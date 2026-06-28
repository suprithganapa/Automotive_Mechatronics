"""
VoltGuard BMS — Live Vehicle Reader
====================================
Connects to a real EV battery ECU via OBD2 or CAN bus and streams
live telemetry to replace the NASA PCoE replay data.

Supported hardware
------------------
OBD2  :  ELM327 USB / Bluetooth adapter      pip install obd
CAN   :  SocketCAN, PCAN, Kvaser adapters     pip install python-can

When no hardware is present the module returns WAITING status and
the server continues streaming NASA reference data.

Compatible vehicles (OBD2 BMS PIDs)
------------------------------------
Tata Nexon EV, Tata Punch EV  — PIDs 0x2101, 0x2105, 0x2141
MG Comet EV, MG Cyberster     — PIDs 0x220101, 0x220105
Ola S1 Pro, Ather 450X        — CAN J1939 0x7E4 / 0x7EC
Mahindra BE6 / BE6e           — CAN J1939 0x18DA40F1
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, List

logger = logging.getLogger("voltguard.live")


@dataclass
class ConnectionStatus:
    connected: bool = False
    protocol: str = "none"       # "OBD2" | "CAN J1939" | "none"
    port: str = ""
    adapter: str = ""
    baud_rate: int = 0
    last_frame_time: float = 0.0
    error: str = ""
    scan_log: List[str] = field(default_factory=list)


class LiveVehicleReader:
    """
    Hardware interface layer for reading battery telemetry from a real EV ECU.

    Connection priority:
      1. OBD2 via ELM327 (universal, easiest to use)
      2. CAN bus via SocketCAN / PCAN / Kvaser (faster, lower latency)

    When connected, read_frame() returns a dict compatible with
    NASADataReplayer.step() — the BMS pipeline sees no difference.

    When not connected, scan() returns status with scan_log entries
    explaining what was tried and what adapter is needed.
    """

    # ── Manufacturer-specific OBD2 PIDs ─────────────────────────────────
    # Service 0x22 (read data by identifier) — common across Tata/MG/Ola
    PIDS = {
        "pack_status":    bytes.fromhex("222101"),  # voltage, current, temp, SOC
        "cell_voltages":  bytes.fromhex("222141"),  # up to 96 cell voltages
        "temperature_arr":bytes.fromhex("222161"),  # temperature array
        "soh":            bytes.fromhex("222105"),  # state of health
    }

    # ── CAN bus ECU addresses ────────────────────────────────────────────
    # Request / response IDs for battery management ECU
    CAN_ECU_REQUEST  = 0x7E4   # BMS request ID (ISO 15765-4)
    CAN_ECU_RESPONSE = 0x7EC   # BMS response ID
    CAN_BAUD_RATE    = 500_000 # 500 kbps (standard EV CAN)

    def __init__(self):
        self.status = ConnectionStatus()
        self._obd_conn = None
        self._can_bus = None

    # ── Connection methods ───────────────────────────────────────────────

    def scan(self) -> ConnectionStatus:
        """
        Attempt all available connection methods in priority order.
        Non-blocking — returns ConnectionStatus immediately.
        """
        self.status = ConnectionStatus()
        log = self.status.scan_log

        log.append("VoltGuard Live Reader — hardware scan starting")
        log.append("─" * 48)

        # Try OBD2 first (most common adapter)
        log.append("[1/2] Scanning serial ports for ELM327 OBD2 adapter...")
        if self._try_obd2(log):
            return self.status

        # Try CAN bus
        log.append("[2/2] Scanning CAN interfaces (socketcan / PCAN / Kvaser)...")
        if self._try_can(log):
            return self.status

        # Nothing found
        log.append("")
        log.append("No compatible hardware detected.")
        log.append("To use Live Mode, connect one of:")
        log.append("  A) ELM327 USB/BT OBD2 adapter to vehicle OBD2 port")
        log.append("  B) PCAN-USB or SocketCAN dongle to vehicle CAN connector")
        log.append("  Then restart Live Mode.")
        self.status.error = "No hardware detected"
        return self.status

    def _try_obd2(self, log: List[str]) -> bool:
        try:
            import obd
        except ImportError:
            log.append("  python-obd not installed — run: pip install obd")
            return False

        try:
            log.append("  Connecting to OBD2 port...")
            conn = obd.OBD(fast=False, timeout=4)
            if conn.is_connected():
                self._obd_conn = conn
                self.status.connected = True
                self.status.protocol  = "OBD2"
                self.status.adapter   = "ELM327"
                self.status.port      = str(conn.port_name())
                log.append(f"  Connected on {conn.port_name()}")
                log.append(f"  Protocol: {conn.protocol_name()}")
                log.append("  Querying battery ECU...")
                logger.info(f"OBD2 connected on {conn.port_name()}")
                return True
            else:
                log.append("  ELM327 found but ECU not responding.")
                log.append("  Check: ignition ON, OBD2 port seated correctly.")
                return False
        except Exception as exc:
            log.append(f"  OBD2 error: {exc}")
            return False

    def _try_can(self, log: List[str]) -> bool:
        try:
            import can
        except ImportError:
            log.append("  python-can not installed — run: pip install python-can")
            return False

        candidates = [
            ("socketcan", "can0"),
            ("socketcan", "can1"),
            ("pcan",      "PCAN_USBBUS1"),
            ("kvaser",    ""),
        ]
        for bustype, channel in candidates:
            try:
                kwargs = {"bustype": bustype, "bitrate": self.CAN_BAUD_RATE}
                if channel:
                    kwargs["channel"] = channel
                bus = can.interface.Bus(**kwargs)
                self._can_bus = bus
                self.status.connected  = True
                self.status.protocol   = "CAN J1939"
                self.status.port       = channel or bustype
                self.status.baud_rate  = self.CAN_BAUD_RATE
                log.append(f"  CAN bus connected: {bustype}/{channel or 'auto'} @ 500 kbps")
                logger.info(f"CAN connected: {bustype}/{channel}")
                return True
            except Exception:
                continue

        log.append("  No CAN interface found.")
        return False

    # ── Frame reading ────────────────────────────────────────────────────

    def read_frame(self) -> Optional[dict]:
        """
        Read one telemetry frame from the connected vehicle ECU.
        Returns a dict compatible with NASADataReplayer.step(), or None.
        """
        if not self.status.connected:
            return None
        try:
            if self._obd_conn:
                return self._read_obd2()
            if self._can_bus:
                return self._read_can()
        except Exception as exc:
            logger.warning(f"Live read error: {exc}")
            self.status.connected = False
        return None

    def _read_obd2(self) -> Optional[dict]:
        """Read live data via OBD2 service 0x22 custom PIDs."""
        import obd

        def query_raw(pid_bytes: bytes):
            cmd = obd.OBDCommand(
                f"CUSTOM_{pid_bytes.hex()}", f"Custom {pid_bytes.hex()}",
                pid_bytes, 40, lambda m: m.raw(), obd.ECU.BATTERY,
            )
            resp = self._obd_conn.query(cmd)
            return resp.value if (resp and not resp.is_null()) else None

        raw_status = query_raw(self.PIDS["pack_status"])
        raw_cells  = query_raw(self.PIDS["cell_voltages"])

        if raw_status is None:
            return None

        pack_voltage = self._decode_u16(raw_status, 2, scale=0.1)     # 100mV steps
        pack_current = self._decode_s16(raw_status, 4, scale=0.1)     # 100mA signed
        temperature  = self._decode_u8 (raw_status, 6, offset=-40)    # °C
        soc_raw      = self._decode_u8 (raw_status, 7)                # 0-100%

        cells = self._decode_cell_voltages(raw_cells)

        self.status.last_frame_time = time.time()
        return {
            "pack_voltage":  round(pack_voltage, 2),
            "pack_current":  round(pack_current, 2),
            "temperature":   round(temperature,  1),
            "cell_voltages": cells,
            "drive_mode":    "live",
            "data_source":   f"Real Vehicle ECU — OBD2 ({self.status.port})",
        }

    def _read_can(self) -> Optional[dict]:
        """Read live data from CAN bus — J1939 / ISO 15765-4."""
        msg = self._can_bus.recv(timeout=0.5)
        if msg is None:
            return None

        data = msg.data

        # 0x4B0: Battery pack status frame (Tata / MG compatible CAN DBC)
        if msg.arbitration_id == 0x4B0 and len(data) >= 6:
            pack_v = ((data[0] << 8) | data[1]) * 0.1   # 100mV resolution
            pack_i = (((data[2] << 8) | data[3]) - 32768) * 0.1  # signed, 100mA
            temp   = float(data[4]) - 40.0               # °C offset
            soc    = float(data[5])                       # 0-100%

            self.status.last_frame_time = time.time()
            return {
                "pack_voltage":  round(pack_v, 2),
                "pack_current":  round(pack_i, 2),
                "temperature":   round(temp, 1),
                "cell_voltages": [],
                "drive_mode":    "live",
                "data_source":   f"Real Vehicle ECU — CAN J1939 ({self.status.port})",
            }

        # 0x18DA40F1: Mahindra BE-platform BMS (extended ID)
        if msg.is_extended_id and msg.arbitration_id == 0x18DA40F1 and len(data) >= 8:
            pack_v = ((data[0] << 8) | data[1]) * 0.05   # 50mV resolution
            pack_i = (((data[2] << 8) | data[3]) - 2000) * 0.1
            temp   = float(data[4]) - 40.0
            soc    = data[5]

            self.status.last_frame_time = time.time()
            return {
                "pack_voltage":  round(pack_v, 2),
                "pack_current":  round(pack_i, 2),
                "temperature":   round(temp, 1),
                "cell_voltages": [],
                "drive_mode":    "live",
                "data_source":   f"Real Vehicle ECU — CAN J1939 Mahindra ({self.status.port})",
            }

        return None  # Unrecognised frame — keep scanning

    # ── Decoding helpers ─────────────────────────────────────────────────

    @staticmethod
    def _decode_u16(raw: str, offset: int, scale: float = 1.0) -> float:
        try:
            return int(raw[offset*2 : offset*2+4], 16) * scale
        except Exception:
            return 0.0

    @staticmethod
    def _decode_s16(raw: str, offset: int, scale: float = 1.0) -> float:
        try:
            v = int(raw[offset*2 : offset*2+4], 16)
            if v >= 0x8000:
                v -= 0x10000
            return v * scale
        except Exception:
            return 0.0

    @staticmethod
    def _decode_u8(raw: str, offset: int, offset_val: float = 0.0) -> float:
        try:
            return int(raw[offset*2 : offset*2+2], 16) + offset_val
        except Exception:
            return 0.0

    @staticmethod
    def _decode_cell_voltages(raw: Optional[str]) -> List[float]:
        if not raw:
            return []
        cells = []
        try:
            for i in range(0, min(len(raw) - 1, 48), 4):
                v = int(raw[i : i+4], 16) * 0.001  # µV to V
                if 2.0 < v < 5.0:
                    cells.append(round(v, 4))
        except Exception:
            pass
        return cells[:12]   # return up to 12 representative cells

    # ── Cleanup ──────────────────────────────────────────────────────────

    def disconnect(self):
        if self._obd_conn:
            try:
                self._obd_conn.close()
            except Exception:
                pass
        if self._can_bus:
            try:
                self._can_bus.shutdown()
            except Exception:
                pass
        self.status.connected = False
        logger.info("Live reader disconnected")
