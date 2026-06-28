"""
VoltGuard BMS — API Server v2.1
=================================
FastAPI + WebSocket backend.

Data sources
------------
Demo mode  : NASA PCoE B0005–B0018 (.mat files) replayed with configurable
             driving scenarios (Normal / Aggressive / Highway / City).
Live mode  : Real EV battery ECU via OBD2 (ELM327) or CAN bus J1939.
             Falls back to NASA data + WAITING banner when no hardware found.

Driving scenarios (demo mode)
------------------------------
  normal     — everyday urban/suburban driving, 1×C-rate
  aggressive — high-performance, rapid acceleration, 1.45×C-rate
  highway    — sustained motorway speed, 1.15×C-rate
  city       — stop-go urban traffic, 0.65×C-rate with brake phases

WebSocket commands (send as JSON from frontend)
-------------------------------------------------
  {"action":"set_vehicle",  "vehicle_id":"mahindra_be6"}
  {"action":"set_scenario", "scenario":"aggressive"}
  {"action":"set_mode",     "mode":"live"}      # or "demo"
  {"action":"reset"}
"""

import asyncio
import json
import math
import os
import time
import logging
from typing import List, Optional
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import (
    API_HOST, API_PORT, WEBSOCKET_UPDATE_INTERVAL,
    CELL_NOMINAL_CAPACITY,
)
from ekf_engine import PackEstimator
from ml_predictor import StressPredictor, DegradationTracker
from self_healing import SelfHealingEngine
from vehicle_profiles import (
    VEHICLE_PROFILES, VehicleProfile, get_profile, list_vehicles,
    NASA_CELL_CAPACITY_AH,
)
from live_reader import LiveVehicleReader

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("voltguard")

DEFAULT_VEHICLE_ID = "mahindra_be6"
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "bms_models.pkl")

# ─── Driving scenario definitions ──────────────────────────────────────
SCENARIO_CONFIGS = {
    "normal": {
        "label":         "Normal Drive",
        "current_scale": 1.00,
        "batteries":     None,   # all batteries
        "city_mode":     False,
        "description":   "Everyday urban and suburban driving profile",
    },
    "aggressive": {
        "label":         "Aggressive Drive",
        "current_scale": 1.45,
        "batteries":     ["B0007"],  # higher-stress NASA battery
        "city_mode":     False,
        "description":   "High-performance driving — rapid acceleration, high discharge rate",
    },
    "highway": {
        "label":         "Highway Cruise",
        "current_scale": 1.15,
        "batteries":     ["B0005", "B0006"],  # steady discharge batteries
        "city_mode":     False,
        "description":   "Sustained high-speed motorway driving",
    },
    "city": {
        "label":         "City Stop-Go",
        "current_scale": 0.65,
        "batteries":     None,
        "city_mode":     True,   # periodic brake/stop phases
        "description":   "Urban traffic with frequent acceleration and braking",
    },
}


# ─── NASA Dataset Replayer ─────────────────────────────────────────────

class NASADataReplayer:
    """
    Replays real NASA PCoE battery discharge cycles in sequence,
    scaled to the selected vehicle pack configuration and driving scenario.

    Scaling equations
    -----------------
    pack_voltage = cell_voltage × n_series              (exact — series stacking)
    pack_current = cell_current × n_parallel × (cap_v / cap_nasa)

    Driving scenario modifiers
    --------------------------
    current_scale: multiplied onto pack_current to represent different C-rates.
    city_mode:     inserts short zero-current stops every ~15 s to simulate
                   stop-go traffic.  Voltage trajectory is unchanged.
    """

    def __init__(self, data_dir: str):
        self.cycles: List[dict] = []
        self.cycle_idx  = 0
        self.sample_idx = 0
        self.elapsed    = 0.0

        self.vehicle: VehicleProfile = get_profile(DEFAULT_VEHICLE_ID)
        self.scenario = "normal"
        self._scenario_scale   = 1.00
        self._scenario_city    = False
        self._active_cycles: List[dict] = []

        self._load_nasa_cycles(data_dir)
        self._apply_scenario("normal")

    # ── Data loading ──────────────────────────────────────────────────

    def _load_nasa_cycles(self, data_dir: str) -> None:
        try:
            from scipy.io import loadmat
        except ImportError:
            raise ImportError("scipy is required: pip install scipy")

        mat_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".mat")])
        if not mat_files:
            raise FileNotFoundError(
                f"No .mat files found in '{data_dir}'.\n"
                "Download NASA PCoE B0005.mat – B0018.mat and place them in the data/ folder."
            )

        for fname in mat_files:
            path = os.path.join(data_dir, fname)
            try:
                cycles = self._extract_discharge_cycles(
                    loadmat(path, simplify_cells=True), fname
                )
                self.cycles.extend(cycles)
                logger.info(f"  {fname}: {len(cycles)} discharge cycles loaded")
            except Exception as exc:
                logger.warning(f"  {fname}: could not parse — {exc}")

        if not self.cycles:
            raise RuntimeError(
                "No discharge cycle data could be extracted. "
                "Check that the .mat files are NASA PCoE format (B0005–B0018)."
            )

        logger.info(
            f"NASA dataset ready: {len(self.cycles)} discharge cycles "
            f"across {len(mat_files)} batteries"
        )

    def _extract_discharge_cycles(self, mat: dict, filename: str) -> List[dict]:
        battery_key = next((k for k in mat if not k.startswith("__")), None)
        if battery_key is None:
            return []

        battery    = mat[battery_key]
        cycles_raw = self._get_field(battery, "cycle")
        if cycles_raw is None:
            return []

        if isinstance(cycles_raw, np.ndarray):
            cycles_raw = cycles_raw.flatten()

        extracted = []
        for cycle in cycles_raw:
            try:
                ctype = self._get_scalar_str(cycle, "type")
                if "discharge" not in ctype.lower():
                    continue

                data = self._get_field(cycle, "data")
                if data is None:
                    continue
                if isinstance(data, np.ndarray) and data.ndim > 0:
                    data = data.flat[0]

                v        = self._get_array(data, ["Voltage_measured", "Voltage_load"])
                i        = self._get_array(data, ["Current_measured", "Current_load"])
                t        = self._get_array(data, ["Temperature_measured"])
                time_arr = self._get_array(data, ["Time"])

                if len(v) < 20 or len(i) < 20:
                    continue

                n = min(len(v), len(i))
                if len(t) == 0:
                    t = np.full(n, 24.0)
                if len(time_arr) == 0:
                    time_arr = np.arange(n, dtype=float)

                v, i, t = v[:n], np.abs(i[:n]), t[:n]
                valid = (v > 2.0) & (v < 4.5) & (i >= 0)
                if valid.sum() < 10:
                    continue

                extracted.append({
                    "voltage":     v[valid].astype(np.float32),
                    "current":     i[valid].astype(np.float32),
                    "temperature": t[valid if len(t) == n else slice(None)].astype(np.float32),
                    "time":        time_arr[valid].astype(np.float32),
                    "battery":     filename.replace(".mat", ""),
                    "n_samples":   int(valid.sum()),
                })
            except Exception:
                continue

        return extracted

    # ── Field access helpers ──────────────────────────────────────────

    def _get_field(self, obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        if hasattr(obj, "dtype") and obj.dtype.names and key in obj.dtype.names:
            val = obj[key]
            return val.flat[0] if (hasattr(val, "flat") and val.size == 1) else val
        return None

    def _get_scalar_str(self, obj, key) -> str:
        v = self._get_field(obj, key)
        if v is None:
            return ""
        if isinstance(v, np.ndarray):
            v = v.flat[0] if v.size == 1 else v
        return str(v).strip()

    def _get_array(self, obj, keys: List[str]) -> np.ndarray:
        for key in keys:
            val = self._get_field(obj, key)
            if val is not None:
                arr = np.array(val).flatten()
                if len(arr) > 0:
                    return arr
        return np.array([])

    # ── Scenario management ───────────────────────────────────────────

    def _apply_scenario(self, scenario: str) -> None:
        cfg = SCENARIO_CONFIGS.get(scenario, SCENARIO_CONFIGS["normal"])
        self._scenario_scale = cfg["current_scale"]
        self._scenario_city  = cfg["city_mode"]

        if cfg["batteries"]:
            filtered = [c for c in self.cycles
                        if any(b in c["battery"] for b in cfg["batteries"])]
            self._active_cycles = filtered if filtered else self.cycles
        else:
            self._active_cycles = self.cycles

        self.cycle_idx  = 0
        self.sample_idx = 0
        self.elapsed    = 0.0

    def set_scenario(self, scenario: str) -> bool:
        if scenario not in SCENARIO_CONFIGS:
            return False
        self.scenario = scenario
        self._apply_scenario(scenario)
        logger.info(f"Scenario: {SCENARIO_CONFIGS[scenario]['label']}")
        return True

    def set_vehicle(self, vehicle_id: str) -> bool:
        if vehicle_id not in VEHICLE_PROFILES:
            return False
        self.vehicle  = get_profile(vehicle_id)
        self.elapsed  = 0.0
        self.cycle_idx  = 0
        self.sample_idx = 0
        logger.info(f"Vehicle switched to: {self.vehicle.name}")
        return True

    # ── Step function (called at 2 Hz) ─────────────────────────────────

    def step(self, dt: float = 0.5) -> dict:
        """Return next sample from the NASA dataset scaled to vehicle pack."""
        cycles = self._active_cycles
        cycle  = cycles[self.cycle_idx % len(cycles)]

        if self.sample_idx >= cycle["n_samples"]:
            self.cycle_idx  = (self.cycle_idx + 1) % len(cycles)
            self.sample_idx = 0
            cycle = cycles[self.cycle_idx]

        s      = self.sample_idx
        cell_v = float(cycle["voltage"][s])
        cell_i = float(cycle["current"][s])
        cell_t = float(cycle["temperature"][s])
        self.sample_idx += 1
        self.elapsed    += dt

        # ── Scenario current modifier ─────────────────────────────────
        if self._scenario_city:
            # 15-second stop-go cycle: ~2 s brake, ~2 s accel, remainder cruise
            phase = self.elapsed % 15.0
            if phase < 2.0:
                cell_i *= 0.04    # near-zero during stop/regen
            elif phase < 4.0:
                cell_i *= 1.25    # acceleration burst
            else:
                cell_i *= 0.65    # steady city cruise
        else:
            cell_i *= self._scenario_scale

        v = self.vehicle

        # ── Voltage: remap NASA NMC range [2.70–4.20 V] to vehicle cell range ──
        # This correctly handles LFP (MG Comet: 2.50–3.65 V) and other chemistries.
        _NASA_V_MIN, _NASA_V_MAX = 2.70, 4.20
        norm = max(0.0, min(1.0, (cell_v - _NASA_V_MIN) / (_NASA_V_MAX - _NASA_V_MIN)))
        vehicle_cell_v = v.cell_min_voltage + norm * (v.cell_max_voltage - v.cell_min_voltage)
        pack_voltage   = vehicle_cell_v * v.cells_in_series

        # ── Current: scale so C-rate is preserved per vehicle cell capacity ──
        current_scale = v.cells_in_parallel * (v.cell_capacity_ah / NASA_CELL_CAPACITY_AH)
        pack_current  = cell_i * current_scale

        # Deterministic cell-to-cell variation (slow seed = stable visual)
        seed = int(self.elapsed / 10.0)
        rng  = np.random.default_rng(seed)
        cell_voltages = [
            round(vehicle_cell_v + float(rng.normal(0.0, 0.003)), 4)
            for _ in range(12)
        ]

        return {
            "timestamp":    round(self.elapsed, 2),
            "pack_voltage": round(pack_voltage,  3),
            "pack_current": round(pack_current,  2),
            "temperature":  round(cell_t,        2),
            "cell_voltages": cell_voltages,
            "drive_mode":   "demo",
            "data_source":  f"NASA PCoE — {cycle['battery']}",
            "scenario":     self.scenario,
            "cycle_index":  self.cycle_idx,
        }


# ─── BMS Controller ────────────────────────────────────────────────────

class BMSController:
    """
    Orchestrates EKF, XGBoost ML predictor, AI self-healing engine,
    and the data source (NASA replayer in demo mode, live reader in live mode).
    """

    def __init__(self, data_dir: str, model_path: Optional[str] = None):
        v = get_profile(DEFAULT_VEHICLE_ID)

        self.replayer = NASADataReplayer(data_dir)
        self.pack_estimator = PackEstimator(
            n_cells=v.cells_in_series,
            n_parallel=v.cells_in_parallel,
            cell_capacity_ah=v.cell_capacity_ah,
            cell_nominal_voltage=v.cell_nominal_voltage,
        )
        self.predictor = StressPredictor(
            model_path=model_path if (model_path and os.path.exists(model_path)) else None
        )
        self.healer     = SelfHealingEngine()
        self.degradation = DegradationTracker(
            initial_capacity=v.cell_capacity_ah * v.cells_in_parallel
        )
        self.current_vehicle = v

        # Mode management
        self.app_mode    = "demo"   # "demo" | "live"
        self.scenario    = "normal"
        self.live_reader = LiveVehicleReader()
        self.live_status = "idle"   # idle / scanning / waiting / connected

    def set_vehicle(self, vehicle_id: str) -> bool:
        ok = self.replayer.set_vehicle(vehicle_id)
        if ok:
            v = get_profile(vehicle_id)
            self.current_vehicle = v
            self.pack_estimator  = PackEstimator(
                n_cells=v.cells_in_series,
                n_parallel=v.cells_in_parallel,
                cell_capacity_ah=v.cell_capacity_ah,
                cell_nominal_voltage=v.cell_nominal_voltage,
            )
            self.degradation = DegradationTracker(
                initial_capacity=v.cell_capacity_ah * v.cells_in_parallel
            )
        return ok

    def set_scenario(self, scenario: str) -> bool:
        ok = self.replayer.set_scenario(scenario)
        if ok:
            self.scenario = scenario
        return ok

    def switch_to_demo(self) -> None:
        self.app_mode   = "demo"
        self.live_status = "idle"
        self.live_reader.disconnect()

    def switch_to_live(self) -> dict:
        """Attempt hardware connection. Returns connection status dict."""
        self.app_mode    = "live"
        self.live_status = "scanning"
        status = self.live_reader.scan()
        if status.connected:
            self.live_status = "connected"
        else:
            self.live_status = "waiting"
        return {
            "connected":  status.connected,
            "protocol":   status.protocol,
            "port":       status.port,
            "adapter":    status.adapter,
            "baud_rate":  status.baud_rate,
            "error":      status.error,
            "scan_log":   status.scan_log,
        }

    def process_step(self) -> dict:
        """Run one complete BMS cycle and return telemetry frame."""
        # ── Sensor data ───────────────────────────────────────────────
        if self.app_mode == "live" and self.live_status == "connected":
            sensor = self.live_reader.read_frame()
            if sensor is None:
                # Lost connection — fall back to NASA
                self.live_status = "waiting"
                sensor = self.replayer.step(dt=WEBSOCKET_UPDATE_INTERVAL)
        else:
            sensor = self.replayer.step(dt=WEBSOCKET_UPDATE_INTERVAL)

        # ── EKF state estimation ──────────────────────────────────────
        v = self.current_vehicle
        # Vehicle-specific efficiency (km/kWh) derived from claimed range
        _eff = v.claimed_range_km / max(v.pack_capacity_kwh, 0.1)
        ekf_result = self.pack_estimator.step(
            pack_voltage=sensor["pack_voltage"],
            pack_current=sensor["pack_current"],
            temperature=sensor["temperature"],
            dt=WEBSOCKET_UPDATE_INTERVAL,
            range_efficiency_km_kwh=_eff,
        )

        cell_v = sensor["pack_voltage"] / v.cells_in_series
        cell_i = sensor["pack_current"] / v.cells_in_parallel

        # ── XGBoost ML prediction ─────────────────────────────────────
        prediction = self.predictor.predict(
            voltage=cell_v,
            current=cell_i,
            temperature=sensor["temperature"],
            soc=ekf_result["soc"],
            internal_resistance=ekf_result["internal_resistance"],
            dt=WEBSOCKET_UPDATE_INTERVAL,
        )

        # ── AI self-healing engine ────────────────────────────────────
        control = self.healer.evaluate(
            soc=ekf_result["soc"],
            temperature=sensor["temperature"],
            current=sensor["pack_current"],
            voltage=sensor["pack_voltage"],
            stress_index=prediction.stress_index,
            temp_prediction=prediction.temp_prediction_60s,
            degradation_rate=prediction.degradation_rate,
            risk_level=prediction.risk_level,
            cell_voltages=sensor["cell_voltages"],
        )

        self.degradation.update(
            ah_delta=abs(cell_i) * WEBSOCKET_UPDATE_INTERVAL / 3600,
            avg_temperature=sensor["temperature"],
        )

        scenario_cfg = SCENARIO_CONFIGS.get(self.scenario, SCENARIO_CONFIGS["normal"])

        return {
            "timestamp":  sensor["timestamp"],
            "sensor":     sensor,
            "estimation": ekf_result,
            "prediction": self.predictor.to_dict(prediction),
            "control": {
                "mode":              control.system_mode.value,
                "power_limit_pct":   control.power_limit_pct,
                "charge_rate_limit": control.charge_rate_limit_c,
                "cooling_duty":      control.cooling_duty_cycle,
                "balancing":         control.balancing_active,
                "micro_rest":        control.micro_rest_active,
                "active_actions":    control.active_actions,
            },
            "degradation": self.degradation.get_state(),
            "vehicle": {
                "id":       v.vehicle_id,
                "name":     v.name,
                "chemistry":v.chemistry,
                "pack_kwh": v.pack_capacity_kwh,
                "config":   f"{v.cells_in_series}s{v.cells_in_parallel}p",
            },
            "system": {
                "app_mode":       self.app_mode,
                "scenario":       self.scenario,
                "scenario_label": scenario_cfg["label"],
                "live_status":    self.live_status,
            },
        }


# ─── FastAPI Application ───────────────────────────────────────────────

bms: Optional[BMSController] = None
active_connections: List[WebSocket] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global bms
    logger.info("VoltGuard BMS Server starting...")
    bms  = BMSController(data_dir=DATA_DIR, model_path=MODEL_PATH)
    task = asyncio.create_task(broadcast_loop())
    logger.info(
        f"\n{'='*55}\n"
        f"  VoltGuard BMS Server\n"
        f"  Dashboard:  http://localhost:{API_PORT}\n"
        f"  WebSocket:  ws://localhost:{API_PORT}/ws/bms\n"
        f"  API Docs:   http://localhost:{API_PORT}/docs\n"
        f"  Data:       NASA PCoE B0005–B0018 (real measurements)\n"
        f"{'='*55}\n"
    )
    yield
    task.cancel()


app = FastAPI(
    title="VoltGuard BMS API",
    version="2.1.0",
    description=(
        "AI-Adaptive Predictive Self-Healing Battery Management System. "
        "Demo: NASA PCoE real data replay. Live: OBD2 / CAN bus vehicle ECU."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def broadcast_loop():
    """Continuously process and broadcast BMS telemetry to all connected clients."""
    while True:
        if active_connections and bms:
            try:
                data    = bms.process_step()
                message = json.dumps(data)
                dead    = []
                for ws in active_connections:
                    try:
                        await ws.send_text(message)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    if ws in active_connections:
                        active_connections.remove(ws)
            except Exception as exc:
                logger.error(f"Broadcast error: {exc}")
        await asyncio.sleep(WEBSOCKET_UPDATE_INTERVAL)


@app.websocket("/ws/bms")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    logger.info(f"Client connected (total: {len(active_connections)})")
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                cmd = json.loads(raw)
            except json.JSONDecodeError:
                continue

            action = cmd.get("action", "")

            # ── Vehicle selection ─────────────────────────────────────
            if action == "set_vehicle":
                vid = cmd.get("vehicle_id", "")
                if bms and bms.set_vehicle(vid):
                    await websocket.send_text(json.dumps({
                        "type":         "vehicle_changed",
                        "vehicle_id":   vid,
                        "vehicle_name": VEHICLE_PROFILES[vid].name,
                    }))
                else:
                    await websocket.send_text(json.dumps({
                        "type":    "error",
                        "message": f"Unknown vehicle: {vid}",
                    }))

            # ── Driving scenario ──────────────────────────────────────
            elif action == "set_scenario":
                sid = cmd.get("scenario", "normal")
                if bms and bms.set_scenario(sid):
                    cfg = SCENARIO_CONFIGS[sid]
                    await websocket.send_text(json.dumps({
                        "type":        "scenario_changed",
                        "scenario":    sid,
                        "label":       cfg["label"],
                        "description": cfg["description"],
                    }))
                else:
                    await websocket.send_text(json.dumps({
                        "type":    "error",
                        "message": f"Unknown scenario: {sid}",
                    }))

            # ── Demo / Live mode switch ───────────────────────────────
            elif action == "set_mode":
                mode = cmd.get("mode", "demo")
                if bms:
                    if mode == "live":
                        # Run scan in background so WS doesn't block
                        async def do_live_connect():
                            info = await asyncio.to_thread(bms.switch_to_live)
                            await websocket.send_text(json.dumps({
                                "type":    "live_status",
                                "status":  bms.live_status,
                                "info":    info,
                                "log":     info.get("scan_log", []),
                            }))
                        asyncio.create_task(do_live_connect())
                        # Immediate ack
                        await websocket.send_text(json.dumps({
                            "type":   "mode_changed",
                            "mode":   "live",
                            "status": "scanning",
                        }))
                    else:
                        bms.switch_to_demo()
                        await websocket.send_text(json.dumps({
                            "type":   "mode_changed",
                            "mode":   "demo",
                            "status": "idle",
                        }))

            # ── Reset ─────────────────────────────────────────────────
            elif action == "reset":
                if bms:
                    bms.replayer.cycle_idx  = 0
                    bms.replayer.sample_idx = 0
                    bms.replayer.elapsed    = 0.0

    except WebSocketDisconnect:
        if websocket in active_connections:
            active_connections.remove(websocket)
        logger.info(f"Client disconnected (total: {len(active_connections)})")


# ─── REST Endpoints ────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    if not bms:
        return JSONResponse({"error": "BMS not initialized"}, status_code=503)
    return JSONResponse(bms.process_step())


@app.get("/api/vehicles")
async def get_vehicles():
    return JSONResponse({"vehicles": list_vehicles()})


@app.get("/api/scenarios")
async def get_scenarios():
    return JSONResponse({
        "scenarios": [
            {"id": k, **{kk: vv for kk, vv in v.items() if kk != "batteries"}}
            for k, v in SCENARIO_CONFIGS.items()
        ]
    })


@app.get("/api/live/status")
async def get_live_status():
    if not bms:
        return JSONResponse({})
    s = bms.live_reader.status
    return JSONResponse({
        "live_status": bms.live_status,
        "connected":   s.connected,
        "protocol":    s.protocol,
        "port":        s.port,
        "adapter":     s.adapter,
    })


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "version": "2.1.0", "name": "VoltGuard BMS"}


@app.get("/api/healing/log")
async def get_healing_log():
    if not bms:
        return JSONResponse({"actions": []})
    return JSONResponse({"actions": bms.healer.get_action_log()})


@app.get("/api/degradation")
async def get_degradation():
    if not bms:
        return JSONResponse({})
    return JSONResponse(bms.degradation.get_state())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
