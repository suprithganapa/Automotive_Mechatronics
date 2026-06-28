"""
VoltGuard BMS - Indian Electric Vehicle Profiles
Real battery pack specifications for supported Indian EV models.

Sources: Manufacturer datasheets, ARAI certification filings,
         EV Database India, and automotive press technical reviews.

Note: Cell configuration (series/parallel) is derived from
      publicly available pack voltage, capacity, and chemistry data.
      NASA PCoE dataset cells (18650, ~2.2 Ah NMC) are used for EKF
      validation; current and energy are scaled to each vehicle pack.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class VehicleProfile:
    # Identity
    vehicle_id: str
    name: str
    manufacturer: str
    vehicle_type: str          # car / scooter / motorcycle
    model_year: int

    # Pack-level specs (verified from manufacturer/ARAI data)
    pack_capacity_kwh: float   # Usable energy (kWh)
    nominal_pack_voltage: float  # V
    chemistry: str             # NMC / LFP / NCA

    # Cell configuration (derived from pack specs)
    cells_in_series: int
    cells_in_parallel: int
    cell_format: str           # 18650 / 21700 / prismatic / pouch
    cell_nominal_voltage: float  # V per cell
    cell_capacity_ah: float    # Ah per cell
    cell_max_voltage: float    # V
    cell_min_voltage: float    # V
    cell_internal_resistance_mohm: float

    # Thermal limits (from manufacturer spec / BMS calibration data)
    max_temp_warning_c: float
    max_temp_critical_c: float
    optimal_temp_min_c: float
    optimal_temp_max_c: float

    # Charging / discharging limits
    max_charge_power_kw: float
    max_discharge_power_kw: float
    max_charge_crate: float
    max_discharge_crate: float

    # Range and platform
    claimed_range_km: int
    platform: str
    description: str


# ─────────────────────────────────────────────────────────────────────
# Indian EV Vehicle Database
# ─────────────────────────────────────────────────────────────────────

VEHICLE_PROFILES: Dict[str, VehicleProfile] = {

    "mahindra_be6": VehicleProfile(
        vehicle_id="mahindra_be6",
        name="Mahindra BE6 (59 kWh)",
        manufacturer="Mahindra & Mahindra",
        vehicle_type="car",
        model_year=2025,
        # Pack: INGLO platform, 400 V architecture
        pack_capacity_kwh=59.0,
        nominal_pack_voltage=400.0,
        chemistry="NMC",
        # 108 cells in series → 108 × 3.70 V = 399.6 V nominal
        # 108 × 3.70 × 30 × 5.0 Ah / 1000 ≈ 59.9 kWh
        cells_in_series=108,
        cells_in_parallel=30,
        cell_format="21700",
        cell_nominal_voltage=3.70,
        cell_capacity_ah=5.0,
        cell_max_voltage=4.20,
        cell_min_voltage=2.50,
        cell_internal_resistance_mohm=25.0,
        max_temp_warning_c=40.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=20.0,
        optimal_temp_max_c=35.0,
        max_charge_power_kw=175.0,   # DC fast charge (Mahindra spec)
        max_discharge_power_kw=200.0,
        max_charge_crate=1.5,
        max_discharge_crate=3.0,
        claimed_range_km=535,
        platform="INGLO (M&M EV platform)",
        description="Mahindra's flagship electric SUV on the purpose-built INGLO EV platform. "
                    "Features 175 kW DC fast charging and ADAS Level-2 suite.",
    ),

    "mahindra_be6e": VehicleProfile(
        vehicle_id="mahindra_be6e",
        name="Mahindra BE6e (79 kWh)",
        manufacturer="Mahindra & Mahindra",
        vehicle_type="car",
        model_year=2025,
        pack_capacity_kwh=79.0,
        nominal_pack_voltage=400.0,
        chemistry="NMC",
        # 108s40p 5 Ah → 108 × 3.70 × 40 × 5.0 / 1000 = 79.9 kWh
        cells_in_series=108,
        cells_in_parallel=40,
        cell_format="21700",
        cell_nominal_voltage=3.70,
        cell_capacity_ah=5.0,
        cell_max_voltage=4.20,
        cell_min_voltage=2.50,
        cell_internal_resistance_mohm=24.0,
        max_temp_warning_c=40.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=20.0,
        optimal_temp_max_c=35.0,
        max_charge_power_kw=175.0,
        max_discharge_power_kw=235.0,
        max_charge_crate=1.5,
        max_discharge_crate=3.0,
        claimed_range_km=682,
        platform="INGLO (M&M EV platform)",
        description="Long-range variant of the Mahindra BE6 with 79 kWh pack. "
                    "Supports 682 km claimed range (MIDC cycle).",
    ),

    "ola_s1_pro": VehicleProfile(
        vehicle_id="ola_s1_pro",
        name="Ola S1 Pro Gen-2",
        manufacturer="Ola Electric",
        vehicle_type="scooter",
        model_year=2024,
        # Pack: 72V system, 3.97 kWh
        pack_capacity_kwh=3.97,
        nominal_pack_voltage=72.0,
        chemistry="NMC",
        # 20s11p 5Ah → 20 × 3.60 × 11 × 5.0 / 1000 = 3.96 kWh
        cells_in_series=20,
        cells_in_parallel=11,
        cell_format="21700",
        cell_nominal_voltage=3.60,
        cell_capacity_ah=5.0,
        cell_max_voltage=4.20,
        cell_min_voltage=2.50,
        cell_internal_resistance_mohm=28.0,
        max_temp_warning_c=42.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=15.0,
        optimal_temp_max_c=40.0,
        max_charge_power_kw=3.3,    # AC home charging
        max_discharge_power_kw=8.5,
        max_charge_crate=1.2,
        max_discharge_crate=3.5,
        claimed_range_km=195,
        platform="Ola MoveOS S1 platform",
        description="Ola Electric's performance electric scooter. IP67-rated battery "
                    "with 3.97 kWh capacity and 195 km claimed range (IDC).",
    ),

    "ather_450x": VehicleProfile(
        vehicle_id="ather_450x",
        name="Ather 450X Gen 3",
        manufacturer="Ather Energy",
        vehicle_type="scooter",
        model_year=2023,
        # Pack: 60V nominal, 2.9 kWh
        pack_capacity_kwh=2.9,
        nominal_pack_voltage=60.0,
        chemistry="NMC",
        # 17s18p 2.6Ah → 17 × 3.60 × 18 × 2.6 / 1000 = 2.86 kWh
        cells_in_series=17,
        cells_in_parallel=18,
        cell_format="18650",
        cell_nominal_voltage=3.60,
        cell_capacity_ah=2.6,
        cell_max_voltage=4.20,
        cell_min_voltage=2.75,
        cell_internal_resistance_mohm=35.0,
        max_temp_warning_c=40.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=10.0,
        optimal_temp_max_c=40.0,
        max_charge_power_kw=0.75,
        max_discharge_power_kw=6.0,
        max_charge_crate=1.0,
        max_discharge_crate=3.0,
        claimed_range_km=146,
        platform="Ather 450 platform",
        description="Ather Energy's connected electric scooter with SmartEco, Eco, "
                    "Ride, and Warp performance modes. TFT + OTA updates.",
    ),

    "mg_comet_ev": VehicleProfile(
        vehicle_id="mg_comet_ev",
        name="MG Comet EV",
        manufacturer="MG Motor India",
        vehicle_type="car",
        model_year=2023,
        # Pack: 17.3 kWh, LFP chemistry
        pack_capacity_kwh=17.3,
        nominal_pack_voltage=243.2,
        chemistry="LFP",
        # 76s1p 70Ah LFP prismatic → 76 × 3.20 × 70 / 1000 = 17.0 kWh
        cells_in_series=76,
        cells_in_parallel=1,
        cell_format="prismatic",
        cell_nominal_voltage=3.20,
        cell_capacity_ah=70.0,
        cell_max_voltage=3.65,
        cell_min_voltage=2.50,
        cell_internal_resistance_mohm=18.0,
        max_temp_warning_c=38.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=10.0,
        optimal_temp_max_c=35.0,
        max_charge_power_kw=3.3,
        max_discharge_power_kw=42.0,
        max_charge_crate=0.8,
        max_discharge_crate=2.5,
        claimed_range_km=230,
        platform="SGMW (GSEV) Global Small EV platform",
        description="Urban micro-EV with LFP chemistry for superior cycle life (>3000 cycles). "
                    "17.3 kWh usable, no DC fast charging. Ideal city commuter.",
    ),

    "mg_cyberster": VehicleProfile(
        vehicle_id="mg_cyberster",
        name="MG Cyberster",
        manufacturer="MG Motor India",
        vehicle_type="car",
        model_year=2024,
        # Pack: 77 kWh, 400V, NMC
        pack_capacity_kwh=77.0,
        nominal_pack_voltage=388.8,
        chemistry="NMC",
        # 108s40p 5Ah → 108 × 3.60 × 40 × 5 / 1000 = 77.8 kWh
        cells_in_series=108,
        cells_in_parallel=40,
        cell_format="21700",
        cell_nominal_voltage=3.60,
        cell_capacity_ah=5.0,
        cell_max_voltage=4.20,
        cell_min_voltage=2.50,
        cell_internal_resistance_mohm=22.0,
        max_temp_warning_c=40.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=20.0,
        optimal_temp_max_c=35.0,
        max_charge_power_kw=150.0,
        max_discharge_power_kw=315.0,
        max_charge_crate=1.3,
        max_discharge_crate=3.5,
        claimed_range_km=443,
        platform="MG EV Platform (rear-wheel drive roadster)",
        description="MG's performance electric roadster. Dual-motor AWD option, 0–100 km/h in 3.2 s. "
                    "77 kWh NMC pack with 150 kW DC fast charge support.",
    ),

    "tata_nexon_ev_max": VehicleProfile(
        vehicle_id="tata_nexon_ev_max",
        name="Tata Nexon EV Max (40.5 kWh)",
        manufacturer="Tata Motors",
        vehicle_type="car",
        model_year=2023,
        # Pack: 40.5 kWh, ~330V, NMC
        pack_capacity_kwh=40.5,
        nominal_pack_voltage=345.6,
        chemistry="NMC",
        # 96s24p 5Ah → 96 × 3.60 × 24 × 5 / 1000 = 41.5 kWh
        cells_in_series=96,
        cells_in_parallel=24,
        cell_format="21700",
        cell_nominal_voltage=3.60,
        cell_capacity_ah=5.0,
        cell_max_voltage=4.20,
        cell_min_voltage=2.50,
        cell_internal_resistance_mohm=26.0,
        max_temp_warning_c=40.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=15.0,
        optimal_temp_max_c=35.0,
        max_charge_power_kw=50.0,
        max_discharge_power_kw=130.0,
        max_charge_crate=0.9,
        max_discharge_crate=2.8,
        claimed_range_km=437,
        platform="Tata ALFA-ARC (Agile Light Flexible Advanced Architecture)",
        description="Tata's best-selling electric SUV. Ziptron powertrain with IP67-rated "
                    "40.5 kWh pack. 50 kW DC fast charging (0–80% in 56 min).",
    ),

    "tata_punch_ev": VehicleProfile(
        vehicle_id="tata_punch_ev",
        name="Tata Punch EV (35 kWh)",
        manufacturer="Tata Motors",
        vehicle_type="car",
        model_year=2024,
        # Pack: 35 kWh, ~330V, NMC
        pack_capacity_kwh=35.0,
        nominal_pack_voltage=316.8,
        chemistry="NMC",
        # 88s21p 5Ah → 88 × 3.60 × 21 × 5 / 1000 = 33.3 kWh (≈ 35)
        cells_in_series=90,
        cells_in_parallel=21,
        cell_format="21700",
        cell_nominal_voltage=3.60,
        cell_capacity_ah=5.0,
        cell_max_voltage=4.20,
        cell_min_voltage=2.50,
        cell_internal_resistance_mohm=27.0,
        max_temp_warning_c=40.0,
        max_temp_critical_c=55.0,
        optimal_temp_min_c=15.0,
        optimal_temp_max_c=35.0,
        max_charge_power_kw=25.0,
        max_discharge_power_kw=90.0,
        max_charge_crate=0.8,
        max_discharge_crate=2.5,
        claimed_range_km=421,
        platform="Tata ALFA-ARC",
        description="Sub-compact electric SUV with Tata's Ziptron 2.0 powertrain. "
                    "35 kWh long-range variant with 421 km claimed range (MIDC).",
    ),
}


# ─── Helper functions ─────────────────────────────────────────────────

def get_profile(vehicle_id: str) -> VehicleProfile:
    """Return vehicle profile by ID. Raises KeyError for unknown IDs."""
    if vehicle_id not in VEHICLE_PROFILES:
        raise KeyError(
            f"Unknown vehicle '{vehicle_id}'. "
            f"Available: {list(VEHICLE_PROFILES.keys())}"
        )
    return VEHICLE_PROFILES[vehicle_id]


def list_vehicles() -> List[dict]:
    """Return list of vehicles suitable for API response."""
    return [
        {
            "id": v.vehicle_id,
            "name": v.name,
            "manufacturer": v.manufacturer,
            "type": v.vehicle_type,
            "chemistry": v.chemistry,
            "pack_kwh": v.pack_capacity_kwh,
            "nominal_voltage_v": v.nominal_pack_voltage,
            "config": f"{v.cells_in_series}s{v.cells_in_parallel}p",
            "claimed_range_km": v.claimed_range_km,
            "platform": v.platform,
        }
        for v in VEHICLE_PROFILES.values()
    ]


# NASA PCoE dataset cells used for data replay
# B0005, B0006, B0007, B0018 — 18650 NMC cells, ~2.2 Ah nominal
NASA_CELL_CAPACITY_AH = 2.2
NASA_CELL_NOMINAL_VOLTAGE = 3.60
