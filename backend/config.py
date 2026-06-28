"""
VoltGuard BMS - Configuration & Battery Parameters
Based on real Li-ion NMC cell characteristics (Samsung INR21700-50E)
"""

import numpy as np

# ─── Cell Specifications ─────────────────────────────────────────────
CELL_NOMINAL_VOLTAGE = 3.6        # V
CELL_MAX_VOLTAGE = 4.2            # V
CELL_MIN_VOLTAGE = 2.5            # V
CELL_NOMINAL_CAPACITY = 5.0       # Ah
CELL_INTERNAL_RESISTANCE = 0.025  # Ohms (fresh cell)

# ─── Pack Configuration ──────────────────────────────────────────────
CELLS_IN_SERIES = 96              # ~350V nominal pack
CELLS_IN_PARALLEL = 4             # 20 Ah per module
NUM_MODULES = 8                   # 12 cells per module
PACK_NOMINAL_VOLTAGE = CELL_NOMINAL_VOLTAGE * CELLS_IN_SERIES  # 345.6V
PACK_CAPACITY_KWH = (CELL_NOMINAL_CAPACITY * CELLS_IN_PARALLEL * PACK_NOMINAL_VOLTAGE) / 1000  # ~69 kWh

# ─── Thevenin Equivalent Circuit Parameters (1RC Model) ──────────────
R0 = 0.025        # Series resistance (Ohms)
R1 = 0.015        # Polarization resistance (Ohms)
C1 = 5000.0       # Polarization capacitance (Farads)
TAU1 = R1 * C1    # Time constant (75s)

# ─── EKF Tuning Parameters ───────────────────────────────────────────
EKF_PROCESS_NOISE = np.diag([1e-6, 1e-8])   # [SoC, V_rc1]
EKF_MEASUREMENT_NOISE = np.array([[1e-4]])   # Voltage measurement noise
EKF_INITIAL_COVARIANCE = np.diag([0.01, 0.01])

# ─── OCV-SoC Lookup Table (NMC Chemistry) ────────────────────────────
# Derived from Samsung INR21700-50E discharge characterization
OCV_SOC_TABLE = {
    'soc':  [0.0,  0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
             0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0],
    'ocv':  [2.80, 3.25, 3.42, 3.50, 3.55, 3.58, 3.61, 3.63, 3.65, 3.68,
             3.70, 3.73, 3.76, 3.80, 3.84, 3.90, 3.96, 4.02, 4.08, 4.13, 4.20]
}

# ─── Thermal Model Parameters ────────────────────────────────────────
THERMAL_MASS = 1200.0             # J/K (cell thermal mass)
THERMAL_RESISTANCE = 3.5          # K/W (cell-to-coolant)
AMBIENT_TEMP = 25.0               # °C
COOLANT_TEMP = 22.0               # °C
MAX_TEMP_WARNING = 40.0           # °C
MAX_TEMP_CRITICAL = 50.0          # °C
OPTIMAL_TEMP_RANGE = (20.0, 35.0) # °C

# ─── Degradation Model Parameters ────────────────────────────────────
# Semi-empirical aging model: Q_loss = A * exp(Ea/RT) * (Ah_throughput)^z
AGING_PRE_EXPONENTIAL = 3.12e4    # Pre-exponential factor
AGING_ACTIVATION_ENERGY = 31700   # J/mol
GAS_CONSTANT = 8.314              # J/(mol·K)
AGING_POWER_LAW_EXPONENT = 0.55   # Power-law exponent

# ─── Self-Healing Thresholds ─────────────────────────────────────────
HEALING_THRESHOLDS = {
    'temp_warning': 40.0,             # °C - begin power reduction
    'temp_critical': 50.0,            # °C - emergency power cut
    'c_rate_max': 2.0,                # C-rate limit for sustained charging
    'cell_imbalance_mv': 50.0,        # mV - trigger balancing
    'stress_index_warning': 0.6,      # 0-1 normalized stress
    'stress_index_critical': 0.85,    # 0-1 normalized stress
    'min_soc': 0.05,                  # Minimum SoC before shutdown
    'max_soc_fast_charge': 0.80,      # SoC limit for fast charging
    'micro_rest_duration': 30,        # seconds
    'power_reduction_step': 0.15,     # 15% per step
}

# ─── ML Model Features ───────────────────────────────────────────────
ML_FEATURE_NAMES = [
    'voltage', 'current', 'temperature', 'soc',
    'delta_voltage', 'delta_temp', 'delta_current',
    'avg_current_30s', 'avg_temp_30s', 'max_temp_30s',
    'c_rate', 'power', 'internal_resistance_est',
    'cycle_count', 'total_ah_throughput',
    'temp_gradient', 'voltage_variance_30s'
]

ML_TARGET_NAMES = [
    'stress_index',          # 0-1 composite stress metric
    'temp_prediction_60s',   # Temperature 60s ahead
    'degradation_rate',      # Capacity fade rate (per hour)
    'remaining_useful_life'  # Estimated cycles remaining
]

# ─── API Server ───────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
WEBSOCKET_UPDATE_INTERVAL = 0.5   # seconds
DATA_BUFFER_SIZE = 3600           # 30 minutes at 0.5s intervals

# ─── Logging ──────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
