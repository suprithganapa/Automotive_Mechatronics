# VoltGuard BMS

**Hybrid Predictive Self-Healing Battery Management System for Electric Vehicles**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-FF6600?logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

VoltGuard combines a physics-based **Extended Kalman Filter** (EKF) with **XGBoost** machine learning to estimate battery state, predict stress and degradation, and automatically trigger protective control actions — all in real time over WebSocket.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Training the ML Models](#training-the-ml-models)
- [API Reference](#api-reference)
- [Battery Specifications](#battery-specifications)
- [Self-Healing Logic](#self-healing-logic)
- [Hardware Integration](#hardware-integration)
- [Limitations & Roadmap](#limitations--roadmap)

---

## Features

- **Real-time SoC estimation** via Extended Kalman Filter with temperature-adaptive parameters
- **ML stress prediction** — XGBoost models trained on NASA Battery Dataset predict stress index, temperature 60 s ahead, degradation rate, and remaining useful life
- **Autonomous self-healing** — priority-queued control actions (power limiting, charge tapering, cell balancing, micro-rest, emergency shutdown)
- **Live React dashboard** — WebSocket-connected charts for voltage, current, temperature, stress, and healing log
- **Drive cycle simulation** — realistic UDDS/HWFET-inspired battery simulator for offline testing
- **NASA data support** — direct import and training from `.mat` battery dataset files (B0005–B0018)

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  SENSOR LAYER                                           │
│  Voltage · Current · Temperature · Cell Voltages        │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│  ESTIMATION LAYER  —  ekf_engine.py                     │
│  1RC Thevenin model → SoC, V_rc1, Internal Resistance   │
│  Temperature-adaptive R0/R1 · Coulomb counting fusion   │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│  PREDICTION LAYER  —  ml_predictor.py                   │
│  XGBoost → Stress Index · Temp +60s · Deg. Rate · RUL   │
│  17 engineered features · Rolling statistics · C-rate   │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│  DECISION LAYER  —  self_healing.py                     │
│  Priority queue · Cooldown management · Mode transitions │
│  Power limit · Charge taper · Micro-rest · Balancing    │
└──────────────────────┬──────────────────────────────────┘
                       ▼
┌─────────────────────────────────────────────────────────┐
│  API + FRONTEND  —  api_server.py + React dashboard     │
│  FastAPI · WebSocket · Real-time charts · Healing log   │
└─────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
voltguard-bms/
├── backend/
│   ├── config.py           # Battery parameters & system constants
│   ├── ekf_engine.py       # Extended Kalman Filter (SoC estimation)
│   ├── ml_predictor.py     # XGBoost stress & degradation prediction
│   ├── self_healing.py     # Decision engine & control actions
│   ├── api_server.py       # FastAPI + WebSocket real-time server
│   ├── train_model.py      # ML training pipeline (NASA data support)
│   ├── data/
│   │   ├── B0005.mat       # NASA Battery Dataset discharge cycles
│   │   ├── B0006.mat
│   │   ├── B0007.mat
│   │   ├── B0018.mat
│   │   ├── processed_features.csv
│   │   └── training_data.csv
│   └── models/
│       └── bms_models.pkl  # Trained XGBoost model bundle
├── frontend/
│   ├── src/
│   │   ├── App.jsx         # Main React app
│   │   └── main.jsx        # Entry point
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
├── voltguard_dashboard.jsx  # Self-contained dashboard component
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API server | FastAPI + Uvicorn |
| Real-time comms | WebSocket |
| SoC estimation | NumPy (custom EKF) |
| ML models | XGBoost + scikit-learn |
| Data processing | Pandas + SciPy |
| Frontend | React 19 + Vite |
| Charts | Recharts |
| Icons | Lucide React |

---

## Quick Start

### 1. Clone and install Python dependencies

```bash
git clone https://github.com/<your-username>/voltguard-bms.git
cd voltguard-bms
pip install -r requirements.txt
```

### 2. Train the ML models

```bash
cd backend

# Option A: Use NASA Battery Dataset (.mat files in backend/data/)
python train_model.py --nasa --data_dir ./data

# Option B: Generate synthetic data (no dataset needed)
python train_model.py --synthetic --n_cycles 300

# Option C: Use your own CSV (columns: voltage, current, temperature, capacity)
python train_model.py --data_dir ./data
```

### 3. Start the API server

```bash
python api_server.py
```

| URL | Purpose |
|---|---|
| `http://localhost:8000` | Base URL |
| `http://localhost:8000/docs` | Swagger / OpenAPI docs |
| `ws://localhost:8000/ws/bms` | WebSocket real-time stream |

### 4. Start the React dashboard

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Training the ML Models

The training pipeline (`train_model.py`) supports three data sources and automatically handles feature engineering, train/test splitting, and model evaluation.

### NASA Battery Dataset

1. Download datasets B0005–B0018 from the [NASA PCoE repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)
2. Place `.mat` files in `backend/data/`
3. Run: `python train_model.py --nasa --data_dir ./data`

The pipeline parses nested MATLAB structs, extracts discharge cycles, computes all 17 features, and trains four XGBoost regressors.

### 17 Engineered Features

| # | Feature | Description |
|---|---|---|
| 0–3 | voltage, current, temperature, soc | Raw sensor + EKF output |
| 4–6 | delta_voltage, delta_temp, delta_current | Rate of change |
| 7–9 | avg_current_30s, avg_temp_30s, max_temp_30s | 30 s rolling stats |
| 10–12 | c_rate, power, internal_resistance_est | Derived electrical |
| 13–14 | cycle_count, total_ah_throughput | Cumulative aging |
| 15–16 | temp_gradient, voltage_variance_30s | Stability metrics |

### Trained Model Outputs

| Model key | Target | Description |
|---|---|---|
| `stress` | Stress Index (0–1) | Composite stress metric |
| `temp` | Temp +60 s (°C) | Thermal prediction |
| `degradation` | Degradation rate | Capacity fade per hour |
| `rul` | RUL (cycles) | Remaining useful life |

---

## API Reference

### REST Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/status` | GET | Current BMS state snapshot |
| `/api/health` | GET | Server health check |
| `/api/healing/log` | GET | Recent self-healing actions |
| `/api/degradation` | GET | Degradation and SoH state |

### WebSocket — `ws://localhost:8000/ws/bms`

The server pushes a JSON payload every 500 ms:

```json
{
  "timestamp": 12.5,
  "sensor": {
    "pack_voltage": 340.2,
    "pack_current": 25.4,
    "temperature": 31.2,
    "drive_mode": "urban"
  },
  "estimation": {
    "soc": 0.74,
    "soc_pct": 74.0,
    "internal_resistance": 0.026,
    "energy_remaining_kwh": 51.2,
    "estimated_range_km": 332.8
  },
  "prediction": {
    "stress_index": 0.42,
    "risk_level": "normal",
    "temp_prediction_60s": 32.1,
    "remaining_useful_life": 1850
  },
  "control": {
    "mode": "normal",
    "power_limit_pct": 100,
    "active_actions": []
  },
  "degradation": {
    "soh": 0.991,
    "soh_pct": 99.1,
    "cycle_count": 4.3
  }
}
```

#### Commands (client → server)

```json
{ "action": "reset" }
{ "action": "set_drive_mode", "mode": "highway" }
```

---

## Battery Specifications

| Parameter | Value |
|---|---|
| Chemistry | NMC (Li-ion) |
| Cell | Samsung INR21700-50E |
| Configuration | 96s4p |
| Nominal pack voltage | 345.6 V |
| Pack capacity | ~69 kWh |
| Cell voltage range | 2.5 V – 4.2 V |
| Max temperature (critical) | 50 °C |

EKF Thevenin parameters: `R0 = 25 mΩ`, `R1 = 15 mΩ`, `C1 = 5000 F`, `τ₁ = 75 s`

---

## Self-Healing Logic

The engine evaluates 7 rules each cycle, using a priority queue with cooldown timers to prevent oscillation:

| Priority | Condition | Action |
|---|---|---|
| P0 | Temp ≥ 50 °C | Emergency shutdown |
| P1 | Predicted temp ≥ 50 °C in 60 s | Power limit + cooling boost |
| P2 | Temp ≥ 40 °C | Graduated power reduction |
| P1 | Stress index ≥ 0.85 | 60% power cap + micro-rest |
| P3 | Stress index ≥ 0.60 | Proportional power reduction |
| P2 | C-rate > 2C or SoC > 80% charging | Charge rate taper |
| P5 | Cell imbalance > 50 mV | Active cell balancing |

**System modes:** `normal` → `warning` → `healing` → `micro_rest` → `emergency`

---

## Hardware Integration (ESP32)

```cpp
// ESP32 sends JSON over WebSocket every ~500 ms
{
  "voltage":     analogRead(V_PIN) * V_SCALE,
  "current":     (analogRead(I_PIN) - 512) * I_SCALE,   // ACS712
  "temperature": analogRead(T_PIN) * T_SCALE             // LM35
}
```

See `backend/config.py` for sensor calibration constants.

---

## Limitations & Roadmap

**Current limitations**
- Single representative-cell EKF (not per-cell)
- Analytical stress model used as fallback when no trained ML model is present
- Simplified lumped-parameter thermal model

**Planned improvements**
- Per-cell EKF with cross-cell correlation
- Cloud fleet monitoring dashboard
- Digital twin integration
- Navigation-aware predictive charging
- Electrochemical Impedance Spectroscopy (EIS) integration

---

## License

MIT License — see [LICENSE](LICENSE) for details.
