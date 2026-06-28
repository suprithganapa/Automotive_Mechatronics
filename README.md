# VoltGuard BMS v2.1

**AI-Powered Predictive Self-Healing Battery Management System for Indian Electric Vehicles**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-FF6600)
![NASA Data](https://img.shields.io/badge/Data-NASA%20PCoE%20B0005--B0018-blue)
![License](https://img.shields.io/badge/License-MIT-green)

VoltGuard is a full-stack BMS that runs on **real NASA PCoE battery data** — no synthetic values anywhere in the pipeline. A physics-based **Extended Kalman Filter** handles SoC estimation; four **XGBoost models** trained on NASA discharge cycles predict stress, thermal events, degradation rate, and remaining useful life; and an **AI Intervention Engine** autonomously issues protective control actions — all streamed live over WebSocket to a React engineering dashboard.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Supported Indian EVs](#supported-indian-evs)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Training the AI Models](#training-the-ai-models)
- [Driving Scenarios (Demo Mode)](#driving-scenarios-demo-mode)
- [Live Vehicle Connection](#live-vehicle-connection)
- [API Reference](#api-reference)
- [Self-Healing / AI Intervention Logic](#self-healing--ai-intervention-logic)
- [Limitations & Roadmap](#limitations--roadmap)

---

## Features

- **Real NASA PCoE data** — B0005, B0006, B0007, B0018 `.mat` files; 18650 NMC Li-ion discharge cycles replayed and scaled to each vehicle pack
- **Extended Kalman Filter (EKF)** — 1RC Thevenin model, temperature-adaptive R0/R1, fused coulomb counting; capacity and voltage range configured per vehicle chemistry
- **AI Predictive Engine (XGBoost × 4)** — stress index, 60 s temperature forecast, degradation rate, remaining useful life; 17 engineered rolling features
- **AI Intervention Engine** — 7-rule priority queue with cooldown management; autonomous power limiting, charge tapering, micro-rest, cell balancing, emergency shutdown
- **8 Indian EV vehicle profiles** — real battery specs (series/parallel config, chemistry, voltage range, cell capacity) for Mahindra, Tata, MG, Ola, Ather
- **4 driving scenarios** — Normal Drive, Aggressive (1.45× current), Highway Cruise, City Stop-Go (15 s cycle with regen phases)
- **Live vehicle connection** — OBD2 (ELM327 adapter) and CAN bus (SocketCAN/PCAN/Kvaser) hardware interface; falls back to NASA data when no hardware is present
- **Engineering dashboard** — React 19 + Recharts; tabbed waveform charts (Pack Voltage, Pack Current, Cell Temperature, Stress Index), EKF state readout, AI Predictive Engine panel, AI Intervention Log, cell voltage bar array
- **Demo / Live mode toggle** — Demo mode replays NASA data with selectable driving scenario; Live mode scans for real EV ECU hardware

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  DATA LAYER                                                      │
│  Demo: NASA PCoE B0005–B0018 (real .mat discharge cycles)        │
│  Live: OBD2 (ELM327) / CAN bus (SocketCAN · PCAN · Kvaser)      │
│  Voltage remapped per vehicle chemistry (NMC / LFP / NCA)        │
└─────────────────────────┬────────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  ESTIMATION LAYER  —  ekf_engine.py                              │
│  1RC Thevenin EKF · State: [SoC, V_rc1]                         │
│  Adaptive R0/R1 with temperature · Vehicle cell capacity aware   │
│  Energy & range corrected per vehicle (km/kWh from spec)         │
└─────────────────────────┬────────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  PREDICTION LAYER  —  ml_predictor.py                            │
│  XGBoost × 4: Stress Index · Temp +60s · Deg. Rate · RUL        │
│  17 engineered features · Rolling stats · C-rate · Cycle count   │
│  Trained exclusively on NASA PCoE real discharge measurements    │
└─────────────────────────┬────────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  AI INTERVENTION ENGINE  —  self_healing.py                      │
│  7-rule priority queue · Cooldown timers · Mode state machine    │
│  Power limit · Charge taper · Cell balance · Micro-rest · E-stop │
└─────────────────────────┬────────────────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│  API + DASHBOARD  —  api_server.py + React + Recharts            │
│  FastAPI · WebSocket 2 Hz · Driving scenarios · Demo/Live toggle  │
│  Waveform charts · EKF readout · AI Intervention Log             │
└──────────────────────────────────────────────────────────────────┘
```

---

## Supported Indian EVs

| Vehicle | Chemistry | Config | Pack | Range |
|---|---|---|---|---|
| Mahindra BE6 (59 kWh) | NMC | 108s30p | 400 V | 535 km |
| Mahindra BE6e (79 kWh) | NMC | 108s40p | 400 V | 682 km |
| Tata Nexon EV Max | NMC | 96s24p | 345 V | 437 km |
| Tata Punch EV | NMC | 90s21p | 317 V | 421 km |
| MG Cyberster | NMC | 108s40p | 389 V | 443 km |
| MG Comet EV | LFP | 76s1p | 243 V | 230 km |
| Ola S1 Pro Gen-2 | NMC | 20s11p | 72 V | 195 km |
| Ather 450X Gen 3 | NMC | 17s18p | 60 V | 146 km |

Each profile stores full cell specs (Ah capacity, min/max voltage, IR, thermal limits) used for voltage remapping, EKF coulomb counting, energy calculation, and range estimation.

---

## Project Structure

```
voltguard-bms/
├── backend/
│   ├── config.py             # EKF parameters, thresholds, ML feature list
│   ├── ekf_engine.py         # Extended Kalman Filter + PackEstimator
│   ├── ml_predictor.py       # XGBoost inference + feature engineering
│   ├── self_healing.py       # AI Intervention Engine (7-rule priority queue)
│   ├── api_server.py         # FastAPI + WebSocket + NASADataReplayer + BMSController
│   ├── train_model.py        # ML training pipeline (NASA .mat files only)
│   ├── vehicle_profiles.py   # 8 Indian EV battery specifications
│   ├── live_reader.py        # OBD2 / CAN bus hardware interface
│   ├── degradation.py        # Ah-throughput degradation tracker + SoH
│   ├── data/
│   │   ├── B0005.mat         # NASA PCoE 18650 NMC discharge data
│   │   ├── B0006.mat
│   │   ├── B0007.mat
│   │   ├── B0018.mat
│   │   ├── processed_features.csv
│   │   └── training_data.csv
│   └── models/
│       └── bms_models.pkl    # Trained XGBoost bundle (4 models)
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # React engineering dashboard (~700 lines)
│   │   └── main.jsx
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API server | FastAPI + Uvicorn |
| Real-time comms | WebSocket (2 Hz broadcast) |
| SoC estimation | NumPy — custom EKF (1RC Thevenin) |
| ML models | XGBoost + scikit-learn |
| Data source | NASA PCoE B0005–B0018 (real .mat files) |
| Hardware interface | python-obd (OBD2) + python-can (CAN bus) |
| Frontend | React 19 + Vite |
| Charts | Recharts (AreaChart + LineChart) |
| Styling | Inline CSS, dark engineering theme |

---

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- NASA PCoE `.mat` files: B0005.mat, B0006.mat, B0007.mat, B0018.mat — place in `backend/data/`
  - Download from: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/voltguard-bms.git
cd voltguard-bms
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the AI models

The pipeline reads only NASA `.mat` files — no synthetic data.

```bash
cd backend
python train_model.py --nasa --data_dir ./data
```

This parses the nested MATLAB structs, extracts all discharge cycles, engineers 17 features, and trains four XGBoost regressors saved to `models/bms_models.pkl`.

### 4. Start the backend server

```bash
python api_server.py
```

| URL | Purpose |
|---|---|
| `http://localhost:8000` | Base |
| `http://localhost:8000/docs` | Swagger / OpenAPI |
| `ws://localhost:8000/ws/bms` | WebSocket stream (2 Hz) |
| `http://localhost:8000/api/vehicles` | Vehicle profiles list |
| `http://localhost:8000/api/scenarios` | Driving scenarios list |

### 5. Start the React dashboard

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## Training the AI Models

The training pipeline (`train_model.py`) only accepts NASA PCoE `.mat` files. No synthetic or manually generated data is used anywhere in the system.

### NASA PCoE Dataset

- Cells: 18650 NMC Li-ion, ~2.2 Ah nominal, charged to 4.2 V, discharged to 2.7 V at 25 °C
- Batteries used: B0005, B0006, B0007, B0018
- Features extracted from discharge cycles only

### 17 Engineered Features

| # | Feature | Description |
|---|---|---|
| 0–3 | voltage, current, temperature, soc | Raw sensor + EKF output |
| 4–6 | delta_voltage, delta_temp, delta_current | Rate of change (per step) |
| 7–9 | avg_current_30s, avg_temp_30s, max_temp_30s | 30 s rolling statistics |
| 10–12 | c_rate, power, internal_resistance_est | Derived electrical quantities |
| 13–14 | cycle_count, total_ah_throughput | Cumulative aging state |
| 15–16 | temp_gradient, voltage_variance_30s | Stability / anomaly metrics |

### Four Model Outputs

| Model | Target | Unit |
|---|---|---|
| `stress` | Composite stress index | 0 – 1 |
| `temp` | Cell temperature 60 s ahead | °C |
| `degradation` | Capacity fade rate | cap.loss / hr |
| `rul` | Remaining useful life | discharge cycles |

---

## Driving Scenarios (Demo Mode)

Select from the scenario bar at the top of the dashboard. Each scenario modifies the replay current scale and cycle selection:

| Scenario | Current Scale | Behaviour |
|---|---|---|
| Normal Drive | 1.00× | Everyday urban / suburban profile |
| Aggressive | 1.45× | High-performance rapid acceleration |
| Highway Cruise | 1.15× | Sustained motorway speed |
| City Stop-Go | 0.65× avg | 15 s cycle: 2 s brake (0.04×) → 2 s accel (1.25×) → 11 s cruise |

Switching scenario resets the data replay and clears chart history.

---

## Live Vehicle Connection

Click **Connect Real Vehicle** in the scenario bar to enter Live Mode. VoltGuard attempts to connect to the vehicle ECU in priority order:

1. **OBD2** via ELM327 USB/Bluetooth adapter (`pip install obd`)
   - Reads BMS PIDs: 0x2101 (pack status), 0x2141 (cell voltages), 0x2105 (SoH)
   - Compatible with Tata Nexon EV, Tata Punch EV, MG Comet EV, MG Cyberster

2. **CAN bus** via SocketCAN / PCAN-USB / Kvaser (`pip install python-can`)
   - Frame 0x4B0: pack voltage, current, temperature, SoC
   - Frame 0x18DA40F1: Mahindra BE-platform extended CAN
   - Compatible with Ola S1 Pro, Ather 450X, Mahindra BE6

When no hardware is detected, the dashboard shows a **Waiting** banner and continues streaming NASA reference data. A full scan log is displayed explaining what was tried.

---

## API Reference

### REST Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/status` | GET | Current BMS state snapshot |
| `/api/vehicles` | GET | All supported vehicle profiles |
| `/api/scenarios` | GET | Driving scenario configurations |
| `/api/healing/log` | GET | Recent AI intervention events |
| `/api/degradation` | GET | SoH, cycle count, Ah throughput |
| `/api/live/status` | GET | Live vehicle connection status |

### WebSocket — `ws://localhost:8000/ws/bms`

Server pushes every 500 ms:

```json
{
  "timestamp": 12.5,
  "sensor": {
    "pack_voltage": 419.4,
    "pack_current": 102.3,
    "temperature": 31.2,
    "cell_voltages": [3.881, 3.883, ...],
    "data_source": "NASA PCoE — B0005",
    "scenario": "normal"
  },
  "estimation": {
    "soc": 0.74,
    "soc_pct": 74.0,
    "internal_resistance": 0.026,
    "energy_remaining_kwh": 43.7,
    "estimated_range_km": 396.4
  },
  "prediction": {
    "stress_index": 0.42,
    "risk_level": "normal",
    "temp_prediction_60s": 32.1,
    "degradation_rate": 0.0012,
    "remaining_useful_life": 1850
  },
  "control": {
    "mode": "normal",
    "power_limit_pct": 100,
    "balancing": false,
    "micro_rest": false,
    "cooling_duty": 0.5,
    "active_actions": []
  },
  "degradation": {
    "soh": 0.991,
    "soh_pct": 99.1,
    "cycle_count": 4.3
  },
  "vehicle": {
    "id": "mahindra_be6",
    "name": "Mahindra BE6 (59 kWh)",
    "chemistry": "NMC",
    "pack_kwh": 59.0,
    "config": "108s30p"
  },
  "system": {
    "app_mode": "demo",
    "scenario": "normal",
    "scenario_label": "Normal Drive"
  }
}
```

#### Commands (client → server)

```json
{ "action": "set_vehicle",  "vehicle_id": "tata_nexon_ev_max" }
{ "action": "set_scenario", "scenario": "aggressive" }
{ "action": "set_mode",     "mode": "live" }
{ "action": "set_mode",     "mode": "demo" }
{ "action": "reset" }
```

---

## Self-Healing / AI Intervention Logic

Seven rules are evaluated every cycle using a priority queue with per-action cooldown timers to prevent oscillation:

| Priority | Trigger Condition | AI Action |
|---|---|---|
| P0 | Temperature ≥ 50 °C | Emergency shutdown |
| P1 | Predicted temp ≥ 50 °C in 60 s | Power limit + max cooling |
| P2 | Temperature ≥ 40 °C | Graduated power reduction |
| P1 | Stress index ≥ 0.85 | 60 % power cap + micro-rest |
| P3 | Stress index ≥ 0.60 | Proportional power reduction |
| P2 | C-rate > 2C or SoC > 80 % (charging) | Charge rate taper |
| P5 | Cell imbalance > 50 mV | Active cell balancing |

**System modes:** `Operational` → `Warning` → `AI Self-Healing` → `Micro-Rest` → `Emergency`

Status indicators (Balancing / Micro-Rest / Cooling+) in the dashboard light up in real time when the AI activates each action.

---

## Limitations & Roadmap

**Current limitations**
- OCV model uses NMC chemistry for all vehicles; SoC accuracy is reduced for LFP (MG Comet)
- XGBoost models trained on 18650 NMC cells; predictions are approximate for scooter form factors
- Single representative-cell EKF (not per-cell)

**Planned improvements**
- Per-chemistry OCV tables (LFP, NCA)
- Per-cell EKF with cross-cell correlation
- Fleet monitoring cloud dashboard
- Navigation-aware predictive charging
- EIS (Electrochemical Impedance Spectroscopy) integration

---

## License

MIT License — see [LICENSE](LICENSE) for details.
