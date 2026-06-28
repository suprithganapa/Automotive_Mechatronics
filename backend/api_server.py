"""
VoltGuard BMS - API Server
FastAPI-based backend with WebSocket support for real-time dashboard updates.
Integrates EKF, ML predictor, and self-healing engine.
"""

import asyncio
import json
import time
import math
import numpy as np
from typing import List
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import (
    API_HOST, API_PORT, WEBSOCKET_UPDATE_INTERVAL,
    CELLS_IN_SERIES, CELLS_IN_PARALLEL, CELL_NOMINAL_CAPACITY,
    PACK_NOMINAL_VOLTAGE, PACK_CAPACITY_KWH, AMBIENT_TEMP
)
from ekf_engine import ExtendedKalmanFilter, PackEstimator
from ml_predictor import StressPredictor, DegradationTracker
from self_healing import SelfHealingEngine, SystemMode


class RealisticBatterySimulator:
    """
    Generates realistic battery data based on real drive cycle patterns.
    Uses UDDS/HWFET-inspired current profiles with thermal dynamics.
    """

    def __init__(self):
        self.time = 0.0
        self.soc = 0.80
        self.temperature = AMBIENT_TEMP + 3.0
        self.cycle_phase = "urban"  # urban, highway, charge, rest
        self.phase_timer = 0.0
        self.rng = np.random.default_rng(42)

    def step(self, dt: float = 0.5) -> dict:
        self.time += dt
        self.phase_timer += dt

        # Phase transitions
        if self.cycle_phase == "urban" and self.phase_timer > 300:
            self.cycle_phase = "highway"
            self.phase_timer = 0
        elif self.cycle_phase == "highway" and self.phase_timer > 200:
            self.cycle_phase = "urban" if self.soc > 0.15 else "charge"
            self.phase_timer = 0
        elif self.cycle_phase == "charge" and self.soc > 0.85:
            self.cycle_phase = "rest"
            self.phase_timer = 0
        elif self.cycle_phase == "rest" and self.phase_timer > 60:
            self.cycle_phase = "urban"
            self.phase_timer = 0

        # Current profile (positive = discharge)
        if self.cycle_phase == "urban":
            base = 25 + 20 * math.sin(self.time * 0.1)
            spikes = 40 * max(0, math.sin(self.time * 0.3))
            current = base + spikes + self.rng.normal(0, 3)
        elif self.cycle_phase == "highway":
            current = 55 + 10 * math.sin(self.time * 0.05) + self.rng.normal(0, 2)
        elif self.cycle_phase == "charge":
            c_rate = min(1.5, 2.0 * (1 - self.soc))  # Taper
            current = -c_rate * CELL_NOMINAL_CAPACITY * CELLS_IN_PARALLEL
        else:
            current = self.rng.normal(0, 0.5)

        # SoC update
        self.soc -= (current * dt) / (3600 * CELL_NOMINAL_CAPACITY * CELLS_IN_PARALLEL)
        self.soc = np.clip(self.soc, 0.02, 0.98)

        # Temperature dynamics
        heat = current**2 * 0.025 * CELLS_IN_SERIES / 1200
        cooling = 0.008 * (self.temperature - AMBIENT_TEMP)
        noise = self.rng.normal(0, 0.05)
        self.temperature += (heat - cooling + noise) * dt
        self.temperature = np.clip(self.temperature, AMBIENT_TEMP - 5, 65)

        # Pack voltage from OCV + IR drop
        soc_table = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1])
        ocv_table = np.array([2.8, 3.25, 3.42, 3.55, 3.61, 3.65, 3.7, 3.76, 3.84, 3.96, 4.08, 4.13, 4.2])
        cell_ocv = float(np.interp(self.soc, soc_table, ocv_table))
        cell_voltage = cell_ocv - current / CELLS_IN_PARALLEL * 0.025
        pack_voltage = cell_voltage * CELLS_IN_SERIES

        # Cell-level variations
        cell_voltages = [
            cell_voltage + self.rng.normal(0, 0.008)
            for _ in range(min(12, CELLS_IN_SERIES))
        ]

        return {
            'timestamp': round(self.time, 2),
            'pack_voltage': round(pack_voltage, 2),
            'pack_current': round(current, 2),
            'temperature': round(self.temperature, 2),
            'cell_voltages': [round(v, 4) for v in cell_voltages],
            'drive_mode': self.cycle_phase,
        }


class BMSController:
    """Orchestrates all BMS subsystems."""

    def __init__(self):
        self.pack_estimator = PackEstimator()
        self.predictor = StressPredictor()
        self.healer = SelfHealingEngine()
        self.degradation = DegradationTracker()
        self.simulator = RealisticBatterySimulator()
        self.step_count = 0

    def process_step(self) -> dict:
        """Run one complete BMS cycle."""
        sensor = self.simulator.step()
        self.step_count += 1

        # EKF estimation
        ekf_result = self.pack_estimator.step(
            pack_voltage=sensor['pack_voltage'],
            pack_current=sensor['pack_current'],
            temperature=sensor['temperature'],
            dt=0.5
        )

        # ML prediction
        cell_v = sensor['pack_voltage'] / CELLS_IN_SERIES
        cell_i = sensor['pack_current'] / CELLS_IN_PARALLEL
        prediction = self.predictor.predict(
            voltage=cell_v,
            current=cell_i,
            temperature=sensor['temperature'],
            soc=ekf_result['soc'],
            internal_resistance=ekf_result['internal_resistance'],
        )

        # Self-healing evaluation
        control = self.healer.evaluate(
            soc=ekf_result['soc'],
            temperature=sensor['temperature'],
            current=sensor['pack_current'],
            voltage=sensor['pack_voltage'],
            stress_index=prediction.stress_index,
            temp_prediction=prediction.temp_prediction_60s,
            degradation_rate=prediction.degradation_rate,
            risk_level=prediction.risk_level,
            cell_voltages=sensor['cell_voltages'],
        )

        # Degradation update
        self.degradation.update(
            ah_delta=abs(sensor['pack_current']) * 0.5 / 3600,
            avg_temperature=sensor['temperature']
        )

        return {
            'timestamp': sensor['timestamp'],
            'sensor': sensor,
            'estimation': ekf_result,
            'prediction': self.predictor.to_dict(prediction),
            'control': {
                'mode': control.system_mode.value,
                'power_limit_pct': control.power_limit_pct,
                'charge_rate_limit': control.charge_rate_limit_c,
                'cooling_duty': control.cooling_duty_cycle,
                'balancing': control.balancing_active,
                'micro_rest': control.micro_rest_active,
                'active_actions': control.active_actions,
            },
            'degradation': self.degradation.get_state(),
        }


# ─── FastAPI Application ─────────────────────────────────────────────

bms = BMSController()
active_connections: List[WebSocket] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(broadcast_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VoltGuard BMS API",
    version="1.0.0",
    description="Hybrid Predictive Self-Healing Battery Management System",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def broadcast_loop():
    """Continuously process and broadcast BMS data."""
    while True:
        if active_connections:
            data = bms.process_step()
            message = json.dumps(data)
            disconnected = []
            for ws in active_connections:
                try:
                    await ws.send_text(message)
                except:
                    disconnected.append(ws)
            for ws in disconnected:
                active_connections.remove(ws)
        await asyncio.sleep(WEBSOCKET_UPDATE_INTERVAL)


@app.websocket("/ws/bms")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            cmd = json.loads(data)
            if cmd.get('action') == 'reset':
                bms.__init__()
            elif cmd.get('action') == 'set_drive_mode':
                bms.simulator.cycle_phase = cmd.get('mode', 'urban')
                bms.simulator.phase_timer = 0
    except WebSocketDisconnect:
        active_connections.remove(websocket)


@app.get("/api/status")
async def get_status():
    return JSONResponse(bms.process_step())


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "version": "1.0.0", "name": "VoltGuard BMS"}


@app.get("/api/healing/log")
async def get_healing_log():
    return JSONResponse({"actions": bms.healer.get_action_log()})


@app.get("/api/degradation")
async def get_degradation():
    return JSONResponse(bms.degradation.get_state())


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 50)
    print("  VoltGuard BMS Server")
    print(f"  Dashboard: http://localhost:{API_PORT}")
    print(f"  WebSocket: ws://localhost:{API_PORT}/ws/bms")
    print(f"  API Docs:  http://localhost:{API_PORT}/docs")
    print("=" * 50 + "\n")
    uvicorn.run(app, host=API_HOST, port=API_PORT)
