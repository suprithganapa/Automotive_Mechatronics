"""
VoltGuard BMS - Extended Kalman Filter Engine
Implements SoC estimation using a 1RC Thevenin equivalent circuit model.

State vector: x = [SoC, V_rc1]
    - SoC:   State of Charge (0 to 1)
    - V_rc1: Voltage across RC polarization network

Measurement: y = V_terminal (measured terminal voltage)
Model: V_terminal = OCV(SoC) - I * R0 - V_rc1
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass, field
from config import (
    R0, R1, C1, TAU1, CELL_NOMINAL_CAPACITY, CELL_NOMINAL_VOLTAGE,
    EKF_PROCESS_NOISE, EKF_MEASUREMENT_NOISE, EKF_INITIAL_COVARIANCE,
    OCV_SOC_TABLE, CELL_MAX_VOLTAGE, CELL_MIN_VOLTAGE
)


@dataclass
class EKFState:
    """Holds the current state of the Extended Kalman Filter."""
    x: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.0]))
    P: np.ndarray = field(default_factory=lambda: EKF_INITIAL_COVARIANCE.copy())
    soc: float = 0.5
    v_rc1: float = 0.0
    innovation: float = 0.0
    kalman_gain: np.ndarray = field(default_factory=lambda: np.zeros((2, 1)))
    timestamp: float = 0.0


class OCVModel:
    """Open Circuit Voltage as a function of SoC using interpolation."""

    def __init__(self):
        self.soc_points = np.array(OCV_SOC_TABLE['soc'])
        self.ocv_points = np.array(OCV_SOC_TABLE['ocv'])
        # Pre-compute derivative for Jacobian
        self.docv_dsoc = np.gradient(self.ocv_points, self.soc_points)

    def ocv(self, soc: float) -> float:
        """Get OCV for a given SoC value."""
        soc_clipped = np.clip(soc, 0.0, 1.0)
        return float(np.interp(soc_clipped, self.soc_points, self.ocv_points))

    def docv(self, soc: float) -> float:
        """Get dOCV/dSoC at a given SoC (for Jacobian computation)."""
        soc_clipped = np.clip(soc, 0.0, 1.0)
        return float(np.interp(soc_clipped, self.soc_points, self.docv_dsoc))


class ExtendedKalmanFilter:
    """
    EKF for battery State of Charge estimation.
    
    Uses a 1RC Thevenin equivalent circuit:
        V_terminal = OCV(SoC) - I*R0 - V_rc1
        dSoC/dt    = -I / (3600 * Q_nom)
        dV_rc1/dt  = -V_rc1/(R1*C1) + I/C1

    Parameters can be updated in real-time for adaptive estimation.
    """

    def __init__(
        self,
        initial_soc: float = 0.5,
        capacity_ah: float = CELL_NOMINAL_CAPACITY,
        r0: float = R0,
        r1: float = R1,
        c1: float = C1,
    ):
        self.Q = capacity_ah
        self.r0 = r0
        self.r1 = r1
        self.c1 = c1
        self.tau1 = r1 * c1
        self.ocv_model = OCVModel()

        # State and covariance
        self.state = EKFState(
            x=np.array([initial_soc, 0.0]),
            P=EKF_INITIAL_COVARIANCE.copy(),
            soc=initial_soc,
            v_rc1=0.0,
        )

        # Noise matrices
        self.Q_noise = EKF_PROCESS_NOISE.copy()
        self.R_noise = EKF_MEASUREMENT_NOISE.copy()

        # History for diagnostics
        self.history = {
            'soc': [], 'voltage_predicted': [], 'voltage_measured': [],
            'innovation': [], 'temperature': [], 'current': [],
        }

    def predict(self, current: float, dt: float) -> None:
        """
        EKF Prediction Step.
        
        Args:
            current: Battery current in Amperes (positive = discharge)
            dt: Time step in seconds
        """
        soc_prev = self.state.x[0]
        v_rc1_prev = self.state.x[1]

        # State transition (discrete-time)
        # SoC update: coulomb counting
        soc_new = soc_prev - (current * dt) / (3600.0 * self.Q)
        soc_new = np.clip(soc_new, 0.0, 1.0)

        # RC network dynamics: V_rc1(k+1) = exp(-dt/tau) * V_rc1(k) + R1*(1-exp(-dt/tau)) * I
        exp_term = np.exp(-dt / self.tau1)
        v_rc1_new = exp_term * v_rc1_prev + self.r1 * (1 - exp_term) * current

        # Update state
        self.state.x = np.array([soc_new, v_rc1_new])

        # State transition Jacobian (F matrix)
        F = np.array([
            [1.0,   0.0],
            [0.0, exp_term]
        ])

        # Covariance prediction
        self.state.P = F @ self.state.P @ F.T + self.Q_noise

    def update(self, voltage_measured: float, current: float) -> float:
        """
        EKF Update Step.
        
        Args:
            voltage_measured: Measured terminal voltage
            current: Battery current (positive = discharge)
            
        Returns:
            Estimated SoC after update
        """
        soc = self.state.x[0]
        v_rc1 = self.state.x[1]

        # Predicted measurement: V_t = OCV(SoC) - I*R0 - V_rc1
        voltage_predicted = self.ocv_model.ocv(soc) - current * self.r0 - v_rc1

        # Measurement Jacobian (H matrix)
        # H = [dV_t/dSoC, dV_t/dV_rc1] = [dOCV/dSoC, -1]
        docv_dsoc = self.ocv_model.docv(soc)
        H = np.array([[docv_dsoc, -1.0]])

        # Innovation (measurement residual)
        innovation = voltage_measured - voltage_predicted
        self.state.innovation = innovation

        # Innovation covariance
        S = H @ self.state.P @ H.T + self.R_noise

        # Kalman gain
        K = self.state.P @ H.T @ np.linalg.inv(S)
        self.state.kalman_gain = K

        # State update
        self.state.x = self.state.x + (K @ np.array([[innovation]])).flatten()
        self.state.x[0] = np.clip(self.state.x[0], 0.0, 1.0)

        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(2) - K @ H
        self.state.P = I_KH @ self.state.P @ I_KH.T + K @ self.R_noise @ K.T

        # Update readable state
        self.state.soc = float(self.state.x[0])
        self.state.v_rc1 = float(self.state.x[1])

        return self.state.soc

    def step(
        self,
        voltage: float,
        current: float,
        dt: float,
        temperature: Optional[float] = None
    ) -> dict:
        """
        Execute one full EKF cycle (predict + update).
        
        Args:
            voltage: Measured terminal voltage (V)
            current: Measured current (A), positive = discharge
            dt: Time step (seconds)
            temperature: Optional temperature for parameter adaptation
            
        Returns:
            Dictionary with estimation results
        """
        # Adapt parameters based on temperature if provided
        if temperature is not None:
            self._adapt_parameters(temperature)

        # EKF cycle
        self.predict(current, dt)
        soc = self.update(voltage, current)

        # Compute derived quantities
        ocv = self.ocv_model.ocv(soc)
        v_predicted = ocv - current * self.r0 - self.state.v_rc1
        internal_resistance = self.r0 + self.r1 * (1 - np.exp(-dt / self.tau1))

        result = {
            'soc': soc,
            'soc_pct': round(soc * 100, 2),
            'ocv': round(ocv, 4),
            'v_predicted': round(v_predicted, 4),
            'v_measured': round(voltage, 4),
            'v_rc1': round(self.state.v_rc1, 4),
            'innovation': round(self.state.innovation, 4),
            'internal_resistance': round(internal_resistance, 5),
            'kalman_gain': self.state.kalman_gain.flatten().tolist(),
            'confidence': self._compute_confidence(),
        }

        # Store history
        self.history['soc'].append(soc)
        self.history['voltage_predicted'].append(v_predicted)
        self.history['voltage_measured'].append(voltage)
        self.history['innovation'].append(self.state.innovation)
        self.history['current'].append(current)
        if temperature is not None:
            self.history['temperature'].append(temperature)

        return result

    def _adapt_parameters(self, temperature: float) -> None:
        """
        Adapt circuit parameters based on temperature.
        Internal resistance increases at low temperatures.
        """
        t_ref = 25.0  # Reference temperature
        temp_factor = 1.0 + 0.015 * (t_ref - temperature)  # ~1.5% per °C below 25
        temp_factor = np.clip(temp_factor, 0.7, 2.5)
        
        self.r0 = R0 * temp_factor
        self.r1 = R1 * temp_factor

    def _compute_confidence(self) -> float:
        """Compute estimation confidence from covariance trace."""
        trace = np.trace(self.state.P)
        # Map trace to 0-1 confidence (lower trace = higher confidence)
        confidence = np.exp(-trace * 100)
        return round(float(np.clip(confidence, 0.0, 1.0)), 4)

    def get_state(self) -> dict:
        """Get current filter state for monitoring."""
        return {
            'soc': self.state.soc,
            'v_rc1': self.state.v_rc1,
            'covariance_trace': float(np.trace(self.state.P)),
            'confidence': self._compute_confidence(),
        }

    def reset(self, initial_soc: float = 0.5) -> None:
        """Reset filter to initial conditions."""
        self.state = EKFState(
            x=np.array([initial_soc, 0.0]),
            P=EKF_INITIAL_COVARIANCE.copy(),
            soc=initial_soc,
            v_rc1=0.0,
        )
        self.history = {k: [] for k in self.history}


# ─── Convenience wrapper for pack-level estimation ───────────────────

class PackEstimator:
    """
    Pack-level SoC estimator that manages per-cell EKFs
    and aggregates results.

    cell_capacity_ah and cell_nominal_voltage should be the VEHICLE's actual
    cell specs (from VehicleProfile) so that coulomb-counting and energy
    calculations are correct regardless of chemistry or cell format.
    """

    def __init__(
        self,
        n_cells: int = 96,
        n_parallel: int = 4,
        cell_capacity_ah: float = None,
        cell_nominal_voltage: float = None,
    ):
        self.n_series = n_cells
        self.n_parallel = n_parallel
        # Use vehicle cell capacity for accurate coulomb counting.
        # Falls back to NASA cell specs if not supplied.
        self.cell_cap_ah = cell_capacity_ah    if cell_capacity_ah    is not None else CELL_NOMINAL_CAPACITY
        self.cell_nom_v  = cell_nominal_voltage if cell_nominal_voltage is not None else CELL_NOMINAL_VOLTAGE

        self.cell_ekf = ExtendedKalmanFilter(
            initial_soc=0.8,
            capacity_ah=self.cell_cap_ah * n_parallel,
        )

    def step(
        self,
        pack_voltage: float,
        pack_current: float,
        temperature: float,
        dt: float,
        range_efficiency_km_kwh: float = 6.5,
    ) -> dict:
        """
        Estimate pack SoC from pack-level measurements.

        Args:
            pack_voltage: Total pack voltage (V)
            pack_current: Pack current (A)
            temperature: Average cell temperature (°C)
            dt: Time step (seconds)
            range_efficiency_km_kwh: Vehicle-specific km/kWh for range estimate
        """
        cell_voltage = pack_voltage / self.n_series
        cell_current = pack_current / self.n_parallel

        result = self.cell_ekf.step(cell_voltage, cell_current, dt, temperature)

        # Pack-level aggregates using vehicle cell specs
        result['pack_voltage']         = round(pack_voltage, 2)
        result['pack_current']         = round(pack_current, 2)
        result['pack_power_kw']        = round(pack_voltage * pack_current / 1000, 2)
        result['energy_remaining_kwh'] = round(
            result['soc'] * self.cell_cap_ah * self.n_parallel *
            self.n_series * self.cell_nom_v / 1000, 2
        )
        result['estimated_range_km']   = round(
            result['energy_remaining_kwh'] * range_efficiency_km_kwh, 1
        )

        return result


# ─── Standalone test ──────────────────────────────────────────────────

if __name__ == "__main__":
    from config import CELL_NOMINAL_VOLTAGE
    
    ekf = ExtendedKalmanFilter(initial_soc=0.9)
    dt = 1.0  # 1 second timestep

    print("EKF SoC Estimation Test (Simulated Discharge)")
    print("-" * 60)

    # Simulate a constant-current discharge
    discharge_current = 2.5  # Amperes
    
    for t in range(0, 600, 10):
        # Simulate voltage (OCV drops as SoC decreases)
        true_soc = 0.9 - (discharge_current * t) / (3600 * CELL_NOMINAL_CAPACITY)
        true_ocv = ekf.ocv_model.ocv(true_soc)
        # Add noise and internal resistance drop
        v_meas = true_ocv - discharge_current * R0 + np.random.normal(0, 0.002)
        
        result = ekf.step(v_meas, discharge_current, dt * 10, temperature=30.0)
        
        if t % 60 == 0:
            print(f"t={t:4d}s | True SoC: {true_soc:.3f} | "
                  f"Est SoC: {result['soc']:.3f} | "
                  f"Error: {abs(true_soc - result['soc']):.4f} | "
                  f"Conf: {result['confidence']:.3f}")
