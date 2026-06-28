"""
VoltGuard BMS - Self-Healing Decision Engine
Implements predictive-adaptive control actions to protect battery health.

Action Priority System:
    1. Emergency shutdown (safety-critical)
    2. Power limiting (thermal protection)
    3. Charge rate reduction
    4. Active cell balancing
    5. Micro-rest insertion
    6. Thermal management adjustment
"""

import time
from typing import List, Optional, Dict
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from config import HEALING_THRESHOLDS


class SystemMode(Enum):
    NORMAL = "normal"
    WARNING = "warning"
    HEALING = "healing"
    EMERGENCY = "emergency"
    MICRO_REST = "micro_rest"


class ActionType(Enum):
    POWER_LIMIT = "power_limit"
    CHARGE_RATE_LIMIT = "charge_rate_limit"
    CELL_BALANCE = "cell_balance"
    MICRO_REST = "micro_rest"
    THERMAL_BOOST = "thermal_boost"
    EMERGENCY_SHUTDOWN = "emergency_shutdown"
    RESTORE_NORMAL = "restore_normal"


@dataclass
class HealingAction:
    """Represents a self-healing control action."""
    action_type: ActionType
    priority: int               # Lower = higher priority
    trigger_reason: str
    parameter: float            # Action magnitude (e.g., power limit %)
    timestamp: float = 0.0
    duration: float = 0.0       # Expected duration in seconds
    active: bool = True
    cooldown_until: float = 0.0


@dataclass
class ControlOutput:
    """Control signals sent to the BMS actuators."""
    power_limit_pct: float = 100.0    # 0-100%
    charge_rate_limit_c: float = 2.0  # C-rate
    cooling_duty_cycle: float = 0.5   # 0-1 (fan/pump speed)
    balancing_active: bool = False
    micro_rest_active: bool = False
    system_mode: SystemMode = SystemMode.NORMAL
    active_actions: List[str] = field(default_factory=list)


class SelfHealingEngine:
    """
    Predictive self-healing engine that translates stress predictions
    into protective control actions.
    
    Uses a priority queue to manage concurrent healing actions
    with cooldown periods to prevent oscillation.
    """

    def __init__(self):
        self.thresholds = HEALING_THRESHOLDS
        self.current_mode = SystemMode.NORMAL
        self.active_actions: Dict[ActionType, HealingAction] = {}
        self.action_history = deque(maxlen=500)
        self.control_output = ControlOutput()
        self.mode_entry_time = time.time()
        self.consecutive_warnings = 0
        self.cooldown_map: Dict[ActionType, float] = {}

        # Cooldown periods (seconds)
        self.cooldowns = {
            ActionType.POWER_LIMIT: 10.0,
            ActionType.CHARGE_RATE_LIMIT: 15.0,
            ActionType.MICRO_REST: 60.0,
            ActionType.CELL_BALANCE: 30.0,
            ActionType.THERMAL_BOOST: 20.0,
        }

    def evaluate(
        self,
        soc: float,
        temperature: float,
        current: float,
        voltage: float,
        stress_index: float,
        temp_prediction: float,
        degradation_rate: float,
        risk_level: str,
        cell_voltages: Optional[List[float]] = None,
        timestamp: Optional[float] = None,
    ) -> ControlOutput:
        """
        Evaluate current state and predictions, decide on healing actions.
        
        Args:
            soc: Current State of Charge (0-1)
            temperature: Current cell temperature (°C)
            current: Current draw/charge (A)
            voltage: Terminal voltage (V)
            stress_index: ML-predicted stress (0-1)
            temp_prediction: Predicted temperature 60s ahead (°C)
            degradation_rate: Current degradation rate
            risk_level: ML risk assessment ("normal"/"warning"/"critical")
            cell_voltages: Optional list of individual cell voltages
            timestamp: Current timestamp
            
        Returns:
            ControlOutput with all control signals
        """
        t = timestamp or time.time()
        actions_to_apply = []

        # ─── Rule 1: Emergency temperature protection ────────────
        if temperature >= self.thresholds['temp_critical']:
            actions_to_apply.append(HealingAction(
                action_type=ActionType.EMERGENCY_SHUTDOWN,
                priority=0,
                trigger_reason=f"Critical temperature: {temperature:.1f}°C",
                parameter=0.0,
                timestamp=t,
            ))
        
        # ─── Rule 2: Predictive thermal protection ───────────────
        elif temp_prediction >= self.thresholds['temp_critical']:
            power_reduction = min(50.0, (temp_prediction - 40.0) * 5.0)
            actions_to_apply.append(HealingAction(
                action_type=ActionType.POWER_LIMIT,
                priority=1,
                trigger_reason=f"Predicted overheat: {temp_prediction:.1f}°C in 60s",
                parameter=100.0 - power_reduction,
                timestamp=t,
                duration=120.0,
            ))
            actions_to_apply.append(HealingAction(
                action_type=ActionType.THERMAL_BOOST,
                priority=3,
                trigger_reason="Preemptive cooling for predicted thermal event",
                parameter=1.0,  # Max cooling
                timestamp=t,
                duration=120.0,
            ))

        # ─── Rule 3: Temperature warning ─────────────────────────
        elif temperature >= self.thresholds['temp_warning']:
            reduction = min(30.0, (temperature - 40.0) * 3.0)
            actions_to_apply.append(HealingAction(
                action_type=ActionType.POWER_LIMIT,
                priority=2,
                trigger_reason=f"Temperature warning: {temperature:.1f}°C",
                parameter=100.0 - reduction,
                timestamp=t,
                duration=60.0,
            ))

        # ─── Rule 4: High stress index response ─────────────────
        if stress_index >= self.thresholds['stress_index_critical']:
            actions_to_apply.append(HealingAction(
                action_type=ActionType.POWER_LIMIT,
                priority=1,
                trigger_reason=f"Critical stress index: {stress_index:.2f}",
                parameter=60.0,
                timestamp=t,
                duration=90.0,
            ))
            if self._can_apply(ActionType.MICRO_REST, t):
                actions_to_apply.append(HealingAction(
                    action_type=ActionType.MICRO_REST,
                    priority=4,
                    trigger_reason="Micro-rest to relieve critical stress",
                    parameter=self.thresholds['micro_rest_duration'],
                    timestamp=t,
                    duration=self.thresholds['micro_rest_duration'],
                ))

        elif stress_index >= self.thresholds['stress_index_warning']:
            reduction = (stress_index - 0.6) * 50.0
            actions_to_apply.append(HealingAction(
                action_type=ActionType.POWER_LIMIT,
                priority=3,
                trigger_reason=f"Elevated stress: {stress_index:.2f}",
                parameter=100.0 - reduction,
                timestamp=t,
                duration=60.0,
            ))

        # ─── Rule 5: Charge rate limiting ────────────────────────
        c_rate = abs(current) / 5.0  # Assuming 5Ah cell
        if current < 0 and c_rate > self.thresholds['c_rate_max']:
            limit = min(c_rate, self.thresholds['c_rate_max'])
            actions_to_apply.append(HealingAction(
                action_type=ActionType.CHARGE_RATE_LIMIT,
                priority=2,
                trigger_reason=f"C-rate {c_rate:.1f}C exceeds limit",
                parameter=limit,
                timestamp=t,
                duration=30.0,
            ))

        # SoC-based charge limiting (taper above 80%)
        if current < 0 and soc > self.thresholds['max_soc_fast_charge']:
            taper_factor = max(0.3, 1.0 - (soc - 0.8) * 5.0)
            actions_to_apply.append(HealingAction(
                action_type=ActionType.CHARGE_RATE_LIMIT,
                priority=3,
                trigger_reason=f"SoC taper at {soc*100:.0f}%",
                parameter=self.thresholds['c_rate_max'] * taper_factor,
                timestamp=t,
                duration=10.0,
            ))

        # ─── Rule 6: Cell balancing ──────────────────────────────
        if cell_voltages and len(cell_voltages) > 1:
            imbalance_mv = (max(cell_voltages) - min(cell_voltages)) * 1000
            if imbalance_mv > self.thresholds['cell_imbalance_mv']:
                actions_to_apply.append(HealingAction(
                    action_type=ActionType.CELL_BALANCE,
                    priority=5,
                    trigger_reason=f"Cell imbalance: {imbalance_mv:.0f}mV",
                    parameter=imbalance_mv,
                    timestamp=t,
                    duration=300.0,
                ))

        # ─── Rule 7: Low SoC protection ─────────────────────────
        if soc <= self.thresholds['min_soc']:
            actions_to_apply.append(HealingAction(
                action_type=ActionType.POWER_LIMIT,
                priority=1,
                trigger_reason=f"Critical SoC: {soc*100:.0f}%",
                parameter=20.0,
                timestamp=t,
                duration=0.0,  # Until charged
            ))

        # ─── Apply actions and determine mode ────────────────────
        self._apply_actions(actions_to_apply, t)
        self._update_control_output(t)
        self._determine_mode(stress_index, temperature, risk_level)

        return self.control_output

    def _can_apply(self, action_type: ActionType, current_time: float) -> bool:
        """Check if action is not in cooldown."""
        cooldown_until = self.cooldown_map.get(action_type, 0.0)
        return current_time >= cooldown_until

    def _apply_actions(self, new_actions: List[HealingAction], current_time: float):
        """Apply new actions, respecting priority and cooldown."""
        for action in new_actions:
            if not self._can_apply(action.action_type, current_time):
                continue

            existing = self.active_actions.get(action.action_type)
            if existing is None or action.priority <= existing.priority:
                self.active_actions[action.action_type] = action
                self.action_history.append({
                    'type': action.action_type.value,
                    'reason': action.trigger_reason,
                    'parameter': action.parameter,
                    'timestamp': action.timestamp,
                    'priority': action.priority,
                })

        # Expire old actions
        expired = []
        for atype, action in self.active_actions.items():
            if action.duration > 0 and (current_time - action.timestamp) > action.duration:
                expired.append(atype)
                self.cooldown_map[atype] = current_time + self.cooldowns.get(atype, 10.0)

        for atype in expired:
            del self.active_actions[atype]

    def _update_control_output(self, current_time: float):
        """Compute final control signals from all active actions."""
        output = ControlOutput()
        active_list = []

        for atype, action in self.active_actions.items():
            if atype == ActionType.POWER_LIMIT:
                output.power_limit_pct = min(output.power_limit_pct, action.parameter)
                active_list.append(f"Power limited to {action.parameter:.0f}%")

            elif atype == ActionType.CHARGE_RATE_LIMIT:
                output.charge_rate_limit_c = min(output.charge_rate_limit_c, action.parameter)
                active_list.append(f"Charge rate: {action.parameter:.1f}C max")

            elif atype == ActionType.THERMAL_BOOST:
                output.cooling_duty_cycle = max(output.cooling_duty_cycle, action.parameter)
                active_list.append("Cooling boosted")

            elif atype == ActionType.CELL_BALANCE:
                output.balancing_active = True
                active_list.append(f"Cell balancing active ({action.parameter:.0f}mV gap)")

            elif atype == ActionType.MICRO_REST:
                output.micro_rest_active = True
                remaining = action.duration - (current_time - action.timestamp)
                active_list.append(f"Micro-rest ({remaining:.0f}s remaining)")

            elif atype == ActionType.EMERGENCY_SHUTDOWN:
                output.power_limit_pct = 0.0
                active_list.append("EMERGENCY: Power cut")

        output.active_actions = active_list
        output.system_mode = self.current_mode
        self.control_output = output

    def _determine_mode(self, stress_index: float, temperature: float, risk_level: str):
        """Determine overall system mode."""
        if ActionType.EMERGENCY_SHUTDOWN in self.active_actions:
            self.current_mode = SystemMode.EMERGENCY
        elif ActionType.MICRO_REST in self.active_actions:
            self.current_mode = SystemMode.MICRO_REST
        elif len(self.active_actions) > 0:
            self.current_mode = SystemMode.HEALING
        elif risk_level == "warning" or stress_index > 0.5:
            self.current_mode = SystemMode.WARNING
        else:
            self.current_mode = SystemMode.NORMAL

        self.control_output.system_mode = self.current_mode

    def get_state(self) -> dict:
        """Get current healing engine state."""
        return {
            'mode': self.current_mode.value,
            'active_action_count': len(self.active_actions),
            'active_actions': self.control_output.active_actions,
            'power_limit_pct': self.control_output.power_limit_pct,
            'charge_rate_limit_c': self.control_output.charge_rate_limit_c,
            'cooling_duty_cycle': self.control_output.cooling_duty_cycle,
            'balancing_active': self.control_output.balancing_active,
            'micro_rest_active': self.control_output.micro_rest_active,
            'recent_actions': list(self.action_history)[-10:],
        }

    def get_action_log(self, n: int = 20) -> List[dict]:
        """Get recent action history."""
        return list(self.action_history)[-n:]


# ─── Standalone test ──────────────────────────────────────────────────

if __name__ == "__main__":
    engine = SelfHealingEngine()
    
    print("Self-Healing Engine Test")
    print("=" * 60)

    scenarios = [
        {"name": "Normal cruise", "soc": 0.70, "temp": 28, "current": 15, "voltage": 3.7,
         "stress": 0.2, "temp_pred": 29, "deg": 0.001, "risk": "normal"},
        {"name": "Hard acceleration", "soc": 0.60, "temp": 38, "current": 80, "voltage": 3.4,
         "stress": 0.55, "temp_pred": 43, "deg": 0.005, "risk": "warning"},
        {"name": "Sustained stress", "soc": 0.45, "temp": 44, "current": 70, "voltage": 3.3,
         "stress": 0.75, "temp_pred": 52, "deg": 0.012, "risk": "warning"},
        {"name": "Critical overheat", "soc": 0.35, "temp": 51, "current": 50, "voltage": 3.2,
         "stress": 0.92, "temp_pred": 58, "deg": 0.025, "risk": "critical"},
    ]

    for s in scenarios:
        output = engine.evaluate(
            soc=s['soc'], temperature=s['temp'], current=s['current'],
            voltage=s['voltage'], stress_index=s['stress'],
            temp_prediction=s['temp_pred'], degradation_rate=s['deg'],
            risk_level=s['risk'],
        )
        print(f"\n{s['name']}:")
        print(f"  Mode: {output.system_mode.value}")
        print(f"  Power limit: {output.power_limit_pct:.0f}%")
        print(f"  Actions: {output.active_actions}")
