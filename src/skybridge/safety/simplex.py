"""
SKYBRIDGE ASTM F3269-17 Simplex Runtime Assurance (RTA) Architecture.
Arbitrates between untrusted experimental learning-enabled components (LEC)
and verified certified baseline safety controllers.
"""

from __future__ import annotations
from enum import Enum
from typing import Dict, Any, Tuple, Optional, Callable
from dataclasses import dataclass, field
import numpy as np

from skybridge.core.telemetry import SkybridgeTelemetryPacket
from skybridge.safety.envelope import FlightEnvelopeMonitor, EnvelopeLimits


class SimplexState(Enum):
    LEC_ACTIVE = "lec_active"                   # Experimental algorithm has full authority
    BASELINE_INTERVENTION = "baseline_active"   # Safety arbiter intervened; baseline has authority
    LATCHED_RECOVERY = "latched_recovery"       # Safety override latched until flight state stabilized


@dataclass
class InterventionEvent:
    sim_time_s: float
    reason: str
    safety_margin: float
    lec_commands: Dict[str, float]
    safe_commands: Dict[str, float]


class SimplexArbiter:
    """
    ASTM F3269-17 Compliant Simplex Runtime Assurance Arbiter.
    Evaluates proposed control commands from the experimental LEC against safety certificates.
    If safety boundaries are breached, control is instantly transferred to the certified baseline.
    """
    def __init__(
        self,
        envelope_monitor: Optional[FlightEnvelopeMonitor] = None,
        margin_threshold: float = 0.15,         # Intervene when margin drops below 15%
        recovery_margin_threshold: float = 0.35, # Return authority to LEC only when margin recovers above 35%
        baseline_controller: Optional[Callable[[SkybridgeTelemetryPacket], Dict[str, float]]] = None
    ):
        self.monitor = envelope_monitor or FlightEnvelopeMonitor()
        self.margin_threshold = margin_threshold
        self.recovery_margin_threshold = recovery_margin_threshold
        self.state = SimplexState.LEC_ACTIVE
        self.intervention_history: list[InterventionEvent] = []

        # Default certified baseline controller (wings-level pitch-trim stabilizer)
        self.baseline_controller = baseline_controller or self._default_baseline_controller

    @staticmethod
    def _default_baseline_controller(packet: SkybridgeTelemetryPacket) -> Dict[str, float]:
        """Certified robust baseline controller: level wings, trim pitch, hold cruise throttle."""
        phi = packet.attitude.phi_rad
        theta = packet.attitude.theta_rad
        p = packet.angular_rates.p_rad_s
        q = packet.angular_rates.q_rad_s

        # Proportional-Derivative (PD) level flight recovery
        da = float(np.clip(-1.5 * phi - 0.4 * p, -0.6, 0.6))
        de = float(np.clip(-2.0 * (theta - 0.04) - 0.5 * q, -0.5, 0.5))
        dr = float(np.clip(-0.5 * packet.beta_rad, -0.4, 0.4))
        th = 0.65  # Moderate cruise power

        return {"elevator": de, "aileron": da, "rudder": dr, "throttle": th}

    def arbitrate(
        self,
        packet: SkybridgeTelemetryPacket,
        lec_command: Dict[str, float]
    ) -> Tuple[Dict[str, float], SimplexState, Dict[str, Any]]:
        """
        Evaluate current vehicle state and arbitrate between LEC and Baseline.
        Returns:
            - final_command: Dict[str, float]
            - state: SimplexState
            - info: Dict[str, Any]
        """
        is_violation, margin, diag = self.monitor.check(packet)
        safe_cmd = self.baseline_controller(packet)

        # State transition logic with hysteresis
        if self.state == SimplexState.LEC_ACTIVE:
            if is_violation or margin < self.margin_threshold:
                self.state = SimplexState.BASELINE_INTERVENTION
                event = InterventionEvent(
                    sim_time_s=packet.timestamp_sim,
                    reason=f"Envelope threat (margin={margin:.3f})",
                    safety_margin=margin,
                    lec_commands=dict(lec_command),
                    safe_commands=dict(safe_cmd)
                )
                self.intervention_history.append(event)
                chosen_cmd = safe_cmd
            else:
                chosen_cmd = lec_command
        else:
            # Currently in baseline safety mode
            if not is_violation and margin > self.recovery_margin_threshold:
                # Safe recovery confirmed; restore authority to LEC
                self.state = SimplexState.LEC_ACTIVE
                chosen_cmd = lec_command
            else:
                # Maintain safe intervention
                chosen_cmd = safe_cmd

        info = {
            "simplex_state": self.state.value,
            "safety_margin": margin,
            "violation": is_violation,
            "intervention_active": (self.state != SimplexState.LEC_ACTIVE),
            "total_interventions": len(self.intervention_history),
            "diagnostics": diag
        }

        return chosen_cmd, self.state, info
