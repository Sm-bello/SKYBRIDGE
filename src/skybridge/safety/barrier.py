"""
SKYBRIDGE Control Barrier Function (CBF) Safety Filter.
Enforces forward invariance of the safe flight envelope set via closed-form barrier projection.
"""

from __future__ import annotations
import math
from typing import Dict, Any, Tuple
import numpy as np

from skybridge.core.telemetry import SkybridgeTelemetryPacket


class ControlBarrierFilter:
    """
    Control Barrier Function (CBF) QP-style safety filter for pitch and angle-of-attack limits.
    Minimizes ||u - u_lec||^2 subject to dot(h)(x, u) + gamma * h(x) >= 0.
    """
    def __init__(self, gamma: float = 2.0, alpha_max_deg: float = 14.0):
        self.gamma = gamma
        self.alpha_max_rad = math.radians(alpha_max_deg)

    def filter_control(
        self,
        packet: SkybridgeTelemetryPacket,
        proposed_commands: Dict[str, float]
    ) -> Tuple[Dict[str, float], bool]:
        """
        Projects proposed elevator command onto safe barrier set.
        Returns:
            - safe_commands: Dict[str, float]
            - modified: bool (True if CBF had to alter command)
        """
        filtered = dict(proposed_commands)
        de_cmd = proposed_commands.get("elevator", 0.0)

        # Barrier function on angle of attack: h(x) = alpha_max - alpha
        alpha = packet.alpha_rad
        q = packet.angular_rates.q_rad_s
        h_val = self.alpha_max_rad - alpha

        # dot(h) = -dot(alpha) ~= - (q - Z_w * alpha - Z_de * de)
        # Simplified: pitch rate q increases alpha; down elevator de decreases q
        # Condition: dot(h) + gamma * h >= 0 => -q + c_de * de + gamma * h >= 0
        # If pitch rate is rapidly pitching up near stall boundary, elevator must pitch down
        c_de = 0.8  # Elevator control effectiveness on pitch rate reduction

        required_de_bound = (q - self.gamma * h_val) / c_de
        # Elevator: negative de pitches nose up, positive de pitches nose down
        # To prevent stall, de must be >= required_de_bound
        modified = False
        if de_cmd < required_de_bound:
            # Command is trying to pull nose up too aggressively
            filtered["elevator"] = float(np.clip(required_de_bound, -1.0, 1.0))
            modified = True

        return filtered, modified
