"""
SKYBRIDGE Flight Envelope Boundary Monitor.
Real-time monitoring of aerodynamic, structural, airspeed, and attitude safety limits.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple, Dict, Any

from skybridge.core.telemetry import SkybridgeTelemetryPacket


@dataclass(frozen=True)
class EnvelopeLimits:
    alpha_stall_deg: float = 16.0          # Stall angle of attack [deg]
    alpha_margin_deg: float = 2.0          # Safety buffer before stall [deg]
    nz_max_g: float = 3.8                  # Positive structural load limit [g] (FAA Normal Category)
    nz_min_g: float = -1.52                # Negative load limit [g]
    v_ne_mps: float = 84.0                 # Never exceed speed [m/s]
    v_so_mps: float = 22.0                 # Stall speed landing configuration [m/s]
    phi_max_deg: float = 60.0              # Maximum bank angle [deg]
    theta_max_deg: float = 30.0            # Maximum pitch angle [deg]
    theta_min_deg: float = -25.0           # Minimum pitch angle (dive) [deg]


class FlightEnvelopeMonitor:
    """
    Monitors vehicle trajectory against critical airworthiness flight envelope boundaries.
    Computes normalized distance to envelope edge (1.0 = safe center, 0.0 = boundary violation).
    """
    def __init__(self, limits: EnvelopeLimits = EnvelopeLimits()):
        self.limits = limits

    def check(self, packet: SkybridgeTelemetryPacket) -> Tuple[bool, float, Dict[str, Any]]:
        """
        Evaluate envelope status for a given telemetry packet.
        Returns:
            - is_violation: bool
            - safety_margin: float [0.0, 1.0] (fraction of envelope remaining)
            - diagnostics: Dict with specific sub-boundary margins
        """
        lim = self.limits
        alpha_deg = math.degrees(packet.alpha_rad)
        phi_deg = abs(packet.attitude.phi_deg)
        theta_deg = packet.attitude.theta_deg
        nz = packet.load_factor_g
        v_ias = packet.airspeed.indicated_airspeed_mps

        # 1. Stall Margin: distance to alpha_limit
        alpha_limit = lim.alpha_stall_deg - lim.alpha_margin_deg
        margin_alpha = max(0.0, min(1.0, (alpha_limit - alpha_deg) / alpha_limit)) if alpha_limit > 0 else 1.0

        # 2. Structural Load Factor Margin
        if nz >= 0:
            margin_nz = max(0.0, min(1.0, (lim.nz_max_g - nz) / (lim.nz_max_g - 1.0)))
        else:
            margin_nz = max(0.0, min(1.0, (nz - lim.nz_min_g) / abs(lim.nz_min_g)))

        # 3. Airspeed Limits Margin
        margin_v_high = max(0.0, min(1.0, (lim.v_ne_mps - v_ias) / (lim.v_ne_mps - lim.v_so_mps)))
        margin_v_low = max(0.0, min(1.0, (v_ias - lim.v_so_mps) / lim.v_so_mps))
        margin_v = min(margin_v_high, margin_v_low)

        # 4. Attitude Margins
        margin_phi = max(0.0, min(1.0, (lim.phi_max_deg - phi_deg) / lim.phi_max_deg))
        if theta_deg >= 0:
            margin_theta = max(0.0, min(1.0, (lim.theta_max_deg - theta_deg) / lim.theta_max_deg))
        else:
            margin_theta = max(0.0, min(1.0, (theta_deg - lim.theta_min_deg) / abs(lim.theta_min_deg)))

        # Overall composite margin (weakest link)
        overall_margin = min(margin_alpha, margin_nz, margin_v, margin_phi, margin_theta)
        is_violation = (overall_margin <= 0.0 or
                        alpha_deg > lim.alpha_stall_deg or
                        nz > lim.nz_max_g or nz < lim.nz_min_g or
                        v_ias > lim.v_ne_mps or v_ias < lim.v_so_mps or
                        phi_deg > lim.phi_max_deg)

        diagnostics = {
            "margin_alpha": float(margin_alpha),
            "margin_nz": float(margin_nz),
            "margin_airspeed": float(margin_v),
            "margin_bank": float(margin_phi),
            "margin_pitch": float(margin_theta),
            "overall_margin": float(overall_margin),
            "violation": is_violation,
        }

        return is_violation, float(overall_margin), diagnostics
