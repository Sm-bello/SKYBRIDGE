"""
SKYBRIDGE Atmospheric Turbulence and Wind Disturbance Models.
Implements:
- MIL-F-8785C Dryden Continuous Turbulence Model
- Discrete 1-Cosine Gust Profile
- Low-Altitude Wind Shear and Microburst Models
"""

from __future__ import annotations
import math
from typing import Tuple, Optional
import numpy as np


class DrydenTurbulenceModel:
    """
    Dryden continuous turbulence model (MIL-F-8785C).
    Uses recursive 1st and 2nd-order digital shaping filters driven by Gaussian white noise.
    """
    def __init__(self, severity: str = "moderate", seed: Optional[int] = 42):
        self.rng = np.random.default_rng(seed)
        
        # Turbulence severity levels at 20 ft (6 m): W20 in knots
        severities = {
            "light": 15.0 * 0.514444,     # ~7.7 m/s
            "moderate": 30.0 * 0.514444,  # ~15.4 m/s
            "severe": 45.0 * 0.514444,    # ~23.1 m/s
        }
        self.w20 = severities.get(severity.lower(), 15.4)

        # Internal filter state registers
        self.state_u = 0.0
        self.state_v1 = 0.0
        self.state_v2 = 0.0
        self.state_w1 = 0.0
        self.state_w2 = 0.0

    def step(self, airspeed_mps: float, altitude_m: float, dt: float) -> Tuple[float, float, float]:
        """
        Generate instantaneous turbulence velocity vector (u_g, v_g, w_g) in body frame [m/s].
        """
        v = max(10.0, airspeed_mps)
        h = max(3.0, altitude_m)

        # Low altitude model (h < 300 m / 1000 ft)
        if h < 300.0:
            sigma_w = 0.1 * self.w20
            sigma_u = sigma_w / ((0.177 + 0.000823 * h) ** 0.4)
            sigma_v = sigma_u
            lw = h
            lu = h / ((0.177 + 0.000823 * h) ** 1.2)
            lv = lu
        else:
            # Medium/high altitude (h >= 300 m)
            sigma_u = 0.15 * self.w20
            sigma_v = sigma_u
            sigma_w = sigma_u
            lu = 533.0
            lv = 533.0
            lw = 533.0

        # White noise drivers
        eta_u = self.rng.standard_normal()
        eta_v = self.rng.standard_normal()
        eta_w = self.rng.standard_normal()

        # Longitudinal u_g: First-order filter H_u(s) = sigma_u * sqrt(2*Lu / (pi*V)) / (1 + (Lu/V)*s)
        tau_u = lu / v
        alpha_u = math.exp(-dt / tau_u)
        gain_u = sigma_u * math.sqrt((2.0 * lu) / (math.pi * v)) * (1.0 - alpha_u)
        self.state_u = alpha_u * self.state_u + gain_u * eta_u
        u_g = self.state_u

        # Lateral v_g: First-order approximation
        tau_v = lv / v
        alpha_v = math.exp(-dt / tau_v)
        gain_v = sigma_v * math.sqrt((2.0 * lv) / (math.pi * v)) * (1.0 - alpha_v)
        self.state_v1 = alpha_v * self.state_v1 + gain_v * eta_v
        v_g = self.state_v1

        # Vertical w_g: First-order approximation
        tau_w = lw / v
        alpha_w = math.exp(-dt / tau_w)
        gain_w = sigma_w * math.sqrt((2.0 * lw) / (math.pi * v)) * (1.0 - alpha_w)
        self.state_w1 = alpha_w * self.state_w1 + gain_w * eta_w
        w_g = self.state_w1

        return (float(u_g), float(v_g), float(w_g))


class DiscreteGustModel:
    """
    Standard 1-cosine discrete gust profile.
    V_gust = (V_m / 2) * [1 - cos(2*pi*d / d_m)] for 0 <= d <= d_m
    """
    def __init__(self, gust_amplitude_mps: float = 8.0, gust_length_m: float = 120.0, start_time_s: float = 5.0):
        self.v_m = gust_amplitude_mps
        self.d_m = gust_length_m
        self.start_time = start_time_s

    def get_gust(self, sim_time_s: float, airspeed_mps: float) -> Tuple[float, float, float]:
        """Compute vertical gust velocity [m/s] at current simulation time."""
        if sim_time_s < self.start_time:
            return (0.0, 0.0, 0.0)

        dt_elapsed = sim_time_s - self.start_time
        dist = dt_elapsed * airspeed_mps

        if dist > self.d_m:
            return (0.0, 0.0, 0.0)

        w_gust = (self.v_m / 2.0) * (1.0 - math.cos((2.0 * math.pi * dist) / self.d_m))
        return (0.0, 0.0, float(w_gust))
