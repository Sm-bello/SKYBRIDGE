"""
SKYBRIDGE Atmospheric Environment Engine.
Computes International Standard Atmosphere (ISA) and non-standard off-nominal deviations
(temperature offset, non-standard lapse rate, density altitude).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AtmosphericProperties:
    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    speed_of_sound_mps: float
    density_altitude_m: float


class ISAAtmosphere:
    """
    1976 Standard Atmosphere model with non-standard temperature offset delta_isa_c.
    """
    R_GAS = 287.05287      # Specific gas constant [J/(kg*K)]
    GAMMA = 1.40           # Ratio of specific heats
    G0 = 9.80665           # Gravitational acceleration [m/s^2]
    T0 = 288.15            # Sea level standard temp [K]
    P0 = 101325.0          # Sea level standard pressure [Pa]
    RHO0 = 1.225           # Sea level standard density [kg/m^3]
    LAPSE_RATE = 0.0065    # Tropospheric lapse rate [K/m]

    def __init__(self, delta_isa_c: float = 0.0):
        self.delta_isa_c = delta_isa_c

    def get_properties(self, altitude_m: float) -> AtmosphericProperties:
        """Compute atmospheric parameters for a given geometric altitude."""
        h = max(0.0, min(altitude_m, 20000.0))

        # Standard temperature at altitude
        if h <= 11000.0:
            t_std = self.T0 - self.LAPSE_RATE * h
            p = self.P0 * ((t_std / self.T0) ** (self.G0 / (self.R_GAS * self.LAPSE_RATE)))
        else:
            t_std = 216.65
            p11 = self.P0 * ((216.65 / self.T0) ** (self.G0 / (self.R_GAS * self.LAPSE_RATE)))
            p = p11 * math.exp(-self.G0 * (h - 11000.0) / (self.R_GAS * 216.65))

        # Apply non-standard delta ISA
        t_actual = t_std + self.delta_isa_c
        rho_actual = p / (self.R_GAS * t_actual)
        a_sound = math.sqrt(self.GAMMA * self.R_GAS * t_actual)

        # Density altitude: altitude in standard atmosphere with equivalent density
        if rho_actual > 0.0:
            # Approximate density altitude in troposphere
            density_alt = (self.T0 / self.LAPSE_RATE) * (1.0 - (rho_actual / self.RHO0) ** (1.0 / ( (self.G0 / (self.R_GAS * self.LAPSE_RATE)) - 1.0 )))
        else:
            density_alt = h

        return AtmosphericProperties(
            altitude_m=h,
            temperature_k=t_actual,
            pressure_pa=p,
            density_kg_m3=rho_actual,
            speed_of_sound_mps=a_sound,
            density_altitude_m=density_alt
        )
