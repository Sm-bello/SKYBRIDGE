"""
SKYBRIDGE Core Types and Mathematical Primitives.
Provides immutable vector and coordinate representation helpers.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Vector3D:
    """3-dimensional Cartesian vector with immutable coordinates."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def to_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def magnitude(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def __add__(self, other: Vector3D) -> Vector3D:
        return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vector3D) -> Vector3D:
        return Vector3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> Vector3D:
        return Vector3D(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: float) -> Vector3D:
        return self.__mul__(scalar)


@dataclass(frozen=True)
class PositionState:
    """Geodetic and topocentric position state."""
    latitude_deg: float = 0.0
    longitude_deg: float = 0.0
    altitude_msl_m: float = 0.0
    altitude_agl_m: float = 0.0


@dataclass(frozen=True)
class AttitudeAngles:
    """Euler attitude angles in body frame (Tait-Bryan: roll, pitch, yaw)."""
    phi_rad: float = 0.0     # Roll angle [rad]
    theta_rad: float = 0.0   # Pitch angle [rad]
    psi_rad: float = 0.0     # Yaw / heading angle [rad]

    @property
    def phi_deg(self) -> float:
        return math.degrees(self.phi_rad)

    @property
    def theta_deg(self) -> float:
        return math.degrees(self.theta_rad)

    @property
    def psi_deg(self) -> float:
        return math.degrees(self.psi_rad)


@dataclass(frozen=True)
class AngularRates:
    """Body angular rates."""
    p_rad_s: float = 0.0   # Roll rate [rad/s]
    q_rad_s: float = 0.0   # Pitch rate [rad/s]
    r_rad_s: float = 0.0   # Yaw rate [rad/s]

    @property
    def p_deg_s(self) -> float:
        return math.degrees(self.p_rad_s)

    @property
    def q_deg_s(self) -> float:
        return math.degrees(self.q_rad_s)

    @property
    def r_deg_s(self) -> float:
        return math.degrees(self.r_rad_s)


@dataclass(frozen=True)
class AirspeedState:
    """Airspeed and atmospheric speed metrics."""
    true_airspeed_mps: float = 0.0
    indicated_airspeed_mps: float = 0.0
    mach: float = 0.0
    dynamic_pressure_pa: float = 0.0


@dataclass(frozen=True)
class BatteryState:
    """Electrochemical battery telemetry."""
    voltage_v: float = 0.0
    current_a: float = 0.0
    state_of_charge: float = 1.0     # [0.0, 1.0]
    state_of_health: float = 1.0     # [0.0, 1.0]
    internal_resistance_ohm: float = 0.015
    temperature_c: float = 25.0


@dataclass(frozen=True)
class HealthIndicator:
    """Component health degradation metrics."""
    component_name: str
    health_index: float = 1.0        # 1.0 = pristine nominal, 0.0 = completely failed
    fault_active: bool = False
    degradation_type: str = "nominal"
    severity: float = 0.0            # Normalized severity [0.0, 1.0]
