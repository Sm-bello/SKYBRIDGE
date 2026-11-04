"""
SKYBRIDGE Standardized Telemetry Schema.
Defines immutable, time-synchronized aerospace telemetry packets.
"""

from __future__ import annotations
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import numpy as np

from skybridge.core.types import (
    Vector3D,
    PositionState,
    AttitudeAngles,
    AngularRates,
    AirspeedState,
    BatteryState,
    HealthIndicator,
)


@dataclass(frozen=True)
class SkybridgeTelemetryPacket:
    """
    Standardized, immutable telemetry packet for cross-platform aerospace simulation.
    Ensures identical telemetry representation across fixed-wing, multirotor, and subsystems.
    """
    # 1. Identification & Time Synchronization
    timestamp_sim: float
    timestamp_utc: float = field(default_factory=time.time)
    experiment_id: str = "default_exp"
    asset_id: str = "unknown_asset"
    sequence_number: int = 0

    # 2. Kinematics and Dynamics (6-DoF)
    position: PositionState = field(default_factory=PositionState)
    velocity_ned: Vector3D = field(default_factory=Vector3D)       # North, East, Down [m/s]
    velocity_body: Vector3D = field(default_factory=Vector3D)      # u, v, w body velocities [m/s]
    airspeed: AirspeedState = field(default_factory=AirspeedState)
    attitude: AttitudeAngles = field(default_factory=AttitudeAngles) # phi, theta, psi [rad]
    angular_rates: AngularRates = field(default_factory=AngularRates) # p, q, r [rad/s]
    accelerations_body: Vector3D = field(default_factory=Vector3D) # a_x, a_y, a_z [m/s^2]
    
    # Aerodynamic angles
    alpha_rad: float = 0.0                                          # Angle of attack [rad]
    beta_rad: float = 0.0                                           # Sideslip angle [rad]
    load_factor_g: float = 1.0                                      # Total normal load factor n_z [g]

    # 3. Actuation and Control
    control_commands: Dict[str, float] = field(default_factory=dict) # e.g. {'elevator': 0.1, ...}
    control_actuals: Dict[str, float] = field(default_factory=dict)  # True actuator surface deflections
    throttles: List[float] = field(default_factory=list)             # Normalized [0, 1]

    # 4. Propulsion & Powertrain Telemetry
    propulsion_rpm: List[float] = field(default_factory=list)
    battery: Optional[BatteryState] = None
    fuel_remaining_kg: Optional[float] = None

    # 5. Component Health & Prognostics (PHM)
    health_states: Dict[str, HealthIndicator] = field(default_factory=dict)
    active_fault_metadata: Dict[str, Any] = field(default_factory=dict)

    # 6. Safety & Runtime Assurance (RTA)
    safety_envelope_margin: float = 1.0                              # Normalized distance to limit [0, 1]
    envelope_violation: bool = False
    rta_intervention_active: bool = False                            # True if Simplex backup has control
    control_mode: str = "nominal"                                    # 'nominal', 'lec', 'baseline_safe'

    def to_flat_vector(self) -> np.ndarray:
        """
        Extract canonical 18-element state vector for ML/RL policy observation:
        [u, v, w, p, q, r, phi, theta, psi, alpha, beta, TAS, alt_agl, a_x, a_y, a_z, n_z, margin]
        """
        return np.array([
            self.velocity_body.x,
            self.velocity_body.y,
            self.velocity_body.z,
            self.angular_rates.p_rad_s,
            self.angular_rates.q_rad_s,
            self.angular_rates.r_rad_s,
            self.attitude.phi_rad,
            self.attitude.theta_rad,
            self.attitude.psi_rad,
            self.alpha_rad,
            self.beta_rad,
            self.airspeed.true_airspeed_mps,
            self.position.altitude_agl_m,
            self.accelerations_body.x,
            self.accelerations_body.y,
            self.accelerations_body.z,
            self.load_factor_g,
            self.safety_envelope_margin,
        ], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        """Convert entire packet to nested dictionary."""
        return asdict(self)

    def to_flat_dict(self) -> Dict[str, Any]:
        """Flatten packet into single-level dictionary suitable for tabular Parquet columns."""
        res: Dict[str, Any] = {
            "timestamp_sim": self.timestamp_sim,
            "timestamp_utc": self.timestamp_utc,
            "experiment_id": self.experiment_id,
            "asset_id": self.asset_id,
            "sequence_number": self.sequence_number,
            "lat_deg": self.position.latitude_deg,
            "lon_deg": self.position.longitude_deg,
            "alt_msl_m": self.position.altitude_msl_m,
            "alt_agl_m": self.position.altitude_agl_m,
            "vel_north_mps": self.velocity_ned.x,
            "vel_east_mps": self.velocity_ned.y,
            "vel_down_mps": self.velocity_ned.z,
            "vel_u_mps": self.velocity_body.x,
            "vel_v_mps": self.velocity_body.y,
            "vel_w_mps": self.velocity_body.z,
            "tas_mps": self.airspeed.true_airspeed_mps,
            "ias_mps": self.airspeed.indicated_airspeed_mps,
            "mach": self.airspeed.mach,
            "phi_rad": self.attitude.phi_rad,
            "theta_rad": self.attitude.theta_rad,
            "psi_rad": self.attitude.psi_rad,
            "p_rad_s": self.angular_rates.p_rad_s,
            "q_rad_s": self.angular_rates.q_rad_s,
            "r_rad_s": self.angular_rates.r_rad_s,
            "accel_x_mps2": self.accelerations_body.x,
            "accel_y_mps2": self.accelerations_body.y,
            "accel_z_mps2": self.accelerations_body.z,
            "alpha_rad": self.alpha_rad,
            "beta_rad": self.beta_rad,
            "load_factor_g": self.load_factor_g,
            "envelope_margin": self.safety_envelope_margin,
            "envelope_violation": int(self.envelope_violation),
            "rta_intervention": int(self.rta_intervention_active),
            "control_mode": self.control_mode,
        }
        if self.battery is not None:
            res["battery_v"] = self.battery.voltage_v
            res["battery_i"] = self.battery.current_a
            res["battery_soc"] = self.battery.state_of_charge
            res["battery_soh"] = self.battery.state_of_health
            res["battery_temp_c"] = self.battery.temperature_c
        return res
