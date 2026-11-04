"""
SKYBRIDGE Landing Gear Component-Level PHM Model.
Simulates oleo-pneumatic shock strut dynamics during touchdown impact and taxi:
- Nonlinear polytropic gas spring (nitrogen chamber)
- Turbulent hydraulic damping orifice
- Dynamic seal friction and wear degradation
- Gas pressure leakage and seal erosion fault injection
"""

from __future__ import annotations
import math
from typing import Dict, Any, Optional, Tuple
import numpy as np

from skybridge.simulators.base import BaseSimulator
from skybridge.core.telemetry import (
    SkybridgeTelemetryPacket,
    PositionState,
    Vector3D,
    AttitudeAngles,
    AngularRates,
    AirspeedState,
    HealthIndicator,
)


class OleoStrutAdapter(BaseSimulator):
    """
    Oleo-Pneumatic Shock Strut Component Model.
    Target research: Component-level Prognostics and Health Management (PHM),
    seal leakage detection, and remaining useful life (RUL) estimation.
    """
    def __init__(self, asset_id: str = "landing_gear_oleo_strut", dt: float = 0.002):
        super().__init__(asset_id=asset_id, dt=dt)
        
        # Strut physical dimensions (typical general aviation main gear)
        self.sprung_mass_kg = 500.0          # Mass supported by single strut [kg]
        self.unsprung_mass_kg = 25.0         # Wheel & tire assembly mass [kg]
        self.max_stroke_m = 0.25             # Total stroke length [m]
        self.piston_area_m2 = 0.0050         # Bore piston cross-sectional area [m^2]
        self.orifice_area_m2 = 0.00025       # Main metering orifice area [m^2]
        self.cd_nominal = 0.65               # Orifice discharge coefficient
        self.gamma = 1.35                    # Polytropic gas expansion exponent
        self.p0_nominal_pa = 9.0e5           # Initial nitrogen pre-charge pressure [Pa] (9 bar)
        self.v0_m3 = 0.0020                  # Initial gas volume [m^3]
        self.rho_oil = 870.0                 # Mil-H-5606 hydraulic oil density [kg/m^3]
        self.seal_friction_coulomb_n = 80.0  # Nominal seal friction [N]

        # Component health states
        self.gas_health = 1.0                # 1.0 = full pre-charge, 0.0 = total pressure loss
        self.seal_health = 1.0               # 1.0 = pristine seal, 0.0 = blown seal
        self.faults: Dict[str, Dict[str, Any]] = {}
        self.health_states: Dict[str, HealthIndicator] = {
            "gas_charge": HealthIndicator("gas_charge", 1.0),
            "hydraulic_seal": HealthIndicator("hydraulic_seal", 1.0),
        }

        # Dynamics state: [stroke_pos (m), stroke_vel (m/s)]
        self.stroke_m = 0.0
        self.stroke_vel_mps = 0.0
        self.impact_velocity_mps = -2.5       # Touchdown sink rate [m/s]
        self.reset()

    def reset(self, initial_state: Optional[Dict[str, Any]] = None) -> SkybridgeTelemetryPacket:
        self.sim_time = 0.0
        self.sequence_number = 0
        self.stroke_m = 0.0
        sink_rate = initial_state.get("sink_rate_mps", -2.5) if initial_state else -2.5
        self.stroke_vel_mps = abs(sink_rate)
        self.faults.clear()
        self.gas_health = 1.0
        self.seal_health = 1.0
        for k in self.health_states:
            self.health_states[k] = HealthIndicator(k, 1.0)
        return self.get_state()

    def inject_fault(self, component: str, fault_type: str, magnitude: float) -> None:
        """
        Inject landing gear component faults:
        - component: 'gas_charge' -> fault_type: 'leak' (drops pre-charge pressure)
        - component: 'hydraulic_seal' -> fault_type: 'erosion' (increases orifice discharge / leakage)
        """
        self.faults[component] = {"type": fault_type, "magnitude": magnitude}
        health = max(0.0, 1.0 - abs(magnitude))
        self.health_states[component] = HealthIndicator(
            component_name=component,
            health_index=health,
            fault_active=True,
            degradation_type=fault_type,
            severity=abs(magnitude)
        )
        if component == "gas_charge":
            self.gas_health = health
        elif component == "hydraulic_seal":
            self.seal_health = health

    def step(self, control_inputs: Dict[str, float]) -> SkybridgeTelemetryPacket:
        """Advance drop-test or touchdown impact by dt."""
        g = 9.80665
        s = self.stroke_m
        s_dot = self.stroke_vel_mps

        # 1. Pneumatic Gas Spring Force
        # Effective precharge pressure under degradation
        p0 = self.p0_nominal_pa * self.gas_health
        v_gas = max(1e-5, self.v0_m3 - self.piston_area_m2 * s)
        p_gas = p0 * ((self.v0_m3 / v_gas) ** self.gamma)
        f_gas = (p_gas - 101325.0) * self.piston_area_m2

        # 2. Hydraulic Damping Force
        # Degradation alters discharge coefficient
        cd = self.cd_nominal * (1.0 + 0.5 * (1.0 - self.seal_health))
        eff_orifice = max(1e-6, self.orifice_area_m2 * cd)
        # Orifice velocity: v_or = (A_p / A_or) * s_dot
        delta_p = 0.5 * self.rho_oil * ((self.piston_area_m2 / eff_orifice) ** 2) * (s_dot ** 2)
        f_hyd = math.copysign(delta_p * self.piston_area_m2, s_dot)

        # 3. Seal Friction Force
        friction_mag = self.seal_friction_coulomb_n * (1.0 + (1.0 - self.seal_health) * 2.0)
        f_friction = math.copysign(friction_mag, s_dot) if abs(s_dot) > 1e-4 else 0.0

        # Total upward reaction force on aircraft mass
        f_total = f_gas + f_hyd + f_friction

        # Downward acceleration: a = g - (F_total / m)
        accel = g - (f_total / self.sprung_mass_kg)

        # Numerical integration
        self.stroke_vel_mps += accel * self.dt
        self.stroke_m += self.stroke_vel_mps * self.dt

        # Hard mechanical limits (bump stop)
        if self.stroke_m >= self.max_stroke_m:
            self.stroke_m = self.max_stroke_m
            self.stroke_vel_mps = min(0.0, self.stroke_vel_mps * -0.2)  # Inelastic rebound
        elif self.stroke_m <= 0.0:
            self.stroke_m = 0.0
            self.stroke_vel_mps = max(0.0, self.stroke_vel_mps * -0.1)

        self.sim_time += self.dt
        self.sequence_number += 1

        # Equivalent load factor on fuselage
        nz = f_total / (self.sprung_mass_kg * g)

        return self._package_state(f_total, p_gas, control_inputs)

    def _package_state(self, f_total: float, p_gas: float, control_inputs: Dict[str, float]) -> SkybridgeTelemetryPacket:
        g = 9.80665
        nz = f_total / (self.sprung_mass_kg * g)
        return SkybridgeTelemetryPacket(
            timestamp_sim=round(self.sim_time, 4),
            experiment_id=self.experiment_id,
            asset_id=self.asset_id,
            sequence_number=self.sequence_number,
            position=PositionState(altitude_agl_m=max(0.0, self.max_stroke_m - self.stroke_m)),
            velocity_ned=Vector3D(z=-self.stroke_vel_mps),
            velocity_body=Vector3D(z=-self.stroke_vel_mps),
            airspeed=AirspeedState(true_airspeed_mps=abs(self.stroke_vel_mps)),
            accelerations_body=Vector3D(z=-f_total / self.sprung_mass_kg),
            load_factor_g=float(nz),
            control_commands=control_inputs,
            health_states=dict(self.health_states),
            active_fault_metadata={
                **self.faults,
                "stroke_m": self.stroke_m,
                "gas_pressure_bar": p_gas / 1e5,
                "f_total_kn": f_total / 1e3,
            }
        )

    def get_state(self) -> SkybridgeTelemetryPacket:
        p0 = self.p0_nominal_pa * self.gas_health
        v_gas = max(1e-5, self.v0_m3 - self.piston_area_m2 * self.stroke_m)
        p_gas = p0 * ((self.v0_m3 / v_gas) ** self.gamma)
        f_gas = (p_gas - 101325.0) * self.piston_area_m2
        return self._package_state(f_gas, p_gas, {})
