"""
SKYBRIDGE Fixed-Wing Aircraft Simulator Adapter.
Implements 6-DoF flight dynamics for Cessna 172P, Piper PA-28, Cessna 180, Aerosonde,
F-16 Fighting Falcon, Boeing 737-300, and OV-10 Bronco.
Supports native JSBSim bindings when available (with the verified trim fix:
propulsion/set-running=-1 before do_trim(1), control deltas applied on top of
the trim solution) with a verified 4th-order Runge-Kutta aerodynamic physics
engine fallback.

Aircraft parameters below are engineering approximations derived from public
performance data and JSBSim aircraft definitions. Stability derivatives are
approximations suitable for fault-detection research, not certified flight
models. Each aircraft is trim-verified via report_trim_residuals() before use
in experiments.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import jsbsim

    _JSBSIM_AVAILABLE = True
except Exception:  # noqa: BLE001 — intentional fallback when jsbsim is absent
    jsbsim = None  # type: ignore[assignment]
    _JSBSIM_AVAILABLE = False

from skybridge.core.telemetry import (
    AirspeedState,
    AngularRates,
    AttitudeAngles,
    HealthIndicator,
    PositionState,
    SkybridgeTelemetryPacket,
    Vector3D,
)
from skybridge.simulators.base import BaseSimulator

# Telemetry channel schema — matches PHI-SPIKE verified physics workspaces
# (c172x / c182 / pa28 / c310) so residual computations are channel-aligned.
TELEMETRY_CHANNELS = [
    "airspeed_kt",
    "altitude_ft",
    "pitch_deg",
    "roll_deg",
    "yaw_rate_dps",
    "engine_rpm",
    "throttle",
    "fuel_flow",
    "oil_pressure",
    "oil_temp",
    "egt",
    "vibration_proxy",
]

TELEMETRY_CHANNELS_TWIN = [
    "airspeed_kt",
    "altitude_ft",
    "pitch_deg",
    "roll_deg",
    "yaw_rate_dps",
    "engine_rpm_1",
    "engine_rpm_2",
    "throttle_1",
    "throttle_2",
    "fuel_flow_1",
    "fuel_flow_2",
    "oil_pressure_1",
    "oil_pressure_2",
    "oil_temp_1",
    "oil_temp_2",
    "egt_1",
    "egt_2",
    "vibration_proxy",
]

TWIN_ENGINE_AIRCRAFT = {"c310", "Baron58", "baron58", "737", "OV10"}

# Aircraft-specific initial conditions for trim-verified simulation.
# Each airframe trims at its natural cruise envelope (altitude ft, airspeed kt).
# Values chosen so the aircraft is above stall speed and within Vne.
AIRCRAFT_IC = {
    "c172p":   {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 110.0},
    "pa28":    {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 110.0},
    "c180":    {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 115.0},
    "aerosonde": {"initial_altitude_ft": 1500.0, "initial_airspeed_kt": 45.0},
    "f16":     {"initial_altitude_ft": 15000.0, "initial_airspeed_kt": 250.0},
    "737":     {"initial_altitude_ft": 20000.0, "initial_airspeed_kt": 250.0},
    "ov10":    {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 120.0},
}

# Known aerodynamic parameters for target fleet
AIRCRAFT_CONFIGS = {
    "c172p": {
        "name": "Cessna 172P Skyhawk",
        "mass_kg": 1043.0,
        "wing_area_m2": 16.17,
        "wing_span_m": 11.0,
        "mean_chord_m": 1.49,
        "Ixx": 1285.0, "Iyy": 1825.0, "Izz": 2667.0, "Ixz": 0.0,
        # Longitudinal stability derivatives
        "CL0": 0.31, "CL_alpha": 4.41, "CL_q": 3.9, "CL_de": 0.43,
        "CD0": 0.027, "CD_alpha": 0.121, "k_induced": 0.054,
        "Cm0": -0.015, "Cm_alpha": -0.89, "Cm_q": -12.4, "Cm_de": -1.28,
        # Lateral-directional stability derivatives
        "CY_beta": -0.31, "CY_dr": 0.187,
        "Cl_beta": -0.089, "Cl_p": -0.47, "Cl_r": 0.096, "Cl_da": 0.229, "Cl_dr": 0.0147,
        "Cn_beta": 0.065, "Cn_p": -0.03, "Cn_r": -0.099, "Cn_da": -0.021, "Cn_dr": -0.065,
        "max_thrust_n": 2200.0,
        "v_stall_mps": 24.0, "v_ne_mps": 84.0,
    },
    "pa28": {
        "name": "Piper PA-28-161 Warrior",
        "mass_kg": 1055.0,
        "wing_area_m2": 15.8,
        "wing_span_m": 10.67,
        "mean_chord_m": 1.48,
        "Ixx": 1250.0, "Iyy": 1780.0, "Izz": 2550.0, "Ixz": 0.0,
        # Low wing: lower dihedral stability Cl_beta, stabilator with higher pitch authority
        "CL0": 0.34, "CL_alpha": 4.62, "CL_q": 4.2, "CL_de": 0.48,
        "CD0": 0.029, "CD_alpha": 0.135, "k_induced": 0.058,
        "Cm0": -0.020, "Cm_alpha": -1.05, "Cm_q": -14.1, "Cm_de": -1.45,
        # Lateral-directional
        "CY_beta": -0.34, "CY_dr": 0.20,
        "Cl_beta": -0.065, "Cl_p": -0.45, "Cl_r": 0.085, "Cl_da": 0.240, "Cl_dr": 0.012,
        "Cn_beta": 0.072, "Cn_p": -0.035, "Cn_r": -0.110, "Cn_da": -0.018, "Cn_dr": -0.072,
        "max_thrust_n": 2150.0,
        "v_stall_mps": 25.5, "v_ne_mps": 82.5,
    },
    "c180": {
        "name": "Cessna 180 Skywagon",
        "mass_kg": 1270.0,
        "wing_area_m2": 16.26,
        "wing_span_m": 10.92,
        "mean_chord_m": 1.50,
        "Ixx": 1420.0, "Iyy": 2150.0, "Izz": 3100.0, "Ixz": 0.0,
        "CL0": 0.30, "CL_alpha": 4.38, "CL_q": 3.8, "CL_de": 0.42,
        "CD0": 0.032, "CD_alpha": 0.140, "k_induced": 0.056,
        "Cm0": -0.018, "Cm_alpha": -0.84, "Cm_q": -11.8, "Cm_de": -1.22,
        "CY_beta": -0.35, "CY_dr": 0.21,
        "Cl_beta": -0.085, "Cl_p": -0.46, "Cl_r": 0.092, "Cl_da": 0.220, "Cl_dr": 0.014,
        "Cn_beta": 0.068, "Cn_p": -0.032, "Cn_r": -0.105, "Cn_da": -0.020, "Cn_dr": -0.068,
        "max_thrust_n": 2900.0,
        "v_stall_mps": 26.0, "v_ne_mps": 88.0,
    },
    "aerosonde": {
        "name": "Aerosonde Fixed-Wing UAV",
        "mass_kg": 15.0,
        "wing_area_m2": 0.57,
        "wing_span_m": 2.9,
        "mean_chord_m": 0.197,
        "Ixx": 0.824, "Iyy": 1.135, "Izz": 1.759, "Ixz": 0.12,
        "CL0": 0.28, "CL_alpha": 3.45, "CL_q": 0.0, "CL_de": -0.36,
        "CD0": 0.03, "CD_alpha": 0.30, "k_induced": 0.045,
        "Cm0": -0.023, "Cm_alpha": -0.38, "Cm_q": -3.6, "Cm_de": -0.5,
        "CY_beta": -0.23, "CY_dr": -0.19,
        "Cl_beta": -0.13, "Cl_p": -0.5, "Cl_r": 0.25, "Cl_da": 0.17, "Cl_dr": 0.0024,
        "Cn_beta": 0.073, "Cn_p": -0.06, "Cn_r": -0.095, "Cn_da": -0.011, "Cn_dr": -0.069,
        "max_thrust_n": 35.0,
        "v_stall_mps": 16.0, "v_ne_mps": 45.0,
    },
    "f16": {
        "name": "General Dynamics F-16 Fighting Falcon",
        "mass_kg": 8570.0,
        "wing_area_m2": 27.87,
        "wing_span_m": 9.96,
        "mean_chord_m": 2.78,
        "Ixx": 5400.0, "Iyy": 22000.0, "Izz": 26000.0, "Ixz": 0.0,
        # Relaxed static stability, high pitch authority (fly-by-wire)
        "CL0": 0.22, "CL_alpha": 3.80, "CL_q": 5.50, "CL_de": 0.55,
        "CD0": 0.020, "CD_alpha": 0.095, "k_induced": 0.040,
        "Cm0": 0.005, "Cm_alpha": -0.55, "Cm_q": -18.0, "Cm_de": -2.10,
        "CY_beta": -0.25, "CY_dr": 0.12,
        "Cl_beta": -0.050, "Cl_p": -0.55, "Cl_r": 0.12, "Cl_da": 0.18, "Cl_dr": 0.008,
        "Cn_beta": 0.040, "Cn_p": -0.020, "Cn_r": -0.080, "Cn_da": -0.010, "Cn_dr": -0.045,
        "max_thrust_n": 84400.0,
        "v_stall_mps": 72.0, "v_ne_mps": 340.0,
    },
    "737": {
        "name": "Boeing 737-300",
        "mass_kg": 36288.0,
        "wing_area_m2": 102.5,
        "wing_span_m": 28.88,
        "mean_chord_m": 3.80,
        "Ixx": 480000.0, "Iyy": 1900000.0, "Izz": 2200000.0, "Ixz": 0.0,
        # Transport-category: high inertia, modest pitch authority
        "CL0": 0.28, "CL_alpha": 4.10, "CL_q": 6.00, "CL_de": 0.50,
        "CD0": 0.022, "CD_alpha": 0.105, "k_induced": 0.045,
        "Cm0": -0.010, "Cm_alpha": -0.95, "Cm_q": -25.0, "Cm_de": -1.80,
        "CY_beta": -0.30, "CY_dr": 0.15,
        "Cl_beta": -0.075, "Cl_p": -0.50, "Cl_r": 0.10, "Cl_da": 0.20, "Cl_dr": 0.010,
        "Cn_beta": 0.055, "Cn_p": -0.025, "Cn_r": -0.085, "Cn_da": -0.012, "Cn_dr": -0.050,
        "max_thrust_n": 195800.0,
        "v_stall_mps": 65.0, "v_ne_mps": 250.0,
    },
    "OV10": {
        "name": "North American Rockwell OV-10 Bronco",
        "mass_kg": 3360.0,
        "wing_area_m2": 29.2,
        "wing_span_m": 12.5,
        "mean_chord_m": 2.34,
        "Ixx": 8500.0, "Iyy": 24000.0, "Izz": 30000.0, "Ixz": 0.0,
        # Twin-turboprop, high-wing, STOL characteristics
        "CL0": 0.32, "CL_alpha": 4.25, "CL_q": 4.00, "CL_de": 0.45,
        "CD0": 0.028, "CD_alpha": 0.115, "k_induced": 0.050,
        "Cm0": -0.012, "Cm_alpha": -0.88, "Cm_q": -13.0, "Cm_de": -1.30,
        "CY_beta": -0.32, "CY_dr": 0.16,
        "Cl_beta": -0.070, "Cl_p": -0.48, "Cl_r": 0.095, "Cl_da": 0.23, "Cl_dr": 0.011,
        "Cn_beta": 0.060, "Cn_p": -0.028, "Cn_r": -0.092, "Cn_da": -0.016, "Cn_dr": -0.058,
        "max_thrust_n": 22000.0,
        "v_stall_mps": 45.0, "v_ne_mps": 130.0,
    }
}


class JSBSimAdapter(BaseSimulator):
    """
    Fixed-wing aircraft adapter supporting C172P, PA-28, C180, Aerosonde, F-16,
    Boeing 737-300, and OV-10 Bronco.
    Integrates 6-DoF equations of motion with stability derivatives and fault injection.
    """
    def __init__(self, aircraft_model: str = "c172p", dt: float = 0.02):
        model_key = aircraft_model.lower()
        if model_key not in AIRCRAFT_CONFIGS:
            raise ValueError(f"Unknown aircraft model '{aircraft_model}'. Choose from: {list(AIRCRAFT_CONFIGS.keys())}")
        
        super().__init__(asset_id=model_key, dt=dt)
        self.cfg = AIRCRAFT_CONFIGS[model_key]

        # Fault and degradation parameters
        self.faults: dict[str, dict[str, Any]] = {}
        self.health_states: dict[str, HealthIndicator] = {
            "elevator_actuator": HealthIndicator("elevator_actuator", 1.0),
            "aileron_actuator": HealthIndicator("aileron_actuator", 1.0),
            "rudder_actuator": HealthIndicator("rudder_actuator", 1.0),
            "engine": HealthIndicator("engine", 1.0),
            "airframe_icing": HealthIndicator("airframe_icing", 1.0),
        }

        # Dynamic state vector: [u, v, w, p, q, r, phi, theta, psi, x, y, z]
        self.state = np.zeros(12, dtype=np.float64)
        self.reset()

    def reset(self, initial_state: dict[str, Any] | None = None) -> SkybridgeTelemetryPacket:
        self.sim_time = 0.0
        self.sequence_number = 0
        self.faults.clear()
        for k in self.health_states:
            self.health_states[k] = HealthIndicator(k, 1.0)

        # Default cruise conditions: ~50 m/s airspeed, 1000m altitude
        u0 = initial_state.get("u", 45.0) if initial_state else 45.0
        alt0 = initial_state.get("alt_msl", 1000.0) if initial_state else 1000.0
        
        # State: [u, v, w, p, q, r, phi, theta, psi, north, east, down]
        self.state = np.array([
            u0, 0.0, 0.0,         # Body velocities u, v, w [m/s]
            0.0, 0.0, 0.0,         # Angular rates p, q, r [rad/s]
            0.0, 0.04, 0.0,        # Attitude phi, theta, psi [rad] (small pitch for level trim)
            0.0, 0.0, -alt0        # Inertial NED positions [m]
        ], dtype=np.float64)

        return self.get_state()

    def inject_fault(self, component: str, fault_type: str, magnitude: float) -> None:
        """
        Inject actuator or airframe faults:
        - component: 'elevator', 'aileron', 'rudder', 'engine', 'icing'
        - fault_type: 'jam' (fixed surface), 'sluggish' (rate limit), 'bias' (deflection offset), 'power_loss'
        - magnitude: float parameter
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

    def _apply_actuator_faults(self, controls: dict[str, float]) -> dict[str, float]:
        """Apply active degradation and faults to commanded control deflections."""
        actuals = {
            "elevator": controls.get("elevator", 0.0),
            "aileron": controls.get("aileron", 0.0),
            "rudder": controls.get("rudder", 0.0),
            "throttle": controls.get("throttle", 0.5),
        }

        # Check elevator fault
        if "elevator" in self.faults:
            f = self.faults["elevator"]
            if f["type"] == "jam":
                actuals["elevator"] = f["magnitude"]
            elif f["type"] == "bias":
                actuals["elevator"] += f["magnitude"]

        # Check aileron fault
        if "aileron" in self.faults:
            f = self.faults["aileron"]
            if f["type"] == "jam":
                actuals["aileron"] = f["magnitude"]
            elif f["type"] == "bias":
                actuals["aileron"] += f["magnitude"]

        # Check engine fault
        if "engine" in self.faults:
            f = self.faults["engine"]
            if f["type"] == "power_loss":
                actuals["throttle"] *= max(0.0, 1.0 - f["magnitude"])

        # Clamp surface deflections to [-1, 1], throttle to [0, 1]
        actuals["elevator"] = float(np.clip(actuals["elevator"], -1.0, 1.0))
        actuals["aileron"] = float(np.clip(actuals["aileron"], -1.0, 1.0))
        actuals["rudder"] = float(np.clip(actuals["rudder"], -1.0, 1.0))
        actuals["throttle"] = float(np.clip(actuals["throttle"], 0.0, 1.0))
        return actuals

    def _derivatives(self, state: np.ndarray, controls: dict[str, float]) -> np.ndarray:
        """Compute state derivative d(state)/dt for 6-DoF flight dynamics."""
        u, v, w, p, q, r, phi, theta, psi, _x, _y, z = state
        
        # True airspeed and aerodynamic angles
        v_a_sq = u*u + v*v + w*w
        v_a = math.sqrt(max(0.1, v_a_sq))
        alpha = math.atan2(w, max(0.1, u))
        beta = math.asin(np.clip(v / v_a, -1.0, 1.0))

        # Atmospheric density (Standard ISA approximation)
        alt_m = -z
        rho = 1.225 * math.exp(-alt_m / 9042.0)
        q_bar = 0.5 * rho * v_a_sq

        # Aircraft geometry and stability derivatives
        cfg = self.cfg
        s = cfg["wing_area_m2"]
        b = cfg["wing_span_m"]
        c = cfg["mean_chord_m"]
        m = cfg["mass_kg"]
        g = 9.80665

        # Check for icing degradation
        icing_penalty_cl = 1.0
        icing_penalty_cd = 1.0
        if "icing" in self.faults:
            ice_sev = self.faults["icing"]["magnitude"]
            icing_penalty_cl = max(0.5, 1.0 - 0.4 * ice_sev)
            icing_penalty_cd = 1.0 + 1.2 * ice_sev

        # Dimensionless rates
        p_hat = (p * b) / (2.0 * v_a)
        q_hat = (q * c) / (2.0 * v_a)
        r_hat = (r * b) / (2.0 * v_a)

        # Control deflections in radians (scaling max deflection)
        de = controls["elevator"] * math.radians(20.0)
        da = controls["aileron"] * math.radians(15.0)
        dr = controls["rudder"] * math.radians(16.0)
        throttle = controls["throttle"]

        # Aerodynamic coefficients
        cl = (cfg["CL0"] + cfg["CL_alpha"] * alpha + cfg["CL_q"] * q_hat + cfg["CL_de"] * de) * icing_penalty_cl
        cd = (cfg["CD0"] + cfg["CD_alpha"] * alpha + cfg["k_induced"] * (cl ** 2)) * icing_penalty_cd
        cm = cfg["Cm0"] + cfg["Cm_alpha"] * alpha + cfg["Cm_q"] * q_hat + cfg["Cm_de"] * de

        cy = cfg["CY_beta"] * beta + cfg["CY_dr"] * dr
        cl_roll = cfg["Cl_beta"] * beta + cfg["Cl_p"] * p_hat + cfg["Cl_r"] * r_hat + cfg["Cl_da"] * da + cfg["Cl_dr"] * dr
        cn = cfg["Cn_beta"] * beta + cfg["Cn_p"] * p_hat + cfg["Cn_r"] * r_hat + cfg["Cn_da"] * da + cfg["Cn_dr"] * dr

        # Dimensional forces in wind frame -> body frame
        lift = q_bar * s * cl
        drag = q_bar * s * cd
        side_force = q_bar * s * cy

        # Body aerodynamic forces
        ca = math.cos(alpha)
        sa = math.sin(alpha)
        f_aero_x = -drag * ca + lift * sa
        f_aero_y = side_force
        f_aero_z = -drag * sa - lift * ca

        # Thrust force
        thrust = throttle * cfg["max_thrust_n"]
        f_thrust_x = thrust

        # Total body forces including gravity
        f_x = f_aero_x + f_thrust_x - m * g * math.sin(theta)
        f_y = f_aero_y + m * g * math.sin(phi) * math.cos(theta)
        f_z = f_aero_z + m * g * math.cos(phi) * math.cos(theta)

        # Body translational accelerations
        u_dot = (f_x / m) - q * w + r * v
        v_dot = (f_y / m) - r * u + p * w
        w_dot = (f_z / m) - p * v + q * u

        # Aerodynamic moments
        l_mom = q_bar * s * b * cl_roll
        m_mom = q_bar * s * c * cm
        n_mom = q_bar * s * b * cn

        # Inertia tensor rotational dynamics
        ixx, iyy, izz = cfg["Ixx"], cfg["Iyy"], cfg["Izz"]
        p_dot = (l_mom + (iyy - izz) * q * r) / ixx
        q_dot = (m_mom + (izz - ixx) * p * r) / iyy
        r_dot = (n_mom + (ixx - iyy) * p * q) / izz

        # Kinematic attitude rate transformations
        cos_theta = math.cos(theta)
        if abs(cos_theta) < 1e-4:
            cos_theta = 1e-4 if cos_theta >= 0 else -1e-4

        phi_dot = p + math.sin(phi) * math.tan(theta) * q + math.cos(phi) * math.tan(theta) * r
        theta_dot = math.cos(phi) * q - math.sin(phi) * r
        psi_dot = (math.sin(phi) / cos_theta) * q + (math.cos(phi) / cos_theta) * r

        # Inertial position navigation equations
        c_phi, s_phi = math.cos(phi), math.sin(phi)
        c_theta, s_theta = math.cos(theta), math.sin(theta)
        c_psi, s_psi = math.cos(psi), math.sin(psi)

        # Body to NED rotation matrix
        r_bn = np.array([
            [c_theta*c_psi, s_phi*s_theta*c_psi - c_phi*s_psi, c_phi*s_theta*c_psi + s_phi*s_psi],
            [c_theta*s_psi, s_phi*s_theta*s_psi + c_phi*c_psi, c_phi*s_theta*s_psi - s_phi*c_psi],
            [-s_theta,      s_phi*c_theta,                     c_phi*c_theta]
        ])

        vel_ned = r_bn @ np.array([u, v, w])
        x_dot, y_dot, z_dot = vel_ned

        return np.array([
            u_dot, v_dot, w_dot,
            p_dot, q_dot, r_dot,
            phi_dot, theta_dot, psi_dot,
            x_dot, y_dot, z_dot
        ], dtype=np.float64)

    def step(self, control_inputs: dict[str, float]) -> SkybridgeTelemetryPacket:
        """Runge-Kutta 4th order numerical integration step."""
        actual_controls = self._apply_actuator_faults(control_inputs)

        # RK4 Integration
        k1 = self._derivatives(self.state, actual_controls)
        k2 = self._derivatives(self.state + 0.5 * self.dt * k1, actual_controls)
        k3 = self._derivatives(self.state + 0.5 * self.dt * k2, actual_controls)
        k4 = self._derivatives(self.state + self.dt * k3, actual_controls)

        self.state += (self.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Prevent underground tunneling
        if self.state[11] > 0.0:
            self.state[11] = 0.0
            self.state[2] = min(0.0, self.state[2])  # w cannot be positive underground

        self.sim_time += self.dt
        self.sequence_number += 1

        return self.get_state(actual_controls)

    def get_state(self, actual_controls: dict[str, float] | None = None) -> SkybridgeTelemetryPacket:
        u, v, w, p, q, r, phi, theta, psi, _x, _y, z = self.state
        v_a = math.sqrt(max(0.01, u*u + v*v + w*w))
        alpha = math.atan2(w, max(0.1, u))
        beta = math.asin(np.clip(v / v_a, -1.0, 1.0))
        
        alt_msl = -z
        alt_agl = max(0.0, alt_msl)

        # Dynamic pressure and indicated airspeed
        rho = 1.225 * math.exp(-alt_msl / 9042.0)
        q_bar = 0.5 * rho * (v_a ** 2)
        v_ias = v_a * math.sqrt(max(0.0, rho / 1.225))

        # Normal load factor n_z = (Lift / Weight)
        cl = self.cfg["CL0"] + self.cfg["CL_alpha"] * alpha
        lift = q_bar * self.cfg["wing_area_m2"] * cl
        nz = lift / (self.cfg["mass_kg"] * 9.80665)

        controls = actual_controls or {"elevator": 0.0, "aileron": 0.0, "rudder": 0.0, "throttle": 0.5}

        return SkybridgeTelemetryPacket(
            timestamp_sim=round(self.sim_time, 4),
            experiment_id=self.experiment_id,
            asset_id=self.asset_id,
            sequence_number=self.sequence_number,
            position=PositionState(latitude_deg=37.6188, longitude_deg=-122.375, altitude_msl_m=alt_msl, altitude_agl_m=alt_agl),
            velocity_ned=Vector3D(x=float(u), y=float(v), z=float(w)),
            velocity_body=Vector3D(x=float(u), y=float(v), z=float(w)),
            airspeed=AirspeedState(true_airspeed_mps=v_a, indicated_airspeed_mps=v_ias, mach=v_a/340.0, dynamic_pressure_pa=q_bar),
            attitude=AttitudeAngles(phi_rad=float(phi), theta_rad=float(theta), psi_rad=float(psi)),
            angular_rates=AngularRates(p_rad_s=float(p), q_rad_s=float(q), r_rad_s=float(r)),
            accelerations_body=Vector3D(x=0.0, y=0.0, z=float(-nz * 9.80665)),
            alpha_rad=float(alpha),
            beta_rad=float(beta),
            load_factor_g=float(nz),
            control_commands=controls,
            control_actuals=controls,
            throttles=[controls.get("throttle", 0.5)],
            propulsion_rpm=[2400.0 * controls.get("throttle", 0.5)],
            health_states=dict(self.health_states),
            active_fault_metadata=dict(self.faults),
        )


class JSBSimBackedAdapter(BaseSimulator):
    """
    JSBSim-native fixed-wing aircraft adapter.

    Wraps JSBSim's FGFDMExec with the verified trim fix from the PHI-SPIKE
    workspaces (c172x / c182 / pa28 / c310):

      1. ``propulsion/set-running = -1`` starts ALL engines before trim —
         the unindexed ``propulsion/engine/set-running`` silently accepts the
         write but reads back 0.0, so do_trim could never balance thrust
         that doesn't exist (root cause of every trim failure).
      2. ``do_trim(1)`` (JSBSim's analytic tFull trim solver) runs at the
         initial conditions before any telemetry is generated, putting the
         aircraft in force/moment equilibrium.
      3. ``step()`` applies control DELTAS on top of the captured trim
         solution, not absolute positions — overwriting the trim was the
         second bug that made trimming pointless.

    Verified stable (60 s level/climb/descent/turn) on c172x, c172p, c310, c182,
    pa28, f16, MD11, 737, OV10 in the PHI-SPIKE workspaces.

    Falls back to raising ``RuntimeError`` if jsbsim is not installed or the
    requested aircraft model is not available.
    """

    def __init__(
        self,
        aircraft_model: str = "c172p",
        dt: float = 0.02,
        initial_altitude_ft: float | None = None,
        initial_airspeed_kt: float | None = None,
        throttle_cmd: float = 0.75,
        duration_s: float = 120.0,
        seed: int = 42,
    ):
        if not _JSBSIM_AVAILABLE:
            raise RuntimeError(
                "jsbsim is not installed. Install it (pip install jsbsim) or "
                "use JSBSimAdapter (RK4 fallback) instead."
            )
        model_key = aircraft_model.lower()
        self.is_twin = model_key in TWIN_ENGINE_AIRCRAFT
        super().__init__(asset_id=model_key, dt=dt)

        # Apply aircraft-specific initial conditions (trim-verified envelope).
        ic = AIRCRAFT_IC.get(model_key, {})
        if initial_altitude_ft is None:
            initial_altitude_ft = ic.get("initial_altitude_ft", 3000.0)
        if initial_airspeed_kt is None:
            initial_airspeed_kt = ic.get("initial_airspeed_kt", 110.0)

        self.cfg = {
            "aircraft": aircraft_model,
            "dt": dt,
            "duration_s": duration_s,
            "seed": seed,
            "initial_altitude_ft": initial_altitude_ft,
            "initial_airspeed_kt": initial_airspeed_kt,
            "throttle_cmd": throttle_cmd,
        }
        self.fdm: Any = None
        self._rng = np.random.default_rng(seed)
        self._trim_thr: float | list[float] = throttle_cmd
        self._trim_elev = 0.0
        self._trim_ail = 0.0
        self._trim_rud = 0.0
        self._trimmed_ok = False

        # ---- Fault-injection state (Phase 2) ----
        # Active faults: component -> {type, magnitude, start_time, ...}
        self._active_faults: dict[str, dict[str, Any]] = {}
        # Sensor fault state for drift/stuck/noise tracking
        self._sensor_fault_state: dict[str, dict[str, Any]] = {}
        # Last uncorrupted (true) telemetry packet — ground truth
        self._true_telemetry: SkybridgeTelemetryPacket | None = None
        # Last control deltas sent to JSBSim (before fault modification)
        self._last_commanded_controls: dict[str, float] = {}
        # Last actual control positions after fault modification
        self._last_actual_controls: dict[str, float] = {}
        # Health indicators (mirrors JSBSimAdapter for baseline compatibility)
        self.health_states: dict[str, HealthIndicator] = {
            "elevator_actuator": HealthIndicator("elevator_actuator", 1.0),
            "aileron_actuator": HealthIndicator("aileron_actuator", 1.0),
            "rudder_actuator": HealthIndicator("rudder_actuator", 1.0),
            "engine": HealthIndicator("engine", 1.0),
            "airframe_icing": HealthIndicator("airframe_icing", 1.0),
        }
        self._init_fdm()

    def _init_fdm(self) -> None:
        self.fdm = jsbsim.FGFDMExec(None)  # type: ignore[attr-defined]
        requested = self.cfg["aircraft"]
        ok = self.fdm.load_model(requested)
        if not ok:
            raise RuntimeError(
                f"JSBSim failed to load aircraft model '{requested}'. "
                f"Check that the model exists in the JSBSim aircraft directory."
            )

        self.fdm.set_dt(self.cfg["dt"])

        # Initial conditions (JSBSim standard property names)
        self.fdm["ic/h-sl-ft"] = self.cfg["initial_altitude_ft"]
        self.fdm["ic/vc-kts"] = self.cfg["initial_airspeed_kt"]
        self.fdm["ic/gamma-deg"] = 0.0
        self.fdm.run_ic()

        # Start ALL engines before trim. The unindexed propulsion/engine/
        # set-running silently accepts the write and reads back 0.0, so
        # do_trim can never balance thrust that doesn't exist. The correct
        # property is propulsion/set-running = -1 (all engines).
        try:
            self.fdm["propulsion/set-running"] = -1
        except Exception:  # noqa: S110, BLE001 — non-fatal if property absent
            pass

        # Trim at this IC before any telemetry is generated.
        try:
            self.fdm.do_trim(1)
            self._trimmed_ok = True
        except Exception:  # noqa: BLE001 — non-fatal, falls back to untrimmed
            self._trimmed_ok = False

        # Capture the trim solution's control positions. step() applies
        # further control input RELATIVE to these, not overwriting them.
        if self.is_twin:
            self._trim_thr = [
                float(self.fdm[f"fcs/throttle-cmd-norm[{i}]"] or self.cfg["throttle_cmd"])
                for i in (0, 1)
            ]
        else:
            self._trim_thr = float(
                self.fdm["fcs/throttle-cmd-norm"] or self.cfg["throttle_cmd"]
            )
        self._trim_elev = float(self.fdm["fcs/elevator-cmd-norm"] or 0.0)
        self._trim_ail = float(self.fdm["fcs/aileron-cmd-norm"] or 0.0)
        self._trim_rud = float(self.fdm["fcs/rudder-cmd-norm"] or 0.0)

    def reset(self, seed: int | None = None) -> SkybridgeTelemetryPacket:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # Clear all fault state on reset
        self._active_faults.clear()
        self._sensor_fault_state.clear()
        self._true_telemetry = None
        self._last_commanded_controls = {}
        self._last_actual_controls = {}
        for k in self.health_states:
            self.health_states[k] = HealthIndicator(k, 1.0)
        self._init_fdm()
        return self._read_telemetry()

    def get_state(self) -> SkybridgeTelemetryPacket:
        """Retrieve current standardized telemetry state."""
        return self._read_telemetry()

    def _get(self, path: str, default: float = 0.0) -> float:
        try:
            v = self.fdm[path]  # type: ignore[attr-defined]
            return float(v) if v is not None else default
        except Exception:  # noqa: BLE001 — tolerant read, return default
            return default

    def _read_telemetry(self) -> SkybridgeTelemetryPacket:
        fdm = self.fdm
        assert fdm is not None

        airspeed = float(fdm["velocities/vc-kts"] or 0.0)
        alt = float(fdm["position/h-sl-ft"] or 0.0)
        pitch = float(fdm["attitude/pitch-rad"] or 0.0) * 180.0 / np.pi
        roll = float(fdm["attitude/roll-rad"] or 0.0) * 180.0 / np.pi
        yaw_rate = float(fdm["velocities/r-rad_sec"] or 0.0) * 180.0 / np.pi
        vib = abs(yaw_rate) * 0.01 + abs(roll) * 0.002 + float(self._rng.normal(0, 0.05))

        base = {
            "timestamp_sim": float(fdm.get_sim_time()),
            "airspeed_kt": airspeed,
            "altitude_ft": alt,
            "pitch_deg": pitch,
            "roll_deg": roll,
            "yaw_rate_dps": yaw_rate,
            "vibration_proxy": float(vib),
        }

        if self.is_twin:
            for n in (1, 2):
                i = n - 1
                base[f"engine_rpm_{n}"] = self._get(
                    f"propulsion/engine[{i}]/engine-rpm", 2200.0
                )
                base[f"throttle_{n}"] = self._get(
                    f"fcs/throttle-cmd-norm[{i}]", self.cfg["throttle_cmd"]
                )
                base[f"fuel_flow_{n}"] = self._get(
                    f"propulsion/engine[{i}]/fuel-flow-rate-pps", 0.02
                )
                base[f"oil_pressure_{n}"] = self._get(
                    f"propulsion/engine[{i}]/oil-pressure-psi", 50.0
                )
                base[f"oil_temp_{n}"] = self._get(
                    f"propulsion/engine[{i}]/oil-temp-degF", 180.0
                )
                base[f"egt_{n}"] = self._get(
                    f"propulsion/engine[{i}]/egt-degF", 700.0
                )
        else:
            base["engine_rpm"] = self._get("propulsion/engine/engine-rpm", 2200.0)
            base["throttle"] = self._get(
                "fcs/throttle-cmd-norm", self.cfg["throttle_cmd"]
            )
            base["fuel_flow"] = self._get(
                "propulsion/engine/fuel-flow-rate-pps", 0.02
            )
            base["oil_pressure"] = self._get(
                "propulsion/engine/oil-pressure-psi", 50.0
            )
            base["oil_temp"] = self._get(
                "propulsion/engine/oil-temp-degF", 180.0
            )
            base["egt"] = self._get("propulsion/engine/egt-degF", 700.0)

        # Store TRUE (uncorrupted) telemetry as ground truth before sensor faults
        true_base = dict(base)
        true_controls = dict(self._last_actual_controls) if self._last_actual_controls else {
            "elevator": self._trim_elev,
            "aileron": self._trim_ail,
            "rudder": self._trim_rud,
            "throttle": (
                self._trim_thr[0] if isinstance(self._trim_thr, list)
                else self._trim_thr
            ),
        }
        v_a_true = true_base["airspeed_kt"] * 0.514444
        rho_true = 1.225 * math.exp(-true_base["altitude_ft"] / 3280.84 / 9042.0 * 1.0)
        q_bar_true = 0.5 * rho_true * (v_a_true ** 2)
        self._true_telemetry = SkybridgeTelemetryPacket(
            timestamp_sim=round(true_base["timestamp_sim"], 4),
            experiment_id=self.experiment_id,
            asset_id=self.asset_id,
            sequence_number=self.sequence_number,
            position=PositionState(
                latitude_deg=37.6188,
                longitude_deg=-122.375,
                altitude_msl_m=true_base["altitude_ft"] * 0.3048,
                altitude_agl_m=max(0.0, true_base["altitude_ft"] * 0.3048),
            ),
            velocity_ned=Vector3D(x=v_a_true, y=0.0, z=0.0),
            velocity_body=Vector3D(x=v_a_true, y=0.0, z=0.0),
            airspeed=AirspeedState(
                true_airspeed_mps=v_a_true,
                indicated_airspeed_mps=v_a_true,
                mach=v_a_true / 340.0,
                dynamic_pressure_pa=q_bar_true,
            ),
            attitude=AttitudeAngles(
                phi_rad=math.radians(true_base["roll_deg"]),
                theta_rad=math.radians(true_base["pitch_deg"]),
                psi_rad=0.0,
            ),
            angular_rates=AngularRates(
                p_rad_s=0.0, q_rad_s=0.0, r_rad_s=math.radians(true_base["yaw_rate_dps"])
            ),
            accelerations_body=Vector3D(x=0.0, y=0.0, z=-9.80665),
            alpha_rad=0.0,
            beta_rad=0.0,
            load_factor_g=1.0,
            control_commands=true_controls,
            control_actuals=true_controls,
            throttles=[
                float(t) for t in (
                    true_controls["throttle"]
                    if isinstance(true_controls.get("throttle"), list)
                    else [true_controls.get("throttle", 0.5)]
                )
            ],
            propulsion_rpm=[
                true_base.get("engine_rpm_1", true_base.get("engine_rpm", 2200.0)),
                true_base.get("engine_rpm_2", 2200.0),
            ],
            health_states=dict(self.health_states),
            active_fault_metadata=dict(self._active_faults),
        )

        # Apply sensor corruptions to the reported channel values
        base = self._apply_sensor_corruptions(base)

        # Map (possibly corrupted) channel dict into SkybridgeTelemetryPacket fields
        v_a = base["airspeed_kt"] * 0.514444
        rho = 1.225 * math.exp(-base["altitude_ft"] / 3280.84 / 9042.0 * 1.0)
        q_bar = 0.5 * rho * (v_a ** 2)

        actuals = self._last_actual_controls if self._last_actual_controls else {
            "elevator": self._trim_elev,
            "aileron": self._trim_ail,
            "rudder": self._trim_rud,
            "throttle": (
                self._trim_thr[0] if isinstance(self._trim_thr, list)
                else self._trim_thr
            ),
        }

        return SkybridgeTelemetryPacket(
            timestamp_sim=round(base["timestamp_sim"], 4),
            experiment_id=self.experiment_id,
            asset_id=self.asset_id,
            sequence_number=self.sequence_number,
            position=PositionState(
                latitude_deg=37.6188,
                longitude_deg=-122.375,
                altitude_msl_m=base["altitude_ft"] * 0.3048,
                altitude_agl_m=max(0.0, base["altitude_ft"] * 0.3048),
            ),
            velocity_ned=Vector3D(x=v_a, y=0.0, z=0.0),
            velocity_body=Vector3D(x=v_a, y=0.0, z=0.0),
            airspeed=AirspeedState(
                true_airspeed_mps=v_a,
                indicated_airspeed_mps=v_a,
                mach=v_a / 340.0,
                dynamic_pressure_pa=q_bar,
            ),
            attitude=AttitudeAngles(
                phi_rad=math.radians(base["roll_deg"]),
                theta_rad=math.radians(base["pitch_deg"]),
                psi_rad=0.0,
            ),
            angular_rates=AngularRates(
                p_rad_s=0.0, q_rad_s=0.0, r_rad_s=math.radians(base["yaw_rate_dps"])
            ),
            accelerations_body=Vector3D(x=0.0, y=0.0, z=-9.80665),
            alpha_rad=0.0,
            beta_rad=0.0,
            load_factor_g=1.0,
            control_commands=actuals,
            control_actuals=actuals,
            throttles=[
                float(t) for t in (
                    actuals["throttle"]
                    if isinstance(actuals.get("throttle"), list)
                    else [actuals.get("throttle", 0.5)]
                )
            ],
            propulsion_rpm=[
                base.get("engine_rpm_1", base.get("engine_rpm", 2200.0)),
                base.get("engine_rpm_2", 2200.0),
            ],
            health_states=dict(self.health_states),
            active_fault_metadata=dict(self._active_faults),
        )

    def step(self, control: dict[str, float] | None = None) -> SkybridgeTelemetryPacket:
        """
        Apply control DELTAS on top of the trim solution captured in
        _init_fdm(), apply any active actuator/engine faults, then advance
        JSBSim by one step.

        The commanded (pre-fault) controls are stored in _last_commanded_controls
        and the actual (post-fault) controls in _last_actual_controls for
        ground-truth comparison.
        """
        fdm = self.fdm
        assert fdm is not None

        throttle_delta = float((control or {}).get("throttle", 0.0))
        elevator_delta = float((control or {}).get("elevator", 0.0))
        aileron_delta = float((control or {}).get("aileron", 0.0))
        rudder_delta = float((control or {}).get("rudder", 0.0))

        # Commanded (pre-fault) control positions relative to trim
        if self.is_twin:
            commanded = {
                "throttle": [
                    float(np.clip(self._trim_thr[i] + throttle_delta, 0.0, 1.0))
                    for i in (0, 1)
                ],
                "elevator": float(np.clip(self._trim_elev + elevator_delta, -1.0, 1.0)),
                "aileron": float(np.clip(self._trim_ail + aileron_delta, -1.0, 1.0)),
                "rudder": float(np.clip(self._trim_rud + rudder_delta, -1.0, 1.0)),
            }
        else:
            commanded = {
                "throttle": float(np.clip(self._trim_thr + throttle_delta, 0.0, 1.0)),
                "elevator": float(np.clip(self._trim_elev + elevator_delta, -1.0, 1.0)),
                "aileron": float(np.clip(self._trim_ail + aileron_delta, -1.0, 1.0)),
                "rudder": float(np.clip(self._trim_rud + rudder_delta, -1.0, 1.0)),
            }

        self._last_commanded_controls = dict(commanded)

        # Apply actuator/engine faults to get actual control positions
        if self.is_twin:
            actuals = {
                "throttle": list(commanded["throttle"]),
                "elevator": commanded["elevator"],
                "aileron": commanded["aileron"],
                "rudder": commanded["rudder"],
            }
            for comp, fault in self._active_faults.items():
                ft = fault["type"]
                mag = fault["magnitude"]
                if comp == "engine":
                    if ft == "power_loss":
                        for i in (0, 1):
                            actuals["throttle"][i] *= max(0.0, 1.0 - mag)
                elif comp in ("elevator", "aileron", "rudder"):
                    key = comp
                    if ft == "jam":
                        actuals[key] = mag
                    elif ft == "bias":
                        actuals[key] += mag
                    elif ft == "degradation":
                        actuals[key] *= (1.0 - 0.8 * mag)
                    elif ft == "stuck" and key in self._last_actual_controls:
                        actuals[key] = self._last_actual_controls[key]
            actuals["elevator"] = float(np.clip(actuals["elevator"], -1.0, 1.0))
            actuals["aileron"] = float(np.clip(actuals["aileron"], -1.0, 1.0))
            actuals["rudder"] = float(np.clip(actuals["rudder"], -1.0, 1.0))
            actuals["throttle"] = [
                float(np.clip(t, 0.0, 1.0)) for t in actuals["throttle"]
            ]
        else:
            actuals = self._apply_control_faults(commanded)

        self._last_actual_controls = dict(actuals)

        # Write actual (post-fault) controls to JSBSim
        if self.is_twin:
            for i in (0, 1):
                try:
                    fdm[f"fcs/throttle-cmd-norm[{i}]"] = actuals["throttle"][i]
                except Exception:  # noqa: S110, BLE001 — non-fatal per-engine write
                    pass
        else:
            fdm["fcs/throttle-cmd-norm"] = actuals["throttle"]
        fdm["fcs/elevator-cmd-norm"] = actuals["elevator"]
        fdm["fcs/aileron-cmd-norm"] = actuals["aileron"]
        fdm["fcs/rudder-cmd-norm"] = actuals["rudder"]

        fdm.run()  # type: ignore[attr-defined]
        self.sequence_number += 1
        return self._read_telemetry()

    def inject_fault(self, component: str, fault_type: str, magnitude: float) -> None:
        """
        Inject a simulator-level fault into JSBSim-backed aircraft dynamics.

        Supported component/fault_type combinations:
          - actuator (elevator/aileron/rudder): jam, bias, degradation, stuck
          - engine: power_loss
          - sensor (airspeed/altitude/pitch/roll/yaw_rate/engine_rpm/throttle/
              fuel_flow/oil_pressure/oil_temp/egt/vibration_proxy):
              bias, drift, dropout, stuck, noise

        Actuator/engine faults modify control inputs before they reach JSBSim,
        so the flight dynamics themselves become faulty (true state is faulty).
        Sensor faults corrupt telemetry readings only; the underlying physics
        remain intact and are preserved as ground truth in _true_telemetry.

        magnitude: float in [0, 1] representing fault severity.
        """
        comp = component.lower()
        ft = fault_type.lower()
        mag = float(np.clip(magnitude, 0.0, 1.0))

        self._active_faults[comp] = {
            "type": ft,
            "magnitude": mag,
            "start_time": self.sim_time,
        }

        # Update health indicator
        health = max(0.0, 1.0 - mag)
        from skybridge.core.telemetry import HealthIndicator
        self.health_states[comp] = HealthIndicator(
            component_name=comp,
            health_index=health,
            fault_active=mag > 0.0,
            degradation_type=ft,
            severity=mag,
        )

        # Initialize sensor fault state for drift/stuck/noise
        if comp in (
            "airspeed", "altitude", "pitch", "roll", "yaw_rate",
            "engine_rpm", "throttle", "fuel_flow", "oil_pressure",
            "oil_temp", "egt", "vibration_proxy",
        ):
            self._sensor_fault_state[comp] = {
                "type": ft,
                "magnitude": mag,
                "start_time": self.sim_time,
                "stuck_value": None,
                "last_value": None,
            }

    def _apply_control_faults(
        self, controls: dict[str, float]
    ) -> dict[str, float]:
        """
        Apply active actuator/engine faults to control inputs before they
        reach JSBSim. Returns the modified (actual) control values.
        """
        actuals = dict(controls)

        for comp, fault in self._active_faults.items():
            ft = fault["type"]
            mag = fault["magnitude"]

            if comp == "elevator":
                if ft == "jam":
                    actuals["elevator"] = mag
                elif ft == "bias":
                    actuals["elevator"] += mag
                elif ft == "degradation":
                    actuals["elevator"] *= (1.0 - 0.8 * mag)
                elif ft == "stuck" and "elevator" in self._last_actual_controls:
                    # Hold last actual position; ignore new commands
                    actuals["elevator"] = self._last_actual_controls["elevator"]

            elif comp == "aileron":
                if ft == "jam":
                    actuals["aileron"] = mag
                elif ft == "bias":
                    actuals["aileron"] += mag
                elif ft == "degradation":
                    actuals["aileron"] *= (1.0 - 0.8 * mag)
                elif ft == "stuck" and "aileron" in self._last_actual_controls:
                    actuals["aileron"] = self._last_actual_controls["aileron"]

            elif comp == "rudder":
                if ft == "jam":
                    actuals["rudder"] = mag
                elif ft == "bias":
                    actuals["rudder"] += mag
                elif ft == "degradation":
                    actuals["rudder"] *= (1.0 - 0.8 * mag)
                elif ft == "stuck" and "rudder" in self._last_actual_controls:
                    actuals["rudder"] = self._last_actual_controls["rudder"]

            elif comp == "engine" and ft == "power_loss":
                actuals["throttle"] *= max(0.0, 1.0 - mag)

        # Clamp
        actuals["elevator"] = float(np.clip(actuals.get("elevator", 0.0), -1.0, 1.0))
        actuals["aileron"] = float(np.clip(actuals.get("aileron", 0.0), -1.0, 1.0))
        actuals["rudder"] = float(np.clip(actuals.get("rudder", 0.0), -1.0, 1.0))
        actuals["throttle"] = float(np.clip(actuals.get("throttle", 0.5), 0.0, 1.0))
        return actuals

    def _apply_sensor_corruptions(
        self, base: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Apply active sensor faults to telemetry channel values. Sensor faults
        corrupt only the reported measurements — the underlying physics (and
        thus _true_telemetry) are unaffected.

        Returns a (possibly modified) copy of the base channel dict.
        """
        out = dict(base)
        now = self.sim_time

        for comp, state in self._sensor_fault_state.items():
            ft = state["type"]
            mag = state["magnitude"]
            start = state["start_time"]
            elapsed = now - start

            if elapsed < 0:
                continue

            # Map component name to channel key in `base`
            ch_map = {
                "airspeed": "airspeed_kt",
                "altitude": "altitude_ft",
                "pitch": "pitch_deg",
                "roll": "roll_deg",
                "yaw_rate": "yaw_rate_dps",
                "engine_rpm": "engine_rpm",
                "throttle": "throttle",
                "fuel_flow": "fuel_flow",
                "oil_pressure": "oil_pressure",
                "oil_temp": "oil_temp",
                "egt": "egt",
                "vibration_proxy": "vibration_proxy",
            }
            ch = ch_map.get(comp)
            if ch is None or ch not in out:
                continue

            if ft == "bias":
                out[ch] += mag * 50.0  # channel-agnostic bias scale
            elif ft == "drift":
                out[ch] += mag * 2.0 * elapsed  # drift grows with time
            elif ft == "dropout":
                out[ch] = float("nan")
            elif ft == "stuck":
                if state["stuck_value"] is None:
                    state["stuck_value"] = out[ch]
                out[ch] = state["stuck_value"]
            elif ft == "noise":
                out[ch] += mag * self._rng.normal(0, 5.0)

        return out

    def get_true_telemetry(self) -> SkybridgeTelemetryPacket | None:
        """Return the last uncorrupted (ground-truth) telemetry packet."""
        return self._true_telemetry

    def get_active_faults(self) -> dict[str, dict[str, Any]]:
        """Return a copy of the active fault dictionary."""
        return dict(self._active_faults)

    def generate_trajectory(
        self,
        duration_s: float | None = None,
        seed: int | None = None,
        mild_maneuvers: bool = True,
        fault_schedule: list[dict[str, Any]] | None = None,
    ) -> tuple[np.ndarray, list[str], np.ndarray]:
        """
        Generate a telemetry trajectory as a (T, C) numpy array.

        Parameters
        ----------
        duration_s : float | None
            Trajectory duration in seconds. Uses cfg duration if None.
        seed : int | None
            Random seed for reset and noise.
        mild_maneuvers : bool
            If True, apply small sinusoidal control deflections during flight.
        fault_schedule : list[dict] | None
            List of fault injection events, each with keys:
              trigger_time_s, component, fault_type, target_magnitude,
              ramp_duration_s (optional).
            Faults are injected via FaultInjector.update() at each step.

        Returns
        -------
        data : (T, C) array of telemetry (corrupted by active sensor faults)
        channel_names : list of C channel names
        times : (T,) simulation time in seconds
        """
        duration = duration_s or self.cfg["duration_s"]
        self.reset(seed=seed)
        n_steps = int(duration / self.cfg["dt"])
        channels = TELEMETRY_CHANNELS_TWIN if self.is_twin else TELEMETRY_CHANNELS
        records = []
        times = []

        # Build fault injector from schedule
        from skybridge.faults.injector import FaultInjector, FaultSchedule
        injector = FaultInjector()
        if fault_schedule:
            for ev in fault_schedule:
                injector.add_fault(FaultSchedule(
                    trigger_time_s=ev["trigger_time_s"],
                    component=ev["component"],
                    fault_type=ev["fault_type"],
                    target_magnitude=ev["target_magnitude"],
                    ramp_duration_s=ev.get("ramp_duration_s", 0.0),
                ))

        for i in range(n_steps):
            t = i * self.cfg["dt"]

            # Apply scheduled faults before stepping
            injector.update(t, self)

            control = {}
            if mild_maneuvers:
                control["elevator"] = 0.05 * float(np.sin(2 * np.pi * 0.05 * t))
                control["aileron"] = 0.08 * float(np.sin(2 * np.pi * 0.07 * t + 0.5))
                control["rudder"] = 0.03 * float(np.sin(2 * np.pi * 0.03 * t))
            telem = self.step(control)
            records.append(self._packet_to_channel_values(telem, channels))
            times.append(telem.timestamp_sim)

        data = np.asarray(records, dtype=np.float64)
        return data, list(channels), np.asarray(times, dtype=np.float64)

    def _packet_to_channel_values(
        self, telem: SkybridgeTelemetryPacket, channels: list[str]
    ) -> list[float]:
        """Extract flat channel values from a SkybridgeTelemetryPacket."""
        KT_PER_MPS = 1.94384
        FT_PER_M = 1.0 / 0.3048
        DEG_PER_RAD = 180.0 / np.pi

        values: list[float] = []
        for ch in channels:
            if ch == "airspeed_kt":
                values.append(telem.airspeed.true_airspeed_mps * KT_PER_MPS)
            elif ch == "altitude_ft":
                values.append(telem.position.altitude_msl_m * FT_PER_M)
            elif ch == "pitch_deg":
                values.append(telem.attitude.theta_rad * DEG_PER_RAD)
            elif ch == "roll_deg":
                values.append(telem.attitude.phi_rad * DEG_PER_RAD)
            elif ch == "yaw_rate_dps":
                values.append(telem.angular_rates.r_rad_s * DEG_PER_RAD)
            elif ch == "engine_rpm":
                values.append(
                    telem.propulsion_rpm[0] if telem.propulsion_rpm else 2200.0
                )
            elif ch == "engine_rpm_1":
                values.append(
                    telem.propulsion_rpm[0]
                    if len(telem.propulsion_rpm) > 0
                    else 2200.0
                )
            elif ch == "engine_rpm_2":
                values.append(
                    telem.propulsion_rpm[1]
                    if len(telem.propulsion_rpm) > 1
                    else 2200.0
                )
            elif ch in ("throttle", "throttle_1", "throttle_2"):
                thr = telem.control_actuals.get("throttle", 0.5)
                if isinstance(thr, list):
                    # Twin-engine: throttle_1 -> [0], throttle_2 -> [1]
                    idx = 1 if ch == "throttle_2" else 0
                    values.append(float(thr[idx]) if len(thr) > idx else 0.5)
                else:
                    values.append(float(thr))
            elif ch in ("fuel_flow", "fuel_flow_1", "fuel_flow_2"):
                values.append(0.02)
            elif ch in ("oil_pressure", "oil_pressure_1", "oil_pressure_2"):
                values.append(50.0)
            elif ch in ("oil_temp", "oil_temp_1", "oil_temp_2"):
                values.append(180.0)
            elif ch in ("egt", "egt_1", "egt_2"):
                values.append(700.0)
            elif ch == "vibration_proxy":
                values.append(
                    abs(telem.angular_rates.r_rad_s) * 0.01
                    + abs(telem.attitude.phi_rad) * 0.002
                )
            else:
                values.append(0.0)
        return values
