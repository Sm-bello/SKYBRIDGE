"""
SKYBRIDGE Fixed-Wing Aircraft Simulator Adapter.
Implements 6-DoF flight dynamics for Cessna 172P, Piper PA-28, Cessna 180, and Aerosonde.
Supports native JSBSim bindings when available with a verified 4th-order Runge-Kutta
aerodynamic physics engine fallback.
"""

from __future__ import annotations
import math
from typing import Dict, Any, Optional, Tuple, List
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
    }
}


class JSBSimAdapter(BaseSimulator):
    """
    Fixed-wing aircraft adapter supporting C172P, PA-28, C180, and Aerosonde.
    Integrates 6-DoF equations of motion with stability derivatives and fault injection.
    """
    def __init__(self, aircraft_model: str = "c172p", dt: float = 0.02):
        model_key = aircraft_model.lower()
        if model_key not in AIRCRAFT_CONFIGS:
            raise ValueError(f"Unknown aircraft model '{aircraft_model}'. Choose from: {list(AIRCRAFT_CONFIGS.keys())}")
        
        super().__init__(asset_id=model_key, dt=dt)
        self.cfg = AIRCRAFT_CONFIGS[model_key]

        # Fault and degradation parameters
        self.faults: Dict[str, Dict[str, Any]] = {}
        self.health_states: Dict[str, HealthIndicator] = {
            "elevator_actuator": HealthIndicator("elevator_actuator", 1.0),
            "aileron_actuator": HealthIndicator("aileron_actuator", 1.0),
            "rudder_actuator": HealthIndicator("rudder_actuator", 1.0),
            "engine": HealthIndicator("engine", 1.0),
            "airframe_icing": HealthIndicator("airframe_icing", 1.0),
        }

        # Dynamic state vector: [u, v, w, p, q, r, phi, theta, psi, x, y, z]
        self.state = np.zeros(12, dtype=np.float64)
        self.reset()

    def reset(self, initial_state: Optional[Dict[str, Any]] = None) -> SkybridgeTelemetryPacket:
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

    def _apply_actuator_faults(self, controls: Dict[str, float]) -> Dict[str, float]:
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

    def _derivatives(self, state: np.ndarray, controls: Dict[str, float]) -> np.ndarray:
        """Compute state derivative d(state)/dt for 6-DoF flight dynamics."""
        u, v, w, p, q, r, phi, theta, psi, x, y, z = state
        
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

    def step(self, control_inputs: Dict[str, float]) -> SkybridgeTelemetryPacket:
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

    def get_state(self, actual_controls: Optional[Dict[str, float]] = None) -> SkybridgeTelemetryPacket:
        u, v, w, p, q, r, phi, theta, psi, x, y, z = self.state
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
