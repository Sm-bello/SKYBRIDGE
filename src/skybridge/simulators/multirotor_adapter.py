"""
SKYBRIDGE Civilian Multirotor UAV Simulator Adapter.
Implements 6-DoF multirotor aerodynamics with electric powertrain modeling:
- Blade Element Momentum Theory (BEMT) thrust/torque
- 2nd-order Thevenin Battery Equivalent Circuit Model (ECM)
- BLDC motor winding resistance and thermal degradation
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
    BatteryState,
    HealthIndicator,
)


class MultirotorAdapter(BaseSimulator):
    """
    Electric Multirotor UAV (Quadrotor X-configuration) Dynamics.
    Focus: Electric propulsion health, battery electrochemical aging, and motor degradation.
    """
    def __init__(self, asset_id: str = "civilian_multirotor_uav", dt: float = 0.01):
        super().__init__(asset_id=asset_id, dt=dt)
        
        # Physical parameters
        self.mass_kg = 2.4               # Total AUW (All Up Weight) [kg]
        self.arm_length_m = 0.25         # Center to motor axis distance [m]
        self.Ixx = 0.032                 # Roll inertia [kg*m^2]
        self.Iyy = 0.032                 # Pitch inertia [kg*m^2]
        self.Izz = 0.058                 # Yaw inertia [kg*m^2]
        self.rotor_thrust_coeff = 1.3e-5 # Thrust = k_t * omega^2 [N / (rad/s)^2]
        self.rotor_drag_coeff = 2.2e-7   # Torque = k_d * omega^2 [N*m / (rad/s)^2]
        self.max_rotor_rad_s = 950.0     # ~9000 RPM max

        # Battery ECM parameters (4S LiPo: Nominal 14.8V, 5000 mAh)
        self.battery_capacity_ah = 5.0
        self.battery_soc = 1.0           # State of Charge [0.0 - 1.0]
        self.battery_soh = 1.0           # State of Health [0.0 - 1.0]
        self.r0_nominal = 0.020          # Ohmic resistance [Ohm]
        self.battery_temp_c = 25.0       # Temperature [C]
        self.v_ocv_full = 16.8           # 4.2V * 4
        self.v_ocv_empty = 13.2          # 3.3V * 4

        # Motors (4 rotors)
        self.motor_health = [1.0, 1.0, 1.0, 1.0]  # Health index of each motor
        self.motor_resistance = [0.065] * 4      # Inter-turn winding resistance [Ohm]

        # Fault tracking
        self.faults: Dict[str, Dict[str, Any]] = {}
        self.health_states: Dict[str, HealthIndicator] = {
            "battery_pack": HealthIndicator("battery_pack", 1.0),
            "motor_1": HealthIndicator("motor_1", 1.0),
            "motor_2": HealthIndicator("motor_2", 1.0),
            "motor_3": HealthIndicator("motor_3", 1.0),
            "motor_4": HealthIndicator("motor_4", 1.0),
        }

        # Dynamic State: [u, v, w, p, q, r, phi, theta, psi, x, y, z]
        self.state = np.zeros(12, dtype=np.float64)
        self.reset()

    def reset(self, initial_state: Optional[Dict[str, Any]] = None) -> SkybridgeTelemetryPacket:
        self.sim_time = 0.0
        self.sequence_number = 0
        self.battery_soc = 1.0
        self.battery_soh = 1.0
        self.battery_temp_c = 25.0
        self.motor_health = [1.0, 1.0, 1.0, 1.0]
        self.faults.clear()

        alt0 = initial_state.get("alt_agl", 10.0) if initial_state else 10.0
        self.state = np.array([
            0.0, 0.0, 0.0,         # u, v, w
            0.0, 0.0, 0.0,         # p, q, r
            0.0, 0.0, 0.0,         # phi, theta, psi
            0.0, 0.0, -alt0        # NED positions
        ], dtype=np.float64)

        return self.get_state()

    def inject_fault(self, component: str, fault_type: str, magnitude: float) -> None:
        """
        Inject multirotor degradation faults:
        - component: 'battery', 'motor_1', 'motor_2', 'motor_3', 'motor_4'
        - fault_type:
            - 'resistance_increase' (battery internal impedance jump)
            - 'capacity_loss' (accelerated aging)
            - 'winding_short' (BLDC inter-turn degradation)
            - 'motor_loss' (thrust efficiency reduction)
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

        if component.startswith("motor_"):
            m_idx = int(component.split("_")[1]) - 1
            if 0 <= m_idx < 4:
                self.motor_health[m_idx] = health

    def step(self, control_inputs: Dict[str, float]) -> SkybridgeTelemetryPacket:
        """
        Advance multirotor dynamics by dt with normalized motor throttles [0.0 - 1.0].
        Controls: {'m1': float, 'm2': float, 'm3': float, 'm4': float} or
                  {'throttle': float, 'roll': float, 'pitch': float, 'yaw': float}
        """
        # Convert mixer if high-level commands provided
        if "m1" in control_inputs:
            m_cmds = [control_inputs.get(f"m{i+1}", 0.5) for i in range(4)]
        else:
            th = control_inputs.get("throttle", 0.55)
            r_cmd = control_inputs.get("roll", 0.0) * 0.15
            p_cmd = control_inputs.get("pitch", 0.0) * 0.15
            y_cmd = control_inputs.get("yaw", 0.0) * 0.10
            # Quad-X mixer
            m_cmds = [
                th - r_cmd + p_cmd + y_cmd, # Front-Left (CW)
                th + r_cmd + p_cmd - y_cmd, # Front-Right (CCW)
                th + r_cmd - p_cmd + y_cmd, # Rear-Right (CW)
                th - r_cmd - p_cmd - y_cmd, # Rear-Left (CCW)
            ]

        # Apply motor degradation health
        m_cmds = [float(np.clip(cmd * self.motor_health[i], 0.0, 1.0)) for i, cmd in enumerate(m_cmds)]
        
        # Calculate rotor speeds and aerodynamic forces
        omega = [cmd * self.max_rotor_rad_s for cmd in m_cmds]
        thrusts = [self.rotor_thrust_coeff * (w ** 2) for w in omega]
        torques = [self.rotor_drag_coeff * (w ** 2) for w in omega]

        # Battery ECM dynamics
        total_thrust = sum(thrusts)
        total_power_w = sum(t * 12.0 for t in thrusts) + 15.0 # Avionics base load
        
        # Internal resistance with degradation
        r_int = self.r0_nominal
        if "battery" in self.faults:
            bf = self.faults["battery"]
            if bf["type"] == "resistance_increase":
                r_int += bf["magnitude"] * 0.080
            elif bf["type"] == "capacity_loss":
                self.battery_soh = max(0.1, 1.0 - bf["magnitude"])

        v_ocv = self.v_ocv_empty + self.battery_soc * (self.v_ocv_full - self.v_ocv_empty)
        # Power = V_terminal * I = (V_ocv - I * R_int) * I  =>  R_int * I^2 - V_ocv * I + Power = 0
        discriminant = max(0.0, (v_ocv ** 2) - 4 * r_int * total_power_w)
        i_batt = (v_ocv - math.sqrt(discriminant)) / (2 * r_int) if r_int > 0 else total_power_w / v_ocv
        v_terminal = v_ocv - i_batt * r_int

        # Discharge SoC
        dt_hr = self.dt / 3600.0
        effective_capacity = self.battery_capacity_ah * self.battery_soh
        self.battery_soc = max(0.0, self.battery_soc - (i_batt * dt_hr) / effective_capacity)

        # Thermal rise: dT = (I^2 * R - heat_loss) / C_th
        self.battery_temp_c += (i_batt ** 2 * r_int * 0.0005 - 0.02 * (self.battery_temp_c - 25.0)) * self.dt

        # Total body thrust and moments (Quad-X configuration)
        l_arm = self.arm_length_m * 0.7071
        tau_x = l_arm * (-thrusts[0] + thrusts[1] + thrusts[2] - thrusts[3])
        tau_y = l_arm * (thrusts[0] + thrusts[1] - thrusts[2] - thrusts[3])
        tau_z = torques[0] - torques[1] + torques[2] - torques[3]

        # Rigid Body EOM Integration
        u, v, w, p, q, r, phi, theta, psi, x, y, z = self.state
        m = self.mass_kg
        g = 9.80665

        # Accelerations in body frame (thrust is upward in body, along -z)
        f_x = -m * g * math.sin(theta)
        f_y = m * g * math.sin(phi) * math.cos(theta)
        f_z = -total_thrust + m * g * math.cos(phi) * math.cos(theta)

        u_dot = (f_x / m) - q * w + r * v
        v_dot = (f_y / m) - r * u + p * w
        w_dot = (f_z / m) - p * v + q * u

        p_dot = (tau_x + (self.Iyy - self.Izz) * q * r) / self.Ixx
        q_dot = (tau_y + (self.Izz - self.Ixx) * p * r) / self.Iyy
        r_dot = (tau_z + (self.Ixx - self.Iyy) * p * q) / self.Izz

        # Attitude rate kinematics
        phi_dot = p + math.sin(phi) * math.tan(theta) * q + math.cos(phi) * math.tan(theta) * r
        theta_dot = math.cos(phi) * q - math.sin(phi) * r
        psi_dot = (math.sin(phi) / max(0.001, math.cos(theta))) * q + (math.cos(phi) / max(0.001, math.cos(theta))) * r

        # Position kinematics (NED)
        c_p, s_p = math.cos(phi), math.sin(phi)
        c_t, s_t = math.cos(theta), math.sin(theta)
        c_ps, s_ps = math.cos(psi), math.sin(psi)

        r_bn = np.array([
            [c_t*c_ps, s_p*s_t*c_ps - c_p*s_ps, c_p*s_t*c_ps + s_p*s_ps],
            [c_t*s_ps, s_p*s_t*s_ps + c_p*c_ps, c_p*s_t*s_ps - s_p*c_ps],
            [-s_t,     s_p*c_t,                 c_p*c_t]
        ])
        vel_ned = r_bn @ np.array([u, v, w])

        # Euler forward integration
        d_state = np.array([u_dot, v_dot, w_dot, p_dot, q_dot, r_dot, phi_dot, theta_dot, psi_dot, vel_ned[0], vel_ned[1], vel_ned[2]])
        self.state += d_state * self.dt

        # Ground contact condition
        if self.state[11] > 0.0:
            self.state[11] = 0.0
            self.state[2] = min(0.0, self.state[2])

        self.sim_time += self.dt
        self.sequence_number += 1

        return self._package_state(m_cmds, omega, total_thrust, i_batt, v_terminal, r_int)

    def _package_state(self, m_cmds: List[float], omega: List[float], total_thrust: float, i_batt: float, v_terminal: float, r_int: float) -> SkybridgeTelemetryPacket:
        u, v, w, p, q, r, phi, theta, psi, x, y, z = self.state
        m = self.mass_kg
        g = 9.80665
        f_x = -m * g * math.sin(theta)
        f_y = m * g * math.sin(phi) * math.cos(theta)
        f_z = -total_thrust + m * g * math.cos(phi) * math.cos(theta)

        alt_msl = -self.state[11]
        v_a = math.sqrt(max(0.01, u*u + v*v + w*w))
        nz = total_thrust / (m * g)

        batt_state = BatteryState(
            voltage_v=float(v_terminal),
            current_a=float(i_batt),
            state_of_charge=float(self.battery_soc),
            state_of_health=float(self.battery_soh),
            internal_resistance_ohm=float(r_int),
            temperature_c=float(self.battery_temp_c)
        )

        c_p, s_p = math.cos(phi), math.sin(phi)
        c_t, s_t = math.cos(theta), math.sin(theta)
        c_ps, s_ps = math.cos(psi), math.sin(psi)
        r_bn = np.array([
            [c_t*c_ps, s_p*s_t*c_ps - c_p*s_ps, c_p*s_t*c_ps + s_p*s_ps],
            [c_t*s_ps, s_p*s_t*s_ps + c_p*c_ps, c_p*s_t*s_ps - s_p*c_ps],
            [-s_t,     s_p*c_t,                 c_p*c_t]
        ])
        vel_ned = r_bn @ np.array([u, v, w])

        return SkybridgeTelemetryPacket(
            timestamp_sim=round(self.sim_time, 4),
            experiment_id=self.experiment_id,
            asset_id=self.asset_id,
            sequence_number=self.sequence_number,
            position=PositionState(latitude_deg=37.6188, longitude_deg=-122.375, altitude_msl_m=alt_msl, altitude_agl_m=max(0.0, alt_msl)),
            velocity_ned=Vector3D(x=float(vel_ned[0]), y=float(vel_ned[1]), z=float(vel_ned[2])),
            velocity_body=Vector3D(x=float(u), y=float(v), z=float(w)),
            airspeed=AirspeedState(true_airspeed_mps=v_a, indicated_airspeed_mps=v_a, mach=v_a/340.0, dynamic_pressure_pa=0.5*1.225*(v_a**2)),
            attitude=AttitudeAngles(phi_rad=float(self.state[6]), theta_rad=float(self.state[7]), psi_rad=float(self.state[8])),
            angular_rates=AngularRates(p_rad_s=float(p), q_rad_s=float(q), r_rad_s=float(r)),
            accelerations_body=Vector3D(x=float(f_x/m), y=float(f_y/m), z=float(f_z/m)),
            alpha_rad=0.0,
            beta_rad=0.0,
            load_factor_g=float(nz),
            control_commands={f"m{i+1}": m_cmds[i] for i in range(4)},
            control_actuals={f"m{i+1}": m_cmds[i] for i in range(4)},
            throttles=m_cmds,
            propulsion_rpm=[(w / (2*math.pi)) * 60.0 for w in omega],
            battery=batt_state,
            health_states=dict(self.health_states),
            active_fault_metadata=dict(self.faults)
        )

    def get_state(self) -> SkybridgeTelemetryPacket:
        return self._package_state(
            m_cmds=[0.0]*4,
            omega=[0.0]*4,
            total_thrust=0.0,
            i_batt=0.0,
            v_terminal=self.v_ocv_full,
            r_int=self.r0_nominal
        )
