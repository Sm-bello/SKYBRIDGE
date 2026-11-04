"""
SKYBRIDGE Sensor Uncertainty and Avionics Noise Engine.
Corrupts ideal simulation states with aerospace sensor imperfections:
- Gaussian white noise
- Low-frequency random walk bias drift (e.g. MEMS gyros)
- Quantization / ADC bit resolution
- Transport delay / latency ring buffer
- Stochastic packet dropout
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import collections
import numpy as np

from skybridge.core.telemetry import (
    SkybridgeTelemetryPacket,
    PositionState,
    Vector3D,
    AttitudeAngles,
    AngularRates,
    AirspeedState,
)


@dataclass
class SensorNoiseConfig:
    """Noise parameters for specific sensor channels."""
    gyro_noise_std_rad_s: float = 0.005      # ~0.3 deg/s
    gyro_bias_drift_std_rad_s: float = 0.0001
    accel_noise_std_mps2: float = 0.05       # ~5 mg
    accel_bias_drift_std: float = 0.001
    airspeed_noise_std_mps: float = 0.4
    altimeter_noise_std_m: float = 1.2
    latency_steps: int = 2                   # Steps of transport delay
    packet_loss_rate: float = 0.01           # 1% packet loss
    quantization_airspeed_mps: float = 0.1   # 0.1 m/s ADC resolution
    quantization_altitude_m: float = 0.3048  # 1 foot resolution


class SensorUncertaintyEngine:
    """
    Simulates avionics sensor chain imperfections between physical truth and algorithms.
    """
    def __init__(self, config: Optional[SensorNoiseConfig] = None, seed: Optional[int] = 42):
        self.cfg = config or SensorNoiseConfig()
        self.rng = np.random.default_rng(seed)

        # Internal state registers for bias drift
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.accel_bias = np.zeros(3, dtype=np.float64)

        # Ring buffer for transport delay / latency
        self._delay_buffer: collections.deque[SkybridgeTelemetryPacket] = collections.deque(
            maxlen=max(1, self.cfg.latency_steps + 1)
        )
        self._last_emitted_packet: Optional[SkybridgeTelemetryPacket] = None

    def reset(self) -> None:
        self.gyro_bias = np.zeros(3, dtype=np.float64)
        self.accel_bias = np.zeros(3, dtype=np.float64)
        self._delay_buffer.clear()
        self._last_emitted_packet = None

    def corrupt(self, true_packet: SkybridgeTelemetryPacket) -> SkybridgeTelemetryPacket:
        """
        Takes a ground-truth telemetry packet and applies sensor uncertainty.
        """
        # Evolve random walk biases
        self.gyro_bias += self.rng.normal(0.0, self.cfg.gyro_bias_drift_std_rad_s, size=3)
        self.accel_bias += self.rng.normal(0.0, self.cfg.accel_bias_drift_std, size=3)

        # 1. Corrupt Angular Rates (Gyros)
        p_raw = true_packet.angular_rates.p_rad_s + self.gyro_bias[0] + self.rng.normal(0.0, self.cfg.gyro_noise_std_rad_s)
        q_raw = true_packet.angular_rates.q_rad_s + self.gyro_bias[1] + self.rng.normal(0.0, self.cfg.gyro_noise_std_rad_s)
        r_raw = true_packet.angular_rates.r_rad_s + self.gyro_bias[2] + self.rng.normal(0.0, self.cfg.gyro_noise_std_rad_s)

        # 2. Corrupt Accelerations
        ax_raw = true_packet.accelerations_body.x + self.accel_bias[0] + self.rng.normal(0.0, self.cfg.accel_noise_std_mps2)
        ay_raw = true_packet.accelerations_body.y + self.accel_bias[1] + self.rng.normal(0.0, self.cfg.accel_noise_std_mps2)
        az_raw = true_packet.accelerations_body.z + self.accel_bias[2] + self.rng.normal(0.0, self.cfg.accel_noise_std_mps2)

        # 3. Corrupt Airspeed (Pitot-Static) + Quantize
        tas_noise = true_packet.airspeed.true_airspeed_mps + self.rng.normal(0.0, self.cfg.airspeed_noise_std_mps)
        if self.cfg.quantization_airspeed_mps > 0.0:
            tas_noise = round(tas_noise / self.cfg.quantization_airspeed_mps) * self.cfg.quantization_airspeed_mps
        tas_corrupted = max(0.0, float(tas_noise))

        # 4. Corrupt Altitude (Barometric Altimeter) + Quantize
        alt_noise = true_packet.position.altitude_msl_m + self.rng.normal(0.0, self.cfg.altimeter_noise_std_m)
        if self.cfg.quantization_altitude_m > 0.0:
            alt_noise = round(alt_noise / self.cfg.quantization_altitude_m) * self.cfg.quantization_altitude_m
        alt_corrupted = float(alt_noise)

        corrupted_packet = SkybridgeTelemetryPacket(
            timestamp_sim=true_packet.timestamp_sim,
            timestamp_utc=true_packet.timestamp_utc,
            experiment_id=true_packet.experiment_id,
            asset_id=true_packet.asset_id,
            sequence_number=true_packet.sequence_number,
            position=PositionState(
                latitude_deg=true_packet.position.latitude_deg,
                longitude_deg=true_packet.position.longitude_deg,
                altitude_msl_m=alt_corrupted,
                altitude_agl_m=max(0.0, alt_corrupted)
            ),
            velocity_ned=true_packet.velocity_ned,
            velocity_body=true_packet.velocity_body,
            airspeed=AirspeedState(
                true_airspeed_mps=tas_corrupted,
                indicated_airspeed_mps=tas_corrupted,
                mach=tas_corrupted / 340.0,
                dynamic_pressure_pa=0.5 * 1.225 * (tas_corrupted ** 2)
            ),
            attitude=true_packet.attitude,
            angular_rates=AngularRates(p_rad_s=float(p_raw), q_rad_s=float(q_raw), r_rad_s=float(r_raw)),
            accelerations_body=Vector3D(x=float(ax_raw), y=float(ay_raw), z=float(az_raw)),
            alpha_rad=true_packet.alpha_rad,
            beta_rad=true_packet.beta_rad,
            load_factor_g=true_packet.load_factor_g,
            control_commands=true_packet.control_commands,
            control_actuals=true_packet.control_actuals,
            throttles=true_packet.throttles,
            propulsion_rpm=true_packet.propulsion_rpm,
            battery=true_packet.battery,
            health_states=true_packet.health_states,
            active_fault_metadata=true_packet.active_fault_metadata,
            safety_envelope_margin=true_packet.safety_envelope_margin,
            envelope_violation=true_packet.envelope_violation,
            rta_intervention_active=true_packet.rta_intervention_active,
            control_mode=true_packet.control_mode
        )

        # 5. Apply Latency Buffer
        self._delay_buffer.append(corrupted_packet)
        if len(self._delay_buffer) <= self.cfg.latency_steps:
            delayed_packet = corrupted_packet
        else:
            delayed_packet = self._delay_buffer[0]

        # 6. Apply Packet Loss (stochastic drop)
        if self.rng.random() < self.cfg.packet_loss_rate and self._last_emitted_packet is not None:
            # Drop packet: re-emit previous stale measurement
            return self._last_emitted_packet

        self._last_emitted_packet = delayed_packet
        return delayed_packet
