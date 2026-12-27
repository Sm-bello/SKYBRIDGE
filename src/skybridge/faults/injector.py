"""
SKYBRIDGE Controlled Degradation and Fault Injection Engine.
Manages scheduled and condition-triggered component faults across airframe,
electric powertrain, control surfaces, and mechanical landing gear.
Also provides array-based fault injection on generated telemetry (PHI-SPIKE
verified fault library: sensor bias/drift/stuck/noise, actuator degradation,
engine performance loss, control surface lag, fuel flow anomaly, vibration anomaly).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from skybridge.simulators.base import BaseSimulator


class TelemetryFaultType(str, Enum):
    """Fault types from the PHI-SPIKE verified fault library."""

    HEALTHY = "healthy"
    SENSOR_BIAS = "sensor_bias"
    SENSOR_DRIFT = "sensor_drift"
    SENSOR_STUCK = "sensor_stuck"
    SENSOR_NOISE = "sensor_noise"
    ACTUATOR_DEGRADATION = "actuator_degradation"
    ENGINE_PERFORMANCE_LOSS = "engine_performance_loss"
    CONTROL_SURFACE_LAG = "control_surface_lag"
    FUEL_FLOW_ANOMALY = "fuel_flow_anomaly"
    VIBRATION_ANOMALY = "vibration_anomaly"


TELEMETRY_FAULT_CLASSES = [f.value for f in TelemetryFaultType]

# Single-engine channel schema matching PHI-SPIKE c172x / c182 / pa28.
TELEMETRY_CHANNEL_NAMES = [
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

# Base bias/noise scales keyed by physical channel type (engine suffix stripped).
_BASE_SCALE = {
    "airspeed_kt": 15.0,
    "altitude_ft": 200.0,
    "pitch_deg": 5.0,
    "roll_deg": 8.0,
    "yaw_rate_dps": 10.0,
    "engine_rpm": 300.0,
    "throttle": 0.3,
    "fuel_flow": 0.02,
    "oil_pressure": 25.0,
    "oil_temp": 20.0,
    "egt": 80.0,
    "vibration_proxy": 1.5,
}

_ENGINE_FAMILY_BASES = {"engine_rpm", "throttle", "fuel_flow", "oil_pressure", "oil_temp", "egt"}


@dataclass
class TelemetryFaultSpec:
    """Specification of an array-based fault injection event."""

    fault_type: TelemetryFaultType
    severity: float
    start_idx: int
    channel: str | None = None
    target_channel_idx: int | None = None
    onset_fraction: float = 0.0


@dataclass
class FaultSchedule:
    """Specification of an in-flight fault injection event."""

    trigger_time_s: float
    component: str                 # 'elevator', 'aileron', 'battery', 'motor_1', 'icing', 'gas_charge'
    fault_type: str                # 'jam', 'bias', 'sluggish', 'power_loss', 'resistance_increase', 'leak'
    target_magnitude: float        # Final fault severity
    ramp_duration_s: float = 0.0   # If > 0, linearly ramp fault magnitude over duration


class TelemetryFaultInjector:
    """
    Array-based fault injector for generated telemetry (PHI-SPIKE verified).

    Applies faults to a (T, C) telemetry array starting at a given fraction
    of the trajectory, with per-channel physical scales and engine-family
    channel resolution for single- and twin-engine schemas.
    """

    def __init__(
        self,
        seed: int = 42,
        channel_names: list[str] | None = None,
    ):
        self.rng = np.random.default_rng(seed)
        self.channel_names = list(channel_names) if channel_names is not None else list(TELEMETRY_CHANNEL_NAMES)
        self.name_to_idx = {n: i for i, n in enumerate(self.channel_names)}
        self.is_twin = "engine_rpm_1" in self.name_to_idx and "engine_rpm_2" in self.name_to_idx

    def _base_name(self, channel: str) -> str:
        for suf in ("_1", "_2"):
            if channel.endswith(suf):
                return channel[: -len(suf)]
        return channel

    def _resolve(self, base_name: str, engine_suffix: str) -> str:
        if self.is_twin and base_name in _ENGINE_FAMILY_BASES:
            suffix = engine_suffix or f"_{int(self.rng.integers(1, 3))}"
            return f"{base_name}{suffix}"
        return base_name

    def inject(
        self,
        data: np.ndarray,
        fault_type: TelemetryFaultType,
        severity: float,
        start_fraction: float | None = None,
        onset_range: tuple[float, float] = (0.15, 0.80),
        channel: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, TelemetryFaultSpec]:
        T, C = data.shape
        assert C == len(self.channel_names), (
            f"data has {C} channels but this TelemetryFaultInjector was built for "
            f"{len(self.channel_names)} channels ({self.channel_names}). "
            f"Pass channel_names= matching the aircraft that generated this data."
        )
        out = data.copy()
        if start_fraction is None:
            start_fraction = float(self.rng.uniform(onset_range[0], onset_range[1]))
        start_idx = int(start_fraction * T)
        labels = np.zeros(T, dtype=np.int64)

        if fault_type == TelemetryFaultType.HEALTHY or severity <= 0.0:
            return out, labels, TelemetryFaultSpec(TelemetryFaultType.HEALTHY, 0.0, 0, onset_fraction=0.0)

        labels[start_idx:] = TELEMETRY_FAULT_CLASSES.index(fault_type.value)

        # One engine chosen consistently across all engine-family channels
        # a real engine fault touches (rpm + fuel + EGT together).
        engine_suffix = ""
        if self.is_twin and fault_type in (
            TelemetryFaultType.ACTUATOR_DEGRADATION,
            TelemetryFaultType.ENGINE_PERFORMANCE_LOSS,
            TelemetryFaultType.FUEL_FLOW_ANOMALY,
        ):
            engine_suffix = f"_{int(self.rng.integers(1, 3))}"

        if channel is None:
            channel = self._default_channel(fault_type, engine_suffix)
        ch_idx = self.name_to_idx.get(channel, 0)

        if fault_type == TelemetryFaultType.SENSOR_BIAS:
            bias = severity * self._bias_scale(channel)
            out[start_idx:, ch_idx] += bias

        elif fault_type == TelemetryFaultType.SENSOR_DRIFT:
            t = np.arange(T - start_idx)
            drift = severity * self._bias_scale(channel) * (t / max(len(t), 1))
            out[start_idx:, ch_idx] += drift

        elif fault_type == TelemetryFaultType.SENSOR_STUCK:
            stuck_val = out[start_idx, ch_idx]
            out[start_idx:, ch_idx] = stuck_val

        elif fault_type == TelemetryFaultType.SENSOR_NOISE:
            noise = self.rng.normal(
                0, severity * self._noise_scale(channel), size=T - start_idx
            )
            out[start_idx:, ch_idx] += noise

        elif fault_type == TelemetryFaultType.ACTUATOR_DEGRADATION:
            rpm_ch = self._resolve("engine_rpm", engine_suffix)
            out[start_idx:, self.name_to_idx[rpm_ch]] *= 1.0 - 0.4 * severity
            out[start_idx:, self.name_to_idx["airspeed_kt"]] *= 1.0 - 0.25 * severity
            channel, ch_idx = rpm_ch, self.name_to_idx[rpm_ch]

        elif fault_type == TelemetryFaultType.ENGINE_PERFORMANCE_LOSS:
            rpm_ch = self._resolve("engine_rpm", engine_suffix)
            fuel_ch = self._resolve("fuel_flow", engine_suffix)
            egt_ch = self._resolve("egt", engine_suffix)
            out[start_idx:, self.name_to_idx[rpm_ch]] *= 1.0 - 0.5 * severity
            out[start_idx:, self.name_to_idx[fuel_ch]] *= 1.0 + 0.3 * severity
            out[start_idx:, self.name_to_idx[egt_ch]] += 80.0 * severity
            out[start_idx:, self.name_to_idx["vibration_proxy"]] += 0.8 * severity
            channel, ch_idx = rpm_ch, self.name_to_idx[rpm_ch]

        elif fault_type == TelemetryFaultType.CONTROL_SURFACE_LAG:
            alpha = 0.3 + 0.5 * severity
            for ch_name in ("pitch_deg", "roll_deg"):
                ci = self.name_to_idx[ch_name]
                for t in range(start_idx + 1, T):
                    out[t, ci] = alpha * out[t - 1, ci] + (1 - alpha) * out[t, ci]

        elif fault_type == TelemetryFaultType.FUEL_FLOW_ANOMALY:
            fuel_ch = self._resolve("fuel_flow", engine_suffix)
            fi = self.name_to_idx[fuel_ch]
            out[start_idx:, fi] *= 1.0 + 0.6 * severity * np.sin(
                np.linspace(0, 6 * np.pi, T - start_idx)
            )

        elif fault_type == TelemetryFaultType.VIBRATION_ANOMALY:
            vi = self.name_to_idx["vibration_proxy"]
            out[start_idx:, vi] += severity * (
                1.5 + self.rng.normal(0, 0.3, size=T - start_idx)
            )

        spec = TelemetryFaultSpec(
            fault_type=fault_type,
            severity=severity,
            start_idx=start_idx,
            channel=channel,
            target_channel_idx=ch_idx,
            onset_fraction=start_fraction,
        )
        return out, labels, spec

    def _default_channel(self, fault_type: TelemetryFaultType, engine_suffix: str = "") -> str:
        mapping = {
            TelemetryFaultType.SENSOR_BIAS: "oil_pressure",
            TelemetryFaultType.SENSOR_DRIFT: "oil_temp",
            TelemetryFaultType.SENSOR_STUCK: "egt",
            TelemetryFaultType.SENSOR_NOISE: "vibration_proxy",
            TelemetryFaultType.FUEL_FLOW_ANOMALY: "fuel_flow",
            TelemetryFaultType.VIBRATION_ANOMALY: "vibration_proxy",
        }
        base = mapping.get(fault_type, "oil_pressure")
        return self._resolve(base, engine_suffix)

    def _bias_scale(self, channel: str) -> float:
        return _BASE_SCALE[self._base_name(channel)]

    def _noise_scale(self, channel: str) -> float:
        return self._bias_scale(channel) * 0.15

    def generate_dataset(
        self,
        clean_trajectories: list[np.ndarray],
        n_per_class: int = 3,
        severities: list[float] | None = None,
        onset_range: tuple[float, float] = (0.15, 0.80),
        start_fraction: float | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[TelemetryFaultSpec]]:
        if severities is None:
            severities = [0.10, 0.25, 0.50, 0.75, 1.00]
        X: list[np.ndarray] = []
        Y: list[np.ndarray] = []
        specs: list[TelemetryFaultSpec] = []
        for traj in clean_trajectories:
            X.append(traj)
            Y.append(np.zeros(len(traj), dtype=np.int64))
            specs.append(TelemetryFaultSpec(TelemetryFaultType.HEALTHY, 0.0, 0, onset_fraction=0.0))

            for ft in TelemetryFaultType:
                if ft == TelemetryFaultType.HEALTHY:
                    continue
                for sev in severities:
                    for _ in range(n_per_class):
                        corrupted, labels, spec = self.inject(
                            traj,
                            ft,
                            sev,
                            start_fraction=start_fraction,
                            onset_range=onset_range,
                        )
                        X.append(corrupted)
                        Y.append(labels)
                        specs.append(spec)
        return X, Y, specs


class FaultInjector:
    """
    Manages timed or condition-based fault injection during simulation campaigns.
    """

    def __init__(self, schedules: list[FaultSchedule] | None = None):
        self.schedules = schedules or []
        self._active_injections: dict[str, float] = {}

    def add_fault(self, schedule: FaultSchedule) -> None:
        self.schedules.append(schedule)

    def update(self, sim_time_s: float, simulator: BaseSimulator) -> None:
        """Evaluate active schedules and inject into simulator."""
        for sched in self.schedules:
            if sim_time_s >= sched.trigger_time_s:
                if sched.ramp_duration_s <= 0.0:
                    current_mag = sched.target_magnitude
                else:
                    elapsed = sim_time_s - sched.trigger_time_s
                    progress = min(1.0, elapsed / sched.ramp_duration_s)
                    current_mag = sched.target_magnitude * progress

                # Apply to simulator
                simulator.inject_fault(
                    component=sched.component,
                    fault_type=sched.fault_type,
                    magnitude=current_mag
                )
                self._active_injections[f"{sched.component}:{sched.fault_type}"] = current_mag

    def get_active_faults(self) -> dict[str, float]:
        return dict(self._active_injections)
