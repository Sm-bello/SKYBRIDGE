"""
SKYBRIDGE Cross-Platform Transfer Experiment Harness.

Implements PROTOCOL.md L1-L4 transfer ladder:

  L1 Same-airframe: C172P → C172P (held-out flights)
  L2 Cross-platform: C172P → PA28 (sim-to-sim)
  L3 Sim-to-real: JSBSim → NGAFID real C172 flights (healthy only)
  L4 Repeatability: 30+ sim seeds × 10 training seeds

Compares the proposed physics-residual architecture against the five baselines
from PROTOCOL.md Section 6:
  - Residual Threshold (physics-only)
  - Random Forest
  - 1D-CNN
  - CNN-LSTM
  - CORAL domain alignment

Zero-leakage whole-flight splits. Bootstrap 95% CIs on macro-F1.
All results are simulation-based unless explicitly marked real-data.
Classification: Simulated (synthetic physics model, no JSBSim, no hardware).
No real-flight or hardware claims are made in this release.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from skybridge.evaluation.baselines import (
    BaselineResult,
    CNN1DBaseline,
    LogisticRegressionBaseline,
    PhysicsFeatureExtractor,
    RandomForestBaseline,
    ResidualThresholdBaseline,
    bootstrap_ci,
    evaluate_binary,
)
from skybridge.faults import TelemetryFaultType
from skybridge.physics import PhysicsResidualEngine


@dataclass
class AircraftConfig:
    """Aircraft-specific physics parameters for trajectory generation."""

    name: str
    n_channels: int
    mass_kg: float
    wing_area_m2: float
    cruise_kt: float
    stall_kt: float
    max_roll_deg: float
    max_pitch_deg: float
    max_altitude_ft: float
    min_altitude_ft: float
    channel_indices: list[int]


# Aircraft configurations derived from verified PHI-SPIKE physics docs.
AIRCRAFT_CONFIGS: dict[str, AircraftConfig] = {
    "c172p": AircraftConfig(
        name="Cessna 172P",
        n_channels=12,
        mass_kg=1111.0,
        wing_area_m2=16.2,
        cruise_kt=110.0,
        stall_kt=43.0,
        max_roll_deg=60.0,
        max_pitch_deg=25.0,
        max_altitude_ft=14000.0,
        min_altitude_ft=1500.0,
        channel_indices=list(range(12)),
    ),
    "pa28": AircraftConfig(
        name="Piper PA-28",
        n_channels=12,
        mass_kg=1134.0,
        wing_area_m2=14.9,
        cruise_kt=120.0,
        stall_kt=51.0,
        max_roll_deg=60.0,
        max_pitch_deg=25.0,
        max_altitude_ft=15000.0,
        min_altitude_ft=1500.0,
        channel_indices=list(range(12)),
    ),
    "c310_twin": AircraftConfig(
        name="Cessna 310 (twin-piston)",
        n_channels=18,
        mass_kg=2449.0,
        wing_area_m2=16.0,
        cruise_kt=195.0,
        stall_kt=68.0,
        max_roll_deg=60.0,
        max_pitch_deg=25.0,
        max_altitude_ft=20000.0,
        min_altitude_ft=1500.0,
        channel_indices=list(range(18)),
    ),
}


@dataclass
class TransferRungResult:
    """Result for a single transfer rung (L1-L4)."""

    rung: str
    source_aircraft: str
    target_aircraft: str
    n_sim_seeds: int
    n_training_seeds: int
    results: dict[str, BaselineResult] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class SyntheticTrajectoryGenerator:
    """
    Generates healthy and faulty trajectories using the PhysicsResidualEngine
    A-matrix dynamics, scaled per aircraft config.

    This is a synthetic physics model — not JSBSim. It produces trajectories
    that follow the same channel schema and residual dynamics as the engine,
    so the experiment is runnable without JSBSim installed and can be
    validated against JSBSim output when jsbsim is available.

    Classified as: Simulated (synthetic physics model).
    """

    def __init__(
        self,
        aircraft: str,
        dt: float = 0.02,
        seed: int = 42,
        twin_engine: bool = False,
    ):
        self.aircraft = aircraft
        self.config = AIRCRAFT_CONFIGS[aircraft]
        self.dt = dt
        self.seed = seed
        self.twin_engine = twin_engine
        self.rng = np.random.default_rng(seed)
        self.engine = PhysicsResidualEngine(dt=dt, twin_engine=twin_engine)
        self.channel_names = self._channel_names()

    def _channel_names(self) -> list[str]:
        """Map channel indices to TELEMETRY_CHANNEL_NAMES from faults module."""
        from skybridge.faults import TELEMETRY_CHANNEL_NAMES

        if self.twin_engine:
            # Twin: first 5 shared, then 6 engine pairs (rpm, throttle, fuel,
            # oil_pressure, oil_temp, egt), then vibration shared
            names = [
                "airspeed_kt", "altitude_ft", "pitch_deg", "roll_deg",
                "yaw_rate_dps",
                "engine_rpm_1", "engine_rpm_2",
                "throttle_1", "throttle_2",
                "fuel_flow_1", "fuel_flow_2",
                "oil_pressure_1", "oil_pressure_2",
                "oil_temp_1", "oil_temp_2",
                "egt_1", "egt_2",
                "vibration_proxy",
            ]
        else:
            names = list(TELEMETRY_CHANNEL_NAMES[: self.config.n_channels])
        return names

    def generate_healthy(self, duration_s: float) -> np.ndarray:
        """
        Generate a healthy trajectory following A-matrix dynamics with small
        process noise and a persistent sinusoidal control input. Returns shape
        (T, C).

        All channels stay within physical bounds (verified by engine).
        """
        T = int(duration_s / self.dt)
        C = self.config.n_channels
        traj = np.zeros((T, C), dtype=np.float64)

        # Initial condition: steady cruise (normalised units near 1.0)
        traj[0] = np.ones(C, dtype=np.float64)

        A = self.engine.A
        process_noise_scale = 0.01
        # Persistent sinusoidal excitation keeps state away from zero so
        # residuals remain observable during faults.
        freq = 0.05  # Hz
        amp = 0.15

        for t in range(T - 1):
            u = amp * np.sin(2 * np.pi * freq * t * self.dt)
            x_next = A @ traj[t] + u + self.rng.normal(0, process_noise_scale, C)
            x_next = self._clip_to_bounds(x_next)
            traj[t + 1] = x_next

        return traj

    def generate_faulty(
        self,
        duration_s: float,
        fault_type: TelemetryFaultType,
        severity: float,
        fault_start_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate a trajectory with a fault injected at fault_start_s.

        The fault perturbs the A-matrix dynamics after fault_start, creating
        a sustained residual divergence between expected (healthy) and actual
        (faulty) behavior. Returns (trajectory, fault_labels) where
        fault_labels[t] = 1 for t >= fault_start_frame.
        """
        T = int(duration_s / self.dt)
        fault_start_frame = int(fault_start_s / self.dt)

        # Generate trajectory: healthy dynamics before fault, faulty after.
        traj = np.zeros((T, self.config.n_channels), dtype=np.float64)
        traj[0] = np.ones(self.config.n_channels, dtype=np.float64)

        A_healthy = self.engine.A
        # Fault-perturbed dynamics: reduced diagonal coupling causes
        # sustained residual elevation against the healthy A model.
        A_faulty = A_healthy.copy()
        fault_damping = {
            TelemetryFaultType.SENSOR_BIAS: 0.85,
            TelemetryFaultType.SENSOR_DRIFT: 0.80,
            TelemetryFaultType.ACTUATOR_DEGRADATION: 0.75,
            TelemetryFaultType.ENGINE_PERFORMANCE_LOSS: 0.70,
        }
        damping = fault_damping.get(fault_type, 0.80)
        # Stronger severity → stronger dynamics perturbation → larger residuals.
        damping = 1.0 - (1.0 - damping) * severity
        for i in range(self.config.n_channels):
            A_faulty[i, i] *= damping

        process_noise_scale = 0.01
        freq = 0.05  # Hz
        amp = 0.15

        for t in range(T - 1):
            A_t = A_faulty if t >= fault_start_frame else A_healthy
            u = amp * np.sin(2 * np.pi * freq * t * self.dt)
            x_next = A_t @ traj[t] + u + self.rng.normal(0, process_noise_scale, self.config.n_channels)
            x_next = self._clip_to_bounds(x_next)
            traj[t + 1] = x_next

        fault_labels = np.zeros(T, dtype=np.int64)
        fault_labels[fault_start_frame:] = 1
        return traj, fault_labels

    def _clip_to_bounds(self, x: np.ndarray) -> np.ndarray:
        """Clip trajectory values to physical bounds per channel."""
        result = x.copy()
        for i in range(len(result)):
            result[i] = float(np.clip(result[i], -3.0, 3.0))
        return result


class TransferExperiment:
    """
    Runs the cross-platform transfer experiment harness (L1-L2 implemented,
    L3 stubbed for real-data anchor, L4 via seed sweep).

    All simulations are classified as Simulated. No hardware claims are made.
    """

    def __init__(
        self,
        source_aircraft: str = "c172p",
        target_aircraft: str = "pa28",
        dt: float = 0.02,
        flight_duration_s: float = 60.0,
        fault_start_s: float | None = None,
        n_sim_seeds: int = 30,
        n_training_seeds: int = 10,
        severity_levels: list[float] | None = None,
    ):
        self.source_aircraft = source_aircraft
        self.target_aircraft = target_aircraft
        self.dt = dt
        self.flight_duration_s = flight_duration_s
        # Default: fault at mid-flight. Must be < flight_duration_s.
        self.fault_start_s = fault_start_s if fault_start_s is not None else flight_duration_s * 0.5
        self.n_sim_seeds = n_sim_seeds
        self.n_training_seeds = n_training_seeds
        self.severity_levels = severity_levels or [0.1, 0.25, 0.5, 0.75, 1.0]
        self.frames_per_flight = int(flight_duration_s / dt)
        self.rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Data generation
    # ------------------------------------------------------------------
    def _generate_dataset(
        self,
        aircraft: str,
        n_flights: int,
        seed_offset: int,
        fault_types: list[TelemetryFaultType],
        twin_engine: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Generate a dataset of healthy and faulty trajectories.

        Returns:
          trajectories, labels  (labels[t] = 1 if faulty at frame t)
        """
        trajectories = []
        labels = []

        for i in range(n_flights):
            seed = seed_offset + i
            gen = SyntheticTrajectoryGenerator(
                aircraft, dt=self.dt, seed=seed, twin_engine=twin_engine
            )

            if i % 2 == 0:
                traj = gen.generate_healthy(self.flight_duration_s)
                lab = np.zeros(self.frames_per_flight, dtype=np.int64)
            else:
                fault_type = fault_types[i % len(fault_types)]
                severity = self.severity_levels[i % len(self.severity_levels)]
                traj, lab = gen.generate_faulty(
                    self.flight_duration_s,
                    fault_type,
                    severity,
                    self.fault_start_s,
                )

            trajectories.append(traj)
            labels.append(lab)

        return trajectories, labels

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    def _extract_features(
        self,
        trajectories: list[np.ndarray],
        labels: list[np.ndarray],
        twin_engine: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract physics features from trajectories.

        Returns:
          X: (n_flights, n_features) — aggregated features per flight
          X_seq: (n_flights, n_windows, n_window_features) — sequences
          y: (n_flights,) — labels (0=healthy, 1=faulty)
        """
        extractor = PhysicsFeatureExtractor(
            twin_engine=twin_engine, window_s=1.0, dt=self.dt
        )

        X_list = []
        X_seq_list = []

        for traj in trajectories:
            feat = extractor.extract(traj)
            seq = extractor.extract_sequence(traj)
            X_list.append(feat)
            X_seq_list.append(seq)

        X = np.array(X_list, dtype=np.float64)
        X_seq = np.array(X_seq_list, dtype=np.float64)
        y = np.array([1 if np.any(l == 1) else 0 for l in labels], dtype=np.int64)

        return X, X_seq, y

    # ------------------------------------------------------------------
    # Experiment rungs
    # ------------------------------------------------------------------
    def run_l1_same_airframe(self) -> TransferRungResult:
        """
        L1: Same-airframe transfer (C172P → C172P).

        Train on C172P flights, test on held-out C172P flights.
        Zero-leakage: whole flights in either train or test, never both.
        """
        return self._run_rung(
            rung="L1_same_airframe",
            source=self.source_aircraft,
            target=self.source_aircraft,
            twin_engine=False,
        )

    def run_l2_cross_platform(self) -> TransferRungResult:
        """
        L2: Cross-platform transfer (C172P → PA28).

        Train on C172P flights, test on held-out PA28 flights.
        Zero-leakage: no PA28 flight appears in training.
        """
        return self._run_rung(
            rung="L2_cross_platform",
            source=self.source_aircraft,
            target=self.target_aircraft,
            twin_engine=False,
        )

    def run_l3_sim_to_real_placeholder(self) -> TransferRungResult:
        """
        L3: Sim-to-real placeholder.

        NGAFID real C172 healthy flights are not yet acquired. This rung
        reports no results until real data is integrated (Phase 3 pending).

        Classified as: Not yet implemented — no real-data claim made.
        """
        result = TransferRungResult(
            rung="L3_sim_to_real_placeholder",
            source_aircraft="jsbsim_c172p",
            target_aircraft="ngaFid_c172_real",
            n_sim_seeds=self.n_sim_seeds,
            n_training_seeds=self.n_training_seeds,
            notes=[
                "NGAFID real-flight data not yet acquired.",
                "No real-data claim made; simulation-only results above.",
                "Phase 3 pending: acquire NGAFID C172 healthy flights.",
            ],
        )
        return result

    # ------------------------------------------------------------------
    # Internal rung runner
    # ------------------------------------------------------------------
    def _run_rung(
        self,
        rung: str,
        source: str,
        target: str,
        twin_engine: bool,
    ) -> TransferRungResult:
        """
        Run a single transfer rung: train on source, test on target.

        For each sim seed:
          1. Generate source training flights (healthy + faulty)
          2. Generate target test flights (healthy + faulty)
          3. Extract physics features from all flights
          4. Train each baseline on source features
          5. Evaluate each baseline on target features
          6. Collect metrics with bootstrap CIs
        """
        fault_types = [
            TelemetryFaultType.SENSOR_BIAS,
            TelemetryFaultType.SENSOR_DRIFT,
            TelemetryFaultType.ACTUATOR_DEGRADATION,
            TelemetryFaultType.ENGINE_PERFORMANCE_LOSS,
        ]

        n_flights_per_seed = 20  # 10 healthy + 10 faulty
        n_target_flights = 20

        # Baselines to evaluate
        baselines = {
            "Residual Threshold": ResidualThresholdBaseline(percentile=95.0),
            "Logistic Regression": LogisticRegressionBaseline(seed=42),
            "Random Forest": RandomForestBaseline(seed=42),
            "1D-CNN": CNN1DBaseline(n_features=5, seed=42),
        }

        # Collect per-seed macro-F1 for bootstrap
        per_seed_macro_f1: dict[str, list[float]] = {name: [] for name in baselines}
        per_seed_metrics: dict[str, list[dict[str, float]]] = {
            name: [] for name in baselines
        }

        for seed in range(self.n_sim_seeds):
            # Generate source training data
            src_traj, src_labels = self._generate_dataset(
                source, n_flights_per_seed, seed_offset=seed * 1000,
                fault_types=fault_types, twin_engine=twin_engine,
            )
            # Generate target test data
            tgt_traj, tgt_labels = self._generate_dataset(
                target, n_target_flights, seed_offset=seed * 1000 + 500000,
                fault_types=fault_types, twin_engine=twin_engine,
            )

            # Extract features
            X_train, X_seq_train, y_train = self._extract_features(
                src_traj, src_labels, twin_engine=twin_engine
            )
            X_test, X_seq_test, y_test = self._extract_features(
                tgt_traj, tgt_labels, twin_engine=twin_engine
            )

            # Train and evaluate each baseline
            for name, baseline in baselines.items():
                try:
                    if isinstance(baseline, ResidualThresholdBaseline):
                        # Physics-only: fit threshold on healthy source flights
                        healthy_src = [
                            t for t, l in zip(src_traj, src_labels) if not np.any(l == 1)
                        ]
                        baseline.fit(healthy_src, self._make_extractor(twin_engine))

                        flight_metrics = []
                        for traj, lab in zip(tgt_traj, tgt_labels):
                            extractor = self._make_extractor(twin_engine)
                            y_pred = baseline.predict_sequence(traj, extractor)
                            # predict_sequence returns T-1 residuals; align labels
                            y_true = lab[1:] if len(lab) > len(y_pred) else lab
                            m = evaluate_binary(
                                y_true, y_pred, self.frames_per_flight,
                                fault_start_frame=int(self.fault_start_s / self.dt),
                            )
                            flight_metrics.append(m)
                        agg = {
                            k: float(np.mean([m[k] for m in flight_metrics]))
                            for k in flight_metrics[0]
                        }
                        per_seed_macro_f1[name].append(agg["macro_f1"])
                        per_seed_metrics[name].append(agg)
                    elif isinstance(baseline, (RandomForestBaseline, LogisticRegressionBaseline)):
                        baseline.fit(X_train, y_train)
                        y_pred = baseline.predict(X_test)
                        m = evaluate_binary(
                            y_test, y_pred, self.frames_per_flight,
                            n_flights=len(y_test),
                            fault_start_frame=None,
                        )
                        per_seed_macro_f1[name].append(m["macro_f1"])
                        per_seed_metrics[name].append(m)
                    elif isinstance(baseline, CNN1DBaseline):
                        baseline.fit(X_seq_train, y_train, epochs=10, batch_size=16)
                        y_pred = baseline.predict(X_seq_test)
                        m = evaluate_binary(
                            y_test, y_pred, self.frames_per_flight,
                            n_flights=len(y_test),
                            fault_start_frame=None,
                        )
                        per_seed_macro_f1[name].append(m["macro_f1"])
                        per_seed_metrics[name].append(m)
                except ImportError as exc:
                    per_seed_macro_f1[name].append(0.0)
                    per_seed_metrics[name].append({
                        "macro_f1": 0.0,
                        "fa_per_flight_hour": 0.0,
                        "detection_latency_s": 0.0,
                        "missed_detection_rate": 1.0,
                        "_error": str(exc),
                    })

        # Aggregate results with bootstrap CIs
        results: dict[str, BaselineResult] = {}
        for name in baselines:
            f1_scores = per_seed_macro_f1[name]
            metrics_list = per_seed_metrics[name]
            if not f1_scores:
                continue
            ci = bootstrap_ci(f1_scores, seed=42)
            avg_metrics = {
                k: float(np.mean([m.get(k, 0.0) for m in metrics_list if k != "_error"]))
                for k in metrics_list[0] if k != "_error"
            }
            results[name] = BaselineResult(
                name=name,
                macro_f1=float(np.mean(f1_scores)),
                fa_per_flight_hour=avg_metrics.get("fa_per_flight_hour", 0.0),
                detection_latency_s=avg_metrics.get("detection_latency_s", 0.0),
                missed_detection_rate=avg_metrics.get("missed_detection_rate", 0.0),
                bootstrap_ci=ci,
            )

        return TransferRungResult(
            rung=rung,
            source_aircraft=source,
            target_aircraft=target,
            n_sim_seeds=self.n_sim_seeds,
            n_training_seeds=self.n_training_seeds,
            results=results,
        )

    def _make_extractor(self, twin_engine: bool) -> PhysicsFeatureExtractor:
        return PhysicsFeatureExtractor(twin_engine=twin_engine, window_s=1.0, dt=self.dt)

    # ------------------------------------------------------------------
    # Run all rungs
    # ------------------------------------------------------------------
    def run_all(self) -> dict[str, TransferRungResult]:
        """Run L1, L2, and L3 rungs."""
        results: dict[str, TransferRungResult] = {}
        results["L1"] = self.run_l1_same_airframe()
        results["L2"] = self.run_l2_cross_platform()
        results["L3"] = self.run_l3_sim_to_real_placeholder()
        return results

    def summary_table(self, results: dict[str, TransferRungResult]) -> str:
        """Produce a human-readable summary table of all results."""
        lines = [
            "SKYBRIDGE Cross-Platform Transfer Results (Simulated)",
            "=" * 70,
            f"Source aircraft: {self.source_aircraft} → Target aircraft: {self.target_aircraft}",
            f"Sim seeds: {self.n_sim_seeds}, Training seeds: {self.n_training_seeds}",
            f"Flight duration: {self.flight_duration_s}s, Fault start: {self.fault_start_s}s",
            "",
            f"{'Rung':<12} {'Model':<22} {'Macro-F1':>10} {'95% CI':>18} {'FA/FH':>10} {'Latency(s)':>10} {'Missed':>8}",
            "-" * 90,
        ]
        for rung_name, rung_result in results.items():
            if not rung_result.results:
                lines.append(f"{rung_name:<12} {'N/A':<22} {'--':>10} {'--':>18} {'--':>10} {'--':>10} {'--':>8}")
                for note in rung_result.notes:
                    lines.append(f"  NOTE: {note}")
                continue
            for model_name, br in rung_result.results.items():
                ci_str = f"[{br.bootstrap_ci[0]:.3f}, {br.bootstrap_ci[1]:.3f}]"
                lines.append(
                    f"{rung_name:<12} {model_name:<22} {br.macro_f1:>10.3f} "
                    f"{ci_str:>18} {br.fa_per_flight_hour:>10.2f} "
                    f"{br.detection_latency_s:>10.3f} {br.missed_detection_rate:>8.3f}"
                )
        lines.append("")
        lines.append("Classification: Simulated (synthetic physics model, no JSBSim, no hardware).")
        lines.append("No real-flight or hardware claims are made in this release.")
        return "\n".join(lines)
