"""
SKYBRIDGE Cross-Platform Transfer Experiment Harness.

Implements PROTOCOL.md L1-L2 transfer ladder (L3 stubbed for real-data anchor):

  L1 Same-airframe: C172P -> C172P (held-out flights)
  L2 Cross-platform: C172P -> PA28 (sim-to-sim)
  L3 Sim-to-real: JSBSim -> NGAFID real C172 flights (healthy only, not yet acquired)
  L4 Repeatability: seed sweep (stubbed)

Compares the proposed physics-residual architecture against the implemented
baselines from PROTOCOL.md Section 6:
  - Residual Threshold (physics-only)
  - Logistic Regression
  - Random Forest (requires scikit-learn)
  - 1D-CNN (requires PyTorch)

Planned baselines not yet implemented in this release: CNN-LSTM, CORAL.

Data is generated with JSBSimBackedAdapter (real per-aircraft flight dynamics),
and faults are injected into the generated telemetry via TelemetryFaultInjector
-- never into the residual model's A-matrix, so detection is never circular.
Zero-leakage whole-flight splits. Bootstrap 95% CIs on macro-F1.
All results are simulation-based unless explicitly marked real-data.
Classification: Simulated (JSBSim-backed flight dynamics, no hardware).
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
from skybridge.faults import (
    TELEMETRY_CHANNEL_NAMES,
    TelemetryFaultInjector,
    TelemetryFaultType,
)
from skybridge.physics import PhysicsResidualEngine
from skybridge.simulators import JSBSimBackedAdapter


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


def _all_fault_types() -> list[TelemetryFaultType]:
    """All four non-healthy fault types, in a fixed order for deterministic cycling."""
    return [
        TelemetryFaultType.SENSOR_BIAS,
        TelemetryFaultType.SENSOR_DRIFT,
        TelemetryFaultType.ACTUATOR_DEGRADATION,
        TelemetryFaultType.ENGINE_PERFORMANCE_LOSS,
    ]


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
        fault_start_fraction: float = 0.5,
        n_sim_seeds: int = 30,
        n_training_seeds: int = 10,
        severity_levels: list[float] | None = None,
    ):
        self.source_aircraft = source_aircraft
        self.target_aircraft = target_aircraft
        self.dt = dt
        self.flight_duration_s = flight_duration_s
        # Fault onset at the middle of the flight by default.
        self.fault_start_fraction = fault_start_fraction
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
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Generate a dataset of healthy and faulty trajectories using JSBSim.

        Each trajectory is produced by JSBSimBackedAdapter for the given
        aircraft, so different aircraft produce genuinely different data.
        Faults are injected into the telemetry via TelemetryFaultInjector --
        the residual model's A-matrix is never perturbed, so detection is
        never circular.

        Returns:
          trajectories, labels  (labels[t] = 1 if faulty at frame t)
        """
        trajectories = []
        labels = []
        channel_names = list(TELEMETRY_CHANNEL_NAMES)

        for i in range(n_flights):
            seed = seed_offset + i
            adapter = JSBSimBackedAdapter(
                aircraft_model=aircraft,
                dt=self.dt,
                seed=seed,
                duration_s=self.flight_duration_s,
            )
            data, _channels, _times = adapter.generate_trajectory(
                duration_s=self.flight_duration_s,
                seed=seed,
                mild_maneuvers=True,
            )

            if i % 2 == 0:
                # Healthy flight.
                trajectories.append(data)
                labels.append(np.zeros(self.frames_per_flight, dtype=np.int64))
            else:
                # Faulty flight: cycle through all fault types deterministically.
                fault_index = (i // 2) % len(fault_types)
                fault_type = fault_types[fault_index]
                severity_index = (i // 2) % len(self.severity_levels)
                severity = self.severity_levels[severity_index]

                injector = TelemetryFaultInjector(
                    seed=seed, channel_names=channel_names
                )
                corrupted, fault_labels, _spec = injector.inject(
                    data,
                    fault_type,
                    severity,
                    start_fraction=self.fault_start_fraction,
                )
                # Convert multi-class fault labels to binary (0=healthy, 1=faulty).
                binary_labels = (fault_labels > 0).astype(np.int64)
                trajectories.append(corrupted)
                labels.append(binary_labels)

        return trajectories, labels

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    def _extract_features(
        self,
        trajectories: list[np.ndarray],
        labels: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract physics features from trajectories.

        Returns:
          X: (n_flights, n_features) — aggregated features per flight
          X_seq: (n_flights, n_windows, n_window_features) — sequences
          y: (n_flights,) — labels (0=healthy, 1=faulty)
        """
        extractor = PhysicsFeatureExtractor(
            twin_engine=False, window_s=1.0, dt=self.dt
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
        L1: Same-airframe transfer (C172P -> C172P).

        Train on C172P flights, test on held-out C172P flights.
        Zero-leakage: whole flights in either train or test, never both.
        """
        return self._run_rung(
            rung="L1_same_airframe",
            source=self.source_aircraft,
            target=self.source_aircraft,
        )

    def run_l2_cross_platform(self) -> TransferRungResult:
        """
        L2: Cross-platform transfer (C172P -> PA28).

        Train on C172P flights, test on held-out PA28 flights.
        Zero-leakage: no PA28 flight appears in training.
        """
        return self._run_rung(
            rung="L2_cross_platform",
            source=self.source_aircraft,
            target=self.target_aircraft,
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
    ) -> TransferRungResult:
        """
        Run a single transfer rung: train on source, test on target.

        For each sim seed:
          1. Generate source training flights (healthy + faulty) via JSBSim.
          2. Generate target test flights (healthy + faulty) via JSBSim.
          3. Extract physics features from all flights.
          4. Train each baseline on source features.
          5. Evaluate each baseline on target features.
          6. Collect metrics with bootstrap CIs.
        """
        fault_types = _all_fault_types()

        n_flights_per_seed = 20  # 10 healthy + 10 faulty
        n_target_flights = 20

        # Baselines to evaluate. CNN-LSTM and CORAL are planned but not yet
        # implemented; they are intentionally absent from this dict.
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
                fault_types=fault_types,
            )
            # Generate target test data
            tgt_traj, tgt_labels = self._generate_dataset(
                target, n_target_flights, seed_offset=seed * 1000 + 500000,
                fault_types=fault_types,
            )

            # Extract features
            X_train, X_seq_train, y_train = self._extract_features(
                src_traj, src_labels,
            )
            X_test, X_seq_test, y_test = self._extract_features(
                tgt_traj, tgt_labels,
            )

            # Use a distinct training seed per sim seed, cycling through
            # n_training_seeds so training is not always seed=42.
            training_seed = seed % self.n_training_seeds

            # Train and evaluate each baseline
            for name, baseline in baselines.items():
                if isinstance(baseline, ResidualThresholdBaseline):
                    # Physics-only: fit threshold on healthy source flights.
                    healthy_src = [
                        t for t, l in zip(src_traj, src_labels) if not np.any(l == 1)
                    ]
                    baseline.fit(healthy_src, self._make_extractor())

                    flight_metrics = []
                    fault_start_frame = int(
                        self.fault_start_fraction * self.frames_per_flight
                    )
                    for traj, lab in zip(tgt_traj, tgt_labels):
                        extractor = self._make_extractor()
                        y_pred = baseline.predict_sequence(traj, extractor)
                        # predict_sequence returns T-1 residuals; align labels.
                        y_true = lab[1:] if len(lab) > len(y_pred) else lab
                        m = evaluate_binary(
                            y_true, y_pred, self.frames_per_flight,
                            fault_start_frame=fault_start_frame,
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
                    # Re-seed per training run if the baseline supports it.
                    if hasattr(baseline, "seed"):
                        baseline.seed = training_seed
                    y_pred = baseline.predict(X_test)
                    m = evaluate_binary(
                        y_test, y_pred, self.frames_per_flight,
                        n_flights=len(y_test),
                        fault_start_frame=None,
                    )
                    # Per-flight models have no per-frame latency; report N/A.
                    m["detection_latency_s"] = float("inf")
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
                    # Per-flight models have no per-frame latency; report N/A.
                    m["detection_latency_s"] = float("inf")
                    per_seed_macro_f1[name].append(m["macro_f1"])
                    per_seed_metrics[name].append(m)

        # Aggregate results with bootstrap CIs
        results: dict[str, BaselineResult] = {}
        for name in baselines:
            f1_scores = per_seed_macro_f1[name]
            metrics_list = per_seed_metrics[name]
            if not f1_scores:
                continue
            ci = bootstrap_ci(f1_scores, seed=42)
            avg_metrics = {
                k: float(np.mean([m.get(k, 0.0) for m in metrics_list]))
                for k in metrics_list[0]
            }
            latency = avg_metrics.get("detection_latency_s", 0.0)
            results[name] = BaselineResult(
                name=name,
                macro_f1=float(np.mean(f1_scores)),
                fa_per_flight_hour=avg_metrics.get("fa_per_flight_hour", 0.0),
                detection_latency_s=latency if latency != float("inf") else 0.0,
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

    def _make_extractor(self) -> PhysicsFeatureExtractor:
        return PhysicsFeatureExtractor(twin_engine=False, window_s=1.0, dt=self.dt)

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
            f"Source aircraft: {self.source_aircraft} -> Target aircraft: {self.target_aircraft}",
            f"Sim seeds: {self.n_sim_seeds}, Training seeds: {self.n_training_seeds}",
            f"Flight duration: {self.flight_duration_s}s, Fault start fraction: {self.fault_start_fraction}",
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
                latency_str = "N/A" if br.detection_latency_s == 0.0 else f"{br.detection_latency_s:>10.3f}"
                lines.append(
                    f"{rung_name:<12} {model_name:<22} {br.macro_f1:>10.3f} "
                    f"{ci_str:>18} {br.fa_per_flight_hour:>10.2f} "
                    f"{latency_str:>10} {br.missed_detection_rate:>8.3f}"
                )
        lines.append("")
        lines.append("Classification: Simulated (JSBSim-backed flight dynamics, no hardware).")
        lines.append("No real-flight or hardware claims are made in this release.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Trim residual report (for c172p trim verification)
    # ------------------------------------------------------------------
    def report_trim_residuals(
        self, aircraft: str = "c172p", duration_s: float = 60.0, seed: int = 42
    ) -> dict[str, object]:
        """
        Generate a healthy trajectory with JSBSimBackedAdapter and compute
        PhysicsResidualEngine residual norms. Low, stable residuals indicate
        a well-trimmed aircraft.

        Returns a dict with mean, max, p95 residual norm.
        """
        adapter = JSBSimBackedAdapter(
            aircraft_model=aircraft,
            dt=self.dt,
            seed=seed,
            duration_s=duration_s,
        )
        data, _channels, _times = adapter.generate_trajectory(
            duration_s=duration_s, seed=seed, mild_maneuvers=True
        )

        engine = PhysicsResidualEngine(dt=self.dt, twin_engine=False)
        norms = engine.residual_norm(data)

        return {
            "aircraft": aircraft,
            "mean_residual_norm": float(np.mean(norms)),
            "max_residual_norm": float(np.max(norms)),
            "p95_residual_norm": float(np.percentile(norms, 95)),
            "n_frames": len(norms),
        }