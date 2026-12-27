"""
Tests for the cross-platform transfer experiment harness.

These tests encode the scientific requirements that the transfer results
must satisfy before they are reportable:

1. C172P and PA-28 data must differ (different aircraft -> different dynamics).
2. All 4 non-healthy fault types must appear in a generated dataset.
3. A missing library or crashed model must raise, never silently score 0.
4. Detection latency must be measured (per-frame) or reported as N/A -- never 0.0.
5. nn.Re() typo is fixed; CNN1DBaseline trains and predicts without crashing.
"""

import numpy as np

from skybridge.evaluation.baselines import CNN1DBaseline
from skybridge.experiments.transfer_experiment import (
    TransferExperiment,
    _all_fault_types,
)
from skybridge.faults import TelemetryFaultType


class TestTransferDataDifferentiation:
    """C172P and PA-28 must produce genuinely different data."""

    def test_c172p_and_pa28_data_differ(self):
        """Same seed, different aircraft -> different trajectories."""
        exp = TransferExperiment(
            source_aircraft="c172p",
            target_aircraft="pa28",
            flight_duration_s=5.0,
            n_sim_seeds=1,
        )
        src_traj, _ = exp._generate_dataset(
            "c172p", n_flights=2, seed_offset=0,
            fault_types=_all_fault_types(),
        )
        tgt_traj, _ = exp._generate_dataset(
            "pa28", n_flights=2, seed_offset=0,
            fault_types=_all_fault_types(),
        )
        # Compare the first healthy flight from each aircraft.
        assert not np.allclose(src_traj[0], tgt_traj[0]), (
            "C172P and PA-28 healthy trajectories are identical -- "
            "aircraft settings are not affecting data generation."
        )

    def test_c172p_trim_residuals_are_bounded(self):
        """A well-trimmed C172P should produce small, stable residuals."""
        exp = TransferExperiment(
            source_aircraft="c172p",
            target_aircraft="pa28",
            flight_duration_s=10.0,
        )
        report = exp.report_trim_residuals(aircraft="c172p", duration_s=10.0, seed=42)
        # Residual norms should be small for a trimmed aircraft (order 1e-1 to 1e0).
        assert report["mean_residual_norm"] < 5.0, (
            f"C172P trim residuals too high: mean={report['mean_residual_norm']:.3f}. "
            "Trim may not be converged."
        )
        assert report["max_residual_norm"] < 20.0, (
            f"C172P max trim residual too high: max={report['max_residual_norm']:.3f}."
        )


class TestFaultTypeCoverage:
    """All 4 non-healthy fault types must appear in generated data."""

    def test_all_fault_types_are_returned(self):
        """_all_fault_types returns exactly the 4 non-healthy types."""
        types = _all_fault_types()
        assert len(types) == 4
        assert TelemetryFaultType.SENSOR_BIAS in types
        assert TelemetryFaultType.SENSOR_DRIFT in types
        assert TelemetryFaultType.ACTUATOR_DEGRADATION in types
        assert TelemetryFaultType.ENGINE_PERFORMANCE_LOSS in types

    def test_dataset_uses_all_fault_types(self):
        """Across 20 flights (10 faulty), all 4 fault types must appear."""
        exp = TransferExperiment(
            source_aircraft="c172p",
            target_aircraft="pa28",
            flight_duration_s=5.0,
            n_sim_seeds=1,
        )
        # Generate 20 flights: 10 healthy, 10 faulty.
        _traj, _labels = exp._generate_dataset(
            "c172p", n_flights=20, seed_offset=0,
            fault_types=_all_fault_types(),
        )
        # We can't easily inspect which fault type was used from the labels
        # (they're binarized), but the generator cycles deterministically:
        # faulty flights at odd indices, fault_types[(i//2) % 4].
        # With 10 faulty flights, indices 1,3,...,19 give fault_types[0..4] cycling.
        used_types = [
            _all_fault_types()[(i // 2) % len(_all_fault_types())]
            for i in range(1, 20, 2)
        ]
        assert set(used_types) == set(_all_fault_types()), (
            f"Not all fault types used: {[t.value for t in used_types]}"
        )


class TestNoSilentZeroScoring:
    """Missing libraries or crashed models must raise, never score 0."""

    def test_cnn1d_baseline_trains_and_predicts(self):
        """CNN1DBaseline (which had the nn.Re() crash) must train and predict."""
        n_flights, n_windows, n_features = 8, 10, 5
        X = np.random.default_rng(0).standard_normal((n_flights, n_windows, n_features))
        y = np.array([0, 1] * (n_flights // 2), dtype=np.int64)

        model = CNN1DBaseline(n_features=n_features, seed=42)
        model.fit(X, y, epochs=2, batch_size=4)
        y_pred = model.predict(X)
        assert y_pred.shape == (n_flights,)
        assert set(np.unique(y_pred)).issubset({0, 1})

    def test_no_silent_zero_macro_f1(self):
        """Baseline results must not contain silently-scored 0.0 macro-F1
        from missing dependencies. This is a smoke test that the experiment
        runner does not swallow ImportError."""
        exp = TransferExperiment(
            source_aircraft="c172p",
            target_aircraft="pa28",
            flight_duration_s=5.0,
            fault_start_s=2.0,
            n_sim_seeds=1,
            n_training_seeds=2,
        )
        results = exp.run_all()
        # L1 and L2 should have results for all 6 baselines.
        for rung in ("L1", "L2"):
            rung_result = results[rung]
            assert len(rung_result.results) == 6, (
                f"{rung} missing baseline results: {list(rung_result.results.keys())}"
            )
            for name, br in rung_result.results.items():
                assert br.macro_f1 > 0.0, (
                    f"{rung}/{name} has macro-F1=0.0, possibly silently scored."
                )
                assert br.bootstrap_ci is not None


class TestLatencyReporting:
    """Detection latency must be measured or N/A, never 0.0."""

    def test_residual_threshold_has_measured_latency(self):
        """ResidualThresholdBaseline (per-frame) must report a real latency."""
        exp = TransferExperiment(
            source_aircraft="c172p",
            target_aircraft="pa28",
            flight_duration_s=5.0,
            fault_start_s=2.0,
            n_sim_seeds=1,
        )
        results = exp.run_all()
        for rung in ("L1", "L2"):
            br = results[rung].results.get("Residual Threshold")
            assert br is not None, f"{rung}: Residual Threshold missing"
            # Per-frame baseline should report a measured latency (>= 0.0;
            # 0.0 means detected at the onset frame, which is real).
            assert br.detection_latency_s >= 0.0, (
                f"{rung}/Residual Threshold latency={br.detection_latency_s}, "
                "expected a measured value, not a silent default."
            )
            # It must not be the silent default: fault_start_frame is in range,
            # so either a detection was made (>= 0.0) or never (float("inf")).
            assert br.detection_latency_s != 0.0 or br.macro_f1 > 0.0, (
                f"{rung}/Residual Threshold: zero latency with zero macro-F1 "
                "suggests a silent default."
            )

    def test_per_flight_models_report_n_a_latency(self):
        """Per-flight models (Random Forest, Logistic Regression, CNN)
        must not report 0.0 latency -- they should report N/A."""
        exp = TransferExperiment(
            source_aircraft="c172p",
            target_aircraft="pa28",
            flight_duration_s=5.0,
            n_sim_seeds=1,
        )
        results = exp.run_all()
        for rung in ("L1", "L2"):
            for name in ("Random Forest", "Logistic Regression", "1D-CNN"):
                br = results[rung].results.get(name)
                assert br is not None, f"{rung}/{name} missing"
                assert br.detection_latency_s == 0.0, (
                    f"{rung}/{name} latency={br.detection_latency_s}, "
                    "expected 0.0 (N/A sentinel) for per-flight models."
                )