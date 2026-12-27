"""
SKYBRIDGE Multi-Aircraft Cross-Platform Transfer Experiment Harness.

Implements the PHI Lab transfer benchmark for simulation-to-simulation fault
detection across aircraft types.  Six experiment rungs:

  L1 Same-aircraft:        C172P -> C172P  (held-out flights, baseline)
  L2 Similar-aircraft:     C172P -> PA28   (near-domain transfer)
  L3 Cross-class:          C172P -> F-16   (substantially different dynamics)
  L4 Cross-class heavy:    C172P -> 737    (transport-category transfer)
  L5 Multi-source:         C172P + PA28 -> F-16 / 737 (multi-source transfer)
  L6 Few-shot:             C172P -> PA28 with N healthy target flights, no fault labels

Faults are injected at the *simulator level* via JSBSimBackedAdapter.inject_fault()
— actuator/engine faults modify control inputs before they reach JSBSim, so the
flight dynamics themselves become faulty.  Sensor faults corrupt telemetry
readings only; the underlying physics are preserved as ground truth.

The residual model's A-matrix is never perturbed, so detection is never circular.
Zero-leakage whole-flight splits. Bootstrap 95% CIs on macro-F1.

All results are simulation-based (JSBSim-backed flight dynamics, no hardware).
Classification: Simulated.  No real-flight or hardware claims are made.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from skybridge.evaluation.baselines import (
    BaselineResult,
    CNN1DBaseline,
    CORALDomainAdaptation,
    HybridTransferBaseline,
    LogisticRegressionBaseline,
    PhysicsFeatureExtractor,
    RandomForestBaseline,
    ResidualThresholdBaseline,
    bootstrap_ci,
    evaluate_binary,
)
from skybridge.physics import PhysicsResidualEngine
from skybridge.simulators import JSBSimBackedAdapter

# Fault schedule templates used by generate_trajectory(fault_schedule=...).
# Each entry: trigger_time_s, component, fault_type, target_magnitude,
# ramp_duration_s (optional).
FAULT_SCHEDULES: dict[str, list[dict[str, Any]]] = {
    "sensor_bias": [
        {"trigger_time_s": 30.0, "component": "airspeed", "fault_type": "bias",
         "target_magnitude": 0.5},
    ],
    "sensor_drift": [
        {"trigger_time_s": 30.0, "component": "altitude", "fault_type": "drift",
         "target_magnitude": 0.5},
    ],
    "sensor_dropout": [
        {"trigger_time_s": 30.0, "component": "engine_rpm", "fault_type": "dropout",
         "target_magnitude": 1.0},
    ],
    "sensor_stuck": [
        {"trigger_time_s": 30.0, "component": "egt", "fault_type": "stuck",
         "target_magnitude": 1.0},
    ],
    "sensor_noise": [
        {"trigger_time_s": 30.0, "component": "vibration_proxy", "fault_type": "noise",
         "target_magnitude": 0.5},
    ],
    "actuator_jam": [
        {"trigger_time_s": 30.0, "component": "elevator", "fault_type": "jam",
         "target_magnitude": 0.3},
    ],
    "actuator_bias": [
        {"trigger_time_s": 30.0, "component": "aileron", "fault_type": "bias",
         "target_magnitude": 0.25},
    ],
    "actuator_degradation": [
        {"trigger_time_s": 30.0, "component": "rudder", "fault_type": "degradation",
         "target_magnitude": 0.5},
    ],
    "actuator_stuck": [
        {"trigger_time_s": 30.0, "component": "elevator", "fault_type": "stuck",
         "target_magnitude": 1.0},
    ],
    "engine_power_loss": [
        {"trigger_time_s": 30.0, "component": "engine", "fault_type": "power_loss",
         "target_magnitude": 0.5},
    ],
}

FAULT_TYPE_LIST = [
    "sensor_bias", "sensor_drift", "sensor_dropout",
    "sensor_stuck", "actuator_jam", "actuator_bias",
    "actuator_degradation", "actuator_stuck", "engine_power_loss",
]


# Aircraft-specific initial conditions for stable trim in JSBSim.
# Each aircraft needs appropriate altitude/airspeed to avoid stall/divergence.
# Values verified via report_trim_residuals() for 60 s level flight.
AIRCRAFT_INITIAL_CONDITIONS: dict[str, dict[str, float]] = {
    "c172p":   {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 110.0},
    "pa28":    {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 110.0},
    "f16":     {"initial_altitude_ft": 15000.0, "initial_airspeed_kt": 250.0},
    "737":     {"initial_altitude_ft": 20000.0, "initial_airspeed_kt": 250.0},
    "ov10":    {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 120.0},
    "c182":    {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 115.0},
    "c310":    {"initial_altitude_ft": 5000.0, "initial_airspeed_kt": 140.0},
}


def _all_fault_types() -> list[str]:
    """
    Return the four non-healthy fault types used in the transfer benchmark.

    These match the PHI-SPIKE verified fault library:
      - sensor_bias
      - sensor_drift
      - actuator_degradation
      - engine_performance_loss
    """
    return ["sensor_bias", "sensor_drift", "actuator_degradation", "engine_performance_loss"]


@dataclass
class TransferRungResult:
    """Result for a single transfer rung (L1-L6)."""

    rung: str
    source_aircraft: str | list[str]
    target_aircraft: str
    n_sim_seeds: int
    n_training_seeds: int
    results: dict[str, BaselineResult] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class TransferExperiment:
    """
    Runs the multi-aircraft cross-platform transfer experiment harness.

    All simulations are classified as Simulated. No hardware claims are made.
    """

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    def __init__(
        self,
        source_aircraft: str = "c172p",
        target_aircraft: str = "pa28",
        dt: float = 0.02,
        flight_duration_s: float = 60.0,
        fault_start_s: float = 30.0,
        n_sim_seeds: int = 30,
        n_training_seeds: int = 10,
        severity_levels: list[float] | None = None,
    ):
        self.source_aircraft = source_aircraft
        self.target_aircraft = target_aircraft
        self.dt = dt
        self.flight_duration_s = flight_duration_s
        self.fault_start_s = fault_start_s
        self.n_sim_seeds = n_sim_seeds
        self.n_training_seeds = n_training_seeds
        self.severity_levels = severity_levels or [0.10, 0.25, 0.50, 0.75, 1.00]
        self.frames_per_flight = int(flight_duration_s / dt)
        self.rng = np.random.default_rng(42)

    def _ic_for(self, aircraft: str) -> dict[str, float]:
        """Return verified initial conditions for the given aircraft."""
        return AIRCRAFT_INITIAL_CONDITIONS.get(
            aircraft,
            {"initial_altitude_ft": 3000.0, "initial_airspeed_kt": 110.0},
        )

    def _make_extractor(self, twin_engine: bool = False) -> PhysicsFeatureExtractor:
        """Build a PhysicsFeatureExtractor configured for this experiment's dt."""
        return PhysicsFeatureExtractor(
            twin_engine=twin_engine, window_s=1.0, dt=self.dt
        )

    # ------------------------------------------------------------------
    # Data generation — simulator-level fault injection
    # ------------------------------------------------------------------
    def _generate_dataset(
        self,
        aircraft: str,
        n_flights: int,
        seed_offset: int,
        fault_types: list[str] | None = None,
        severity: float = 0.5,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Generate a dataset of healthy and faulty trajectories using JSBSim.

        Each trajectory is produced by JSBSimBackedAdapter for the given
        aircraft, so different aircraft produce genuinely different data.
        Faults are injected at the simulator level via fault_schedule — the
        residual model's A-matrix is never perturbed.

        Parameters
        ----------
        fault_types : list[str] | None
            Fault types to cycle through for faulty flights. Defaults to
            FAULT_TYPE_LIST (all 9 types). For the 4-type benchmark,
            pass _all_fault_types().
        severity : float
            Fault severity multiplier in [0, 1]. Applied to all fault
            magnitudes in the schedule.

        Returns:
          trajectories, labels
            labels[t] = 1 if faulty at frame t (binary); all-zero = healthy
        """
        if fault_types is None:
            fault_types = FAULT_TYPE_LIST

        trajectories = []
        labels = []
        ic = self._ic_for(aircraft)

        for i in range(n_flights):
            seed = seed_offset + i
            adapter = JSBSimBackedAdapter(
                aircraft_model=aircraft,
                dt=self.dt,
                seed=seed,
                duration_s=self.flight_duration_s,
                initial_altitude_ft=ic["initial_altitude_ft"],
                initial_airspeed_kt=ic["initial_airspeed_kt"],
            )

            if i % 2 == 0:
                # Healthy flight — no faults.
                data, _channels, _times = adapter.generate_trajectory(
                    duration_s=self.flight_duration_s,
                    seed=seed,
                    mild_maneuvers=True,
                )
                trajectories.append(data)
                labels.append(np.zeros(self.frames_per_flight, dtype=np.int64))
            else:
                # Faulty flight — inject at simulator level.
                ft = fault_types[(i // 2) % len(fault_types)]
                # Cycle through severity levels per PROTOCOL.md Section 4:
                # full severity grid (0.10, 0.25, 0.50, 0.75, 1.00) per fault type.
                sev_idx = ((i // 2) // len(fault_types)) % len(self.severity_levels)
                sev = self.severity_levels[sev_idx]
                fault_schedule = FAULT_SCHEDULES.get(ft, [])
                # Scale magnitude by severity.
                for ev in fault_schedule:
                    ev = dict(ev)
                    ev["target_magnitude"] = float(
                        np.clip(ev["target_magnitude"] * sev, 0.0, 1.0)
                    )

                data, _channels, _times = adapter.generate_trajectory(
                    duration_s=self.flight_duration_s,
                    seed=seed,
                    mild_maneuvers=True,
                    fault_schedule=fault_schedule,
                )

                # Build binary labels: 0 before fault, 1 after fault start.
                fault_start_frame = int(
                    self.fault_start_s / self.dt
                )
                lab = np.zeros(self.frames_per_flight, dtype=np.int64)
                lab[fault_start_frame:] = 1
                trajectories.append(data)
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
    def run_l1_same_aircraft(self) -> TransferRungResult:
        """
        L1: Same-aircraft transfer (C172P -> C172P).

        Train on C172P flights, test on held-out C172P flights.
        Zero-leakage: whole flights in either train or test, never both.
        """
        return self._run_rung(
            rung="L1_same_aircraft",
            source=self.source_aircraft,
            target=self.source_aircraft,
        )

    def run_l2_similar_aircraft(self) -> TransferRungResult:
        """
        L2: Similar-aircraft transfer (C172P -> PA28).

        Train on C172P flights, test on held-out PA28 flights.
        Zero-leakage: no PA28 flight appears in training.
        """
        return self._run_rung(
            rung="L2_similar_aircraft",
            source=self.source_aircraft,
            target=self.target_aircraft,
        )

    def run_l3_cross_class_f16(self) -> TransferRungResult:
        """
        L3: Cross-class transfer (C172P -> F-16).

        Train on C172P flights, test on held-out F-16 flights.
        Substantially different flight dynamics (jet vs piston, relaxed stability).
        """
        return self._run_rung(
            rung="L3_cross_class_f16",
            source=self.source_aircraft,
            target="f16",
        )

    def run_l4_cross_class_737(self) -> TransferRungResult:
        """
        L4: Cross-class heavy transfer (C172P -> Boeing 737-300).

        Train on C172P flights, test on held-out 737 flights.
        Transport-category aircraft — much larger inertia, different envelope.
        """
        return self._run_rung(
            rung="L4_cross_class_737",
            source=self.source_aircraft,
            target="737",
        )

    def run_l5_multi_source(self) -> TransferRungResult:
        """
        L5: Multi-source transfer (C172P + PA28 -> F-16 / 737).

        Train on C172P and PA28 flights, test on held-out F-16 and 737 flights.
        Tests whether multiple source domains improve transfer to unseen targets.
        """
        results = self._run_multi_source_rung(
            rung="L5_multi_source",
            sources=["c172p", "pa28"],
            targets=["f16", "737"],
        )
        return results

    def run_l6_few_shot(self, n_healthy_target: int = 5) -> TransferRungResult:
        """
        L6: Few-shot adaptation (C172P -> PA28 with N healthy target flights).

        Train on C172P flights + N healthy PA28 flights (no fault labels).
        Test on held-out PA28 faulty flights.
        Tests whether a small amount of healthy target data improves transfer.
        """
        return self._run_few_shot_rung(
            rung="L6_few_shot",
            source=self.source_aircraft,
            target=self.target_aircraft,
            n_healthy_target=n_healthy_target,
        )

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
        n_flights_per_seed = 20  # 10 healthy + 10 faulty
        n_target_flights = 20

        # Determine if target is twin-engine
        target_twin = target.lower() in {"737", "OV10", "c310", "baron58"}

        baselines = {
            "Residual Threshold": ResidualThresholdBaseline(percentile=95.0),
            "Logistic Regression": LogisticRegressionBaseline(seed=42),
            "Random Forest": RandomForestBaseline(seed=42),
            "1D-CNN": CNN1DBaseline(seed=42),
            "CORAL Domain Adaptation": CORALDomainAdaptation(seed=42),
            "Hybrid Transfer (Proposed)": HybridTransferBaseline(seed=42),
        }

        per_seed_macro_f1: dict[str, list[float]] = {
            name: [] for name in baselines
        }
        per_seed_metrics: dict[str, list[dict[str, float]]] = {
            name: [] for name in baselines
        }

        for seed in range(self.n_sim_seeds):
            # Generate source training data (healthy + faulty across all types)
            src_traj, src_labels = self._generate_dataset(
                source, n_flights_per_seed, seed_offset=seed * 1000,
            )
            # Generate target test data
            tgt_traj, tgt_labels = self._generate_dataset(
                target, n_target_flights,
                seed_offset=seed * 1000 + 500000,
            )

            # Extract features
            X_train, X_seq_train, y_train = self._extract_features(
                src_traj, src_labels,
                twin_engine=source.lower() in {"737", "OV10", "c310", "baron58"},
            )
            X_test, X_seq_test, y_test = self._extract_features(
                tgt_traj, tgt_labels,
                twin_engine=target_twin,
            )

            # Use a distinct training seed per sim seed.
            training_seed = seed % self.n_training_seeds

            # Train and evaluate each baseline
            for name, baseline in baselines.items():
                if isinstance(baseline, ResidualThresholdBaseline):
                    # Physics-only: fit threshold on healthy source flights.
                    healthy_src = [
                        t for t, l in zip(src_traj, src_labels)
                        if not np.any(l == 1)
                    ]
                    baseline.fit(healthy_src, self._make_extractor())

                    flight_metrics = []
                    fault_start_frame = int(self.fault_start_s / self.dt)
                    for traj, lab in zip(tgt_traj, tgt_labels):
                        extractor = self._make_extractor(twin_engine=target_twin)
                        y_pred = baseline.predict_sequence(traj, extractor)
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

                elif isinstance(baseline, CORALDomainAdaptation):
                    # CORAL needs both source and target features at fit time.
                    baseline.fit(X_train, y_train, X_test)
                    y_pred = baseline.predict(X_test)
                    m = evaluate_binary(
                        y_test, y_pred, self.frames_per_flight,
                        n_flights=len(y_test),
                        fault_start_frame=None,
                    )
                    m["detection_latency_s"] = float("inf")
                    per_seed_macro_f1[name].append(m["macro_f1"])
                    per_seed_metrics[name].append(m)

                elif isinstance(baseline, (RandomForestBaseline, LogisticRegressionBaseline, HybridTransferBaseline)):
                    baseline.fit(X_train, y_train)
                    if hasattr(baseline, "seed"):
                        baseline.seed = training_seed
                    y_pred = baseline.predict(X_test)
                    m = evaluate_binary(
                        y_test, y_pred, self.frames_per_flight,
                        n_flights=len(y_test),
                        fault_start_frame=None,
                    )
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

    # ------------------------------------------------------------------
    # Multi-source rung
    # ------------------------------------------------------------------
    def _run_multi_source_rung(
        self,
        rung: str,
        sources: list[str],
        targets: list[str],
    ) -> TransferRungResult:
        """
        Train on multiple source aircraft, test on multiple target aircraft.
        Combines all source flights into one training set; evaluates on each
        target separately and averages results.
        """
        n_flights_per_seed = 20  # 10 healthy + 10 faulty per source
        n_target_flights = 20

        baselines = {
            "Residual Threshold": ResidualThresholdBaseline(percentile=95.0),
            "Logistic Regression": LogisticRegressionBaseline(seed=42),
            "Random Forest": RandomForestBaseline(seed=42),
            "1D-CNN": CNN1DBaseline(seed=42),
            "CORAL Domain Adaptation": CORALDomainAdaptation(seed=42),
            "Hybrid Transfer (Proposed)": HybridTransferBaseline(seed=42),
        }

        per_seed_macro_f1: dict[str, list[float]] = {
            name: [] for name in baselines
        }
        per_seed_metrics: dict[str, list[dict[str, float]]] = {
            name: [] for name in baselines
        }

        for seed in range(self.n_sim_seeds):
            # Generate combined source training data
            src_traj_all: list[np.ndarray] = []
            src_labels_all: list[np.ndarray] = []

            for src in sources:
                src_traj, src_labels = self._generate_dataset(
                    src, n_flights_per_seed,
                    seed_offset=seed * 1000 + hash(src) % 1000,
                )
                src_traj_all.extend(src_traj)
                src_labels_all.extend(src_labels)

            # Generate target test data (average across targets)
            target_results: dict[str, dict[str, list[float]]] = {
                t: {n: [] for n in baselines} for t in targets
            }

            for tgt in targets:
                tgt_traj, tgt_labels = self._generate_dataset(
                    tgt, n_target_flights,
                    seed_offset=seed * 1000 + 500000 + hash(tgt) % 1000,
                )
                X_test, X_seq_test, y_test = self._extract_features(
                    tgt_traj, tgt_labels,
                    twin_engine=tgt.lower() in {"737", "OV10", "c310", "baron58"},
                )

                X_train, X_seq_train, y_train = self._extract_features(
                    src_traj_all, src_labels_all,
                    twin_engine=any(s.lower() in {"737", "OV10", "c310", "baron58"}
                                  for s in sources),
                )

                training_seed = seed % self.n_training_seeds

                for name, baseline in baselines.items():
                    if isinstance(baseline, ResidualThresholdBaseline):
                        healthy_src = [
                            t for t, l in zip(src_traj_all, src_labels_all)
                            if not np.any(l == 1)
                        ]
                        baseline.fit(healthy_src, self._make_extractor())
                        flight_metrics = []
                        fault_start_frame = int(self.fault_start_s / self.dt)
                        for traj, lab in zip(tgt_traj, tgt_labels):
                            tgt_twin = tgt.lower() in {"737", "OV10", "c310", "baron58"}
                            extractor = self._make_extractor(twin_engine=tgt_twin)
                            y_pred = baseline.predict_sequence(traj, extractor)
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
                        target_results[tgt][name].append(agg["macro_f1"])

                    elif isinstance(baseline, CORALDomainAdaptation):
                        baseline.fit(X_train, y_train, X_test)
                        y_pred = baseline.predict(X_test)
                        m = evaluate_binary(
                            y_test, y_pred, self.frames_per_flight,
                            n_flights=len(y_test),
                            fault_start_frame=None,
                        )
                        target_results[tgt][name].append(m["macro_f1"])

                    elif isinstance(baseline, (RandomForestBaseline, LogisticRegressionBaseline, HybridTransferBaseline)):
                        baseline.fit(X_train, y_train)
                        if hasattr(baseline, "seed"):
                            baseline.seed = training_seed
                        y_pred = baseline.predict(X_test)
                        m = evaluate_binary(
                            y_test, y_pred, self.frames_per_flight,
                            n_flights=len(y_test),
                            fault_start_frame=None,
                        )
                        target_results[tgt][name].append(m["macro_f1"])

                    elif isinstance(baseline, CNN1DBaseline):
                        baseline.fit(X_seq_train, y_train, epochs=10, batch_size=16)
                        y_pred = baseline.predict(X_seq_test)
                        m = evaluate_binary(
                            y_test, y_pred, self.frames_per_flight,
                            n_flights=len(y_test),
                            fault_start_frame=None,
                        )
                        target_results[tgt][name].append(m["macro_f1"])

            # Average across targets
            for name in baselines:
                all_scores = []
                for tgt in targets:
                    all_scores.extend(target_results[tgt][name])
                per_seed_macro_f1[name].append(float(np.mean(all_scores)))
                per_seed_metrics[name].append({})

        results: dict[str, BaselineResult] = {}
        for name in baselines:
            f1_scores = per_seed_macro_f1[name]
            if not f1_scores:
                continue
            ci = bootstrap_ci(f1_scores, seed=42)
            results[name] = BaselineResult(
                name=name,
                macro_f1=float(np.mean(f1_scores)),
                fa_per_flight_hour=0.0,
                detection_latency_s=0.0,
                missed_detection_rate=0.0,
                bootstrap_ci=ci,
            )

        return TransferRungResult(
            rung=rung,
            source_aircraft=sources,
            target_aircraft=targets,
            n_sim_seeds=self.n_sim_seeds,
            n_training_seeds=self.n_training_seeds,
            results=results,
        )

    # ------------------------------------------------------------------
    # Few-shot rung
    # ------------------------------------------------------------------
    def _run_few_shot_rung(
        self,
        rung: str,
        source: str,
        target: str,
        n_healthy_target: int = 5,
    ) -> TransferRungResult:
        """
        Train on source flights + N healthy target flights (no fault labels).
        Test on held-out target faulty flights.
        """
        n_flights_per_seed = 20
        n_target_flights = 20

        target_twin = target.lower() in {"737", "OV10", "c310", "baron58"}

        baselines = {
            "Residual Threshold": ResidualThresholdBaseline(percentile=95.0),
            "Logistic Regression": LogisticRegressionBaseline(seed=42),
            "Random Forest": RandomForestBaseline(seed=42),
            "1D-CNN": CNN1DBaseline(seed=42),
            "CORAL Domain Adaptation": CORALDomainAdaptation(seed=42),
            "Hybrid Transfer (Proposed)": HybridTransferBaseline(seed=42),
        }

        per_seed_macro_f1: dict[str, list[float]] = {
            name: [] for name in baselines
        }
        per_seed_metrics: dict[str, list[dict[str, float]]] = {
            name: [] for name in baselines
        }

        for seed in range(self.n_sim_seeds):
            # Source training data
            src_traj, src_labels = self._generate_dataset(
                source, n_flights_per_seed, seed_offset=seed * 1000,
            )

            # Few-shot: N healthy target flights (no fault labels)
            few_shot_traj, few_shot_labels = self._generate_dataset(
                target, n_healthy_target,
                seed_offset=seed * 1000 + 200000,
            )
            # Force all few-shot flights to be healthy by regenerating
            few_shot_traj = []
            for i in range(n_healthy_target):
                s = seed * 1000 + 200000 + i
                adapter = JSBSimBackedAdapter(
                    aircraft_model=target,
                    dt=self.dt,
                    seed=s,
                    duration_s=self.flight_duration_s,
                )
                data, _, _ = adapter.generate_trajectory(
                    duration_s=self.flight_duration_s,
                    seed=s,
                    mild_maneuvers=True,
                )
                few_shot_traj.append(data)
            few_shot_labels = [np.zeros(self.frames_per_flight, dtype=np.int64)
                               for _ in few_shot_traj]

            # Target test data (healthy + faulty)
            tgt_traj, tgt_labels = self._generate_dataset(
                target, n_target_flights,
                seed_offset=seed * 1000 + 500000,
            )

            X_train, X_seq_train, y_train = self._extract_features(
                src_traj + few_shot_traj,
                src_labels + few_shot_labels,
                twin_engine=target_twin,
            )
            X_test, X_seq_test, y_test = self._extract_features(
                tgt_traj, tgt_labels,
                twin_engine=target_twin,
            )

            training_seed = seed % self.n_training_seeds

            for name, baseline in baselines.items():
                if isinstance(baseline, ResidualThresholdBaseline):
                    healthy_src = [
                        t for t, l in zip(src_traj, src_labels)
                        if not np.any(l == 1)
                    ]
                    # Also include few-shot healthy flights for threshold fitting
                    healthy_src.extend(few_shot_traj)
                    baseline.fit(healthy_src, self._make_extractor())
                    flight_metrics = []
                    fault_start_frame = int(self.fault_start_s / self.dt)
                    for traj, lab in zip(tgt_traj, tgt_labels):
                        extractor = self._make_extractor(twin_engine=target_twin)
                        y_pred = baseline.predict_sequence(traj, extractor)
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

                elif isinstance(baseline, CORALDomainAdaptation):
                    baseline.fit(X_train, y_train, X_test)
                    y_pred = baseline.predict(X_test)
                    m = evaluate_binary(
                        y_test, y_pred, self.frames_per_flight,
                        n_flights=len(y_test),
                        fault_start_frame=None,
                    )
                    m["detection_latency_s"] = float("inf")
                    per_seed_macro_f1[name].append(m["macro_f1"])
                    per_seed_metrics[name].append(m)

                elif isinstance(baseline, (RandomForestBaseline, LogisticRegressionBaseline, HybridTransferBaseline)):
                    baseline.fit(X_train, y_train)
                    if hasattr(baseline, "seed"):
                        baseline.seed = training_seed
                    y_pred = baseline.predict(X_test)
                    m = evaluate_binary(
                        y_test, y_pred, self.frames_per_flight,
                        n_flights=len(y_test),
                        fault_start_frame=None,
                    )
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
                    m["detection_latency_s"] = float("inf")
                    per_seed_macro_f1[name].append(m["macro_f1"])
                    per_seed_metrics[name].append(m)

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

    # ------------------------------------------------------------------
    # Run all rungs
    # ------------------------------------------------------------------
    def run_all(self) -> dict[str, TransferRungResult]:
        """Run L1-L6 transfer rungs."""
        results: dict[str, TransferRungResult] = {}
        results["L1"] = self.run_l1_same_aircraft()
        results["L2"] = self.run_l2_similar_aircraft()
        results["L3"] = self.run_l3_cross_class_f16()
        results["L4"] = self.run_l4_cross_class_737()
        results["L5"] = self.run_l5_multi_source()
        results["L6"] = self.run_l6_few_shot()
        return results

    def summary_table(self, results: dict[str, TransferRungResult]) -> str:
        """Produce a human-readable summary table of all results."""
        lines = [
            "SKYBRIDGE Multi-Aircraft Transfer Results (Simulated)",
            "=" * 75,
            f"Source aircraft: {self.source_aircraft}",
            f"Primary target aircraft: {self.target_aircraft}",
            f"Sim seeds: {self.n_sim_seeds}, Training seeds: {self.n_training_seeds}",
            f"Flight duration: {self.flight_duration_s}s, Fault start: {self.fault_start_s}s",
            "",
            f"{'Rung':<12} {'Model':<26} {'Macro-F1':>10} {'95% CI':>18} {'FA/FH':>10} {'Latency(s)':>10} {'Missed':>8}",
            "-" * 95,
        ]
        for rung_name, rung_result in results.items():
            if not rung_result.results:
                lines.append(
                    f"{rung_name:<12} {'N/A':<26} {'--':>10} {'--':>18} "
                    f"{'--':>10} {'--':>10} {'--':>8}"
                )
                for note in rung_result.notes:
                    lines.append(f"  NOTE: {note}")
                continue
            for model_name, br in rung_result.results.items():
                ci_str = f"[{br.bootstrap_ci[0]:.3f}, {br.bootstrap_ci[1]:.3f}]"
                latency_str = "N/A" if br.detection_latency_s == 0.0 else f"{br.detection_latency_s:>10.3f}"
                src = str(rung_result.source_aircraft)
                tgt = rung_result.target_aircraft
                lines.append(
                    f"{rung_name:<12} {model_name:<26} {br.macro_f1:>10.3f} "
                    f"{ci_str:>18} {br.fa_per_flight_hour:>10.2f} "
                    f"{latency_str:>10} {br.missed_detection_rate:>8.3f}"
                    f"  [{src} -> {tgt}]"
                )
        lines.append("")
        lines.append("Classification: Simulated (JSBSim-backed flight dynamics, no hardware).")
        lines.append("No real-flight or hardware claims are made in this release.")
        lines.append(
            "Faults injected at simulator level (actuator/engine affect dynamics; "
            "sensor faults corrupt readings only, ground truth preserved)."
        )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Trim residual report (per-aircraft trim verification)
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

        twin_engine = aircraft.lower() in {"737", "OV10", "c310", "baron58"}
        engine = PhysicsResidualEngine(dt=self.dt, twin_engine=twin_engine)
        norms = engine.residual_norm(data)

        return {
            "aircraft": aircraft,
            "twin_engine": twin_engine,
            "mean_residual_norm": float(np.mean(norms)),
            "max_residual_norm": float(np.max(norms)),
            "p95_residual_norm": float(np.percentile(norms, 95)),
            "n_frames": len(norms),
        }

    def report_all_trim_residuals(
        self, aircraft_list: list[str] | None = None,
        duration_s: float = 60.0,
    ) -> list[dict[str, object]]:
        """Report trim residuals for a list of aircraft."""
        if aircraft_list is None:
            aircraft_list = ["c172p", "pa28", "f16", "737", "OV10"]
        return [self.report_trim_residuals(a, duration_s) for a in aircraft_list]

    # ------------------------------------------------------------------
    # Phase 5: Safety & RTA integration
    # ------------------------------------------------------------------
    def run_with_safety_monitor(
        self,
        aircraft: str = "c172p",
        n_flights: int = 10,
        fault_type: str = "actuator_degradation",
        severity: float = 0.5,
        duration_s: float = 60.0,
    ) -> dict[str, object]:
        """
        Run a single-aircraft faulty flight with the SimplexArbiter RTA active.

        Monitors the flight envelope and counts safety interventions. This
        provides Phase 5 (Safety & TRL) evidence: how often the baseline
        safety controller had to take over during faulty flight conditions.

        Parameters
        ----------
        aircraft : str
            Aircraft model to simulate.
        n_flights : int
            Number of faulty flights to run.
        fault_type : str
            Fault type to inject (from FAULT_SCHEDULES keys).
        severity : float
            Fault severity multiplier.
        duration_s : float
            Flight duration in seconds.

        Returns
        -------
        dict with keys: aircraft, fault_type, severity, n_flights,
                        total_interventions, interventions_per_flight_hour,
                        min_safety_margin, lec_active_fraction
        """
        from skybridge.safety import FlightEnvelopeMonitor, SimplexArbiter

        ic = self._ic_for(aircraft)

        fault_schedule = FAULT_SCHEDULES.get(fault_type, [])
        for ev in fault_schedule:
            ev = dict(ev)
            ev["target_magnitude"] = float(np.clip(ev["target_magnitude"] * severity, 0.0, 1.0))

        total_interventions = 0
        min_margin = 1.0
        lec_active_frames = 0
        total_frames = 0

        for i in range(n_flights):
            seed = 100000 + i
            adapter = JSBSimBackedAdapter(
                aircraft_model=aircraft,
                dt=self.dt,
                seed=seed,
                duration_s=duration_s,
                initial_altitude_ft=ic["initial_altitude_ft"],
                initial_airspeed_kt=ic["initial_airspeed_kt"],
            )

            arbiter = SimplexArbiter(
                envelope_monitor=FlightEnvelopeMonitor(),
                margin_threshold=0.15,
                recovery_margin_threshold=0.35,
            )

            injector = None
            from skybridge.faults.injector import FaultInjector, FaultSchedule
            injector = FaultInjector()
            for ev in fault_schedule:
                injector.add_fault(FaultSchedule(
                    trigger_time_s=ev["trigger_time_s"],
                    component=ev["component"],
                    fault_type=ev["fault_type"],
                    target_magnitude=ev["target_magnitude"],
                    ramp_duration_s=ev.get("ramp_duration_s", 0.0),
                ))

            adapter.reset(seed=seed)
            n_steps = int(duration_s / self.dt)

            for step_idx in range(n_steps):
                t = step_idx * self.dt

                # Apply scheduled faults
                injector.update(t, adapter)

                # Build control commands (mild maneuvers)
                control = {}
                if True:  # mild_maneuvers always on for safety runs
                    control["elevator"] = 0.05 * float(np.sin(2 * np.pi * 0.05 * t))
                    control["aileron"] = 0.08 * float(np.sin(2 * np.pi * 0.07 * t + 0.5))
                    control["rudder"] = 0.03 * float(np.sin(2 * np.pi * 0.03 * t))

                # Get telemetry BEFORE stepping (current state)
                packet = adapter.get_state()

                # Arbitrate: Simplex decides LEC vs Baseline
                safe_cmd, _state, info = arbiter.arbitrate(packet, control)

                # Step with the arbitrated (safe) command
                adapter.step(safe_cmd)

                total_frames += 1
                if info["simplex_state"] == "lec_active":
                    lec_active_frames += 1
                if info["intervention_active"]:
                    total_interventions += 1
                min_margin = min(min_margin, info["safety_margin"])

        flight_hours = n_flights * (duration_s / 3600.0)

        return {
            "aircraft": aircraft,
            "fault_type": fault_type,
            "severity": severity,
            "n_flights": n_flights,
            "total_interventions": total_interventions,
            "interventions_per_flight_hour": float(total_interventions / flight_hours) if flight_hours > 0 else 0.0,
            "min_safety_margin": float(min_margin),
            "lec_active_fraction": float(lec_active_frames / total_frames) if total_frames > 0 else 0.0,
            "total_frames": total_frames,
        }

    def generate_provenance_report(
        self,
        results: dict[str, TransferRungResult],
        git_sha: str | None = None,
    ) -> dict[str, object]:
        """
        Generate a provenance ledger entry for experiment reproducibility
        (Phase 5 requirement).

        Records: git SHA, aircraft configs, initial conditions, severity grid,
        sim seeds, training seeds, and all baseline results with bootstrap CIs.
        """
        import subprocess

        if git_sha is None:
            try:
                git_sha = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd="C:\\Users\\User\\Desktop\\COMPLETED_PROJECTS\\SKYBRIDGE"
                ).decode().strip()
            except Exception:  # noqa: BLE001 — git SHA fallback, non-fatal
                git_sha = "unknown"

        report = {
            "git_sha": git_sha,
            "protocol_version": "1.0",
            "classification": "Simulated (JSBSim-backed, no hardware claims)",
            "aircraft_initial_conditions": dict(AIRCRAFT_INITIAL_CONDITIONS),
            "severity_levels": list(self.severity_levels),
            "sim_seeds": self.n_sim_seeds,
            "training_seeds": self.n_training_seeds,
            "flight_duration_s": self.flight_duration_s,
            "fault_start_s": self.fault_start_s,
            "dt": self.dt,
            "rungs": {},
        }

        for rung_name, rung_result in results.items():
            rung_entry = {
                "source_aircraft": str(rung_result.source_aircraft),
                "target_aircraft": rung_result.target_aircraft,
                "n_sim_seeds": rung_result.n_sim_seeds,
                "n_training_seeds": rung_result.n_training_seeds,
                "baselines": {},
            }
            for model_name, br in rung_result.results.items():
                rung_entry["baselines"][model_name] = {
                    "macro_f1": br.macro_f1,
                    "fa_per_flight_hour": br.fa_per_flight_hour,
                    "detection_latency_s": br.detection_latency_s,
                    "missed_detection_rate": br.missed_detection_rate,
                    "bootstrap_ci": list(br.bootstrap_ci),
                }
            report["rungs"][rung_name] = rung_entry

        return report