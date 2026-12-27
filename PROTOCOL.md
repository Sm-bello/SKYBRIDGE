# SKYBRIDGE Experimental Protocol

**PHI Lab** — Physics Hybrid Integrity Lab, Nigeria
**Project:** SKYBRIDGE — Cross-Platform UAV and Aircraft Simulation-to-Reality Verification Environment
**Version:** 1.1
**Date:** 2026-12-28
**Status:** Draft — for approval before any experiment runs

---

## 1. Research Question

Can component-specific, physics-informed fault detection and isolation (FDI) architectures trained on one simulation asset (Cessna 172P) transfer with bounded degradation to different airframes (Piper PA-28, F-16, Boeing 737, OV-10) and to real flight data, without retraining on target test data?

**Engineering motivation:** General-aviation and mixed fleets operate heterogeneous airframes under one maintenance organization. A digital twin that must be retrained per airframe is not deployable at scale. SKYBRIDGE tests whether physics-constrained features (residuals from a first-order dynamics model, channel-wise normalisation, physical bound violations) enable zero-shot cross-platform transfer.

**Physical assumptions:**
- Aircraft dynamics are locally well-approximated by a first-order discrete linear transition between adjacent telemetry frames (`r_t = x_{t+1} - A x_t`).
- Residuals normalised by channel-specific physical scales are sensitive to incipient faults while remaining stable under nominal maneuvering.
- Engine-family channels (rpm, fuel flow, oil pressure, oil temp, EGT) fail together on a single engine; airframe-level channels (airspeed, altitude, attitude, vibration) are shared.
- JSBSim flight dynamics, after the verified trim fix (`propulsion/set-running = -1` → `do_trim(1)` → control deltas on trim), produce stable nominal trajectories suitable for clean baseline generation.
- All aircraft are trim-verified via `report_trim_residuals()` before inclusion in experiments.

---

## 2. Tasks and Scope

| Task | Description | In Scope | Out of Scope |
|------|-------------|----------|--------------|
| **T1 Fault Detection** | Binary classification: healthy vs. faulty per telemetry window | ✅ | — |
| **T2 Fault Isolation** | Multi-class: which fault type / which component | ✅ | — |
| **T3 Detection Latency** | Time from fault onset to first positive detection | ✅ | — |
| **T4 RUL Estimation** | Remaining useful life prediction | Only where real degradation data exists (NGAFID track) | Synthetic RUL on pure-simulation runs |
| **T5 Transfer Evaluation** | Source (C172P) → Target (PA28/F-16/737/OV10) → Real flight | ✅ | — |
| **T6 Safety & RTA** | Runtime Assurance via Simplex arbiter + envelope monitoring | ✅ | — |

---

## 3. Aircraft Fleet (Phase 1)

| Aircraft | Role | JSBSim Model | Trim Verified | Initial Conditions |
|----------|------|-------------|---------------|-------------------|
| Cessna 172P | Baseline training | c172p | ✅ | 3000 ft, 110 kt |
| Piper PA-28 | Near-domain transfer | pa28 | ✅ | 3000 ft, 110 kt |
| F-16 Fighting Falcon | Cross-class (jet vs piston) | f16 | ✅ | 15000 ft, 250 kt |
| Boeing 737-300 | Cross-class heavy (transport) | 737 | ✅ | 20000 ft, 250 kt |
| OV-10 Bronco | Twin-turboprop STOL | OV10 | ✅ | 3000 ft, 120 kt |

All aircraft models verified stable for 60 s level flight via `report_trim_residuals()`. Twin-engine aircraft (737, OV10) use 18-channel telemetry; single-engine (c172p, pa28, f16) use 12-channel.

---

## 4. Transfer Ladder

Experiments run in order. Each rung must pass before the next begins.

| Rung | Source | Target | Data | Purpose |
|------|--------|--------|------|---------|
| **L1** | C172P sim | C172P sim | Same airframe, different seeds | Intra-airframe generalization baseline |
| **L2** | C172P sim | PA28 sim | Different airframe, sim-to-sim | Zero-shot cross-platform transfer |
| **L3** | C172P sim | F-16 sim | Jet vs piston, sim-to-sim | Cross-class transfer |
| **L4** | C172P sim | 737 sim | Transport-category, sim-to-sim | Heavy cross-class transfer |
| **L5** | C172P + PA28 sim | F-16 / 737 sim | Multi-source transfer | Multiple source domains |
| **L6** | C172P sim | PA28 sim | N healthy target flights, no fault labels | Few-shot adaptation |

**Rule:** No rung may use target test data for training, hyperparameter tuning, or model selection. Target data is held out entirely until final evaluation.

---

## 5. Fault Injection Laboratory (Phase 2)

Faults are injected at the *simulator level* via `JSBSimBackedAdapter.inject_fault()`:
- **Actuator faults** (elevator, aileron, rudder): jam, bias, degradation, stuck — modify control inputs before they reach JSBSim, so flight dynamics become faulty.
- **Engine faults**: power_loss — reduces throttle effectiveness before it reaches JSBSim.
- **Sensor faults** (airspeed, altitude, pitch, roll, yaw_rate, engine_rpm, throttle, fuel_flow, oil_pressure, oil_temp, egt, vibration_proxy): bias, drift, dropout, stuck, noise — corrupt telemetry readings only; underlying physics preserved as ground truth.

**Fault severity grid (PROTOCOL.md Section 4):** Each split contains the full grid (0.10, 0.25, 0.50, 0.75, 1.00) for each fault type, so severity-dependent performance is measurable.

**Ground truth:** The simulator retains both true physical state and corrupted measurements. `_true_telemetry` preserves uncorrupted state for validation.

---

## 6. Data Splits (Zero-Leakage)

**Never split by window.** A single flight must appear entirely in train OR entirely in test — never both.

| Split | Criterion | Proportion |
|-------|-----------|------------|
| Train | Whole flights, source airframe only | 70% of source flights |
| Val | Whole flights, source airframe only | 15% of source flights |
| Test | Whole flights, target airframe | 100% of target flights (held out) |
| Real | Whole flights, real aircraft (NGAFID) | All available real flights |

**Leakage test:** Before any experiment, verify that no flight ID appears in more than one split. Fail the experiment if violated.

**Fault severity stratification:** Each split must contain the full severity grid (0.10, 0.25, 0.50, 0.75, 1.00) for each fault type.

**Simulation seeds:** 30+ distinct seeds per configuration.
**Training seeds:** 10+ distinct weight initialisations per model.

---

## 7. Metrics

All metrics computed per fault type and macro-averaged across fault types.

| Metric | Definition | Target |
|--------|------------|--------|
| **Macro-F1** | Unweighted mean of per-class F1 scores | ≥ 0.85 on L1; ≥ 0.70 on L2 |
| **False Alarms per Flight Hour (FA/FH)** | False positive detections divided by total flight hours | ≤ 0.5 FA/FH |
| **Detection Latency** | Median seconds from fault onset to first positive detection | ≤ 5.0 s (at dt=0.02, ≤ 250 frames) |
| **Missed Detections** | Faulty windows never detected within 10 s of onset | ≤ 10% of faulty trajectories |
| **Transfer Gap** | \|Metric_source − Metric_target\| | ≤ 0.15 absolute for Macro-F1 |
| **Generalization Gap** | RMSE_target − RMSE_source | ≤ 0.05 absolute |
| **Safety Interventions** | Simplex arbiter interventions per flight hour | Reported, no threshold (TRL evidence) |
| **Min Safety Margin** | Minimum envelope margin during faulty flight | Reported, no threshold (TRL evidence) |

---

## 8. Baselines

Every experiment must compare the proposed architecture against these baselines, implemented identically (same data splits, same seeds, same evaluation harness):

| Baseline | Description |
|----------|-------------|
| **Residual Threshold** | Physics-only: flag when `\|r_t\| > threshold` (threshold from val split, 95th percentile of healthy residuals) |
| **Logistic Regression** | NumPy-only, L2-regularized, gradient descent |
| **Random Forest** | 100 trees, max depth 10, class weight balanced, scikit-learn |
| **1D-CNN** | Three conv1d layers + global average pooling + dense, ReLU, Adam, PyTorch |
| **CORAL Domain Adaptation** | Correlation alignment of source/target covariance, NumPy only |
| **Hybrid Transfer (Proposed)** | PhysicsResidualEngine features → channel-wise normalisation → physical bound violations → temporal consistency → logistic regression with source normalisation. Component-specific, physics-grounded, real-time feasible. |

**Proposed architecture justification:** Physics-informed residuals capture aircraft-specific dynamics; source normalisation reduces cross-aircraft feature shift; lightweight classifier enables real-time deployment. Uncertainty via bootstrap 95% CI on macro-F1.

---

## 9. Safety & Runtime Assurance (Phase 5)

The **SimplexArbiter** provides Runtime Assurance (RTA):
- **FlightEnvelopeMonitor**: Monitors alpha (stall), load factor (structural), airspeed (Vne/Vso), attitude (bank/pitch) limits.
- **ControlBarrierFilter**: CBF QP-style safety filter for pitch/AoA limits.
- **SimplexArbiter**: Arbitrates between experimental LEC and verified baseline controller; intervenes when envelope margin drops below threshold.

Safety metrics are reported alongside detection metrics but carry no pass/fail threshold — they provide TRL (Technology Readiness Level) evidence for simulation testbed validation.

---

## 10. Statistics and Reproducibility

| Requirement | Specification |
|-------------|---------------|
| **Simulation seeds** | 30+ distinct seeds per configuration |
| **Training seeds** | 10+ distinct weight initialisations per model |
| **Confidence intervals** | Bootstrap 95% CI (1000 resamples) on all headline metrics |
| **Random state** | Fixed seed per experiment run, logged in provenance ledger |
| **Regeneration** | One command regenerates all tables/figures from raw telemetry |
| **Hardware** | Latency measured on named hardware (not WCET) |

**Reproducibility checklist (must all be true before results are reported):**
- [ ] Git commit SHA recorded in provenance ledger
- [ ] All hyperparameters logged
- [ ] Data splits fixed and leakage-tested
- [ ] 30+ simulation seeds completed
- [ ] 10+ training seeds completed
- [ ] Bootstrap CIs computed
- [ ] Tables/figures regenerated by one command
- [ ] No target test data used in training or tuning
- [ ] All aircraft trim-verified before experiments
- [ ] Safety intervention metrics reported

---

## 11. Success / Failure Criteria (Stated Before Any Result)

| Criterion | Pass Threshold | Failure Mode |
|-----------|---------------|--------------|
| L1 Macro-F1 | ≥ 0.85 | Architecture fails on same-airframe — do not proceed to L2 |
| L2 Macro-F1 | ≥ 0.70 | Transfer gap too large; revisit feature set or add domain adaptation |
| L2 FA/FH | ≤ 0.5 | Excess false alarms; tune threshold or add temporal smoothing |
| L2 Detection Latency | ≤ 5.0 s | Latency too high for real-time intervention; simplify feature pipeline |
| L3 Cross-class (F-16) Macro-F1 | ≥ 0.60 | Jet dynamics too dissimilar; revisit physics features |
| L4 Cross-class heavy (737) Macro-F1 | ≥ 0.55 | Transport dynamics too dissimilar; revisit feature set |
| L5 Multi-source Macro-F1 | ≥ L3/L4 individual | Multi-source does not improve over single-source |
| L6 Few-shot Macro-F1 | ≥ L2 without few-shot | Healthy target data does not improve transfer |
| Any rung leakage violation | 0 allowed | Experiment invalidated; restart with corrected splits |

---

## 12. Related Work

| Reference | Type | Relevance to SKYBRIDGE | Gap SKYBRIDGE Addresses |
|-----------|------|----------------------|------------------------|
| **RflyMAD** | Multirotor fault dataset (SIL/HIL/real) | Multirotor fault taxonomy; hardware-in-loop validation | Fixed-wing general aviation, not multirotor |
| **ALFA** | Fixed-wing UAV fault dataset | Real flight fault data from an actual fixed-wing UAV; closest to SKYBRIDGE target | No public cross-platform transfer study |
| **NGAFID** | Real Cessna 172 flight data | General-aviation real-flight anchor | Flights annotated before/after maintenance (not fault-labeled); used for healthy-flight validation only |
| **General-aviation digital twins** | Industry practice | Per-airframe digital twin deployment | SKYBRIDGE tests zero-shot cross-airframe transfer |

**Distinction:** SKYBRIDGE is simulation-first with real-flight validation (L3-L6). It does not claim hardware validation without measured execution performance (PHI Lab Rule 4).

---

## 13. Limitations (Stated Upfront)

- All results are **Simulated** (JSBSim-backed flight dynamics, no hardware). No real-flight or hardware claims are made.
- JSBSim aircraft models are engineering approximations from public data; not certified flight models.
- Twin-engine results limited to 737 and OV10; c310 trim verification pending.
- Real-flight fault labels are not available in NGAFID (healthy flights only); real-flight validation measures healthy-flight residual distribution, not fault detection on real faults.
- Latency measured on named hardware, not WCET (per PHI Lab Rule 7).
- No claim of ASTM F3269 compliance; architecture is "informed by" safety standards, not certified against them.
- The hybrid architecture is **Proposed** — not yet validated against success criteria pending full experiment execution.

---

## 14. Experiment Execution Order

1. Write and approve this protocol (Phase 2 — current step)
2. Implement baselines and proposed architecture (Phase 4 prep)
3. Generate clean trajectories per aircraft envelope (verified ICs in Section 3)
4. Inject faults per severity grid; generate labelled dataset
5. Run L1 (same airframe) — must pass before L2
6. Run L2 (cross-platform sim-to-sim: PA28)
7. Run L3 (cross-class: F-16)
8. Run L4 (cross-class heavy: 737)
9. Run L5 (multi-source: C172P + PA28 → F-16 / 737)
10. Run L6 (few-shot: C172P → PA28 with N healthy flights)
11. Run safety/RTA integration (SimplexArbiter monitoring)
12. Compile results with bootstrap CIs; compare against success criteria
13. Document limitations; proceed to Phase 5 (RTA/TRL evidence)
14. Archive results, configurations, and provenance for reproducibility

---

## 15. Approval

This protocol must be approved before any experiment runs. Approval confirms:
- Data splits satisfy the zero-leakage rule
- Success/failure criteria are fixed before results
- Baselines are implemented and ready
- Aircraft fleet and initial conditions are verified

**Approver:** ________________________ **Date:** ___________
