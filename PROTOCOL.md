# SKYBRIDGE Experimental Protocol

**PHI Lab** — Physics Hybrid Integrity Lab, Nigeria
**Project:** SKYBRIDGE — Cross-Platform UAV and Aircraft Simulation-to-Reality Verification Environment
**Version:** 1.0
**Date:** 2026-12-27
**Status:** Draft — for approval before any experiment runs

---

## 1. Research Question

Can a component-specific, physics-informed fault detection and isolation (FDI) architecture trained on one simulation asset (Cessna 172P) transfer with bounded degradation to a different airframe (Piper PA-28) and to real flight data, without retraining on target test data?

**Engineering motivation:** General-aviation fleets operate heterogeneous airframes under one maintenance organization. A digital twin that must be retrained per airframe is not deployable at scale. SKYBRIDGE tests whether physics-constrained features (residuals from a first-order dynamics model, channel-wise normalisation, physical bound violations) enable zero-shot cross-platform transfer.

**Physical assumptions:**
- Aircraft dynamics are locally well-approximated by a first-order discrete linear transition between adjacent telemetry frames (`r_t = x_{t+1} - A x_t`).
- Residuals normalised by channel-specific physical scales are sensitive to incipient faults while remaining stable under nominal maneuvering.
- Engine-family channels (rpm, fuel flow, oil pressure, oil temp, EGT) fail together on a single engine; airframe-level channels (airspeed, altitude, attitude, vibration) are shared.
- JSBSim flight dynamics, after the verified trim fix (`propulsion/set-running = -1` → `do_trim(1)` → control deltas on trim), produce stable nominal trajectories suitable for clean baseline generation.

---

## 2. Tasks and Scope

| Task | Description | In Scope | Out of Scope |
|------|-------------|----------|--------------|
| **T1 Fault Detection** | Binary classification: healthy vs. faulty per telemetry window | ✅ | — |
| **T2 Fault Isolation** | Multi-class: which fault type / which component | ✅ | — |
| **T3 Detection Latency** | Time from fault onset to first positive detection | ✅ | — |
| **T4 RUL Estimation** | Remaining useful life prediction | Only where real degradation data exists (NGAFID track) | Synthetic RUL on pure-simulation runs |
| **T5 Transfer Evaluation** | Source (C172P) → Target (PA28) → Real flight | ✅ | — |

---

## 3. Transfer Ladder

Experiments run in order. Each rung must pass before the next begins.

| Rung | Source | Target | Data | Purpose |
|------|--------|--------|------|---------|
| **L1** | C172P sim | C172P sim | Same airframe, different seeds | Intra-airframe generalization baseline |
| **L2** | C172P sim | PA28 sim | Different airframe, sim-to-sim | Zero-shot cross-platform transfer |
| **L3** | C172P sim + PA28 sim | Real flight (NGAFID C172) | Sim-to-real | Simulation-to-reality verification |
| **L4** | C182 sim | PA28 sim | Second source airframe | Repeatability of transfer across source assets |

**Rule:** No rung may use target test data for training, hyperparameter tuning, or model selection. Target data is held out entirely until final evaluation.

---

## 4. Data Splits (Zero-Leakage)

**Never split by window.** A single flight must appear entirely in train OR entirely in test — never both.

| Split | Criterion | Proportion |
|-------|-----------|------------|
| Train | Whole flights, source airframe only (C172P) | 70% of C172P flights |
| Val | Whole flights, source airframe only (C172P) | 15% of C172P flights |
| Test | Whole flights, target airframe (PA28) | 100% of PA28 flights (held out) |
| Real | Whole flights, real aircraft (NGAFID C172) | All available real flights |

**Leakage test:** Before any experiment, verify that no flight ID appears in more than one split. Fail the experiment if violated.

**Fault severity stratification:** Each split must contain the full severity grid (0.10, 0.25, 0.50, 0.75, 1.00) for each fault type, so severity-dependent performance is measurable.

---

## 5. Metrics

All metrics computed per fault type and macro-averaged across fault types.

| Metric | Definition | Target |
|--------|------------|--------|
| **Macro-F1** | Unweighted mean of per-class F1 scores | ≥ 0.85 on L1; ≥ 0.70 on L2 |
| **False Alarms per Flight Hour (FA/FH)** | False positive detections divided by total flight hours | ≤ 0.5 FA/FH |
| **Detection Latency** | Median seconds from fault onset (ground-truth start_idx) to first positive detection | ≤ 5.0 s (at dt=0.02, ≤ 250 frames) |
| **Missed Detections** | Faulty windows never detected within 10 s of onset | ≤ 10% of faulty trajectories |
| **Transfer Gap** | `|Metric_source − Metric_target|` | ≤ 0.15 absolute for Macro-F1 |
| **Generalization Gap** | `RMSE_target − RMSE_source` | ≤ 0.05 absolute |

---

## 6. Baselines

Every experiment must compare the proposed architecture against these baselines, implemented identically (same data splits, same seeds, same evaluation harness):

| Baseline | Description |
|----------|-------------|
| **Residual Threshold** | Physics-only: flag when `||r_t|| > threshold` (threshold from val split, 95th percentile of healthy residuals) |
| **Random Forest** | 100 trees, max depth 10, class weight balanced, sklearn `RandomForestClassifier` |
| **1D-CNN** | Three conv1d layers + global average pooling + dense, ReLU, Adam |
| **CNN-LSTM** | Two conv1d layers → LSTM → dense, for temporal fault evolution |
| **CORAL or DANN** | Domain-adaptation baseline (one chosen, not both) to bound the value of domain alignment |

**Proposed architecture:** PhysicsResidualEngine features → channel-wise normalisation → physical bound violations → temporal consistency → lightweight classifier (logistic regression or small MLP). Justification: component-specific, physics-grounded, real-time feasible (no heavy sequence model per frame).

---

## 7. Statistics and Reproducibility

| Requirement | Specification |
|-------------|---------------|
| **Simulation seeds** | 30+ distinct seeds per configuration |
| **Training seeds** | 10+ distinct weight initialisations per model |
| **Confidence intervals** | Bootstrap 95% CI (1000 resamples) on all headline metrics |
| **Random state** | Fixed seed per experiment run, logged in provenance ledger |
| **Regeneration** | One command regenerates all tables/figures from raw telemetry |
| **Hardware** | Latency measured on named hardware (not WCET — see Rule 7 in agent prompt) |

**Reproducibility checklist (must all be true before results are reported):**
- [ ] Git commit SHA recorded in provenance ledger
- [ ] All hyperparameters logged
- [ ] Data splits fixed and leakage-tested
- [ ] 30+ simulation seeds completed
- [ ] 10+ training seeds completed
- [ ] Bootstrap CIs computed
- [ ] Tables/figures regenerated by one command
- [ ] No target test data used in training or tuning

---

## 8. Success / Failure Criteria (Stated Before Any Result)

| Criterion | Pass Threshold | Failure Mode |
|-----------|---------------|--------------|
| L1 Macro-F1 | ≥ 0.85 | Architecture fails on same-airframe — do not proceed to L2 |
| L2 Macro-F1 | ≥ 0.70 | Transfer gap too large; revisit feature set or add domain adaptation |
| L2 FA/FH | ≤ 0.5 | Excess false alarms; tune threshold or add temporal smoothing |
| L2 Detection Latency | ≤ 5.0 s | Latency too high for real-time intervention; simplify feature pipeline |
| L3 Real-flight correlation | p < 0.05 (sim residual vs. real fault label) | Sim-to-real gap unbridgeable with current feature set |
| Any rung leakage violation | 0 allowed | Experiment invalidated; restart with corrected splits |

---

## 9. Related Work

| Reference | Type | Relevance to SKYBRIDGE | Gap SKYBRIDGE Addresses |
|-----------|------|----------------------|------------------------|
| **RflyMAD** | Multirotor fault dataset (SIL/HIL/real) | Multirotor fault taxonomy; hardware-in-loop validation | Fixed-wing general aviation, not multirotor |
| **ALFA** | Fixed-wing UAV fault dataset | Real flight fault data from an actual fixed-wing UAV; closest to SKYBRIDGE target | No public cross-platform transfer study |
| **NGAFID** | Real Cessna 172 flight data | General-aviation real-flight anchor | Flights annotated before/after maintenance (not fault-labeled); used for healthy-flight validation only |
| **General-aviation digital twins** | Industry practice | Per-airframe digital twin deployment | SKYBRIDGE tests zero-shot cross-airframe transfer |

**Distinction:** SKYBRIDGE is simulation-first with real-flight validation (L3). It does not claim hardware validation without measured execution performance (PHI Lab Rule 4).

---

## 10. Experiment Execution Order

1. Write and approve this protocol (Phase 2 — current step)
2. Implement baselines and proposed architecture (Phase 4 prep)
3. Generate clean trajectories per aircraft envelope (c172x: 2500–3700 ft / 95–119 kt; pa28: 1500–3000 ft / 75–90 kt; c182: verified range from CHANGES_c182_lif_fix.md)
4. Inject faults per severity grid; generate labelled dataset
5. Run L1 (same airframe) — must pass before L2
6. Run L2 (cross-platform sim-to-sim)
7. Run L3 (sim-to-real on NGAFID healthy flights + real fault data if available)
8. Run L4 (c182 → pa28 repeatability)
9. Compile results with bootstrap CIs; compare against success criteria
10. Document limitations; proceed to Phase 5 (RTA/TRL evidence)

---

## 11. Limitations (Stated Upfront)

- JSBSim c310 cannot be trimmed in the current build (see `docs/verified_physics/c172x/CHANGES_trim_fix_pass.md`); twin-engine results limited to c172x single-engine and pa28/c182 single-engine.
- Real-flight fault labels are not available in NGAFID (healthy flights only); L3 measures healthy-flight residual distribution, not fault detection on real faults.
- Latency measured on named hardware, not WCET (per PHI Lab Rule 7).
- No claim of ASTM F3269 compliance; architecture is "informed by" safety standards, not certified against them.

---

## Approval

This protocol must be approved before any experiment runs. Approval confirms:
- Data splits satisfy the zero-leakage rule
- Success/failure criteria are fixed before results
- Baselines are implemented and ready

**Approver:** ________________________ **Date:** ___________
