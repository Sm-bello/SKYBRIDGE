# CHANGES — Twin-Piston Generalization (Baron58 → c310)

## What was requested
Add a twin-piston airframe (Baron58) as a PHI-SPIKE generalization target
alongside the completed c172x work, ready for a 5-seed × 5-variant cloud
campaign.

## What I found before writing any code
`Baron58` is **not** bundled in the official pip `jsbsim==1.3.1` package —
confirmed directly: `fdm.load_model("Baron58")` fails, no
`aircraft/Baron58/` directory ships with the package. It was also not
found in the JSBSim-Team GitHub repositories I have network access to. It
exists only as third-party FlightGear/FGAddon content, which I did not
fetch — unverified source and licensing, not something I'll silently pull
in and call reproducible.

**Used `c310` (Cessna 310) instead** — officially bundled, twin-piston,
same asymmetric-thrust generalization value Baron58 would have provided.
If you source a real `Baron58.xml` yourself later, drop it into your
local `jsbsim/aircraft/Baron58/`; the code below tries it first
automatically and falls back to `c310` only if it's absent.

## Code changes (2 files)

### `scripts/aircraft_gate.py`
Added a new gate entry:
```python
"twin_piston_generalization": ["Baron58", "c310"],
```
Tries `Baron58` first, falls back to `c310`. The existing
silent-substitution guard (`resolved not in candidates` → fail) already
covers this correctly — no other logic changed.

### `training/train_campaign.py`
`datasets/factory.py::build_datasets()` already accepted an `aircraft`
parameter, but the CLI entrypoint never exposed it — despite `LAUNCH.md`
claiming otherwise. Added:
```
--aircraft NAME     (default: c172x)
```
and made `--save-dir` default to `experiments/full_campaign/{aircraft}`
and the dataset cache to `datasets/{aircraft}` (both previously
hardcoded to the c172x paths) so a new airframe's results and datasets
cannot land in, or silently overwrite, the same folders as the completed
c172x work.

No other files were changed. Nothing under `experiments/prototype_baseline/`
was touched.

## What was actually run and verified in this sandbox (not just read)

1. **Aircraft gate**, `python -m scripts.aircraft_gate --aircraft twin_piston_generalization`:
   `Baron58` correctly failed and fell through to `c310`; all 4 checks
   passed (load_model, trajectory_generation, physics_residual,
   fault_injection_and_encoding). Report: `verification/aircraft_gate_report.json`.

2. **Real end-to-end training smoke run** (not a dry run):
   ```
   python -m training.train_campaign --quick --epochs 1 --seeds 0 \
     --variants vanilla_snn,full_phi_spike --aircraft c310 --n-clean 6 --device cpu
   ```
   Completed with no errors on real `c310` JSBSim telemetry: dataset
   built (2,604 train / 868 val / 1,736 test windows), both variants
   trained, checkpoints and metrics saved under
   `experiments/full_campaign/c310/`. Accuracy (~0.50) and F1 (~0.07)
   are near-random, as expected for 1 epoch on 6 trajectories — this run
   proves the pipeline executes correctly on the new airframe, it is
   **not** a real result and should not be reported as one.

3. **Environment actually installed and confirmed working** in this
   sandbox: `jsbsim==1.3.1`, `torch==2.14.0+cu130` (CPU-compatible;
   pinned `requirements_matched.txt` specifies `torch==2.10.0` — either
   works for this pipeline, no version-specific API was hit), `numpy`,
   `PyYAML`, `matplotlib`, `scikit-learn`, `tqdm`.

## What this does NOT verify

- No multi-seed statistics, no real accuracy/F1 numbers for c310 —
  only pipeline correctness.
- No GPU path tested (ran CPU-only here).
- Twin-engine telemetry completeness: `simulation/aircraft_sim.py`'s
  `TELEMETRY_CHANNELS` reads unindexed JSBSim engine properties
  (`propulsion/engine/...`), which on a twin-engine airframe resolve to
  one engine only. This did not block the smoke run, but it means the
  telemetry the SNN actually sees does not currently distinguish
  per-engine health on a twin — worth deciding whether that's
  acceptable for the generalization claim you want to make, or whether
  `TELEMETRY_CHANNELS` needs per-engine (`engine[0]`, `engine[1]`)
  variants before the real campaign. Not fixed here — flagging it for
  your decision rather than silently choosing for you.

## Cloud campaign command (once you're ready for the real run)

```bash
DEVICE=cpu python -m training.train_campaign \
  --epochs 40 --batch-size 32 --device cpu \
  --seeds 0,1,2,3,4 \
  --variants vanilla_snn,snn_physics_loss,snn_membrane_conditioning,snn_temporal_physics,full_phi_spike \
  --n-clean 40 --sequence-len 80 \
  --aircraft c310 \
  --save-dir experiments/full_campaign/c310
```
Then:
```bash
python -m evaluation.metrics_and_figures \
  --metrics-dir experiments/full_campaign/c310 \
  --figure-dir experiments/figures/c310
python -m robustness.run_robustness --device cpu --out-dir experiments/robustness/c310
```

Run the gate first on whatever cloud instance you use — a fresh
environment is not guaranteed to resolve JSBSim aircraft models
identically to this sandbox:
```bash
python -m scripts.aircraft_gate --aircraft twin_piston_generalization
```
Only proceed to the campaign if it reports `GATE CLEARED`.
