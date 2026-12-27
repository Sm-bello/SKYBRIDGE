# CHANGES — Reconciliation Pass (C172X pipeline fixes × C310 generalization)

## What this pass found

The uploaded `PHI-SPIKE-c310-ready.zip` correctly implemented the C310
generalization plumbing described in `CHANGES_twin_piston.md`
(`scripts/aircraft_gate.py`, `training/train_campaign.py --aircraft`
support, real gate verification with `PASS` on all 4 checks). That work
is sound and untouched here.

However, the zip had branched from a **snapshot of the C172X pipeline
before 7 of the 10 fixes** made during the original c172x campaign
(NaN in `snn_membrane_conditioning`/`snn_physics_loss`, torch-version
mismatches, checkpoint-loading bugs, etc.) had been applied — and it
carried **2 more latent bugs** (`EdgeEmulator.step()`,
`training/train_phi_spike.py`) that only surface once you actually run
the affected scripts, which hadn't happened yet in this branch.

Running the C310 campaign as-uploaded would have hit the exact same
crashes/silent failures already diagnosed and fixed for c172x — and,
critically, `robustness/run_robustness.py` and
`baselines/train_baselines.py` had **zero `aircraft` awareness at
all**: running them for a "c310" comparison would have silently
evaluated c172x data/checkpoints while writing output into a
c310-labeled folder.

## Fixes re-applied from the c172x pipeline (7 files)

1. `physics/residual.py`, `models/phi_spike/phi_snn.py`,
   `training/train_campaign.py` — already present in the uploaded zip,
   confirmed intact, untouched here.
2. `robustness/run_robustness.py` — `torch.load(..., weights_only=False)`;
   fixed the hardcoded `quick=True`/small dataset bug in `run_matrix()`.
3. `edge_emulation/streaming_infer.py` — `n_hidden=128` (was 64),
   `window=80` (was 40), checkpoint auto-select by test F1 (was a
   hardcoded nonexistent path), fixed **two** separate 3-value unpacks
   (`run_demo()` and the previously-unpatched `EdgeEmulator.step()`).
4. `verification/run_verification.py` — 4-value unpack fix.
5. `dashboard/server.py` — `n_hidden=128`, checkpoint auto-select,
   4-value unpack, added `json` import.
6. `evaluation/metrics_and_figures.py` — unwraps
   `campaign_summary.json`'s `{"results": ..., "failed_runs": ...}`
   shape.
7. `baselines/train_baselines.py` — matched dataset config
   (`n_clean=40, duration_s=80, sequence_len=80`, was a much smaller
   mismatched config).
8. `training/train_phi_spike.py` (legacy trainer, still referenced in
   `README.md`) — both 3-value unpacks fixed. Not part of the active
   pipeline but left crash-safe for anyone who runs it via the README
   example.

## New: `--aircraft` threading added (2 files, new work this pass)

`train_campaign.py` already had `--aircraft` support. Extended the same
pattern to the two scripts that didn't:

- **`robustness/run_robustness.py`**: added `--aircraft` (default
  `c172x`). Checkpoint auto-discovery now looks in
  `experiments/full_campaign/{aircraft}/` first (falling back to the
  legacy flat `experiments/full_campaign/` path only for `c172x`, to
  stay compatible with your already-completed campaign). Dataset
  regeneration is threaded through the same `--aircraft` value. Default
  `--out-dir` is now `experiments/robustness/{aircraft}`.
- **`baselines/train_baselines.py`**: same pattern — `--aircraft`,
  dataset threading, default `--save-dir` is now
  `experiments/baselines/{aircraft}`.
- **`edge_emulation/streaming_infer.py`** and **`dashboard/server.py`**:
  checkpoint auto-selection now searches
  `experiments/full_campaign/{aircraft}/` (with the same c172x legacy
  fallback), instead of a single hardcoded path.

This means **your existing c172x results are never at risk of being
silently mixed with c310 results** — every script now keys its
checkpoint discovery, dataset cache, and output location off the same
`--aircraft` value, matching the pattern `train_campaign.py` already
established.

## What was NOT changed

- `experiments/prototype_baseline/` — untouched.
- The completed c172x `experiments/full_campaign/` results — untouched
  (legacy flat-path fallback preserves compatibility with them).
- `simulation/aircraft_sim.py`'s `TELEMETRY_CHANNELS` still reads
  unindexed `propulsion/engine/...` properties. On C310 (twin-engine),
  this resolves to one engine only — flagged already in
  `CHANGES_twin_piston.md`, still unresolved, still your decision to
  make before the real campaign (see below).
- `configs/paper_campaign.yaml` still says `aircraft_alt: "f16"` —
  stale from before the C310 pivot. Not consumed by any script (pure
  documentation), so harmless, but worth updating for consistency if
  you ever hand this repo to someone else to read.

## Verified

- All touched files compile clean (`python3 -m py_compile` on all 13
  affected/adjacent files).
- Zero remaining 3-value `model(x, r)`-style unpacks anywhere in the
  repo (full grep sweep).
- `aircraft_gate.py`'s `verification/aircraft_gate_report.json` result
  (PASS, all 4 checks, `resolved_model: c310`) was independently
  spot-checked against the report file, not just the changelog's claim.

## Before you run the real campaign — same open decision as before

The twin-engine channel-indexing gap (`CHANGES_twin_piston.md`'s own
flagged item) is still open: PHI-SPIKE's SNN currently sees one
engine's telemetry on the C310, not both. This didn't block the smoke
test and won't block the real campaign — it will just mean the model
can't use per-engine asymmetry as a signal, even though a twin's real
fault modes often show up as a two-engine *difference*, not a single
value. Decide before the real run whether that's acceptable for your
generalization claim, or whether `TELEMETRY_CHANNELS` needs
`engine[0]`/`engine[1]` variants first.

## Cloud commands (aircraft-aware now, safe to run for c310)

```bash
python -m scripts.aircraft_gate --aircraft twin_piston_generalization

python -m training.train_campaign \
  --epochs 40 --batch-size 32 --device cpu --seeds 0,1,2,3,4 \
  --variants vanilla_snn,snn_physics_loss,snn_membrane_conditioning,snn_temporal_physics,full_phi_spike \
  --n-clean 40 --sequence-len 80 --aircraft c310

python -m evaluation.metrics_and_figures \
  --metrics-dir experiments/full_campaign/c310 --figure-dir experiments/figures/c310

python -m robustness.run_robustness --device cpu --aircraft c310

python -m baselines.train_baselines --aircraft c310
```

All four now correctly isolate c310 from your existing c172x results —
no `--save-dir`/`--out-dir` overrides needed unless you want a custom
path.
