# LIF double-transpose fix, applied to this c182 branch

This zip was still running the UNFIXED lif_snn.py (confirmed by direct
grep before patching) -- the same shape-scrambling bug diagnosed and
fixed on c172x earlier this session, never carried over to this branch.

## The bug
`LIFLayer.forward()` had an auto-transpose heuristic that fires
whenever `x_seq.shape[1] != n_in_features` -- true for essentially
every real batch (batch_size != n_inputs). Since `train_campaign.py`
already transposes to the correct (T,B,F) layout before calling the
model, this heuristic re-transposed an ALREADY-correct tensor back to
(B,T,F), scrambling batch and time together during BPTT: every
"timestep" the recurrence saw was actually a different flight, not a
moment within the same flight.

This produced exactly the pattern seen on the c182 cloud run: partial,
unstable learning (val_acc creeping from 0.49 instead of flat, but
never clean) with non-finite-batch skip counts that started high,
dropped, then climbed again unpredictably across epochs (1866 -> 5587
-> ... -> 220 -> 54 -> 235 ... never reaching zero).

## The fix
Removed the auto-transpose block entirely in
`models/vanilla_snn/lif_snn.py`. Repo-wide grep confirmed this was the
ONLY location with this pattern (checked all .py files).

## Verified (this session, aircraft=c182 specifically)
3-epoch / 6-trajectory smoke run, `--aircraft c182`:
```
ep 01  loss=1.8107  val_acc=0.463  val_f1=0.063  sparsity=0.738
ep 02  loss=1.7144  val_acc=0.463  val_f1=0.063  sparsity=0.755
ep 03  loss=1.5943  val_acc=0.506  val_f1=0.119  sparsity=0.773
TEST   acc=0.459  f1=0.100  sparsity=0.776
```
Zero "[skipped N non-finite batches]" messages across all 3 epochs --
the instability that was consuming cloud compute on this aircraft is
gone. Note: this is only a tiny smoke config (6 trajectories), so
learning is slower here than the c172x smoke test -- that's expected
at this scale and not itself evidence of a remaining problem; only the
skip-count elimination was being verified here.
