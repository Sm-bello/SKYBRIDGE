# Trim-fix reconciliation pass

Verified against a live 60s JSBSim run (not just claimed) for both c172x and c310.

## Fixed, confirmed working

**`simulation/aircraft_sim.py` — two stacked bugs, both root-caused and fixed:**

1. Engine never actually started. `propulsion/engine/set-running` is not a
   real JSBSim property -- the write silently succeeds but reads back
   `0.0`. Real property: `propulsion/set-running = -1` (all engines).
   Without a running engine, `do_trim()` has no thrust to balance and
   fails every time.

2. Trim solution was discarded on the first control input. `step()` was
   setting `fcs/elevator-cmd-norm` etc directly to the raw perturbation
   value instead of adding it to the trim solution. Fixed: `_init_fdm()`
   now captures `_trim_elev` / `_trim_ail` / `_trim_rud` / `_trim_thr`
   (list of 2 for twin-engine) right after `do_trim(1)`, and `step()`
   applies all `control` dict values as DELTAS on top of that baseline.
   `generate_trajectory()`'s default `throttle_cmd` absolute-override was
   removed in favor of holding at trim (delta 0.0) unless overridden.

**Verified: c172x, 60s run, seed=0**
```
t=0   alt=3000.0  pitch=0.4   roll=-0.1  kt=110.0
t=10  alt=2946.1  pitch=-3.2  roll=4.8   kt=113.8
t=20  alt=2901.0  pitch=1.2   roll=14.3  kt=114.7
t=30  alt=2945.9  pitch=1.8   roll=-4.7  kt=109.0
t=40  alt=2934.1  pitch=-1.6  roll=-6.9  kt=110.5
t=50  alt=2882.7  pitch=-0.2  roll=10.4  kt=113.4
t=59  alt=2889.9  pitch=0.7   roll=-6.6  kt=111.1
```
Stable mild-maneuvering flight, no tumble, altitude/attitude stay in a
physically sane band around the trim point for the full duration.

## NOT fixed -- open blocker, needs a decision before use

**c310 cannot be trimmed at all in this JSBSim build.** Swept 8
altitude/airspeed combinations (2000-6000ft, 110-160kt) x 2 trim modes
(tFull, tLongitudinal) -- every attempt fails with
`"Sorry, udot doesn't appear to be trimmable"`. Fuel load confirmed
symmetric (225/225 lbs both main tanks), so that's not the cause. This
appears to be a genuine limitation of the bundled c310 aerodynamic/
propulsion model (self-flagged `BETA... probably will not fly as
expected` -- c172x has the same banner but trims fine; c310 does not).

Telemetry generated for c310 before this is resolved is NOT valid nominal
flight data -- do not train on it. See conversation log for options
(different JSBSim version's c310 XML, documented non-equilibrium IC as a
fallback, or dropping c310 for a different twin-engine candidate).

## Second pass: per-aircraft envelope gap (found while prepping pa28/c182 for cloud)

`datasets/factory.py::generate_clean_trajectories()` was generating initial
conditions from ONE hardcoded range (2500-3700ft / 95-119kt) regardless of
`aircraft`. That range was implicitly tuned for c172x. For pa28 (verified
trim envelope: 1500-3000ft / 75-90kt), every single one of those airspeeds
(95-119kt) is outside pa28's working range -- every trajectory would have
failed to trim.

Worse: nothing checked `_trimmed_ok` or sanity-bounded pitch/roll before
appending a trajectory to the "clean" dataset, so a failed/diverged
trajectory would have gone in silently.

Fixed both together:
- Added an `ENVELOPES` lookup keyed by aircraft (c172x unchanged, c182 and
  pa28 added from this session's verified ranges). Unlisted aircraft fall
  back to the original c172x range (no behavior change for existing use).
- Added a validity gate: skip any trajectory where `sim._trimmed_ok` is
  False, or where max|pitch| > 30 deg or max|roll| > 45 deg despite trim
  succeeding. Retries with a new seed/IC within the envelope, up to 4x
  the requested count, and prints a warning if it still comes up short.

Verified: `generate_clean_trajectories(n_traj=10, aircraft='pa28')` and
`aircraft='c182'` both now return 10/10 valid trajectories, shape (1500, 12).
