# CHANGES — Twin-Engine Channel Indexing (closes the gap from CHANGES_twin_piston.md)

## What was closed

`CHANGES_twin_piston.md` flagged this and left it open; this pass closes
it, across 4 files, additively (nothing about the c172x single-engine
path changed — verified by full-repo compile + a backward-compatibility
test showing `FaultInjector(seed=..)` with no `channel_names` behaves
identically to before).

### `simulation/aircraft_sim.py`
- New `TELEMETRY_CHANNELS_TWIN` (18 channels): 5 shared airframe channels
  + 6 engine-specific channels × 2 engines + vibration_proxy.
- New `TWIN_ENGINE_AIRCRAFT` allowlist (`c310`, `Baron58`) —
  explicit, not runtime-detected. An aircraft not on this list is treated
  as single-engine; fail loud on a real twin you forget to add, rather
  than silently guessing from engine count at runtime.
- `_read_telemetry()` and `step()` now branch on `cfg.is_twin_engine`:
  twin reads/writes explicit `propulsion/engine[0]/...` and
  `propulsion/engine[1]/...` (indexed), not the unindexed path that
  silently resolves to one engine only on a multi-engine airframe.

### `physics/residual.py`
- New `PhysicsResidualEngine(twin_engine=True)` path with its own
  `CHANNEL_IDX_TWIN` (18-dim) and an 18×18 transition matrix. Every
  single-engine coupling coefficient (rpm←throttle, fuel_flow←throttle,
  oil_pressure/oil_temp/egt←rpm) is mirrored independently per engine —
  not shared or averaged — so a fault on one engine produces a residual
  localized to that engine's channels.
- `channel_scales` auto-mirrors from a 12-value single-engine
  `PhysicsConfig` into the 18-value twin layout unless you pass one
  already sized for twin use.
- Default (`twin_engine=False`) path is byte-identical to before.

### `fault_injection/injector.py`
- `FaultInjector` now takes `channel_names=` (defaults to the original
  12-name single-engine list — unspecified means identical behavior to
  before this change).
- `is_twin` auto-detected from whether `engine_rpm_1`/`engine_rpm_2` are
  both present in `channel_names`.
- **The actual scientific point of this work**: for the 3 fault types
  that touch multiple engine-family channels in one event
  (`ACTUATOR_DEGRADATION`, `ENGINE_PERFORMANCE_LOSS`,
  `FUEL_FLOW_ANOMALY`), a single engine is chosen at random *once* per
  fault instance and used consistently across every channel that fault
  touches — so a fault event degrades engine 1's rpm+fuel_flow+egt
  together, never a physically-nonsensical mix of both engines' channels
  in one event. Single-sensor fault types (`SENSOR_BIAS/DRIFT/STUCK`)
  independently pick a random engine per instance for their one target
  sensor.
- `_bias_scale`/`_noise_scale` now key off the physical base channel
  name (stripping any `_1`/`_2` suffix) instead of a positional index,
  so scale values stay physically correct regardless of channel count.
- Fixed a **pre-existing** (not introduced by this change) metadata
  quirk: `spec.channel` for `ACTUATOR_DEGRADATION`/
  `ENGINE_PERFORMANCE_LOSS` was always a meaningless fallback label
  ("oil_pressure") even on the original single-engine schema, since
  those fault types never actually used `channel`/`ch_idx` in their
  effect logic. Now records the actually-affected engine channel, which
  matters more now that per-engine metadata is worth reporting.

### `datasets/factory.py`
- `build_datasets()` now detects `FlightConfig(aircraft=...).is_twin_engine`
  and threads the correct `channel_names`/`twin_engine=` into
  `FaultInjector` and `PhysicsResidualEngine`. Without this, the two
  above would never actually receive twin-engine configuration and would
  crash immediately on 18-channel C310 data (a hard assertion failure in
  the injector, a silent shape mismatch in the residual engine).

## Verified (not just claimed)

```
single-engine channel touched: oil_pressure   (no _1/_2 suffix — unchanged from before)
twin-engine channel touched:   oil_pressure_2
engine_rpm_2 (faulted) changed:    True
engine_rpm_1 (healthy) unchanged:  True
```

Confirmed empirically with synthetic data (pure numpy, no jsbsim/torch
needed for this check) that:
1. Single-engine (c172x) injection behavior is unchanged.
2. Twin-engine injection produces genuinely **asymmetric** fault
   signatures — one engine's channels change, the other's don't — which
   is the entire physical point of doing this work. A symmetric/blended
   fault would have made the twin-engine generalization claim
   meaningless (the model would never see the asymmetric-thrust signal
   that's the actual generalization axis you described).
3. Full-repo `python3 -m py_compile` passes on every `.py` file.

## Still needs a real JSBSim run to confirm

Everything above is verified at the *data-structure and logic* level
with synthetic arrays — it has NOT yet been run through the actual
JSBSim `c310` model to confirm `propulsion/engine[0]/...` and
`propulsion/engine[1]/...` resolve to sane, distinct values (vs. one of
them silently returning the `_get()` fallback default, same class of
risk as the original piston-vs-turbine F-16 property concern).

**Run this before trusting any C310 telemetry**, on the cloud where
JSBSim + the c310 model are actually installed:

```bash
python3 -c "
from simulation.aircraft_sim import AircraftSimulator, FlightConfig
sim = AircraftSimulator(FlightConfig(aircraft='c310', duration_s=10.0))
data, names, times = sim.generate_trajectory(duration_s=10.0, seed=0)
print('shape:', data.shape, '(expect (T, 18))')
print('channels:', names)
import numpy as np
i1, i2 = names.index('engine_rpm_1'), names.index('engine_rpm_2')
print('engine_rpm_1 mean:', data[:, i1].mean())
print('engine_rpm_2 mean:', data[:, i2].mean())
print('identical (BAD if True — means engine[1] silently mirrored engine[0]):',
      np.allclose(data[:, i1], data[:, i2]))
"
```

If the last line prints `True`, `propulsion/engine[1]/...` is not
actually resolving to the second engine on this JSBSim build and the
`_get()` fallback is masking it — same failure mode we already caught
once for the F-16's piston-specific properties. Don't proceed to a full
campaign until this prints `False` with two genuinely different, sane
RPM values.
