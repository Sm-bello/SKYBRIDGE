#!/usr/bin/env python3
"""
SKYBRIDGE — All-Phase Experiment Runner

Executes the complete 6-rung multi-aircraft transfer benchmark:
  L1  Same-aircraft:        C172P → C172P
  L2  Similar-aircraft:     C172P → PA-28
  L3  Cross-class:          C172P → F-16
  L4  Cross-class heavy:    C172P → Boeing 737
  L5  Multi-source:         C172P + PA-28 → F-16 / 737
  L6  Few-shot adaptation:  C172P → PA-28 with N healthy target flights

Also runs safety monitoring (Phase 5) and generates provenance reports.

Usage:
    python scripts/run_all_phases.py [--rungs L1,L2,L3,L4,L5,L6]
                                     [--sim-seeds 30]
                                     [--training-seeds 10]
                                     [--fast]

--fast uses reduced seeds (sim=5, training=3) for smoke testing only.

PHI Lab Classification: All results are Simulated (JSBSim-backed).
No hardware or real-flight claims are made.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skybridge.experiments.transfer_experiment import TransferExperiment


RUNGS = {
    "L1": ("c172p", "c172p", "same_aircraft"),
    "L2": ("c172p", "pa28", "similar_aircraft"),
    "L3": ("c172p", "f16", "cross_class"),
    "L4": ("c172p", "737", "cross_class_heavy"),
    "L5": (("c172p", "pa28"), ("f16", "737"), "multi_source"),
    "L6": ("c172p", "pa28", "few_shot"),
}

REQUIREMENTS = {
    "L1": 0.85,
    "L2": 0.70,
    "L3": 0.60,
    "L4": 0.55,
    "L5": 0.55,
    "L6": 0.70,  # Few-shot on PA-28 target, no target fault labels
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SKYBRIDGE all-phase experiment runner")
    parser.add_argument(
        "--rungs",
        default="L1,L2,L3,L4,L5,L6",
        help="Comma-separated rungs to run (default: all)",
    )
    parser.add_argument(
        "--sim-seeds",
        type=int,
        default=30,
        help="Number of simulation seeds per configuration",
    )
    parser.add_argument(
        "--training-seeds",
        type=int,
        default=10,
        help="Number of training seeds per model",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Smoke test: 5 sim seeds, 3 training seeds",
    )
    return parser.parse_args()


def run_rung(rung_id: str, source, targets, sim_seeds: int, training_seeds: int) -> dict:
    print(f"\n{'=' * 70}")
    print(f"RUNG {rung_id}")
    print(f"{'=' * 70}")

    exp = TransferExperiment(
        source_aircraft=source[0] if isinstance(source, tuple) else source,
        target_aircraft=targets[0] if isinstance(targets, tuple) else targets,
        flight_duration_s=60.0,
        sim_seeds=sim_seeds,
        training_seeds=training_seeds,
        dt=0.02,
        severity_levels=[0.10, 0.25, 0.50, 0.75, 1.00],
    )

    if rung_id == "L5":
        results = exp.run_multi_source_rung(
            source_aircrafts=list(source),
            target_aircrafts=list(targets),
        )
    elif rung_id == "L6":
        results = exp.run_few_shot_rung(
            source_aircraft=source,
            target_aircraft=targets,
            n_healthy_target_flights=5,
        )
    else:
        results = exp.run_rung(
            source_aircraft=source,
            target_aircraft=targets,
        )

    return results


def main() -> int:
    args = parse_args()
    rungs_to_run = [r.strip() for r in args.rungs.split(",")]

    sim_seeds = 5 if args.fast else args.sim_seeds
    training_seeds = 3 if args.fast else args.training_seeds

    print("=" * 70)
    print("SKYBRIDGE Multi-Aircraft Transfer Benchmark")
    print(f"Started: {datetime.now().isoformat()}")
    print(f"Sim seeds: {sim_seeds}, Training seeds: {training_seeds}")
    print(f"Rungs: {rungs_to_run}")
    print(f"Classification: Simulated (JSBSim-backed)")
    print(f"PHI Lab v1.1")
    print("=" * 70)

    all_results = {}
    pass_fail = {}

    for rung_id in rungs_to_run:
        if rung_id not in RUNGS:
            print(f"\nSKIP: unknown rung '{rung_id}'")
            continue

        source, targets, _ = RUNGS[rung_id]
        results = run_rung(rung_id, source, targets, sim_seeds, training_seeds)
        all_results[rung_id] = results

        # Extract macro-F1 for pass/fail check
        macro_f1 = results.get("macro_f1")
        threshold = REQUIREMENTS[rung_id]
        passed = macro_f1 is not None and macro_f1 >= threshold
        pass_fail[rung_id] = {
            "macro_f1": macro_f1,
            "threshold": threshold,
            "passed": passed,
        }

        status = "PASS" if passed else "FAIL"
        print(f"\nRung {rung_id}: macro-F1={macro_f1:.4f} threshold={threshold:.2f} -> {status}")

    # Safety monitoring on representative flights
    print("\n" + "=" * 70)
    print("PHASE 5 — Safety Monitoring")
    print("=" * 70)
    exp = TransferExperiment(source_aircraft="c172p", target_aircraft="pa28")
    safety = exp.run_with_safety_monitor(
        aircraft="c172p",
        n_flights=10,
        fault_type="actuator_degradation",
        severity=0.5,
        duration_s=60.0,
    )
    print(f"Interventions: {safety.get('total_interventions')}")
    print(f"Min safety margin: {safety.get('min_safety_margin'):.4f}")
    print(f"LEC active fraction: {safety.get('lec_active_fraction'):.4f}")

    # Provenance report
    provenance = exp.generate_provenance_report(all_results)
    provenance_path = Path("data/provenance_ledger.json")
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    with open(provenance_path, "w") as f:
        json.dump(provenance, f, indent=2, default=str)
    print(f"\nProvenance ledger written to: {provenance_path}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    all_passed = True
    for rung_id in rungs_to_run:
        pf = pass_fail.get(rung_id, {})
        status = "PASS" if pf.get("passed") else "FAIL"
        print(f"  Rung {rung_id}: macro-F1={pf.get('macro_f1'):.4f} "
              f"(threshold={pf.get('threshold'):.2f}) -> {status}")
        if not pf.get("passed"):
            all_passed = False

    print(f"\nOverall: {'ALL PASS' if all_passed else 'SOME FAILURES'}")
    print(f"Classification: Simulated (JSBSim-backed, no hardware claims)")
    print(f"Finished: {datetime.now().isoformat()}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
