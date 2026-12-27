"""
SKYBRIDGE Cross-Platform Verification Benchmark.
Demonstrates:
1. Flight simulation on Cessna 172P and Piper PA-28 under turbulence.
2. Cross-platform domain-shift evaluation (zero-shot transfer analysis).
3. Aerodynamic sensitivity attribution (identifying why transfer degraded).
4. Component-level PHM (landing gear gas leakage & multirotor battery aging).
5. ASTM F3269-17 Simplex Runtime Assurance safety intervention.
6. W3C PROV-O cryptographic provenance record generation and Parquet export.
"""

import json
import os

import skybridge

from skybridge.evaluation.domain_shift import DomainShiftEvaluator
from skybridge.evaluation.phm_benchmark import PHMBenchmarkEvaluator
from skybridge.experiments.campaign import SimulationCampaign, CampaignConfig
from skybridge.faults.injector import FaultSchedule
from skybridge.simulators.component_adapter import OleoStrutAdapter
from skybridge.simulators.jsbsim_adapter import JSBSimAdapter
from skybridge.simulators.multirotor_adapter import MultirotorAdapter


def run_benchmark():
    print("=" * 80)
    print(" SKYBRIDGE: Cross-Platform UAV & Aircraft Verification Environment")
    print("=" * 80)

    output_dir = "data/experiments_output"
    os.makedirs(output_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Cross-Platform Evaluation: Cessna 172P vs Piper PA-28
    # -------------------------------------------------------------------------
    print("\n[1/3] Executing Cross-Platform Evaluation (C172P vs PA-28)...")
    
    # Run C172P Campaign
    sim_c172 = JSBSimAdapter(aircraft_model="c172p", dt=0.02)
    cfg_c172 = CampaignConfig(
        experiment_id="c172p_baseline_campaign",
        duration_s=10.0,
        dt=0.02,
        random_seed=42,
        turbulence_severity="moderate",
        enable_simplex_rta=True
    )
    campaign_c172 = SimulationCampaign(simulator=sim_c172, config=cfg_c172)
    packets_c172 = campaign_c172.run()
    parquet_c172 = os.path.join(output_dir, "c172p_flight.parquet")
    campaign_c172.bus.save_parquet(parquet_c172)
    prov_c172 = campaign_c172.get_provenance_record()

    # Run PA-28 Campaign (Identical Environment & Seed, No Retraining)
    sim_pa28 = JSBSimAdapter(aircraft_model="pa28", dt=0.02)
    cfg_pa28 = CampaignConfig(
        experiment_id="pa28_transfer_eval",
        duration_s=10.0,
        dt=0.02,
        random_seed=42,
        turbulence_severity="moderate",
        enable_simplex_rta=True
    )
    campaign_pa28 = SimulationCampaign(simulator=sim_pa28, config=cfg_pa28)
    packets_pa28 = campaign_pa28.run()
    parquet_pa28 = os.path.join(output_dir, "pa28_flight.parquet")
    campaign_pa28.bus.save_parquet(parquet_pa28)
    prov_pa28 = campaign_pa28.get_provenance_record()

    # Evaluate Domain Shift
    evaluator = DomainShiftEvaluator()
    report = evaluator.evaluate_transfer(
        source_asset="c172p",
        target_asset="pa28",
        source_packets=packets_c172,
        target_packets=packets_pa28
    )

    print("\n--- Domain-Shift Evaluation Results ---")
    print(f" Source Asset:                  {report.source_asset}")
    print(f" Target Asset (Zero-Shot):      {report.target_asset}")
    print(f" 1-Wasserstein Trajectory Dist: {report.wasserstein_distance:.4f}")
    print(f" Maximum Mean Discrepancy (MMD):{report.mmd_metric:.4f}")
    print(f" Source Tracking RMSE:          {report.source_tracking_error_rmse:.4f}")
    print(f" Target Tracking RMSE:          {report.target_tracking_error_rmse:.4f}")
    print(f" Generalization Gap:            {report.generalization_gap:+.4f}")
    print(f" Transferability Score:         {report.transferability_score:.4f} / 1.0000")
    print("\n Aerodynamic Discrepancy Breakdown:")
    for aero_param, pct_diff in report.aerodynamic_divergence.items():
        print(f"   - {aero_param:<12}: {pct_diff * 100:.1f}% discrepancy")
    print(f" Primary Failure Drivers:       {', '.join([d[0] for d in report.primary_failure_drivers[:3]])}")

    # -------------------------------------------------------------------------
    # 2. Electric Multirotor UAV Propulsion PHM Scenario
    # -------------------------------------------------------------------------
    print("\n[2/3] Simulating Multirotor Battery ECM Aging & Motor Fault...")
    sim_uav = MultirotorAdapter(dt=0.01)
    cfg_uav = CampaignConfig(
        experiment_id="uav_propulsion_phm",
        duration_s=8.0,
        dt=0.01,
        random_seed=101,
        fault_schedules=[
            FaultSchedule(trigger_time_s=3.0, component="battery", fault_type="resistance_increase", target_magnitude=0.7),
            FaultSchedule(trigger_time_s=5.0, component="motor_1", fault_type="motor_loss", target_magnitude=0.35),
        ],
        enable_simplex_rta=False
    )
    campaign_uav = SimulationCampaign(simulator=sim_uav, config=cfg_uav)
    packets_uav = campaign_uav.run()
    last_uav = packets_uav[-1]
    print(f" Final Battery SoC:            {last_uav.battery.state_of_charge * 100:.2f}%")
    print(f" Final Battery Voltage:        {last_uav.battery.voltage_v:.2f} V")
    print(f" Final Battery Temperature:    {last_uav.battery.temperature_c:.1f} °C")
    print(f" Final Motor 1 Health:         {last_uav.health_states['motor_1'].health_index:.2f}")

    # -------------------------------------------------------------------------
    # 3. Landing Gear Component-Level Drop Test PHM
    # -------------------------------------------------------------------------
    print("\n[3/3] Simulating Oleo-Pneumatic Strut Touchdown PHM (Gas Leak)...")
    sim_gear = OleoStrutAdapter(dt=0.002)
    sim_gear.inject_fault(component="gas_charge", fault_type="leak", magnitude=0.4)
    gear_packets = []
    for _ in range(250):  # 0.5s of impact
        pkt = sim_gear.step({})
        gear_packets.append(pkt)

    peak_g = max(p.load_factor_g for p in gear_packets)
    max_stroke = max(p.active_fault_metadata.get("stroke_m", 0.0) for p in gear_packets)
    print(f" Strut Gas Health Index:       {sim_gear.gas_health:.2f}")
    print(f" Peak Touchdown Load Factor:   {peak_g:.2f} g")
    print(f" Max Shock Strut Compression:  {max_stroke * 100:.1f} cm (Limit: {sim_gear.max_stroke_m * 100:.1f} cm)")

    # -------------------------------------------------------------------------
    # 4. Cryptographic Provenance Export
    # -------------------------------------------------------------------------
    print("\n--- Cryptographic Provenance Export (W3C PROV-O) ---")
    jsonld_path = os.path.join(output_dir, "provenance_c172.jsonld")
    jsonld_data = campaign_c172.provenance.export_w3c_prov_jsonld(prov_c172)
    with open(jsonld_path, "w") as f:
        json.dump(jsonld_data, f, indent=2)

    print(f" C172 Flight Hash (SHA-256):    {prov_c172.trajectory_sha256}")
    print(f" PA28 Flight Hash (SHA-256):    {prov_pa28.trajectory_sha256}")
    print(f" W3C PROV-O JSON-LD saved to:   {jsonld_path}")
    print(f" Parquet telemetry saved to:    {output_dir}")
    print("\n" + "=" * 80)
    print(" SKYBRIDGE Benchmark Completed Successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
