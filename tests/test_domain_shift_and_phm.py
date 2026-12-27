import numpy as np
import pytest

from skybridge.core.telemetry import (
    AirspeedState,
    HealthIndicator,
    PositionState,
    SkybridgeTelemetryPacket,
)
from skybridge.evaluation.domain_shift import DomainShiftEvaluator
from skybridge.evaluation.phm_benchmark import PHMBenchmarkEvaluator


def test_domain_shift_evaluator():
    evaluator = DomainShiftEvaluator()
    
    # Generate synthetic C172P and PA28 trajectory samples
    np.random.seed(42)
    src_packets = []
    tgt_packets = []

    for i in range(100):
        # C172 high-wing: slightly lower roll rate, higher pitch stiffness
        src_p = SkybridgeTelemetryPacket(
            timestamp_sim=i * 0.02,
            asset_id="c172p",
            airspeed=AirspeedState(true_airspeed_mps=48.0 + np.random.normal(0, 0.5)),
            position=PositionState(altitude_msl_m=1000.0)
        )
        src_packets.append(src_p)

        # PA28 low-wing: distinct dihedral response
        tgt_p = SkybridgeTelemetryPacket(
            timestamp_sim=i * 0.02,
            asset_id="pa28",
            airspeed=AirspeedState(true_airspeed_mps=46.5 + np.random.normal(0, 0.8)),
            position=PositionState(altitude_msl_m=1000.0)
        )
        tgt_packets.append(tgt_p)

    report = evaluator.evaluate_transfer(
        source_asset="c172p",
        target_asset="pa28",
        source_packets=src_packets,
        target_packets=tgt_packets
    )

    assert report.source_asset == "c172p"
    assert report.target_asset == "pa28"
    assert report.wasserstein_distance >= 0.0
    assert report.mmd_metric >= 0.0
    assert report.transferability_score > 0.0
    assert len(report.aerodynamic_divergence) > 0


def test_phm_benchmark_evaluator():
    evaluator = PHMBenchmarkEvaluator()
    packets = []
    predicted_alarms = []

    for i in range(50):
        t = i * 0.1
        # Inject fault at t = 2.0s
        is_fault = (t >= 2.0)
        h_ind = HealthIndicator("elevator", 0.5 if is_fault else 1.0, fault_active=is_fault)
        pkt = SkybridgeTelemetryPacket(
            timestamp_sim=t,
            health_states={"elevator": h_ind}
        )
        packets.append(pkt)
        # Detector raises alarm at t = 2.2s (latency = 0.2s)
        predicted_alarms.append(t >= 2.2)

    latency, tpr, far, f1 = evaluator.evaluate_fault_detection(packets, predicted_alarms, "elevator")
    assert latency == pytest.approx(0.2, abs=0.05)
    assert tpr > 0.8
    assert far == 0.0
    assert f1 > 0.85

    # RUL metrics
    true_rul = np.linspace(100.0, 0.0, 50)
    pred_rul = true_rul + np.random.normal(0, 2.0, 50)
    rmse, _mape = evaluator.evaluate_rul(true_rul, pred_rul)
    assert rmse < 5.0
