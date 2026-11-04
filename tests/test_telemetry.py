import os
import pytest
import numpy as np
import pandas as pd
from skybridge.core.telemetry import (
    SkybridgeTelemetryPacket,
    PositionState,
    Vector3D,
    AttitudeAngles,
    AngularRates,
    AirspeedState,
    BatteryState,
    HealthIndicator,
)
from skybridge.core.bus import TelemetryBus


def test_telemetry_packet_creation_and_vector():
    pkt = SkybridgeTelemetryPacket(
        timestamp_sim=10.5,
        asset_id="c172p",
        position=PositionState(altitude_msl_m=1200.0, altitude_agl_m=1000.0),
        airspeed=AirspeedState(true_airspeed_mps=52.0),
        attitude=AttitudeAngles(phi_rad=0.05, theta_rad=0.08, psi_rad=1.2),
        angular_rates=AngularRates(p_rad_s=0.01, q_rad_s=-0.02, r_rad_s=0.005),
        load_factor_g=1.05,
    )
    vec = pkt.to_flat_vector()
    assert isinstance(vec, np.ndarray)
    assert len(vec) == 18
    assert vec[6] == pytest.approx(0.05)  # phi
    assert vec[7] == pytest.approx(0.08)  # theta
    assert vec[11] == pytest.approx(52.0) # TAS


def test_telemetry_bus_and_parquet(tmp_path):
    bus = TelemetryBus(buffer_capacity=50)
    received = []
    bus.subscribe(lambda p: received.append(p.timestamp_sim))

    for i in range(10):
        p = SkybridgeTelemetryPacket(
            timestamp_sim=float(i) * 0.1,
            asset_id="pa28",
            sequence_number=i,
            airspeed=AirspeedState(true_airspeed_mps=45.0 + i)
        )
        bus.publish(p)

    assert len(received) == 10
    assert len(bus.get_all_packets()) == 10

    df = bus.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10
    assert "tas_mps" in df.columns

    parquet_file = str(tmp_path / "telemetry_test.parquet")
    bus.save_parquet(parquet_file)
    assert os.path.exists(parquet_file)
