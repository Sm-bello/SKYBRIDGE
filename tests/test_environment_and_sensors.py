import pytest

from skybridge.core.telemetry import (
    AirspeedState,
    AngularRates,
    PositionState,
    SkybridgeTelemetryPacket,
)
from skybridge.environment.atmosphere import ISAAtmosphere
from skybridge.environment.turbulence import DiscreteGustModel, DrydenTurbulenceModel
from skybridge.sensors.uncertainty import SensorNoiseConfig, SensorUncertaintyEngine


def test_isa_atmosphere():
    atm = ISAAtmosphere(delta_isa_c=0.0)
    p_sl = atm.get_properties(0.0)
    assert p_sl.pressure_pa == pytest.approx(101325.0, rel=1e-3)
    assert p_sl.density_kg_m3 == pytest.approx(1.225, rel=1e-2)

    p_1000 = atm.get_properties(1000.0)
    assert p_1000.pressure_pa < p_sl.pressure_pa
    assert p_1000.density_kg_m3 < p_sl.density_kg_m3


def test_dryden_and_gust():
    dryden = DrydenTurbulenceModel(severity="moderate", seed=123)
    u_g, v_g, w_g = dryden.step(airspeed_mps=50.0, altitude_m=500.0, dt=0.02)
    assert isinstance(u_g, float)
    assert isinstance(v_g, float)
    assert isinstance(w_g, float)

    gust = DiscreteGustModel(gust_amplitude_mps=10.0, gust_length_m=100.0, start_time_s=1.0)
    # Before start time
    assert gust.get_gust(0.5, 50.0) == (0.0, 0.0, 0.0)
    # During gust
    g_mid = gust.get_gust(2.0, 50.0)
    assert g_mid[2] > 0.0


def test_sensor_uncertainty():
    cfg = SensorNoiseConfig(latency_steps=2, packet_loss_rate=0.0)
    engine = SensorUncertaintyEngine(config=cfg, seed=42)

    true_packet = SkybridgeTelemetryPacket(
        timestamp_sim=1.0,
        airspeed=AirspeedState(true_airspeed_mps=50.0),
        position=PositionState(altitude_msl_m=1000.0),
        angular_rates=AngularRates(p_rad_s=0.0)
    )

    corrupted = engine.corrupt(true_packet)
    assert isinstance(corrupted, SkybridgeTelemetryPacket)
    # Corrupted airspeed should have small deviation from 50.0
    assert abs(corrupted.airspeed.true_airspeed_mps - 50.0) < 5.0
