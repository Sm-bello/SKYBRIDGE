import pytest
import math
from skybridge.core.telemetry import (
    SkybridgeTelemetryPacket,
    AttitudeAngles,
    AirspeedState,
)
from skybridge.safety.envelope import FlightEnvelopeMonitor, EnvelopeLimits
from skybridge.safety.simplex import SimplexArbiter, SimplexState
from skybridge.safety.barrier import ControlBarrierFilter


def test_flight_envelope_monitor():
    monitor = FlightEnvelopeMonitor()
    
    # Nominal safe state
    safe_pkt = SkybridgeTelemetryPacket(
        timestamp_sim=1.0,
        alpha_rad=math.radians(4.0),
        load_factor_g=1.0,
        airspeed=AirspeedState(indicated_airspeed_mps=50.0),
        attitude=AttitudeAngles(phi_rad=0.1, theta_rad=0.05)
    )
    is_violation, margin, diag = monitor.check(safe_pkt)
    assert not is_violation
    assert margin > 0.5

    # Dangerous stall state
    stall_pkt = SkybridgeTelemetryPacket(
        timestamp_sim=1.0,
        alpha_rad=math.radians(18.0), # Stalled
        load_factor_g=1.0,
        airspeed=AirspeedState(indicated_airspeed_mps=40.0),
        attitude=AttitudeAngles(phi_rad=0.0, theta_rad=0.2)
    )
    is_violation, margin, diag = monitor.check(stall_pkt)
    assert is_violation
    assert margin == 0.0


def test_simplex_arbiter():
    arbiter = SimplexArbiter(margin_threshold=0.20, recovery_margin_threshold=0.40)
    
    safe_pkt = SkybridgeTelemetryPacket(
        timestamp_sim=1.0,
        alpha_rad=math.radians(3.0),
        load_factor_g=1.0,
        airspeed=AirspeedState(indicated_airspeed_mps=50.0),
        attitude=AttitudeAngles(phi_rad=0.0, theta_rad=0.04)
    )
    lec_cmd = {"elevator": -0.1, "aileron": 0.0, "throttle": 0.6}
    chosen, state, info = arbiter.arbitrate(safe_pkt, lec_cmd)
    assert state == SimplexState.LEC_ACTIVE
    assert chosen["elevator"] == -0.1

    # Dangerous dive towards V_NE
    dangerous_pkt = SkybridgeTelemetryPacket(
        timestamp_sim=2.0,
        alpha_rad=math.radians(2.0),
        load_factor_g=3.7, # Near limit
        airspeed=AirspeedState(indicated_airspeed_mps=83.0), # Near V_NE = 84
        attitude=AttitudeAngles(phi_rad=0.0, theta_rad=-0.3)
    )
    chosen_safe, state_safe, info_safe = arbiter.arbitrate(dangerous_pkt, lec_cmd)
    assert state_safe == SimplexState.BASELINE_INTERVENTION
    assert info_safe["intervention_active"] is True


def test_control_barrier_filter():
    cbf = ControlBarrierFilter(alpha_max_deg=14.0)
    
    # Packet near alpha max pulling up
    risky_pkt = SkybridgeTelemetryPacket(
        timestamp_sim=1.0,
        alpha_rad=math.radians(13.8) # Right at boundary
    )
    # Aggressive pull-up elevator command (negative elevator pulls nose up)
    proposed = {"elevator": -0.8}
    safe_cmd, modified = cbf.filter_control(risky_pkt, proposed)
    assert modified is True
    assert safe_cmd["elevator"] > -0.8
