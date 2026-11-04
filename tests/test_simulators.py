import pytest
from skybridge.simulators.jsbsim_adapter import JSBSimAdapter
from skybridge.simulators.multirotor_adapter import MultirotorAdapter
from skybridge.simulators.component_adapter import OleoStrutAdapter


def test_fixed_wing_c172p_and_pa28():
    for model in ["c172p", "pa28", "c180", "aerosonde"]:
        sim = JSBSimAdapter(aircraft_model=model, dt=0.02)
        pkt0 = sim.reset({"u": 48.0, "alt_msl": 1000.0})
        assert pkt0.asset_id == model
        assert pkt0.airspeed.true_airspeed_mps > 40.0

        # Step forward 20 steps
        for _ in range(20):
            pkt = sim.step({"elevator": 0.0, "aileron": 0.0, "rudder": 0.0, "throttle": 0.6})

        assert pkt.timestamp_sim == pytest.approx(0.40)
        assert pkt.position.altitude_msl_m > 900.0


def test_fixed_wing_fault_injection():
    sim = JSBSimAdapter(aircraft_model="c172p", dt=0.02)
    sim.reset()
    sim.inject_fault(component="elevator", fault_type="jam", magnitude=0.25)
    assert sim.health_states["elevator"].fault_active is True
    assert sim.health_states["elevator"].health_index < 1.0

    pkt = sim.step({"elevator": -0.5, "throttle": 0.6})
    # Actual elevator command should reflect jammed value
    assert pkt.control_actuals["elevator"] == pytest.approx(0.25)


def test_multirotor_dynamics_and_battery():
    sim = MultirotorAdapter(dt=0.01)
    pkt0 = sim.reset({"alt_agl": 15.0})
    assert pkt0.battery is not None
    assert pkt0.battery.state_of_charge == pytest.approx(1.0)

    # Step with hover throttle
    for _ in range(50):
        pkt = sim.step({"throttle": 0.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0})

    assert pkt.timestamp_sim == pytest.approx(0.50)
    assert pkt.battery.current_a > 0.0
    assert pkt.battery.state_of_charge <= 1.0

    # Inject motor fault
    sim.inject_fault(component="motor_1", fault_type="motor_loss", magnitude=0.4)
    assert sim.motor_health[0] == pytest.approx(0.6)


def test_oleo_strut_landing_gear():
    sim = OleoStrutAdapter(dt=0.002)
    pkt0 = sim.reset({"sink_rate_mps": -2.0})
    assert sim.stroke_m == 0.0

    # Step through touchdown compression
    for _ in range(50):
        pkt = sim.step({})

    assert sim.stroke_m > 0.0
    assert pkt.load_factor_g > 0.5

    # Test gas charge leakage fault
    sim.inject_fault(component="gas_charge", fault_type="leak", magnitude=0.5)
    assert sim.gas_health == pytest.approx(0.5)
