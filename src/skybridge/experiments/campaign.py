"""
SKYBRIDGE Automated Experimental Campaign Orchestrator.
Manages multi-aircraft flight simulations, time-synchronization, environmental disturbances,
sensor uncertainty, fault injection, and cryptographic provenance recording.
"""

from __future__ import annotations
import uuid
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field

from skybridge.simulators.base import BaseSimulator
from skybridge.core.telemetry import SkybridgeTelemetryPacket
from skybridge.core.bus import TelemetryBus
from skybridge.environment.turbulence import DrydenTurbulenceModel, DiscreteGustModel
from skybridge.sensors.uncertainty import SensorUncertaintyEngine, SensorNoiseConfig
from skybridge.faults.injector import FaultInjector, FaultSchedule
from skybridge.safety.simplex import SimplexArbiter, SimplexState
from skybridge.provenance.ledger import ProvenanceLedger, ProvenanceRecord


@dataclass
class CampaignConfig:
    experiment_id: str = field(default_factory=lambda: f"exp_{uuid.uuid4().hex[:8]}")
    duration_s: float = 30.0
    dt: float = 0.02
    random_seed: int = 42
    turbulence_severity: Optional[str] = None         # 'light', 'moderate', 'severe'
    gust: Optional[DiscreteGustModel] = None
    enable_sensor_noise: bool = True
    fault_schedules: List[FaultSchedule] = field(default_factory=list)
    enable_simplex_rta: bool = True


class SimulationCampaign:
    """
    Executes an end-to-end reproducible simulation campaign for any SKYBRIDGE simulator asset.
    """
    def __init__(
        self,
        simulator: BaseSimulator,
        config: CampaignConfig,
        policy: Optional[Callable[[SkybridgeTelemetryPacket], Dict[str, float]]] = None
    ):
        self.sim = simulator
        self.cfg = config
        self.policy = policy or self._default_nominal_policy

        self.bus = TelemetryBus()
        self.provenance = ProvenanceLedger(
            experiment_id=self.cfg.experiment_id,
            asset_id=self.sim.asset_id,
            seed=self.cfg.random_seed
        )

        # Environmental models
        self.turbulence = (
            DrydenTurbulenceModel(severity=self.cfg.turbulence_severity, seed=self.cfg.random_seed)
            if self.cfg.turbulence_severity else None
        )
        self.gust = self.cfg.gust

        # Sensor uncertainty
        self.sensor_engine = (
            SensorUncertaintyEngine(seed=self.cfg.random_seed)
            if self.cfg.enable_sensor_noise else None
        )

        # Fault injector
        self.fault_injector = FaultInjector(self.cfg.fault_schedules)

        # Safety Simplex
        self.simplex = SimplexArbiter() if self.cfg.enable_simplex_rta else None

    @staticmethod
    def _default_nominal_policy(packet: SkybridgeTelemetryPacket) -> Dict[str, float]:
        """Default trim holding policy for aircraft."""
        return {
            "elevator": -0.02, # Slight up-elevator for level cruise trim
            "aileron": 0.0,
            "rudder": 0.0,
            "throttle": 0.65
        }

    def run(self) -> List[SkybridgeTelemetryPacket]:
        """
        Execute the complete simulation campaign.
        Returns the full sequence of telemetry packets.
        """
        self.bus.clear()
        self.sim.experiment_id = self.cfg.experiment_id
        current_packet = self.sim.reset()

        if self.sensor_engine:
            self.sensor_engine.reset()

        total_steps = int(self.cfg.duration_s / self.cfg.dt)

        for step_idx in range(total_steps):
            t_sim = self.sim.sim_time

            # 1. Update Fault Injections
            self.fault_injector.update(t_sim, self.sim)

            # 2. Inject Environmental Disturbances
            wind_u, wind_v, wind_w = 0.0, 0.0, 0.0
            if self.turbulence:
                tu, tv, tw = self.turbulence.step(
                    airspeed_mps=current_packet.airspeed.true_airspeed_mps,
                    altitude_m=current_packet.position.altitude_msl_m,
                    dt=self.cfg.dt
                )
                wind_u += tu
                wind_v += tv
                wind_w += tw

            if self.gust:
                gu, gv, gw = self.gust.get_gust(
                    sim_time_s=t_sim,
                    airspeed_mps=current_packet.airspeed.true_airspeed_mps
                )
                wind_u += gu
                wind_v += gv
                wind_w += gw

            self.sim.set_wind_disturbance((wind_u, wind_v, wind_w))

            # 3. Sensor Uncertainty / Observation
            observed_packet = self.sensor_engine.corrupt(current_packet) if self.sensor_engine else current_packet

            # 4. Experimental Policy Evaluation
            lec_command = self.policy(observed_packet)

            # 5. Runtime Assurance Safety Arbitration
            if self.simplex:
                final_command, simplex_state, info = self.simplex.arbitrate(current_packet, lec_command)
                rta_active = (simplex_state != SimplexState.LEC_ACTIVE)
                mode_str = simplex_state.value
            else:
                final_command = lec_command
                rta_active = False
                mode_str = "nominal"

            # 6. Step Simulation
            current_packet = self.sim.step(final_command)

            # 7. Update Provenance and Bus
            self.provenance.log_frame(current_packet)
            self.bus.publish(current_packet)

        return self.bus.get_all_packets()

    def get_provenance_record(self) -> ProvenanceRecord:
        env_dict = {
            "turbulence": self.cfg.turbulence_severity,
            "has_gust": (self.cfg.gust is not None),
            "sensor_noise": self.cfg.enable_sensor_noise,
        }
        self.provenance.set_environment(env_dict)
        self.provenance.set_faults([
            {"component": f.component, "type": f.fault_type, "mag": f.target_magnitude, "time": f.trigger_time_s}
            for f in self.cfg.fault_schedules
        ])
        return self.provenance.generate_record()
