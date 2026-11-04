"""
SKYBRIDGE Abstract Simulator Interface.
Defines the contract that every simulation asset must satisfy.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple

from skybridge.core.telemetry import SkybridgeTelemetryPacket


class BaseSimulator(ABC):
    """
    Abstract Base Class for all SKYBRIDGE simulation assets.
    Every platform (Cessna 172, Piper PA-28, Multirotor, Landing Gear)
    implements this unified interface.
    """
    def __init__(self, asset_id: str, dt: float = 0.02):
        self.asset_id = asset_id
        self.dt = dt
        self.sim_time = 0.0
        self.sequence_number = 0
        self.experiment_id = "default_exp"
        self._wind_ned_mps: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    @abstractmethod
    def reset(self, initial_state: Optional[Dict[str, Any]] = None) -> SkybridgeTelemetryPacket:
        """Reset the simulator to initial operating conditions."""
        pass

    @abstractmethod
    def step(self, control_inputs: Dict[str, float]) -> SkybridgeTelemetryPacket:
        """
        Advance the simulation by dt with normalized control inputs.
        Control inputs typically in range [-1.0, 1.0] (elevator, aileron, rudder)
        and [0.0, 1.0] (throttle).
        """
        pass

    @abstractmethod
    def get_state(self) -> SkybridgeTelemetryPacket:
        """Retrieve current standardized telemetry state."""
        pass

    def set_wind_disturbance(self, wind_ned_mps: Tuple[float, float, float]) -> None:
        """Inject ambient wind vector in NED frame [m/s]."""
        self._wind_ned_mps = wind_ned_mps

    @abstractmethod
    def inject_fault(self, component: str, fault_type: str, magnitude: float) -> None:
        """Inject controlled component degradation or actuator fault."""
        pass
