"""
SKYBRIDGE Simulation Adapters Package.
"""

from skybridge.simulators.base import BaseSimulator
from skybridge.simulators.jsbsim_adapter import JSBSimAdapter, AIRCRAFT_CONFIGS
from skybridge.simulators.multirotor_adapter import MultirotorAdapter
from skybridge.simulators.component_adapter import OleoStrutAdapter

__all__ = [
    "BaseSimulator",
    "JSBSimAdapter",
    "MultirotorAdapter",
    "OleoStrutAdapter",
    "AIRCRAFT_CONFIGS",
]
