"""
SKYBRIDGE Simulation Adapters Package.
"""

from skybridge.simulators.base import BaseSimulator
from skybridge.simulators.component_adapter import OleoStrutAdapter
from skybridge.simulators.jsbsim_adapter import (
    AIRCRAFT_CONFIGS,
    TELEMETRY_CHANNELS,
    TELEMETRY_CHANNELS_TWIN,
    TWIN_ENGINE_AIRCRAFT,
    JSBSimAdapter,
    JSBSimBackedAdapter,
)
from skybridge.simulators.multirotor_adapter import MultirotorAdapter

__all__ = [
    "AIRCRAFT_CONFIGS",
    "TELEMETRY_CHANNELS",
    "TELEMETRY_CHANNELS_TWIN",
    "TWIN_ENGINE_AIRCRAFT",
    "BaseSimulator",
    "JSBSimAdapter",
    "JSBSimBackedAdapter",
    "MultirotorAdapter",
    "OleoStrutAdapter",
]
