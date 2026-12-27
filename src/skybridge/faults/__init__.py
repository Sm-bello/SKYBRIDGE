"""
SKYBRIDGE Fault Injection and Component Degradation Package.
"""

from skybridge.faults.injector import (
    TELEMETRY_CHANNEL_NAMES,
    TELEMETRY_FAULT_CLASSES,
    FaultInjector,
    FaultSchedule,
    TelemetryFaultInjector,
    TelemetryFaultSpec,
    TelemetryFaultType,
)

__all__ = [
    "TELEMETRY_CHANNEL_NAMES",
    "TELEMETRY_FAULT_CLASSES",
    "FaultInjector",
    "FaultSchedule",
    "TelemetryFaultInjector",
    "TelemetryFaultSpec",
    "TelemetryFaultType",
]
