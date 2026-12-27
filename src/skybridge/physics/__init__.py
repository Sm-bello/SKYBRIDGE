"""
SKYBRIDGE Physics Module.
Channel-wise physics residual engine for PHM (Prognostics and Health Management).

Computes multi-channel residual between measured telemetry and a first-order
expected-dynamics model, with channel-wise normalisation, physical bound
checking, and temporal consistency scoring.
"""

from skybridge.physics.residual import (
    PhysicsConfig,
    PhysicsResidualEngine,
)

__all__ = [
    "PhysicsConfig",
    "PhysicsResidualEngine",
]
