"""
SKYBRIDGE Controlled Degradation and Fault Injection Engine.
Manages scheduled and condition-triggered component faults across airframe,
electric powertrain, control surfaces, and mechanical landing gear.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np

from skybridge.simulators.base import BaseSimulator


@dataclass
class FaultSchedule:
    """Specification of an in-flight fault injection event."""
    trigger_time_s: float
    component: str                 # 'elevator', 'aileron', 'battery', 'motor_1', 'icing', 'gas_charge'
    fault_type: str                # 'jam', 'bias', 'sluggish', 'power_loss', 'resistance_increase', 'leak'
    target_magnitude: float        # Final fault severity
    ramp_duration_s: float = 0.0   # If > 0, linearly ramp fault magnitude over duration


class FaultInjector:
    """
    Manages timed or condition-based fault injection during simulation campaigns.
    """
    def __init__(self, schedules: Optional[List[FaultSchedule]] = None):
        self.schedules = schedules or []
        self._active_injections: Dict[str, float] = {}

    def add_fault(self, schedule: FaultSchedule) -> None:
        self.schedules.append(schedule)

    def update(self, sim_time_s: float, simulator: BaseSimulator) -> None:
        """Evaluate active schedules and inject into simulator."""
        for sched in self.schedules:
            if sim_time_s >= sched.trigger_time_s:
                if sched.ramp_duration_s <= 0.0:
                    current_mag = sched.target_magnitude
                else:
                    elapsed = sim_time_s - sched.trigger_time_s
                    progress = min(1.0, elapsed / sched.ramp_duration_s)
                    current_mag = sched.target_magnitude * progress

                # Apply to simulator
                simulator.inject_fault(
                    component=sched.component,
                    fault_type=sched.fault_type,
                    magnitude=current_mag
                )
                self._active_injections[f"{sched.component}:{sched.fault_type}"] = current_mag

    def get_active_faults(self) -> Dict[str, float]:
        return dict(self._active_injections)
