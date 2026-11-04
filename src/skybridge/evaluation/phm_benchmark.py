"""
SKYBRIDGE Prognostics and Health Management (PHM) Benchmark Engine.
Evaluates degradation detection, fault classification, and Remaining Useful Life (RUL) estimation.
"""

from __future__ import annotations
import math
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np

from skybridge.core.telemetry import SkybridgeTelemetryPacket


@dataclass
class PHMEvaluationReport:
    component: str
    detection_latency_s: float
    true_positive_rate: float
    false_alarm_rate: float
    f1_score: float
    rul_rmse_s: float
    rul_mape_percent: float


class PHMBenchmarkEvaluator:
    """
    Evaluator for component-level aerospace health monitoring and predictive maintenance.
    """
    def evaluate_fault_detection(
        self,
        packets: List[SkybridgeTelemetryPacket],
        predicted_alarms: List[bool],
        target_component: str
    ) -> Tuple[float, float, float, float]:
        """
        Evaluate binary alarm series against ground truth fault injection timeline.
        Returns:
            - detection_latency_s: float (-1.0 if not detected)
            - tpr: float (True Positive Rate)
            - far: float (False Alarm Rate)
            - f1: float
        """
        n = min(len(packets), len(predicted_alarms))
        if n == 0:
            return -1.0, 0.0, 0.0, 0.0

        injection_time = None
        first_alarm_time = None

        tp, fp, fn, tn = 0, 0, 0, 0

        for i in range(n):
            pkt = packets[i]
            pred = predicted_alarms[i]

            # Check ground truth fault
            h_state = pkt.health_states.get(target_component)
            is_fault = (h_state.fault_active or h_state.health_index < 0.99) if h_state else False

            if is_fault and injection_time is None:
                injection_time = pkt.timestamp_sim

            if pred and is_fault:
                tp += 1
                if first_alarm_time is None and injection_time is not None:
                    first_alarm_time = pkt.timestamp_sim
            elif pred and not is_fault:
                fp += 1
            elif not pred and is_fault:
                fn += 1
            else:
                tn += 1

        latency = (first_alarm_time - injection_time) if (first_alarm_time and injection_time) else -1.0
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * precision * tpr) / (precision + tpr) if (precision + tpr) > 0 else 0.0

        return latency, tpr, far, f1

    def evaluate_rul(
        self,
        true_rul_s: np.ndarray,
        predicted_rul_s: np.ndarray
    ) -> Tuple[float, float]:
        """Compute RMSE and MAPE for Remaining Useful Life predictions."""
        error = predicted_rul_s - true_rul_s
        rmse = float(np.sqrt(np.mean(error ** 2)))
        mape = float(np.mean(np.abs(error) / (np.abs(true_rul_s) + 1.0)) * 100.0)
        return rmse, mape
