"""
SKYBRIDGE Physics-Constrained Domain-Shift Evaluation Engine.
Evaluates cross-platform model transferability, covariate shift, and aerodynamic failure attribution:
- 1-Wasserstein Trajectory Distance (Earth Mover's Distance)
- Maximum Mean Discrepancy (MMD)
- Generalization Transfer Gap & Performance Degradation Index (PDI)
- Aerodynamic Sensitivity Attribution (identifies which stability derivatives caused transfer failure)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from skybridge.core.telemetry import SkybridgeTelemetryPacket
from skybridge.simulators.jsbsim_adapter import AIRCRAFT_CONFIGS


@dataclass
class DomainShiftReport:
    """Summary of cross-platform evaluation metrics."""
    source_asset: str
    target_asset: str
    wasserstein_distance: float
    mmd_metric: float
    source_tracking_error_rmse: float
    target_tracking_error_rmse: float
    generalization_gap: float            # (Target RMSE - Source RMSE)
    transferability_score: float         # 1.0 = perfect transfer, 0.0 = catastrophic failure
    aerodynamic_divergence: dict[str, float]
    primary_failure_drivers: list[tuple[str, float]]


class DomainShiftEvaluator:
    """
    Evaluates learning-enabled aerospace models across different simulation assets
    without retraining on target test data.
    """
    def __init__(self, rbf_gamma: float = 0.05):
        self.rbf_gamma = rbf_gamma

    def compute_wasserstein_distance(
        self,
        source_trajectories: np.ndarray,
        target_trajectories: np.ndarray
    ) -> float:
        """
        Compute average 1-Wasserstein distance across all state dimensions:
        W_1(P_source, P_target) = (1/d) * sum_i W_1(P_source^{(i)}, P_target^{(i)})
        """
        d = min(source_trajectories.shape[1], target_trajectories.shape[1])
        w_dists = []
        for i in range(d):
            w = wasserstein_distance(source_trajectories[:, i], target_trajectories[:, i])
            w_dists.append(w)
        return float(np.mean(w_dists))

    def compute_mmd(
        self,
        source_samples: np.ndarray,
        target_samples: np.ndarray
    ) -> float:
        """
        Compute Maximum Mean Discrepancy (MMD) with Gaussian RBF kernel:
        MMD^2(P, Q) = E[k(x,x')] - 2*E[k(x,y)] + E[k(y,y')]
        """
        n = min(len(source_samples), 500)
        m = min(len(target_samples), 500)
        
        # Subsample for computational efficiency
        x = source_samples[:n]
        y = target_samples[:m]

        # Standardize features
        mean = np.mean(x, axis=0)
        std = np.std(x, axis=0) + 1e-6
        x_norm = (x - mean) / std
        y_norm = (y - mean) / std

        # Compute pairwise kernel matrices
        gamma = self.rbf_gamma
        k_xx = np.exp(-gamma * cdist(x_norm, x_norm, 'sqeuclidean'))
        k_yy = np.exp(-gamma * cdist(y_norm, y_norm, 'sqeuclidean'))
        k_xy = np.exp(-gamma * cdist(x_norm, y_norm, 'sqeuclidean'))

        mmd_sq = np.mean(k_xx) - 2.0 * np.mean(k_xy) + np.mean(k_yy)
        return float(math.sqrt(max(0.0, mmd_sq)))

    def attribute_aerodynamic_causes(
        self,
        source_asset: str,
        target_asset: str,
        state_divergences: dict[str, float]
    ) -> tuple[dict[str, float], list[tuple[str, float]]]:
        """
        Identifies aerodynamic stability derivative discrepancies that drive performance collapse.
        For example:
        - Roll-rate divergence correlates with dihedral effect (Cl_beta) and roll damping (Cl_p).
        - Pitch divergence correlates with pitch stiffness (Cm_alpha) and elevator power (Cm_de).
        - Yaw divergence correlates with weathercock stability (Cn_beta) and rudder power (Cn_dr).
        """
        cfg_src = AIRCRAFT_CONFIGS.get(source_asset, {})
        cfg_tgt = AIRCRAFT_CONFIGS.get(target_asset, {})
        if not cfg_src or not cfg_tgt:
            return {}, []

        aero_keys = [
            "CL_alpha", "Cm_alpha", "Cm_de", "Cl_beta", "Cl_p", "Cl_da", "Cn_beta", "Cn_dr"
        ]
        divergence_dict = {}
        for k in aero_keys:
            if k in cfg_src and k in cfg_tgt:
                val_s = cfg_src[k]
                val_t = cfg_tgt[k]
                pct_diff = abs(val_t - val_s) / (abs(val_s) + 1e-6)
                divergence_dict[k] = float(pct_diff)

        # Rank primary drivers based on aerodynamic discrepancy
        sorted_drivers = sorted(divergence_dict.items(), key=lambda item: item[1], reverse=True)
        return divergence_dict, sorted_drivers

    def evaluate_transfer(
        self,
        source_asset: str,
        target_asset: str,
        source_packets: list[SkybridgeTelemetryPacket],
        target_packets: list[SkybridgeTelemetryPacket],
        desired_trajectory: np.ndarray | None = None
    ) -> DomainShiftReport:
        """
        Execute full domain shift evaluation between source and target datasets.
        """
        # Convert packets to feature arrays
        src_feats = np.array([p.to_flat_vector() for p in source_packets])
        tgt_feats = np.array([p.to_flat_vector() for p in target_packets])

        w_dist = self.compute_wasserstein_distance(src_feats, tgt_feats)
        mmd_val = self.compute_mmd(src_feats, tgt_feats)

        # Compute trajectory tracking RMSE
        # Feature vector indices: 6 = roll, 7 = pitch, 11 = TAS, 12 = alt_agl
        if desired_trajectory is not None:
            min_len_s = min(len(src_feats), len(desired_trajectory))
            min_len_t = min(len(tgt_feats), len(desired_trajectory))
            rmse_s = float(np.sqrt(np.mean((src_feats[:min_len_s, 6:8] - desired_trajectory[:min_len_s, 0:2]) ** 2)))
            rmse_t = float(np.sqrt(np.mean((tgt_feats[:min_len_t, 6:8] - desired_trajectory[:min_len_t, 0:2]) ** 2)))
        else:
            # Baseline attitude stability RMS (root-mean-square deviation from
            # zero attitude, not RMSE against a reference trajectory).
            rmse_s = float(np.sqrt(np.mean(src_feats[:, 6:8] ** 2)))
            rmse_t = float(np.sqrt(np.mean(tgt_feats[:, 6:8] ** 2)))

        gen_gap = rmse_t - rmse_s
        # Transferability score: 1.0 if target performs as well as source; approaches 0.0 as gap explodes
        transfer_score = max(0.0, float(1.0 / (1.0 + max(0.0, gen_gap))))

        # Attribute aerodynamic causes
        state_divs = {
            "roll_div": float(np.mean(abs(src_feats[:, 6] - tgt_feats[:, 6]))),
            "pitch_div": float(np.mean(abs(src_feats[:, 7] - tgt_feats[:, 7]))),
        }
        aero_divs, drivers = self.attribute_aerodynamic_causes(source_asset, target_asset, state_divs)

        return DomainShiftReport(
            source_asset=source_asset,
            target_asset=target_asset,
            wasserstein_distance=w_dist,
            mmd_metric=mmd_val,
            source_tracking_error_rmse=rmse_s,
            target_tracking_error_rmse=rmse_t,
            generalization_gap=gen_gap,
            transferability_score=transfer_score,
            aerodynamic_divergence=aero_divs,
            primary_failure_drivers=drivers
        )
