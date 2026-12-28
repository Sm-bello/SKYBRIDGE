"""
SKYBRIDGE Baseline Models for Cross-Platform Transfer Evaluation.

Implements the baselines specified in PROTOCOL.md Section 6:
- Residual Threshold (physics-only)
- Logistic Regression (NumPy-only, no extra dependency)
- Random Forest (requires scikit-learn)
- 1D-CNN (requires PyTorch)
- Hybrid Transfer (Proposed) — physics-informed cross-aircraft transfer model

Planned but not yet implemented in this release: CNN-LSTM. See PROTOCOL.md Section 6.

All baselines share the same feature extractor (physics residual features)
and the same data splits, so differences reflect model capacity, not data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skybridge.physics import PhysicsResidualEngine


@dataclass
class BaselineResult:
    """Evaluation result for a single baseline on a single transfer rung."""

    name: str
    macro_f1: float
    fa_per_flight_hour: float
    detection_latency_s: float
    missed_detection_rate: float
    bootstrap_ci: tuple[float, float]  # 95% CI on macro-F1


class PhysicsFeatureExtractor:
    """
    Extracts physics-informed features from raw telemetry trajectories.

    Features per window:
      - mean residual norm (channel-wise normalised)
      - max residual norm
      - physical bound violation rate
      - temporal consistency score
      - residual norm slope (trend over window)
    """

    def __init__(self, twin_engine: bool = False, window_s: float = 1.0, dt: float = 0.02):
        self.engine = PhysicsResidualEngine(dt=dt, twin_engine=twin_engine)
        self.window_s = window_s
        self.dt = dt
        self.window_frames = max(1, int(window_s / dt))

    def extract(self, trajectory: np.ndarray) -> np.ndarray:
        """
        Extract a feature vector from a full trajectory.

        Parameters
        ----------
        trajectory : np.ndarray
            Shape (T, C) where C matches the engine channel count.

        Returns
        -------
        np.ndarray
            Feature vector of length 10.
        """
        T, C = trajectory.shape
        if C != self.engine.n:
            raise ValueError(
                f"Trajectory has {C} channels but extractor expects "
                f"{self.engine.n} channels."
            )

        residuals = self.engine.residual_sequence(trajectory, apply_norm=True)
        norms = np.linalg.norm(residuals, axis=1)
        violations = self.engine.physical_bound_violations(trajectory)
        temporal_score = self.engine.temporal_consistency_score(trajectory)

        # Windowed stats: split trajectory into non-overlapping windows
        n_windows = max(1, T // self.window_frames)
        window_means = []
        for w in range(n_windows):
            start = w * self.window_frames
            end = min((w + 1) * self.window_frames, T)
            window_means.append(float(np.mean(norms[start:end])))

        window_means = np.array(window_means)
        slope = 0.0
        if len(window_means) > 1:
            x = np.arange(len(window_means), dtype=np.float64)
            slope = float(np.polyfit(x, window_means, 1)[0])

        return np.array([
            float(np.mean(norms)),           # mean residual norm
            float(np.max(norms)),            # max residual norm
            float(np.std(norms)),            # residual norm std
            float(violations["overall"]),    # bound violation rate
            float(temporal_score),           # temporal consistency
            float(slope),                    # residual trend slope
            float(np.percentile(norms, 95)), # p95 residual norm
            float(np.percentile(norms, 99)), # p99 residual norm
            float(np.mean(window_means)) if len(window_means) else 0.0,
            float(np.std(window_means)) if len(window_means) else 0.0,
        ], dtype=np.float64)

    def extract_sequence(self, trajectory: np.ndarray) -> np.ndarray:
        """
        Extract per-window feature sequences for temporal models (CNN, CNN-LSTM).

        Returns shape (n_windows, n_features_per_window).
        """
        T, C = trajectory.shape
        if C != self.engine.n:
            raise ValueError(
                f"Trajectory has {C} channels but extractor expects "
                f"{self.engine.n} channels."
            )

        residuals = self.engine.residual_sequence(trajectory, apply_norm=True)
        norms = np.linalg.norm(residuals, axis=1)

        n_windows = max(1, T // self.window_frames)
        features = []
        for w in range(n_windows):
            start = w * self.window_frames
            end = min((w + 1) * self.window_frames, T)
            win_norms = norms[start:end]
            win_viol = self.engine.physical_bound_violations(trajectory[start:end])
            features.append([
                float(np.mean(win_norms)),
                float(np.max(win_norms)),
                float(np.std(win_norms)),
                float(win_viol["overall"]),
                float(np.percentile(win_norms, 95)),
            ])

        return np.array(features, dtype=np.float64)


class ResidualThresholdBaseline:
    """
    Physics-only baseline: flag when ||r_t|| > threshold.

    Threshold set from validation split at the 95th percentile of healthy
    residual norms. No learned parameters.
    """

    def __init__(self, percentile: float = 95.0):
        self.percentile = percentile
        self.threshold: float | None = None

    def fit(self, healthy_trajectories: list[np.ndarray], extractor: PhysicsFeatureExtractor) -> None:
        all_norms = []
        for traj in healthy_trajectories:
            residuals = extractor.engine.residual_sequence(traj, apply_norm=True)
            norms = np.linalg.norm(residuals, axis=1)
            all_norms.extend(norms.tolist())
        self.threshold = float(np.percentile(all_norms, self.percentile))

    def predict_sequence(self, trajectory: np.ndarray, extractor: PhysicsFeatureExtractor) -> np.ndarray:
        """
        Return per-frame fault labels (0=healthy, 1=faulty).
        """
        if self.threshold is None:
            raise RuntimeError("Threshold not set. Call fit() first.")
        residuals = extractor.engine.residual_sequence(trajectory, apply_norm=True)
        norms = np.linalg.norm(residuals, axis=1)
        return (norms > self.threshold).astype(np.int64)


def _try_import_sklearn() -> Any:
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        return RandomForestClassifier, StandardScaler, Pipeline
    except ImportError:
        return None, None, None


def _try_import_torch() -> Any:
    try:
        import torch
        from torch import nn
        return torch, nn
    except ImportError:
        return None, None


class RandomForestBaseline:
    """
    Random Forest baseline on physics residual features.

    100 trees, max depth 10, balanced class weights.
    """

    def __init__(self, n_estimators: int = 100, max_depth: int = 10, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self._model = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        RF, Scaler, Pipeline = _try_import_sklearn()
        if RF is None:
            raise ImportError("scikit-learn is required for RandomForestBaseline. pip install scikit-learn")
        self._model = Pipeline([
            ("scaler", Scaler()),
            ("rf", RF(n_estimators=self.n_estimators, max_depth=self.max_depth,
                      class_weight="balanced", random_state=self.seed)),
        ])
        self._model.fit(X, y)
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self._model.predict(X).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self._model.predict_proba(X)


class CNN1DBaseline:
    """
    1D-CNN baseline on per-window feature sequences.

    Three conv1d layers + global average pooling + dense.
    """

    def __init__(self, n_features: int = 5, seed: int = 42):
        self.n_features = n_features
        self.seed = seed
        self._model = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 20, batch_size: int = 32) -> None:
        torch, nn = _try_import_torch()
        if torch is None:
            raise ImportError("PyTorch is required for CNN1DBaseline. pip install torch")
        torch.manual_seed(self.seed)

        class Net(nn.Module):
            def __init__(self, n_in: int):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv1d(n_in, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv1d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                    nn.Linear(64, 1),
                )
            def forward(self, x):
                # x: (batch, n_features, n_windows) -> conv1d expects (batch, channels, length)
                return self.net(x)

        self._model = Net(self.n_features)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        X_t = torch.tensor(X.transpose(0, 2, 1), dtype=torch.float32)  # (batch, features, windows)
        y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self._model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self._model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        torch, _ = _try_import_torch()
        self._model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X.transpose(0, 2, 1), dtype=torch.float32)
            logits = self._model(X_t)
            probs = torch.sigmoid(logits).squeeze(1)
            return (probs > 0.5).numpy().astype(np.int64)


def bootstrap_ci(scores: list[float], n_resamples: int = 1000, seed: int = 42) -> tuple[float, float]:
    """
    Compute bootstrap 95% confidence interval on mean of scores.
    """
    rng = np.random.default_rng(seed)
    scores = np.array(scores)
    n = len(scores)
    if n == 0:
        return (0.0, 0.0)
    resample_means = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        resample_means.append(float(np.mean(scores[idx])))
    lo = float(np.percentile(resample_means, 2.5))
    hi = float(np.percentile(resample_means, 97.5))
    return (lo, hi)


def evaluate_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_frames_per_flight: int,
    n_flights: int | None = None,
    fault_start_frame: int | None = None,
) -> dict[str, float]:
    """
    Compute binary classification metrics for fault detection.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels per frame or per flight (0=healthy, 1=faulty).
    y_pred : np.ndarray
        Predicted labels per frame or per flight.
    n_frames_per_flight : int
        Frames per flight, used to compute FA per flight hour.
    n_flights : int | None
        Number of flights, if labels are per-flight. If None, derived from
        len(y_true) // n_frames_per_flight (per-frame mode).
    fault_start_frame : int | None
        Frame index where fault starts (for detection latency, per-frame only).

    Returns
    -------
    dict with keys: macro_f1, fa_per_flight_hour, detection_latency_s, missed_detection_rate
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    # Per-class F1 (binary: healthy=0, faulty=1)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    precision_faulty = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_faulty = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_faulty = 2 * precision_faulty * recall_faulty / (precision_faulty + recall_faulty) if (precision_faulty + recall_faulty) > 0 else 0.0

    precision_healthy = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_healthy = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_healthy = 2 * precision_healthy * recall_healthy / (precision_healthy + recall_healthy) if (precision_healthy + recall_healthy) > 0 else 0.0

    macro_f1 = (f1_faulty + f1_healthy) / 2.0

    # False alarms per flight hour
    if n_flights is not None:
        total_flights = max(1, n_flights)
    else:
        total_flights = max(1, len(y_true) // n_frames_per_flight)
    flight_hours = total_flights * (n_frames_per_flight * 0.02) / 3600.0  # dt=0.02s
    fa_per_flight_hour = fp / flight_hours if flight_hours > 0 else 0.0

    # Detection latency: frames from fault start to first positive prediction
    detection_latency_s = 0.0
    if fault_start_frame is not None and fault_start_frame < len(y_pred):
        for i in range(fault_start_frame, len(y_pred)):
            if y_pred[i] == 1:
                detection_latency_s = (i - fault_start_frame) * 0.02
                break
        else:
            detection_latency_s = float("inf")  # never detected

    # Missed detection rate: fraction of faulty frames never detected
    faulty_frames = int(np.sum(y_true == 1))
    detected_faulty = int(np.sum((y_pred == 1) & (y_true == 1)))
    missed_detection_rate = 1.0 - (detected_faulty / faulty_frames) if faulty_frames > 0 else 0.0

    return {
        "macro_f1": float(macro_f1),
        "fa_per_flight_hour": float(fa_per_flight_hour),
        "detection_latency_s": float(detection_latency_s),
        "missed_detection_rate": float(missed_detection_rate),
    }


class LogisticRegressionBaseline:
    """
    NumPy-only logistic regression baseline on physics residual features.

    L2-regularized, trained with gradient descent. No scikit-learn dependency.
    """

    def __init__(self, lr: float = 0.1, n_iter: int = 1000, l2: float = 1e-4, seed: int = 42):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.seed = seed
        self._w: np.ndarray | None = None
        self._b: float = 0.0
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X.shape
        self._w = rng.normal(0, 0.01, n_features)
        self._b = 0.0

        for _ in range(self.n_iter):
            linear = X @ self._w + self._b
            probs = 1.0 / (1.0 + np.exp(-np.clip(linear, -500, 500)))
            error = probs - y
            grad_w = (X.T @ error) / n_samples + self.l2 * self._w
            grad_b = float(np.mean(error))
            self._w -= self.lr * grad_w
            self._b -= self.lr * grad_b

        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        probs = self.predict_proba(X)
        return (probs > 0.5).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        linear = X @ self._w + self._b
        return 1.0 / (1.0 + np.exp(-np.clip(linear, -500, 500)))


class HybridTransferBaseline:
    """
    SKYBRIDGE proposed architecture: physics-informed cross-aircraft transfer model.

    Architecture (PHI Lab component-specific design):
      1. PhysicsResidualEngine generates channel-wise normalised residuals from
         telemetry (physics-grounded, not purely statistical).
      2. PhysicsFeatureExtractor aggregates residuals into per-flight features
         (mean/max/p95 residual norm, bound violation rate, temporal consistency,
         residual trend slope).
      3. A lightweight logistic regression classifier operates on these features.
      4. Domain normalisation: source and target features are z-scored using
         source-aircraft statistics, reducing aircraft-dependent feature shifts.

    Justification: component-specific (uses aircraft-specific residual engine),
    physics-grounded (residuals from first-order dynamics model), real-time
    feasible (no heavy sequence model per frame — single forward pass of a
    linear model). Uncertainty via bootstrap CI on macro-F1.

    Classification: Proposed (not yet validated against success criteria).
    """

    def __init__(self, lr: float = 0.1, n_iter: int = 1000, l2: float = 1e-4,
                 seed: int = 42, use_source_normalisation: bool = True):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.seed = seed
        self.use_source_normalisation = use_source_normalisation
        self._classifier = LogisticRegressionBaseline(
            lr=lr, n_iter=n_iter, l2=l2, seed=seed
        )
        self._source_mean: np.ndarray | None = None
        self._source_std: np.ndarray | None = None
        self._fitted = False

    def _normalise_source(self, X: np.ndarray) -> np.ndarray:
        """Z-score features using source statistics; store for target normalisation."""
        self._source_mean = X.mean(axis=0)
        self._source_std = X.std(axis=0) + 1e-8
        return (X - self._source_mean) / self._source_std

    def _normalise_target(self, X: np.ndarray) -> np.ndarray:
        """Apply source statistics to target features (domain normalisation)."""
        if self._source_mean is None:
            return X
        return (X - self._source_mean) / self._source_std

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.use_source_normalisation:
            Xn = self._normalise_source(X)
        else:
            Xn = X
        self._classifier.fit(Xn, y)
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        Xn = self._normalise_target(X)
        return self._classifier.predict(Xn)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        Xn = self._normalise_target(X)
        return self._classifier.predict_proba(Xn)


class CORALDomainAdaptation:
    """
    CORAL (Correlation Alignment) domain adaptation baseline.

    Aligns the second-order statistics (covariance) of source and target
    feature distributions by whitening source features with source covariance
    and recoloring with target covariance (Sun & Saenko, 2016).

    Wraps a LogisticRegressionBaseline as the downstream classifier.
    No deep-learning dependency — NumPy only.
    """

    def __init__(self, lr: float = 0.1, n_iter: int = 1000, l2: float = 1e-4, seed: int = 42):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.seed = seed
        self._classifier = LogisticRegressionBaseline(lr=lr, n_iter=n_iter, l2=l2, seed=seed)
        self._coral_transform: np.ndarray | None = None
        self._fitted = False

    @staticmethod
    def _cov_sqrt_inv(X: np.ndarray) -> np.ndarray:
        """Compute C^(-1/2) via eigendecomposition for covariance matrix C.

        Falls back to SVD, then to identity (no whitening) if both fail.
        """
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / max(X.shape[0] - 1, 1)
        n = cov.shape[0]
        # Strong regularization for ill-conditioned covariance
        reg = 1e-3 * np.trace(cov) / n + 1e-6
        cov = cov + reg * np.eye(n)
        try:
            eigvals, eigvecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            try:
                U, S, Vt = np.linalg.svd(cov)
                S_inv_sqrt = 1.0 / np.sqrt(np.maximum(S, 1e-8))
                return (U * S_inv_sqrt) @ Vt
            except np.linalg.LinAlgError:
                return np.eye(n)
        eigvals = np.clip(eigvals, 1e-8, None)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        return inv_sqrt

    @staticmethod
    def _cov_sqrt(X: np.ndarray) -> np.ndarray:
        """Compute C^(1/2) via eigendecomposition.

        Falls back to SVD, then to identity if both fail.
        """
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / max(X.shape[0] - 1, 1)
        n = cov.shape[0]
        reg = 1e-3 * np.trace(cov) / n + 1e-6
        cov = cov + reg * np.eye(n)
        try:
            eigvals, eigvecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            try:
                U, S, Vt = np.linalg.svd(cov)
                S_sqrt = np.sqrt(np.maximum(S, 1e-8))
                return (U * S_sqrt) @ Vt
            except np.linalg.LinAlgError:
                return np.eye(n)
        eigvals = np.clip(eigvals, 1e-8, None)
        sqrt = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        return sqrt

    def fit(self, Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray) -> None:
        """
        Fit the CORAL transformation and downstream classifier.

        Parameters
        ----------
        Xs : (ns, nf) source features
        ys : (ns,) source labels
        Xt : (nt, nf) target features (unlabeled — used only for covariance)
        """
        cs_inv_sqrt = self._cov_sqrt_inv(Xs)
        ct_sqrt = self._cov_sqrt(Xt)
        self._coral_transform = cs_inv_sqrt @ ct_sqrt

        Xs_coral = Xs @ self._coral_transform
        self._classifier.fit(Xs_coral, ys)
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_coral = X @ self._coral_transform
        return self._classifier.predict(X_coral)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_coral = X @ self._coral_transform
        return self._classifier.predict_proba(X_coral)
