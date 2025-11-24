"""LiDAR vehicle tracking via Kalman filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class KalmanParams:
    dt: float = 0.5
    process_noise: float = 1.0
    measurement_noise: float = 4.0


class LidarTracker:
    """Linear Kalman filter for (x, v) vehicle states."""

    def __init__(self, params: KalmanParams | None = None) -> None:
        self.params = params or KalmanParams()
        dt = self.params.dt
        self.F = np.array([[1, dt], [0, 1]], dtype=np.float32)
        self.B = np.array([[0.5 * dt ** 2], [dt]], dtype=np.float32)
        self.H = np.eye(2, dtype=np.float32)
        self.Q = self.params.process_noise * np.eye(2, dtype=np.float32)
        self.R = self.params.measurement_noise * np.eye(2, dtype=np.float32)
        self.x = np.zeros((2, 1), dtype=np.float32)
        self.P = np.eye(2, dtype=np.float32)

    def predict(self, control_input: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        u = np.array([[control_input]], dtype=np.float32)
        self.x = self.F @ self.x + self.B @ u
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy(), self.P.copy()

    def update(self, measurement: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
        z = np.array(measurement, dtype=np.float32).reshape(2, 1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P
        return self.x.copy(), self.P.copy()

