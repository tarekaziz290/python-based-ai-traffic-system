"""Stub Faster R-CNN classifier for real-time perception."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class DetectionCounts:
    pedestrians: int
    vehicles: int
    emergency: int


class FasterRCNNClassifier:
    """Proxy for a real detector. Consumes feature vectors instead of images."""

    def __init__(self, confidence_threshold: float = 0.5) -> None:
        self.confidence_threshold = confidence_threshold

    def infer(self, frame_features: np.ndarray) -> DetectionCounts:
        logits = 1 / (1 + np.exp(-frame_features))
        pedestrians = int(np.sum(logits[:3] > self.confidence_threshold))
        vehicles = int(np.sum(logits[3:6] > self.confidence_threshold))
        emergency = int(np.sum(logits[6:] > self.confidence_threshold))
        return DetectionCounts(pedestrians, vehicles, emergency)

    def summarize(self, detection: DetectionCounts) -> Dict[str, float]:
        total = detection.pedestrians + detection.vehicles + detection.emergency
        scale = total or 1
        return {
            "pedestrian_density": detection.pedestrians / scale,
            "vehicle_mix": detection.vehicles / scale,
            "emergency_probability": detection.emergency / scale,
        }

