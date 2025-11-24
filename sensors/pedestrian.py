"""Pressure sensor based pedestrian intent detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PedestrianConfig:
    avg_speed: float = 1.2  # m/s
    safety_buffer: float = 3.0


class PedestrianEstimator:
    def __init__(self, config: PedestrianConfig | None = None) -> None:
        self.config = config or PedestrianConfig()

    def safe_crossing_time(self, crosswalk_width: float, crowd_factor: float = 1.0) -> float:
        dt = crosswalk_width * crowd_factor
        base = dt / max(self.config.avg_speed, 0.1)
        return base + self.config.safety_buffer

    def hold_time(self, width: float) -> float:
        return max(15.0, 2.5 * width)

    def estimate(self, pressure_map: Tuple[float, float], crosswalk_width: float) -> dict:
        occupancy, bustle = pressure_map
        intent = occupancy > 0.3 or bustle > 0.4
        t_safe = self.safe_crossing_time(crosswalk_width, crowd_factor=max(1.0, bustle * 2))
        return {
            "intent_detected": intent,
            "safe_time": t_safe,
            "hold_time": self.hold_time(crosswalk_width) if intent and bustle > 0.8 else 0.0,
        }

