"""Alert system for reckless drivers and safety overrides."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class AlertMetrics:
    ttc_threshold: float = 2.5
    max_deceleration: float = 4.0
    friction_coeff: float = 0.7


class AlertSystem:
    def __init__(self, metrics: AlertMetrics | None = None) -> None:
        self.metrics = metrics or AlertMetrics()

    def time_to_collision(self, delta_x: float, delta_v: float) -> float:
        base = delta_x / max(abs(delta_v), 0.1)
        reaction = self.metrics.max_deceleration / (2 * self.metrics.friction_coeff * 9.81)
        return base + reaction

    def reckless_warning(self, has_run_red: bool, delta_x: float, delta_v: float) -> Dict[str, float | bool]:
        ttc = self.time_to_collision(delta_x, delta_v)
        alert = has_run_red and ttc < self.metrics.ttc_threshold
        return {
            "warning_active": alert,
            "ttc": ttc,
        }

