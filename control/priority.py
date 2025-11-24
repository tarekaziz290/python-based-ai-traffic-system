"""Priority computation and green-time allocation logic."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List


class LanePriority(Enum):
    HIGHWAY = auto()
    CONNECTOR = auto()
    CITY = auto()
    VILLAGE = auto()
    TRAM = auto()
    EMERGENCY = auto()
    EVENT = auto()


PRIORITY_RANK = {
    LanePriority.EMERGENCY: 6,
    LanePriority.TRAM: 5,
    LanePriority.HIGHWAY: 4,
    LanePriority.CONNECTOR: 3,
    LanePriority.CITY: 2,
    LanePriority.EVENT: 2,
    LanePriority.VILLAGE: 1,
}


@dataclass
class LaneState:
    lane_id: str
    priority: LanePriority
    vehicle_count: int
    width_factor: float
    density: float
    has_emergency: bool = False
    tram_present: bool = False


class PriorityLogic:
    def __init__(self) -> None:
        self.priority_table = PRIORITY_RANK

    def calculate_green_time(self, lane: LaneState, priority_factor: float = 1.0) -> float:
        cv = max(lane.vehicle_count, 1)
        width = max(lane.width_factor, 0.8)
        return (cv * width) / max(priority_factor, 0.5)

    def choose_next_lane(self, lanes: List[LaneState]) -> LaneState:
        sorted_lanes = sorted(
            lanes,
            key=lambda lane: (
                lane.has_emergency,
                lane.tram_present,
                self.priority_table.get(lane.priority, 0),
                lane.density,
                lane.vehicle_count,
            ),
            reverse=True,
        )
        return sorted_lanes[0]

    def lane_metrics(self, lanes: List[LaneState]) -> Dict[str, float]:
        total_density = sum(l.density for l in lanes) or 1
        return {
            "avg_density": total_density / len(lanes),
            "max_density_lane": max(lanes, key=lambda l: l.density).lane_id,
        }

