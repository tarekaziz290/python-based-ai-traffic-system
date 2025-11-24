"""Bridge utilities for consuming live SUMO/TraCI data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

from control import LanePriority, LaneState

try:
    import traci  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    traci = None  # type: ignore


@dataclass
class TraCIConfig:
    """Configuration for launching and interpreting a SUMO simulation."""

    sumo_binary: str
    config_file: str
    step_length: float = 1.0
    lane_priority_map: Dict[str, LanePriority] = field(default_factory=dict)
    lane_phase_map: Dict[Tuple[str, str], int] = field(default_factory=dict)
    crosswalk_widths: Dict[str, float] = field(default_factory=dict)
    emergency_vehicle_types: Tuple[str, ...] = ("emergency", "fire", "ambulance")
    tram_vehicle_types: Tuple[str, ...] = ("tram",)
    extra_args: Tuple[str, ...] = ()

    def build_command(self, use_gui: bool = False) -> List[str]:
        binary = self.sumo_binary
        if use_gui and not binary.endswith("-gui"):
            binary = f"{binary}-gui"
        cmd = [
            binary,
            "-c",
            self.config_file,
            "--step-length",
            str(self.step_length),
        ]
        cmd.extend(self.extra_args)
        return cmd


class TraCIBridge:
    """Helper around traci to expose lane states and apply signal plans."""

    def __init__(self, config: TraCIConfig, use_gui: bool = False) -> None:
        if traci is None:  # pragma: no cover - executed when traci missing
            raise ImportError("The 'traci' package is unavailable. Install SUMO to proceed.")
        self.config = config
        self.use_gui = use_gui
        self.connected = False

    def connect(self) -> None:
        if self.connected:
            return
        traci.start(self.config.build_command(self.use_gui))
        self.connected = True

    def close(self) -> None:
        if not self.connected:
            return
        traci.close()
        self.connected = False

    def step(self) -> None:
        if not self.connected:
            self.connect()
        traci.simulationStep()

    # ---------------- sensing helpers ---------------- #

    def _lane_priority(self, lane_id: str) -> LanePriority:
        return self.config.lane_priority_map.get(lane_id, LanePriority.CITY)

    def _lane_width_factor(self, lane_id: str) -> float:
        try:
            width = traci.lane.getWidth(lane_id)
        except traci.TraCIException:
            width = 3.5
        return max(width / 3.5, 0.8)

    def _lane_density(self, lane_id: str) -> float:
        occupancy = traci.lane.getLastStepOccupancy(lane_id)
        return min(occupancy / 100.0, 1.0)

    def _lane_has_vehicle_type(self, lane_id: str, types: Iterable[str]) -> bool:
        veh_ids = traci.lane.getLastStepVehicleIDs(lane_id)
        for vid in veh_ids:
            v_type = traci.vehicle.getTypeID(vid)
            if v_type in types:
                return True
        return False

    def detect_network_emergency(self) -> bool:
        """Return True if any emergency vehicle is present."""
        for veh_id in traci.vehicle.getIDList():
            if traci.vehicle.getTypeID(veh_id) in self.config.emergency_vehicle_types:
                return True
        return False

    def get_lane_states(self, intersection_id: str) -> List[LaneState]:
        """Return current LaneState objects for a traffic light controlled junction."""
        lane_ids = traci.trafficlight.getControlledLanes(intersection_id)
        unique_lanes: Dict[str, LaneState] = {}
        for lane_id in lane_ids:
            if lane_id in unique_lanes:
                continue
            veh_count = traci.lane.getLastStepVehicleNumber(lane_id)
            state = LaneState(
                lane_id=lane_id,
                priority=self._lane_priority(lane_id),
                vehicle_count=veh_count,
                width_factor=self._lane_width_factor(lane_id),
                density=self._lane_density(lane_id),
                has_emergency=self._lane_has_vehicle_type(lane_id, self.config.emergency_vehicle_types),
                tram_present=self._lane_has_vehicle_type(lane_id, self.config.tram_vehicle_types),
            )
            unique_lanes[lane_id] = state
        return list(unique_lanes.values())

    def pedestrian_pressure(self, intersection_id: str) -> Tuple[Tuple[float, float], float]:
        """Approximate pressure sensor values using waiting pedestrians."""
        person_ids = traci.person.getIDList()
        if not person_ids:
            return (0.0, 0.0), self.config.crosswalk_widths.get(intersection_id, 8.0)

        waits = [traci.person.getWaitingTime(pid) for pid in person_ids]
        speeds = [traci.person.getSpeed(pid) for pid in person_ids]
        occupancy = min(sum(waits) / (len(waits) * 30.0), 1.0)
        bustle = min(sum(speeds) / (len(speeds) * 1.5), 1.0)
        width = self.config.crosswalk_widths.get(intersection_id, 8.0)
        return (occupancy, bustle), width

    # ---------------- actuation helpers ---------------- #

    def apply_signal_plan(self, intersection_id: str, lane_id: str, green_time: float) -> None:
        """Set the SUMO signal phase based on the computed winner lane."""
        phase_map = self.config.lane_phase_map
        if not phase_map:
            return
        phase_idx = phase_map.get((intersection_id, lane_id))
        if phase_idx is None:
            return
        traci.trafficlight.setPhase(intersection_id, phase_idx)
        traci.trafficlight.setPhaseDuration(intersection_id, max(green_time, 5.0))

