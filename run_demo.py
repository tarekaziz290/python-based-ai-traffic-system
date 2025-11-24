"""CLI demo for the AI-based dynamic traffic controller."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from control import AlertSystem, LanePriority, LaneState, MultiIntersectionAgent, PriorityLogic
from integration import TraCIConfig, TraCIBridge
from models import FasterRCNNClassifier
from sensors import AudioDetector, LidarTracker, PedestrianEstimator
from simulation import TrafficEnvironment, IntersectionConfig


def _default_intersections() -> List[IntersectionConfig]:
    lanes = [
        LaneState("H1", LanePriority.HIGHWAY, vehicle_count=30, width_factor=1.2, density=0.8),
        LaneState("C1", LanePriority.CITY, vehicle_count=18, width_factor=1.0, density=0.6, tram_present=True),
        LaneState("V1", LanePriority.VILLAGE, vehicle_count=10, width_factor=0.9, density=0.4),
        LaneState("E1", LanePriority.CONNECTOR, vehicle_count=22, width_factor=1.1, density=0.7),
    ]
    return [IntersectionConfig("X1", lanes)]


def load_intersections(config_path: str | None) -> List[IntersectionConfig]:
    if not config_path:
        return _default_intersections()
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    intersections: List[IntersectionConfig] = []
    for inter in data.get("intersections", []):
        lanes: List[LaneState] = []
        for lane in inter.get("lanes", []):
            priority_name = lane.get("priority", "CITY").upper()
            priority = LanePriority[priority_name]
            lanes.append(
                LaneState(
                    lane_id=lane["id"],
                    priority=priority,
                    vehicle_count=lane.get("vehicle_count", 10),
                    width_factor=lane.get("width_factor", 1.0),
                    density=lane.get("density", 0.5),
                    has_emergency=False,
                    tram_present=lane.get("tram_present", False),
                )
            )
        intersections.append(IntersectionConfig(inter["id"], lanes))
    return intersections


def parse_lane_priority_map(raw: str | None) -> Dict[str, LanePriority]:
    mapping: Dict[str, LanePriority] = {}
    if not raw:
        return mapping
    for part in raw.split(","):
        if not part:
            continue
        lane_id, priority_name = part.split(":")
        mapping[lane_id] = LanePriority[priority_name.upper()]
    return mapping


def parse_lane_phase_map(raw: str | None) -> Dict[Tuple[str, str], int]:
    mapping: Dict[Tuple[str, str], int] = {}
    if not raw:
        return mapping
    for part in raw.split(","):
        if not part:
            continue
        intersection_id, lane_id, phase = part.split(":")
        mapping[(intersection_id, lane_id)] = int(phase)
    return mapping


def parse_crosswalk_widths(raw: str | None) -> Dict[str, float]:
    mapping: Dict[str, float] = {}
    if not raw:
        return mapping
    for part in raw.split(","):
        if not part:
            continue
        intersection_id, width = part.split(":")
        mapping[intersection_id] = float(width)
    return mapping


def build_environment(args: argparse.Namespace) -> TrafficEnvironment:
    random.seed(args.seed)
    np.random.seed(args.seed)

    intersections = load_intersections(args.lane_config)
    action_space = {cfg.intersection_id: cfg.lane_ids or [lane.lane_id for lane in cfg.lanes] for cfg in intersections}

    rl_agent = MultiIntersectionAgent(action_space=action_space)
    priority_logic = PriorityLogic()
    audio_detector = AudioDetector()
    lidar_tracker = LidarTracker()
    pedestrian_estimator = PedestrianEstimator()
    classifier = FasterRCNNClassifier()
    alert_system = AlertSystem()

    traci_bridge = None
    if args.sumo_config:
        lane_priority_map = parse_lane_priority_map(args.lane_priority_map)
        if not lane_priority_map:
            lane_priority_map = {
                lane.lane_id: lane.priority for cfg in intersections for lane in cfg.lanes
            }
        lane_phase_map = parse_lane_phase_map(args.phase_map)
        crosswalk_widths = parse_crosswalk_widths(args.crosswalk_widths)
        extra_args = tuple(args.sumo_extra_args.strip().split()) if args.sumo_extra_args else ()
        traci_config = TraCIConfig(
            sumo_binary=args.sumo_binary,
            config_file=args.sumo_config,
            step_length=args.sumo_step,
            lane_priority_map=lane_priority_map,
            lane_phase_map=lane_phase_map,
            crosswalk_widths=crosswalk_widths,
            extra_args=extra_args,
        )
        traci_bridge = TraCIBridge(traci_config, use_gui=args.use_gui)

    return TrafficEnvironment(
        intersections,
        rl_agent,
        priority_logic,
        audio_detector,
        lidar_tracker,
        pedestrian_estimator,
        classifier,
        alert_system,
        traci_bridge=traci_bridge,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI traffic optimization demo")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lane-config", type=str, help="Path to JSON lane/intersection config file")

    parser.add_argument("--sumo-config", type=str, help="Path to SUMO .sumocfg file")
    parser.add_argument("--sumo-binary", type=str, default="sumo", help="SUMO binary (sumo or sumo-gui)")
    parser.add_argument("--sumo-step", type=float, default=1.0, help="Simulation step length")
    parser.add_argument("--use-gui", action="store_true", help="Use SUMO GUI binary")
    parser.add_argument("--sumo-extra-args", type=str, default="", help="Additional args passed to SUMO")
    parser.add_argument("--lane-priority-map", type=str, help="CSV lane_id:PRIORITY overrides for SUMO lanes")
    parser.add_argument("--phase-map", type=str, help="CSV intersection:lane:phase mapping for signal control")
    parser.add_argument("--crosswalk-widths", type=str, help="CSV intersection:width for pedestrian buffers")

    args = parser.parse_args()

    env = build_environment(args)
    try:
        for step in range(args.steps):
            obs = env.step()
            print(f"Step {step + 1}:")
            for inter_id, info in obs.items():
                print(
                    f"  {inter_id} -> lane={info['selected_lane']} green={info['green_time']:.1f}s "
                    f"delay={info['delay']:.1f}s alert={info['alert']['warning_active']}"
                )
                print(
                    f"       sensors: siren={info['siren_detected']} (score={info['siren_score']:.2f}) "
                    f"ped_safe={info['pedestrian_safe_time']:.1f}s TTC={info['alert']['ttc']:.1f}"
                )
        summary = env.summarize()
        print("\nSummary Metrics")
        for k, v in summary.items():
            print(f"  {k}: {v:.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

