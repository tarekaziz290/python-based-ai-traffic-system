"""AI-driven traffic environment that fuses sensors, RL control, and TraCI data."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

import numpy as np

from control import AlertSystem, LaneState, MultiIntersectionAgent, PriorityLogic
from integration import TraCIBridge
from models import FasterRCNNClassifier
from sensors import AudioDetector, LidarTracker, PedestrianEstimator


@dataclass
class IntersectionConfig:
    intersection_id: str
    lanes: List[LaneState]
    lane_ids: List[str] | None = None

    def __post_init__(self) -> None:
        if self.lane_ids is None:
            self.lane_ids = [lane.lane_id for lane in self.lanes]


class TrafficEnvironment:
    def __init__(
        self,
        intersections: List[IntersectionConfig],
        rl_agent: MultiIntersectionAgent,
        priority_logic: PriorityLogic,
        audio_detector: AudioDetector,
        lidar_tracker: LidarTracker,
        pedestrian_estimator: PedestrianEstimator,
        classifier: FasterRCNNClassifier,
        alert_system: AlertSystem,
        traci_bridge: TraCIBridge | None = None,
    ) -> None:
        self.intersections = {cfg.intersection_id: cfg for cfg in intersections}
        self.rl_agent = rl_agent
        self.priority_logic = priority_logic
        self.audio_detector = audio_detector
        self.lidar_tracker = lidar_tracker
        self.pedestrian_estimator = pedestrian_estimator
        self.classifier = classifier
        self.alert_system = alert_system
        self.traci_bridge = traci_bridge
        self.metrics: Dict[str, List[float]] = {
            "delay": [],
            "stops": [],
            "fuel": [],
            "ped_safe": [],
            "alerts": [],
        }

    def _simulate_audio(self) -> Tuple[bool, float]:
        samples = np.random.randn(1024).astype(np.float32)
        sr = 16000
        return self.audio_detector.detect_siren(samples, sr)

    def _simulate_lidar(self) -> Tuple[np.ndarray, np.ndarray]:
        accel = random.uniform(-1.0, 1.0)
        self.lidar_tracker.predict(accel)
        measurement = (random.uniform(5, 50), random.uniform(-5, 15))
        return self.lidar_tracker.update(measurement)

    def _pedestrian_estimate(self, intersection_id: str) -> dict:
        if self.traci_bridge:
            pressure, width = self.traci_bridge.pedestrian_pressure(intersection_id)
        else:
            pressure = (random.random(), random.random())
            width = random.uniform(6, 12)
        estimate = self.pedestrian_estimator.estimate(pressure, width)
        self.metrics["ped_safe"].append(estimate["safe_time"])
        return estimate

    def _simulate_vision(self) -> Dict[str, float]:
        features = np.random.randn(9).astype(np.float32)
        detection = self.classifier.infer(features)
        return self.classifier.summarize(detection)

    def _reward(self, delay: float, stops: float, fuel: float) -> float:
        return -0.7 * delay - 0.2 * stops + 0.1 * fuel

    def _lane_states_for(self, intersection_id: str) -> List[LaneState]:
        if self.traci_bridge:
            return self.traci_bridge.get_lane_states(intersection_id)
        cfg = self.intersections[intersection_id]
        return [replace(lane) for lane in cfg.lanes]

    def step(self) -> Dict[str, dict]:
        if self.traci_bridge:
            self.traci_bridge.step()
            siren = self.traci_bridge.detect_network_emergency()
            score = 0.0
        else:
            siren, score = self._simulate_audio()
        _, _ = self._simulate_lidar()
        vision_summary = self._simulate_vision()
        observations: Dict[str, dict] = {}

        for inter_id, cfg in self.intersections.items():
            lanes = self._lane_states_for(inter_id)
            if not lanes:
                continue
            observation = f"density>{vision_summary['vehicle_mix']:.2f}"
            action_lane_id = self.rl_agent.select_action(inter_id, observation)
            candidate_lane = next((lane for lane in lanes if lane.lane_id == action_lane_id), lanes[0])

            if siren:
                candidate_lane.has_emergency = True
                priority_factor = 1.5
            else:
                priority_factor = 1.0

            winner = self.priority_logic.choose_next_lane(lanes)
            green_time = self.priority_logic.calculate_green_time(winner, priority_factor)
            delay = max(0.0, 90 - green_time)
            stops = max(0.0, winner.vehicle_count - winner.width_factor * 10)
            fuel = max(0.0, winner.vehicle_count * winner.width_factor * 0.1)
            reward = self._reward(delay, stops, fuel)
            self.rl_agent.update(inter_id, observation, action_lane_id, reward, observation)
            self.metrics["delay"].append(delay)
            self.metrics["stops"].append(stops)
            self.metrics["fuel"].append(fuel)

            if self.traci_bridge:
                self.traci_bridge.apply_signal_plan(inter_id, winner.lane_id, green_time)

            reckless = random.random() < 0.1
            delta_x = random.uniform(10, 60)
            delta_v = random.uniform(1, 15)
            alert_info = self.alert_system.reckless_warning(reckless, delta_x, delta_v)
            self.metrics["alerts"].append(float(alert_info["warning_active"]))

            pedestrian_info = self._pedestrian_estimate(inter_id)
            observations[inter_id] = {
                "selected_lane": winner.lane_id,
                "green_time": green_time,
                "delay": delay,
                "reward": reward,
                "pedestrian_safe_time": pedestrian_info["safe_time"],
                "siren_detected": siren,
                "siren_score": score,
                "alert": alert_info,
            }
        return observations

    def summarize(self) -> Dict[str, float]:
        def avg(metric: str) -> float:
            values = self.metrics.get(metric, [])
            return sum(values) / len(values) if values else 0.0

        return {
            "avg_delay": avg("delay"),
            "avg_stops": avg("stops"),
            "avg_fuel": avg("fuel"),
            "avg_ped_safe_time": avg("ped_safe"),
            "alert_rate": avg("alerts"),
        }

    def close(self) -> None:
        if self.traci_bridge:
            self.traci_bridge.close()

