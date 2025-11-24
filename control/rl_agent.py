"""Multi-agent reinforcement learning controller."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class RLConfig:
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon: float = 0.1


class MultiIntersectionAgent:
    def __init__(self, action_space: Dict[str, List[str]], config: RLConfig | None = None) -> None:
        self.action_space = action_space
        self.config = config or RLConfig()
        self.q_table: Dict[Tuple[str, str], float] = defaultdict(float)

    def _actions_for(self, intersection_id: str) -> List[str]:
        actions = self.action_space.get(intersection_id)
        if actions:
            return actions
        # Fall back to a global union if intersection not configured
        unique: List[str] = []
        for items in self.action_space.values():
            for action in items:
                if action not in unique:
                    unique.append(action)
        return unique

    def select_action(self, intersection_id: str, observation: str) -> str:
        actions = self._actions_for(intersection_id)
        if not actions:
            raise ValueError(f"No actions configured for intersection {intersection_id}")
        if np.random.rand() < self.config.epsilon:
            return str(np.random.choice(actions))
        values = [self.q_table[(intersection_id, f"{observation}|{a}")] for a in actions]
        best_idx = int(np.argmax(values))
        return actions[best_idx]

    def update(self, intersection_id: str, observation: str, action: str, reward: float, next_observation: str) -> None:
        actions = self._actions_for(intersection_id)
        key = (intersection_id, f"{observation}|{action}")
        next_values = [self.q_table[(intersection_id, f"{next_observation}|{a}")] for a in actions]
        td_target = reward + self.config.gamma * max(next_values, default=0.0)
        td_error = td_target - self.q_table[key]
        self.q_table[key] += self.config.alpha * td_error

    def summarize_policy(self) -> Dict[str, str]:
        policy: Dict[str, str] = {}
        for (intersection_id, state_action), value in self.q_table.items():
            state, action = state_action.split("|")
            key = f"{intersection_id}:{state}"
            if key not in policy:
                policy[key] = action
                continue
            current = policy[key]
            current_value = self.q_table[(intersection_id, f"{state}|{current}")]
            if value > current_value:
                policy[key] = action
        return policy

