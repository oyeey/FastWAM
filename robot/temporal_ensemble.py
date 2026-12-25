from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import threading

import numpy as np


@dataclass(frozen=True)
class ActionPrediction:
    start_step: float
    actions: np.ndarray


class TemporalEnsemble:
    def __init__(
        self,
        *,
        weight_temperature: float = 0.01,
        max_chunks: int = 50,
        interpolator: Callable[[np.ndarray, np.ndarray, float], np.ndarray] | None = None,
        apply_to_gripper: bool = True,
        gripper_dims: tuple[int, ...] = (9, 19),
    ):
        if weight_temperature < 0:
            raise ValueError("weight_temperature 必须 >= 0")
        if max_chunks <= 0:
            raise ValueError("max_chunks 必须 > 0")
        self.weight_temperature = float(weight_temperature)
        self.max_chunks = int(max_chunks)
        self._interpolator = interpolator
        self._apply_to_gripper = apply_to_gripper
        self._gripper_dims = list(gripper_dims)
        self._predictions: deque[ActionPrediction] = deque()
        self._lock = threading.Lock()

    def add(self, start_step: float, actions: np.ndarray) -> int:
        actions = np.asarray(actions, dtype=np.float32)
        if start_step < 0:
            raise ValueError("start_step 必须 >= 0")
        if actions.ndim != 2 or len(actions) == 0:
            raise ValueError("actions 必须是非空二维数组")
        with self._lock:
            self._predictions.append(ActionPrediction(float(start_step), actions.copy()))
            while len(self._predictions) > self.max_chunks:
                self._predictions.popleft()
            return len(self._predictions)

    def action_for_step(self, step: float) -> np.ndarray | None:
        step = self._normalize_step(step)
        with self._lock:
            while self._predictions and (
                self._predictions[0].start_step + len(self._predictions[0].actions) <= step
            ):
                self._predictions.popleft()
            return self._weighted_action(step)

    def clear(self) -> None:
        with self._lock:
            self._predictions.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._predictions)

    @staticmethod
    def _normalize_step(step: float) -> float:
        step = float(step)
        nearest = round(step)
        if abs(step - nearest) < 1e-9:
            return float(nearest)
        return step

    def _weighted_action(self, step: float) -> np.ndarray | None:
        weighted = None
        weight_sum = 0.0
        latest_action = None
        for prediction in self._predictions:
            age = step - prediction.start_step
            if age < 0 or age >= len(prediction.actions):
                continue
            left = int(np.floor(age))
            fraction = age - left
            right = left + 1
            action = prediction.actions[left]
            if fraction > 0 and right < len(prediction.actions):
                if self._interpolator is None:
                    action = (1.0 - fraction) * action + fraction * prediction.actions[right]
                else:
                    action = self._interpolator(action, prediction.actions[right], fraction)
            latest_action = action
            weight = float(np.exp(-self.weight_temperature * age))
            if weighted is None:
                weighted = weight * action
            else:
                weighted += weight * action
            weight_sum += weight
        if weighted is None:
            return None
        result = (weighted / weight_sum).astype(np.float32)
        if not self._apply_to_gripper:
            result[self._gripper_dims] = latest_action[self._gripper_dims]
        return result
