from __future__ import annotations

from copy import deepcopy

import numpy as np

from stable_worldmodel.envs.pusht.env import PushT


class PushTGateEnv(PushT):
    """Push-style task with an internal wall and a narrow gate near the top."""

    def __init__(
        self,
        render_mode: str = "rgb_array",
        init_value: dict | None = None,
        barrier_x: float = 256.0,
        gate_center_y: float = 170.0,
        gate_half_height: float = 38.0,
    ):
        super().__init__(render_mode=render_mode, init_value=None)
        self.env_name = "PushTGate"
        self.barrier_x = float(barrier_x)
        self.gate_center_y = float(gate_center_y)
        self.gate_half_height = float(gate_half_height)
        self.base_variation_values = {
            "agent.shape": 0,
            "agent.angle": 0.0,
            "agent.velocity": np.array([0.0, 0.0], dtype=np.float64),
            "block.shape": 4,
            "block.angle": 0.0,
            "goal.angle": 0.0,
        }
        if init_value is not None:
            self.base_variation_values.update(_flatten_nested(init_value))

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        options = deepcopy(options or {})

        if options.get("state") is None:
            agent_state = np.array(
                [
                    rng.uniform(90.0, 135.0),
                    rng.uniform(360.0, 430.0),
                ],
                dtype=np.float64,
            )
            block_state = np.array(
                [
                    rng.uniform(150.0, 205.0),
                    rng.uniform(305.0, 360.0),
                ],
                dtype=np.float64,
            )
            options["state"] = np.concatenate(
                [agent_state, block_state, [0.0], [0.0, 0.0]]
            )

        goal_state = options.get("goal_state")
        if goal_state is None:
            goal_pos = np.array(
                [
                    rng.uniform(370.0, 420.0),
                    rng.uniform(145.0, 185.0),
                ],
                dtype=np.float64,
            )
            agent_goal = np.array(
                [goal_pos[0] - 65.0, goal_pos[1]], dtype=np.float64
            )
            goal_state = np.concatenate(
                [agent_goal, goal_pos, [0.0], [0.0, 0.0]]
            )
            options["goal_state"] = goal_state
        goal_pos = np.asarray(goal_state[2:4], dtype=np.float64)

        user_values = options.get("variation_values", {})
        fixed_values = dict(self.base_variation_values)
        fixed_values["goal.position"] = goal_pos
        fixed_values.update(user_values)
        options["variation_values"] = fixed_values

        obs, info = super().reset(seed=seed, options=options)
        self.goal_pose = np.concatenate([goal_pos, [0.0]])
        return obs, self._augment_info(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return obs, reward, terminated, truncated, self._augment_info(info)

    def eval_state(self, goal_state, cur_state):
        pos_diff = np.linalg.norm(goal_state[2:4] - cur_state[2:4])
        angle_diff = np.abs(goal_state[4] - cur_state[4])
        angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
        success = pos_diff < 20 and angle_diff < np.pi / 9
        state_dist = np.linalg.norm(goal_state[2:5] - cur_state[2:5])
        return success, state_dist

    def _setup(self):
        super()._setup()

        gap_top = self.gate_center_y + self.gate_half_height
        gap_bottom = self.gate_center_y - self.gate_half_height
        barrier_segments = [
            self._add_segment(
                (self.barrier_x, 506), (self.barrier_x, gap_top), 4
            ),
            self._add_segment(
                (self.barrier_x, gap_bottom), (self.barrier_x, 5), 4
            ),
        ]
        self.space.add(*barrier_segments)

    def _augment_info(self, info: dict) -> dict:
        info["gate_x"] = np.array([self.barrier_x], dtype=np.float32)
        info["gate_center"] = np.array([self.gate_center_y], dtype=np.float32)
        info["gate_half_height"] = np.array(
            [self.gate_half_height], dtype=np.float32
        )
        return info


def _merge_nested(base: dict, update: dict) -> dict:
    merged = deepcopy(base)
    for key, value in update.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _merge_nested(merged[key], value)
        else:
            merged[key] = value
    return merged


def _flatten_nested(values: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in values.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_nested(value, full_key))
        else:
            flat[full_key] = value
    return flat
