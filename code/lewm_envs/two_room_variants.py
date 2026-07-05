from __future__ import annotations

from copy import deepcopy

import numpy as np

from stable_worldmodel.envs.two_room.env import TwoRoomEnv


class TwoRoomFarDoorEnv(TwoRoomEnv):
    """TwoRoom variant where the only door is far from the straight-line goal path."""

    def __init__(
        self,
        render_mode: str = "rgb_array",
        render_target: bool = False,
        init_value: dict | None = None,
        door_y_range: tuple[int, int] = (42, 74),
        agent_x_range: tuple[int, int] = (40, 78),
        target_x_range: tuple[int, int] = (146, 184),
        lower_band_y_range: tuple[int, int] = (150, 188),
        door_half_extent: int = 10,
    ):
        super().__init__(
            render_mode=render_mode,
            render_target=render_target,
            init_value=None,
        )
        self.env_name = "TwoRoomFarDoor"
        self.door_y_range = door_y_range
        self.agent_x_range = agent_x_range
        self.target_x_range = target_x_range
        self.lower_band_y_range = lower_band_y_range
        self.door_half_extent = int(door_half_extent)
        self.base_variation_values = {
            "wall.axis": 1,
            "wall.thickness": 10,
            "door.number": 1,
            "door.size": np.array(
                [self.door_half_extent, 14, 14], dtype=np.int64
            ),
            "rendering.render_target": int(self.render_target_flag),
            "task.min_steps": 30,
        }
        if init_value is not None:
            self.base_variation_values.update(_flatten_nested(init_value))

        # Replay resets resample structure keys before applying dataset values.
        # Use init positions that are valid for both wall orientations so the
        # variation-space consistency check cannot fail early.
        self.variation_space.set_init_value(
            {
                "agent.position": np.array([60.0, 60.0], dtype=np.float32),
                "target.position": np.array([164.0, 164.0], dtype=np.float32),
            }
        )

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        options = deepcopy(options or {})

        door_y = int(
            options.pop(
                "door_center_y",
                rng.integers(self.door_y_range[0], self.door_y_range[1] + 1),
            )
        )

        if options.get("state") is None:
            options["state"] = np.array(
                [
                    rng.uniform(*self.agent_x_range),
                    rng.uniform(*self.lower_band_y_range),
                ],
                dtype=np.float32,
            )

        if options.get("target_state") is None:
            options["target_state"] = np.array(
                [
                    rng.uniform(*self.target_x_range),
                    rng.uniform(*self.lower_band_y_range),
                ],
                dtype=np.float32,
            )

        user_values = options.get("variation_values", {})
        fixed_values = dict(self.base_variation_values)
        fixed_values["door.position"] = np.array(
            [door_y, door_y, door_y], dtype=np.int64
        )
        fixed_values.update(user_values)
        options["variation_values"] = fixed_values

        obs, info = super().reset(seed=seed, options=options)
        return obs, self._augment_info(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return obs, reward, terminated, truncated, self._augment_info(info)

    def _set_door_center_y(self, door_center_y):
        door_y = int(np.asarray(door_center_y).reshape(-1)[0])
        self.variation_space["door"]["position"].set_value(
            np.array([door_y, door_y, door_y], dtype=np.int64)
        )
        self._cache_params()
        self._target_img = self._render_frame(agent_pos=self.target_position)

    def _augment_info(self, info: dict) -> dict:
        obs = self._get_obs().detach().cpu().numpy()
        info["navigation_state"] = obs
        info["door_centers"] = obs[4:].copy()
        info["distance_to_target"] = float(
            np.linalg.norm(
                self.agent_position.detach().cpu().numpy()
                - self.target_position.detach().cpu().numpy()
            )
        )
        info["door_center_y"] = np.array(
            [float(self.door_positions[0].item())], dtype=np.float32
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
