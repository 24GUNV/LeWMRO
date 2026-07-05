import argparse
from pathlib import Path

import numpy as np
import stable_worldmodel as swm

import lewm_envs  # noqa: F401


class TwoRoomFarDoorExpertPolicy(swm.policy.BasePolicy):
    def get_action(self, info_dict, **kwargs):
        proprio = _squeeze_time(info_dict["proprio"])
        goal_state = _squeeze_time(info_dict["goal_state"])
        door_centers = _squeeze_time(info_dict["door_centers"])

        actions = np.zeros((proprio.shape[0], 2), dtype=np.float32)
        for i in range(proprio.shape[0]):
            agent = proprio[i]
            target = goal_state[i]
            door_x, door_y = _first_door_center(door_centers[i])

            left_x = door_x - 18.0
            right_x = door_x + 24.0

            # Approach the deceptive far-away door by aligning vertically first,
            # then crossing the wall horizontally through the doorway.
            if agent[0] < left_x:
                if abs(agent[1] - door_y) > 3.0:
                    waypoint = np.array([agent[0], door_y], dtype=np.float32)
                else:
                    waypoint = np.array([left_x, door_y], dtype=np.float32)
            elif agent[0] < right_x:
                waypoint = np.array([right_x, door_y], dtype=np.float32)
            else:
                if abs(agent[1] - target[1]) > 3.0:
                    waypoint = np.array(
                        [agent[0], target[1]], dtype=np.float32
                    )
                else:
                    waypoint = target

            delta = waypoint - agent
            norm = np.linalg.norm(delta)
            if norm > 1e-6:
                delta = delta / norm
            actions[i] = np.clip(delta, -1.0, 1.0)

        return actions


class PushTGateExpertPolicy(swm.policy.BasePolicy):
    def get_action(self, info_dict, **kwargs):
        agent_pos = _squeeze_time(info_dict["pos_agent"])
        block_pose = _squeeze_time(info_dict["block_pose"])
        goal_pose = _squeeze_time(info_dict["goal_pose"])
        gate_x = _squeeze_time(info_dict["gate_x"]).reshape(-1)
        gate_center = _squeeze_time(info_dict["gate_center"]).reshape(-1)

        actions = np.zeros((agent_pos.shape[0], 2), dtype=np.float32)
        for i in range(agent_pos.shape[0]):
            agent = agent_pos[i]
            block_xy = block_pose[i, :2]
            goal_xy = goal_pose[i, :2]

            waypoints = [
                np.array([gate_x[i] - 46.0, gate_center[i]], dtype=np.float32),
                np.array([gate_x[i] + 56.0, gate_center[i]], dtype=np.float32),
                goal_xy.astype(np.float32),
            ]

            if block_xy[0] < gate_x[i] - 40.0:
                desired_block = waypoints[0]
            elif block_xy[0] < gate_x[i] + 28.0:
                desired_block = waypoints[1]
            else:
                desired_block = waypoints[2]

            push_dir = desired_block - block_xy
            push_dist = np.linalg.norm(push_dir)
            if push_dist > 1e-6:
                push_dir = push_dir / push_dist
            else:
                push_dir = np.zeros_like(push_dir)

            staging_point = block_xy - push_dir * 72.0
            if np.linalg.norm(agent - staging_point) > 34.0:
                target_point = staging_point
            else:
                target_point = block_xy + push_dir * 84.0

            delta = (target_point - agent) / 100.0
            actions[i] = np.clip(delta, -1.0, 1.0)

        return actions


def _first_door_center(values: np.ndarray) -> np.ndarray:
    coords = values.reshape(-1, 2)
    for coord in coords:
        if not np.allclose(coord, 0.0):
            return coord.astype(np.float32)
    raise ValueError("No non-zero door coordinates found in info dict.")


def _squeeze_time(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim > 2 and array.shape[1] == 1:
        array = np.squeeze(array, axis=1)
    return array


def build_world(env_name: str, num_envs: int, max_episode_steps: int) -> swm.World:
    return swm.World(
        env_name=env_name,
        num_envs=num_envs,
        image_shape=(224, 224),
        history_size=1,
        frame_skip=1,
        max_episode_steps=max_episode_steps,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate deceptive planning datasets."
    )
    parser.add_argument(
        "--task",
        choices=("tworoom_far_door", "pusht_gate"),
        required=True,
    )
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    args = parser.parse_args()

    if args.task == "tworoom_far_door":
        max_episode_steps = args.max_episode_steps or 80
        world = build_world(
            "lewm/TwoRoomFarDoor-v0", args.num_envs, max_episode_steps
        )
        policy = TwoRoomFarDoorExpertPolicy()
    else:
        max_episode_steps = args.max_episode_steps or 120
        world = build_world(
            "lewm/PushTGate-v0", args.num_envs, max_episode_steps
        )
        policy = PushTGateExpertPolicy()

    world.set_policy(policy)
    world.record_dataset(
        dataset_name=args.dataset_name,
        episodes=args.episodes,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
