from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import gymnasium as gym
import h5py
import hdf5plugin  # noqa: F401
import numpy as np

import lewm_envs  # noqa: F401


def _episode_filter_mask(
    episode_idx: np.ndarray,
    *,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
) -> np.ndarray:
    if episode_filter == "all" or episode_mod <= 0:
        return np.ones_like(episode_idx, dtype=bool)

    remainder_mask = (episode_idx.astype(np.int64) % int(episode_mod)) == int(
        episode_remainder
    )
    if episode_filter == "include":
        return remainder_mask
    if episode_filter == "exclude":
        return ~remainder_mask
    raise ValueError(f"Unknown episode_filter: {episode_filter}")


def _angle_error(a: float, b: float) -> float:
    err = abs(float(a) - float(b))
    return float(min(err, 2 * np.pi - err))


def _pose_metrics(block_pose: np.ndarray, target_pose: np.ndarray) -> dict:
    pos_error = float(np.linalg.norm(block_pose[:2] - target_pose[:2]))
    angle_error = _angle_error(block_pose[2], target_pose[2])
    return {
        "block_goal_pos_error": pos_error,
        "block_goal_angle_error": angle_error,
        "block_goal_pose_error": float(np.sqrt(pos_error**2 + angle_error**2)),
        "success_threshold": bool(pos_error < 20.0 and angle_error < np.pi / 9),
    }


def _valid_start_rows(
    f: h5py.File,
    *,
    goal_offset_steps: int,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
    start_step_mode: str,
) -> np.ndarray:
    ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
    episode_idx = np.asarray(f[ep_key])
    step_idx = np.asarray(f["step_idx"])
    ep_len = np.asarray(f["ep_len"])

    max_start_per_ep = ep_len - int(goal_offset_steps) - 1
    max_start_per_row = max_start_per_ep[episode_idx.astype(np.int64)]

    valid = step_idx <= max_start_per_row
    valid &= _episode_filter_mask(
        episode_idx,
        episode_mod=episode_mod,
        episode_remainder=episode_remainder,
        episode_filter=episode_filter,
    )
    if start_step_mode == "zero":
        valid &= step_idx == 0
    elif start_step_mode == "nonzero":
        valid &= step_idx > 0
    elif start_step_mode != "all":
        raise ValueError(f"Unknown start_step_mode: {start_step_mode}")

    return np.nonzero(valid)[0]


def _row_lookup(f: h5py.File) -> dict[tuple[int, int], int]:
    ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
    episode_idx = np.asarray(f[ep_key])
    step_idx = np.asarray(f["step_idx"])
    return {
        (int(ep), int(step)): int(row)
        for row, (ep, step) in enumerate(zip(episode_idx, step_idx, strict=True))
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay recorded PushT expert actions after resetting from dataset "
            "rows. This diagnoses whether dataset-start eval is faithful for "
            "mid-contact PushT states."
        )
    )
    parser.add_argument("--dataset-name", default="pusht_gate_v2_expert")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--env-name", default="lewm/PushTGate-v0")
    parser.add_argument("--num-eval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--eval-budget", type=int, default=75)
    parser.add_argument("--episode-mod", type=int, default=0)
    parser.add_argument("--episode-remainder", type=int, default=0)
    parser.add_argument(
        "--episode-filter",
        choices=["all", "include", "exclude"],
        default="all",
    )
    parser.add_argument(
        "--start-step-mode",
        choices=["all", "zero", "nonzero"],
        default="all",
    )
    return parser.parse_args()


def _get_info(env: gym.Env) -> dict:
    base = env.unwrapped
    info = base._get_info()
    if hasattr(base, "_augment_info"):
        info = base._augment_info(info)
    return info


def main() -> None:
    args = parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    cache_dir = args.cache_dir or Path(os.environ.get("STABLEWM_HOME", "data"))
    dataset_path = cache_dir / f"{args.dataset_name}.h5"

    with h5py.File(dataset_path, "r") as f:
        valid_rows = _valid_start_rows(
            f,
            goal_offset_steps=args.goal_offset_steps,
            episode_mod=args.episode_mod,
            episode_remainder=args.episode_remainder,
            episode_filter=args.episode_filter,
            start_step_mode=args.start_step_mode,
        )
        num_eval = int(args.num_eval)
        if len(valid_rows) < num_eval:
            print(
                f"Only {len(valid_rows)} valid starts for mode "
                f"{args.start_step_mode}; using all available instead of "
                f"requested {num_eval}.",
                flush=True,
            )
            num_eval = len(valid_rows)

        rng = np.random.default_rng(args.seed)
        sampled = np.sort(rng.choice(valid_rows, size=num_eval, replace=False))
        lookup = _row_lookup(f)

        ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
        episode_idx = np.asarray(f[ep_key])
        step_idx = np.asarray(f["step_idx"])
        state = np.asarray(f["state"], dtype=np.float64)
        action = np.asarray(f["action"], dtype=np.float32)

        env = gym.make(args.env_name, render_mode="rgb_array")
        episodes = []
        for eval_idx, row in enumerate(sampled):
            row = int(row)
            ep = int(episode_idx[row])
            start_step = int(step_idx[row])
            goal_step = start_step + int(args.goal_offset_steps)
            goal_row = lookup[(ep, goal_step)]
            target_state = state[goal_row]
            target_pose = target_state[2:5]

            # Match stable_worldmodel.World.evaluate_from_dataset: reset the
            # env normally, then apply dataset state/goal callables. Passing the
            # future state through reset can violate PushTGate's static goal
            # variation bounds when an intermediate block state overshoots x=450.
            env.reset(seed=args.seed + eval_idx)
            base = env.unwrapped
            base._set_state(state[row])
            base._set_goal_state(target_state)
            if hasattr(base, "goal_pose"):
                base.goal_pose = np.asarray(target_pose, dtype=np.float64).copy()
            info = _get_info(env)

            metrics = [_pose_metrics(info["block_pose"], target_pose)]
            terminated = bool(metrics[-1]["success_threshold"])
            truncated = False
            success_step = 0 if terminated else None
            max_contacts = int(np.asarray(info.get("n_contacts", 0)).max())

            for local_step in range(args.eval_budget):
                action_row = lookup.get((ep, start_step + local_step))
                if action_row is None:
                    break
                _, _, terminated, truncated, info = env.step(action[action_row])
                step_metrics = _pose_metrics(info["block_pose"], target_pose)
                metrics.append(step_metrics)
                max_contacts = max(
                    max_contacts,
                    int(np.asarray(info.get("n_contacts", 0)).max()),
                )
                if terminated and success_step is None:
                    success_step = local_step + 1
                if terminated or truncated:
                    break

            final = metrics[-1]
            min_pos_error = min(m["block_goal_pos_error"] for m in metrics)
            min_pose_error = min(m["block_goal_pose_error"] for m in metrics)
            episodes.append(
                {
                    "episode_idx": ep,
                    "start_step": start_step,
                    "goal_step": goal_step,
                    "success": bool(terminated),
                    "success_step": success_step,
                    "truncated": bool(truncated),
                    "steps_run": len(metrics) - 1,
                    "final_block_goal_pos_error": final["block_goal_pos_error"],
                    "final_block_goal_angle_error": final["block_goal_angle_error"],
                    "final_block_goal_pose_error": final["block_goal_pose_error"],
                    "min_block_goal_pos_error": float(min_pos_error),
                    "min_block_goal_pose_error": float(min_pose_error),
                    "max_contacts": int(max_contacts),
                }
            )

        env.close()

    success = np.asarray([ep["success"] for ep in episodes], dtype=bool)
    final_pos = np.asarray(
        [ep["final_block_goal_pos_error"] for ep in episodes],
        dtype=np.float64,
    )
    min_pos = np.asarray(
        [ep["min_block_goal_pos_error"] for ep in episodes],
        dtype=np.float64,
    )
    output = {
        "config": {
            "dataset_name": args.dataset_name,
            "env_name": args.env_name,
            "num_eval_requested": args.num_eval,
            "num_eval": int(len(episodes)),
            "seed": args.seed,
            "goal_offset_steps": args.goal_offset_steps,
            "eval_budget": args.eval_budget,
            "episode_mod": args.episode_mod,
            "episode_remainder": args.episode_remainder,
            "episode_filter": args.episode_filter,
            "start_step_mode": args.start_step_mode,
        },
        "summary": {
            "success_rate": float(success.mean() * 100.0),
            "success_count": int(success.sum()),
            "final_block_goal_pos_error_mean": float(final_pos.mean()),
            "final_block_goal_pos_error_median": float(np.median(final_pos)),
            "min_block_goal_pos_error_mean": float(min_pos.mean()),
            "min_block_goal_pos_error_median": float(np.median(min_pos)),
            "mean_steps_run": float(
                np.mean([ep["steps_run"] for ep in episodes])
            ),
            "mean_max_contacts": float(
                np.mean([ep["max_contacts"] for ep in episodes])
            ),
        },
        "episodes": episodes,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2))
    print(json.dumps(output["summary"], indent=2), flush=True)
    print(f"Saved replay diagnostic to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
