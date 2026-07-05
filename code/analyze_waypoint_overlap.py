import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import stable_worldmodel as swm
import torch
from sklearn import preprocessing


def episode_filter_mask(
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


def resolve_path(path: str | Path, cache_dir: str | Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    candidate = Path(cache_dir or swm.data.utils.get_cache_dir()) / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(path)


def normalize_proprio(
    proprio: np.ndarray,
    *,
    stats_checkpoint: str | None,
    cache_dir: Path,
) -> np.ndarray:
    if stats_checkpoint:
        payload = torch.load(
            resolve_path(stats_checkpoint, cache_dir=cache_dir),
            map_location="cpu",
            weights_only=False,
        )
        stats = payload["stats"]
        mean = np.asarray(stats["proprio_mean"], dtype=np.float32)
        scale = np.asarray(stats["proprio_scale"], dtype=np.float32)
        return ((proprio - mean) / scale).astype(np.float32)

    scaler = preprocessing.StandardScaler()
    fit_rows = proprio[~np.isnan(proprio).any(axis=1)]
    return scaler.fit(fit_rows).transform(proprio).astype(np.float32)


def build_eval_rows(
    episode_idx: np.ndarray,
    step_idx: np.ndarray,
    *,
    seed: int,
    num_eval: int,
    goal_offset_steps: int,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
) -> np.ndarray:
    ep_indices = np.unique(episode_idx)
    episode_len = np.asarray(
        [np.max(step_idx[episode_idx == ep_id]) + 1 for ep_id in ep_indices]
    )
    max_start_idx = episode_len - int(goal_offset_steps) - 1
    max_start_by_ep = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    valid_mask = step_idx <= np.asarray([max_start_by_ep[ep_id] for ep_id in episode_idx])
    valid_mask &= episode_filter_mask(
        episode_idx,
        episode_mod=episode_mod,
        episode_remainder=episode_remainder,
        episode_filter=episode_filter,
    )
    valid_rows = np.nonzero(valid_mask)[0]
    if len(valid_rows) < num_eval:
        raise ValueError(f"Only {len(valid_rows)} valid rows for num_eval={num_eval}")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(valid_rows, size=num_eval, replace=False))


def build_library_rows(
    episode_idx: np.ndarray,
    step_idx: np.ndarray,
    *,
    action_block: int,
    prefix_steps: int,
    waypoint_action_steps: int,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
    library_fraction: float,
    max_library_size: int | None,
    library_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    required_action_steps = max(
        int(prefix_steps) * int(action_block),
        int(waypoint_action_steps),
    )
    library_episode_mask = episode_filter_mask(
        episode_idx,
        episode_mod=episode_mod,
        episode_remainder=episode_remainder,
        episode_filter=episode_filter,
    )
    current_rows = []
    waypoint_rows = []
    for ep_id in np.unique(episode_idx[library_episode_mask]):
        row_idx = np.nonzero(episode_idx == ep_id)[0]
        order = np.argsort(step_idx[row_idx])
        row_idx = row_idx[order]
        steps = step_idx[row_idx]
        for start in range(0, len(row_idx) - required_action_steps):
            end = start + required_action_steps + 1
            expected = np.arange(steps[start], steps[start] + required_action_steps + 1)
            if not np.array_equal(steps[start:end], expected):
                continue
            current_rows.append(row_idx[start])
            waypoint_rows.append(row_idx[start + waypoint_action_steps])

    current_rows = np.asarray(current_rows, dtype=np.int64)
    waypoint_rows = np.asarray(waypoint_rows, dtype=np.int64)
    original_size = len(current_rows)
    keep_size = original_size
    if library_fraction < 1.0:
        keep_size = min(keep_size, max(1, int(round(original_size * library_fraction))))
    if max_library_size is not None:
        keep_size = min(keep_size, int(max_library_size))
    if keep_size < original_size:
        rng = np.random.default_rng(library_seed)
        keep = np.sort(rng.choice(original_size, size=keep_size, replace=False))
        current_rows = current_rows[keep]
        waypoint_rows = waypoint_rows[keep]
    return current_rows, waypoint_rows


def summarize_bool(values):
    return float(np.mean(values)) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", default="tworoom_far_door_v2_expert")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-eval", type=int, default=200)
    parser.add_argument("--goal-offset-steps", type=int, default=25)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--prefix-steps", type=int, default=3)
    parser.add_argument("--waypoint-action-steps", type=int, default=15)
    parser.add_argument("--waypoint-samples", type=int, default=128)
    parser.add_argument("--neighbor-pool", type=int, default=128)
    parser.add_argument("--library-fraction", type=float, default=1.0)
    parser.add_argument("--max-library-size", type=int, default=None)
    parser.add_argument("--library-seed", type=int, default=42)
    parser.add_argument("--stats-checkpoint", default=None)
    parser.add_argument("--eval-episode-mod", type=int, default=0)
    parser.add_argument("--eval-episode-remainder", type=int, default=0)
    parser.add_argument(
        "--eval-episode-filter",
        choices=["all", "include", "exclude"],
        default="all",
    )
    parser.add_argument("--library-episode-mod", type=int, default=0)
    parser.add_argument("--library-episode-remainder", type=int, default=0)
    parser.add_argument(
        "--library-episode-filter",
        choices=["all", "include", "exclude"],
        default="all",
    )
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    dataset_path = cache_dir / f"{args.dataset_name}.h5"
    with h5py.File(dataset_path, "r") as f:
        ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
        episode_idx = np.asarray(f[ep_key])
        step_idx = np.asarray(f["step_idx"])
        proprio = np.asarray(f["proprio"], dtype=np.float32)

    norm_proprio = normalize_proprio(
        proprio,
        stats_checkpoint=args.stats_checkpoint,
        cache_dir=cache_dir,
    )
    eval_rows = build_eval_rows(
        episode_idx,
        step_idx,
        seed=args.seed,
        num_eval=args.num_eval,
        goal_offset_steps=args.goal_offset_steps,
        episode_mod=args.eval_episode_mod,
        episode_remainder=args.eval_episode_remainder,
        episode_filter=args.eval_episode_filter,
    )
    current_rows, waypoint_rows = build_library_rows(
        episode_idx,
        step_idx,
        action_block=args.action_block,
        prefix_steps=args.prefix_steps,
        waypoint_action_steps=args.waypoint_action_steps,
        episode_mod=args.library_episode_mod,
        episode_remainder=args.library_episode_remainder,
        episode_filter=args.library_episode_filter,
        library_fraction=args.library_fraction,
        max_library_size=args.max_library_size,
        library_seed=args.library_seed,
    )

    lib_current = norm_proprio[current_rows]
    eval_current = norm_proprio[eval_rows]
    distances = ((eval_current[:, None, :] - lib_current[None, :, :]) ** 2).sum(axis=-1)
    candidate_count = min(max(args.waypoint_samples, args.neighbor_pool), len(current_rows))
    candidate_indices = np.argpartition(distances, kth=candidate_count - 1, axis=1)[
        :, :candidate_count
    ]
    candidate_distances = np.take_along_axis(distances, candidate_indices, axis=1)
    order = np.argsort(candidate_distances, axis=1)
    candidate_indices = np.take_along_axis(candidate_indices, order, axis=1)
    nearest = candidate_indices[:, 0]

    current_row_set = set(current_rows.tolist())
    exact_current_hit = []
    candidate_has_exact_current = []
    candidate_has_same_episode = []
    candidate_same_episode_frac = []
    nearest_same_episode = []
    nearest_current_step_offset = []
    nearest_waypoint_step_offset = []
    nearest_waypoint_equals_goal = []
    per_eval = []

    for i, eval_row in enumerate(eval_rows):
        eval_ep = episode_idx[eval_row]
        eval_step = step_idx[eval_row]
        goal_step = eval_step + args.goal_offset_steps
        candidates = candidate_indices[i]
        cand_current_rows = current_rows[candidates]
        cand_same_episode = episode_idx[cand_current_rows] == eval_ep
        nearest_idx = nearest[i]
        nearest_ep = episode_idx[current_rows[nearest_idx]]
        nearest_current_offset = int(step_idx[current_rows[nearest_idx]] - eval_step)
        nearest_waypoint_offset = int(step_idx[waypoint_rows[nearest_idx]] - eval_step)
        nearest_is_same_episode = bool(nearest_ep == eval_ep)
        nearest_is_goal = bool(
            nearest_is_same_episode and step_idx[waypoint_rows[nearest_idx]] == goal_step
        )

        exact_hit = int(eval_row) in current_row_set
        candidate_exact = bool(np.any(cand_current_rows == eval_row))

        exact_current_hit.append(exact_hit)
        candidate_has_exact_current.append(candidate_exact)
        candidate_has_same_episode.append(bool(np.any(cand_same_episode)))
        candidate_same_episode_frac.append(float(np.mean(cand_same_episode)))
        nearest_same_episode.append(nearest_is_same_episode)
        nearest_current_step_offset.append(nearest_current_offset)
        nearest_waypoint_step_offset.append(nearest_waypoint_offset)
        nearest_waypoint_equals_goal.append(nearest_is_goal)
        per_eval.append(
            {
                "eval_row": int(eval_row),
                "eval_episode": int(eval_ep),
                "eval_step": int(eval_step),
                "exact_current_hit": bool(exact_hit),
                "candidate_has_exact_current": candidate_exact,
                "candidate_has_same_episode": bool(np.any(cand_same_episode)),
                "candidate_same_episode_frac": float(np.mean(cand_same_episode)),
                "nearest_same_episode": nearest_is_same_episode,
                "nearest_current_step_offset": nearest_current_offset,
                "nearest_waypoint_step_offset": nearest_waypoint_offset,
                "nearest_waypoint_equals_goal": nearest_is_goal,
            }
        )

    output = {
        "config": vars(args),
        "num_eval": int(len(eval_rows)),
        "library_size": int(len(current_rows)),
        "candidate_count": int(candidate_count),
        "exact_current_hit_rate": summarize_bool(exact_current_hit),
        "candidate_has_exact_current_rate": summarize_bool(candidate_has_exact_current),
        "candidate_has_same_episode_rate": summarize_bool(candidate_has_same_episode),
        "candidate_same_episode_frac_mean": float(np.mean(candidate_same_episode_frac)),
        "nearest_same_episode_rate": summarize_bool(nearest_same_episode),
        "nearest_current_step_offset_mean": float(np.mean(nearest_current_step_offset)),
        "nearest_waypoint_step_offset_mean": float(np.mean(nearest_waypoint_step_offset)),
        "nearest_waypoint_equals_goal_rate": summarize_bool(nearest_waypoint_equals_goal),
        "per_eval": per_eval,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(json.dumps({k: v for k, v in output.items() if k != "per_eval"}, indent=2))
    print(f"Saved overlap diagnostic to {out_path}")


if __name__ == "__main__":
    main()
