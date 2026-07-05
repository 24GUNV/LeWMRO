import os

os.environ["MUJOCO_GL"] = "egl"

import json
import re
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm
import lewm_envs  # noqa: F401
from jepa import JEPA
from module import ARPredictor, Embedder, MLP


def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


def _episode_filter_mask(
    episode_idx,
    *,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
):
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


def _scaler_from_stats(mean, scale):
    scaler = preprocessing.StandardScaler()
    scaler.mean_ = np.asarray(mean, dtype=np.float64)
    scaler.scale_ = np.asarray(scale, dtype=np.float64)
    scaler.var_ = scaler.scale_**2
    scaler.n_features_in_ = scaler.mean_.shape[0]
    scaler.n_samples_seen_ = 1
    return scaler


def _resolve_path(path, cache_dir=None):
    candidate = Path(path)
    if candidate.exists():
        return candidate
    candidate = Path(cache_dir or swm.data.utils.get_cache_dir()) / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(path)


def load_process_stats_from_checkpoint(path, cache_dir=None):
    payload = torch.load(
        _resolve_path(path, cache_dir=cache_dir),
        map_location="cpu",
        weights_only=False,
    )
    stats = payload.get("stats", {})
    state_key = payload.get("config", {}).get("state_key", stats.get("state_key", "proprio"))
    required = ["action_mean", "action_scale"]
    if "feature_mean" not in stats:
        required.extend([f"{state_key}_mean", f"{state_key}_scale"])
    missing = [key for key in required if key not in stats]
    if missing:
        raise KeyError(f"Checkpoint {path} is missing process stats: {missing}")

    action_scaler = _scaler_from_stats(stats["action_mean"], stats["action_scale"])
    if "feature_mean" in stats:
        state_scaler = _scaler_from_stats(stats["feature_mean"], stats["feature_scale"])
    else:
        state_scaler = _scaler_from_stats(
            stats[f"{state_key}_mean"], stats[f"{state_key}_scale"]
        )
    return {
        "action": action_scaler,
        state_key: state_scaler,
        f"goal_{state_key}": state_scaler,
    }


def build_goal_rows(dataset, episodes_idx, start_steps, goal_offset_steps):
    """Build per-episode goal rows using the same chunk logic as world eval."""
    data = dataset.load_chunk(
        np.asarray(episodes_idx),
        np.asarray(start_steps),
        np.asarray(start_steps) + goal_offset_steps,
    )

    goal_rows = {}
    for ep in data:
        for col in dataset.column_names:
            if col.startswith("goal"):
                continue

            value = ep[col]
            if not isinstance(value, (torch.Tensor | np.ndarray)):
                continue

            goal_value = value[-1]
            if not isinstance(goal_value, (np.ndarray | torch.Tensor)):
                continue

            if isinstance(goal_value, torch.Tensor):
                goal_value = goal_value.numpy()

            key = "goal" if col == "pixels" else f"goal_{col}"
            goal_rows.setdefault(key, []).append(goal_value)

    return {key: np.stack(values) for key, values in goal_rows.items()}


class MetricsCollector:
    """Wraps world.step() to collect per-step rewards and task distances."""

    def __init__(self, world, goal_rows=None):
        self.world = world
        self.goal_rows = goal_rows or {}
        self.env_name = str(getattr(world, "env_name", "") or "")
        self.step_rewards = []
        self.step_distances = []
        self.step_terminateds = []
        self.step_truncateds = []
        self._original_step = world.step

        def step_with_metrics():
            self._original_step()
            self.step_rewards.append(self.world.rewards.copy())
            self.step_distances.append(self._extract_distances(self.world.infos))
            self.step_terminateds.append(self.world.terminateds.copy())
            self.step_truncateds.append(self.world.truncateds.copy())

        world.step = step_with_metrics

    def _get_first_present(self, infos, keys):
        for key in keys:
            if key in infos:
                return np.asarray(infos[key])
        return None

    def _get_goal_row(self, keys):
        for key in keys:
            if key in self.goal_rows:
                return np.asarray(self.goal_rows[key])
        return None

    def _squeeze_nonbatch(self, values):
        arr = np.asarray(values)
        squeeze_axes = tuple(
            axis for axis in range(1, arr.ndim) if arr.shape[axis] == 1
        )
        if squeeze_axes:
            arr = np.squeeze(arr, axis=squeeze_axes)
        return arr

    def _align_goal_shape(self, current, goal):
        current_arr = np.asarray(current)
        goal_arr = np.asarray(goal)

        if current_arr.shape == goal_arr.shape:
            return goal_arr

        if current_arr.shape[0] != goal_arr.shape[0]:
            return goal_arr

        while goal_arr.ndim < current_arr.ndim:
            goal_arr = np.expand_dims(goal_arr, axis=1)

        return goal_arr

    def _extract_reacher_distances(self, infos):
        qpos = self._get_first_present(infos, ["qpos"])
        goal_qpos = self._get_goal_row(["goal_qpos", "qpos"])
        if qpos is None or goal_qpos is None:
            return None
        goal_qpos = self._align_goal_shape(qpos, goal_qpos)

        # The custom Reacher eval task terminates when every joint is within a
        # fixed tolerance of the goal qpos, so the max abs joint error is the
        # most faithful continuous proxy for success margin.
        distances = np.max(np.abs(qpos - goal_qpos), axis=-1)
        return self._squeeze_nonbatch(distances)

    def _extract_cube_distances(self, infos):
        current = {}
        goals = {}

        current_patterns = [
            re.compile(r"^privileged[/_]block_(\d+)_pos$"),
        ]
        goal_patterns = [
            re.compile(r"^goal_privileged[_/]block_(\d+)_pos$"),
        ]

        for key in infos:
            for pattern in current_patterns:
                match = pattern.match(key)
                if match:
                    current[int(match.group(1))] = np.asarray(infos[key])
                    break
            for pattern in goal_patterns:
                match = pattern.match(key)
                if match:
                    goals[int(match.group(1))] = np.asarray(infos[key])
                    break

        shared = sorted(set(current) & set(goals))
        if not shared:
            return None

        per_block = []
        for idx in shared:
            cur = current[idx]
            goal = self._align_goal_shape(cur, goals[idx])
            per_block.append(np.linalg.norm(cur - goal, axis=-1))

        return np.mean(np.stack(per_block, axis=0), axis=0)

    def _extract_cube_goal_row_distances(self, infos):
        current = {}
        goals = {}

        current_patterns = [
            re.compile(r"^privileged[/_]block_(\d+)_pos$"),
        ]
        goal_patterns = [
            re.compile(r"^goal_privileged[/_]block_(\d+)_pos$"),
            re.compile(r"^privileged_block_(\d+)_pos$"),
        ]

        for key in infos:
            for pattern in current_patterns:
                match = pattern.match(key)
                if match:
                    current[int(match.group(1))] = np.asarray(infos[key])
                    break

        for key, value in self.goal_rows.items():
            for pattern in goal_patterns:
                match = pattern.match(key)
                if match:
                    goals[int(match.group(1))] = np.asarray(value)
                    break

        shared = sorted(set(current) & set(goals))
        if not shared:
            return None

        per_block = []
        for idx in shared:
            cur = current[idx]
            goal = goals[idx]
            per_block.append(np.linalg.norm(cur - goal, axis=-1))

        return np.mean(np.stack(per_block, axis=0), axis=0)

    def _extract_distances(self, infos):
        """Compute a task-aligned distance per env from state/info, not reward."""
        if "ReacherDMControl" in self.env_name:
            distances = self._extract_reacher_distances(infos)
            if distances is not None:
                return distances.astype(np.float64, copy=False)

        if "OGBCube" in self.env_name:
            distances = self._extract_cube_goal_row_distances(infos)
            if distances is not None:
                return self._squeeze_nonbatch(
                    distances.astype(np.float64, copy=False)
                )

        if "PushT" in self.env_name:
            block_pose = self._get_first_present(infos, ["block_pose"])
            goal_state = self._get_first_present(infos, ["goal_state"])
            goal_pose = None
            if goal_state is not None:
                goal_pose = np.asarray(goal_state)[..., 2:5]
            else:
                goal_pose = self._get_first_present(infos, ["goal_pose"])
            if block_pose is not None and goal_pose is not None:
                goal_pose = self._align_goal_shape(block_pose, goal_pose)
                pos_dist = np.linalg.norm(
                    block_pose[..., :2] - goal_pose[..., :2],
                    axis=-1,
                )
                angle_dist = np.abs(block_pose[..., 2] - goal_pose[..., 2])
                angle_dist = np.minimum(angle_dist, 2 * np.pi - angle_dist)
                distances = np.sqrt(pos_dist**2 + angle_dist**2)
                return self._squeeze_nonbatch(
                    distances.astype(np.float64, copy=False)
                )

        distances = self._get_first_present(infos, ["distance_to_target"])
        if distances is not None:
            return self._squeeze_nonbatch(
                distances.astype(np.float64, copy=False)
            )

        finger_pos = self._get_first_present(infos, ["finger_pos"])
        target_pos = self._get_first_present(infos, ["target_pos"])
        if finger_pos is not None and target_pos is not None:
            return self._squeeze_nonbatch(
                np.linalg.norm(finger_pos - target_pos, axis=-1)
            )

        state = self._get_first_present(infos, ["state"])
        goal_state = self._get_first_present(infos, ["goal_state"])
        if goal_state is None:
            goal_state = self._get_goal_row(["goal_state", "state"])
        if state is not None and goal_state is not None:
            goal_state = self._align_goal_shape(state, goal_state)
            return self._squeeze_nonbatch(
                np.linalg.norm(state - goal_state, axis=-1)
            )

        qpos = self._get_first_present(infos, ["qpos"])
        goal_qpos = self._get_first_present(infos, ["goal_qpos"])
        if goal_qpos is None:
            goal_qpos = self._get_goal_row(["goal_qpos", "qpos"])
        if qpos is not None and goal_qpos is not None:
            goal_qpos = self._align_goal_shape(qpos, goal_qpos)
            return self._squeeze_nonbatch(
                np.linalg.norm(qpos - goal_qpos, axis=-1)
            )

        cube_distances = self._extract_cube_distances(infos)
        if cube_distances is not None:
            return self._squeeze_nonbatch(cube_distances)

        rewards = np.asarray(self.world.rewards)
        return self._squeeze_nonbatch(-rewards.astype(np.float64, copy=False))

    def get_metrics(self, episode_successes):
        """Compute continuous metrics from collected rewards and distances."""
        rewards = self._squeeze_nonbatch(np.asarray(self.step_rewards))
        distances = self._squeeze_nonbatch(np.asarray(self.step_distances))
        terminateds = np.asarray(self.step_terminateds, dtype=bool)
        truncateds = np.asarray(self.step_truncateds, dtype=bool)
        dones = np.logical_or(terminateds, truncateds)

        # In the single-env case, squeezing removes the env dimension. Promote
        # it back so the aggregation logic below can stay uniform.
        if rewards.ndim == 1:
            rewards = rewards[:, None]
        if distances.ndim == 1:
            distances = distances[:, None]
        if terminateds.ndim == 1:
            terminateds = terminateds[:, None]
        if truncateds.ndim == 1:
            truncateds = truncateds[:, None]
            dones = np.logical_or(terminateds, truncateds)

        num_steps, num_envs = distances.shape
        stop_steps = np.full(num_envs, num_steps - 1, dtype=np.int64)
        success_steps = np.full(num_envs, -1, dtype=np.int64)
        final_dist = np.empty(num_envs, dtype=np.float64)
        min_dist = np.empty(num_envs, dtype=np.float64)
        mean_dist = np.empty(num_envs, dtype=np.float64)

        for env_idx in range(num_envs):
            done_idx = np.flatnonzero(dones[:, env_idx])
            if len(done_idx) > 0:
                stop_steps[env_idx] = int(done_idx[0])

            success_idx = np.flatnonzero(terminateds[:, env_idx])
            if len(success_idx) > 0:
                success_steps[env_idx] = int(success_idx[0])

            prefix = distances[: stop_steps[env_idx] + 1, env_idx]
            final_dist[env_idx] = float(prefix[-1])
            min_dist[env_idx] = float(np.min(prefix))
            mean_dist[env_idx] = float(np.mean(prefix))

        mean_reward_curve = []
        mean_distance_curve = []
        for step_idx in range(num_steps):
            active = stop_steps >= step_idx
            if not np.any(active):
                mean_reward_curve.append(float("nan"))
                mean_distance_curve.append(float("nan"))
                continue
            mean_reward_curve.append(float(np.mean(rewards[step_idx, active])))
            mean_distance_curve.append(float(np.mean(distances[step_idx, active])))

        return {
            "final_distance_mean": float(np.mean(final_dist)),
            "final_distance_std": float(np.std(final_dist)),
            "min_distance_mean": float(np.mean(min_dist)),
            "min_distance_std": float(np.std(min_dist)),
            "mean_distance_mean": float(np.mean(mean_dist)),
            "mean_distance_std": float(np.std(mean_dist)),
            "final_distance_median": float(np.median(final_dist)),
            "min_distance_median": float(np.median(min_dist)),
            "per_episode_final_dist": final_dist.tolist(),
            "per_episode_min_dist": min_dist.tolist(),
            "per_episode_success": np.asarray(episode_successes, dtype=bool).tolist(),
            "per_episode_success_step": [
                None if step < 0 else int(step) for step in success_steps
            ],
            "per_episode_stop_step": stop_steps.tolist(),
            "reward_curve": mean_reward_curve,
            "distance_curve": mean_distance_curve,
        }

    def restore(self):
        self.world.step = self._original_step


def _remap_official_targets(cfg_node):
    target_map = {
        "stable_worldmodel.wm.lewm.LeWM": "jepa.JEPA",
        "stable_worldmodel.wm.lewm.module.Predictor": "module.ARPredictor",
        "stable_worldmodel.wm.lewm.module.Embedder": "module.Embedder",
        "stable_worldmodel.wm.lewm.module.MLP": "module.MLP",
    }

    if isinstance(cfg_node, dict):
        if "_target_" in cfg_node and cfg_node["_target_"] in target_map:
            cfg_node["_target_"] = target_map[cfg_node["_target_"]]
        for value in cfg_node.values():
            _remap_official_targets(value)
    elif isinstance(cfg_node, list):
        for value in cfg_node:
            _remap_official_targets(value)


def _candidate_state_dicts(raw_obj):
    if isinstance(raw_obj, dict):
        yield raw_obj
        for key in ("state_dict", "model", "module"):
            value = raw_obj.get(key)
            if isinstance(value, dict):
                yield value


def _strip_prefix(state_dict, prefix):
    return {
        key[len(prefix):] if key.startswith(prefix) else key: value
        for key, value in state_dict.items()
    }


def _build_model_from_official_dir(model_dir: Path):
    cfg = OmegaConf.load(model_dir / "config.json")
    cfg_container = OmegaConf.to_container(cfg, resolve=True)
    _remap_official_targets(cfg_container)
    model = hydra.utils.instantiate(cfg_container)

    raw_state = torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=False)
    prefixes = ("", "model.", "module.", "wm.", "world_model.")

    best_error = None
    for state_candidate in _candidate_state_dicts(raw_state):
        for prefix in prefixes:
            trial_state = _strip_prefix(state_candidate, prefix) if prefix else state_candidate
            missing, unexpected = model.load_state_dict(trial_state, strict=False)
            if not missing and not unexpected:
                return model
            error = (len(missing), len(unexpected), prefix, missing[:5], unexpected[:5])
            if best_error is None or error[:2] < best_error[:2]:
                best_error = error

    if best_error is None:
        raise RuntimeError(f"Could not find a usable state dict in {model_dir / 'weights.pt'}")

    raise RuntimeError(
        "Failed to load official checkpoint "
        f"{model_dir}: missing={best_error[0]}, unexpected={best_error[1]}, prefix='{best_error[2]}'"
    )


def load_cost_model(policy_name: str, cache_dir: str | Path | None = None):
    cache_root = Path(cache_dir or swm.data.utils.get_cache_dir())
    policy_path = Path(policy_name)
    if not policy_path.exists():
        policy_path = cache_root / policy_name

    if policy_path.is_dir():
        config_path = policy_path / "config.json"
        weights_path = policy_path / "weights.pt"
        if config_path.exists() and weights_path.exists():
            return _build_model_from_official_dir(policy_path)

    return swm.policy.AutoCostModel(policy_name, cache_dir=cache_dir)


@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation with continuous metrics (distance, reward curves)."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    if OmegaConf.is_missing(cfg.world, "max_episode_steps") or cfg.world.max_episode_steps is None:
        cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]

    process_stats_checkpoint = cfg.eval.get("process_stats_checkpoint", None)
    if process_stats_checkpoint is not None:
        process.update(
            load_process_stats_from_checkpoint(
                process_stats_checkpoint,
                cache_dir=cfg.get("cache_dir"),
            )
        )
        print(
            f"Loaded action/proprio process stats from {process_stats_checkpoint}",
            flush=True,
        )

    policy = cfg.get("policy", "random")
    if policy != "random":
        model = load_cost_model(cfg.policy, cache_dir=cfg.get("cache_dir"))
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        plan_cfg_container = OmegaConf.to_container(cfg.plan_config)
        model.cost_discount = cfg.plan_config.get("cost_discount", 0.0)
        model.cost_mode = cfg.plan_config.get("cost_mode", "auto")
        model.cost_prefix_step = cfg.plan_config.get("cost_prefix_step", None)
        model.cost_mix_alpha = cfg.plan_config.get("cost_mix_alpha", 0.5)
        model.cost_value_alpha = cfg.plan_config.get("cost_value_alpha", 1.0)
        plan_cfg = {
            k: v
            for k, v in plan_cfg_container.items()
            if not str(k).startswith("cost_")
        }
        config = swm.PlanConfig(**plan_cfg)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )
    else:
        policy = swm.policy.RandomPolicy()

    results_path = (
        Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
        if cfg.policy != "random"
        else Path(__file__).parent
    )

    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    row_episode_idx = dataset.get_col_data(col_name)
    max_start_per_row = np.array([max_start_idx_dict[ep_id] for ep_id in row_episode_idx])

    row_step_idx = dataset.get_col_data("step_idx")
    valid_mask = row_step_idx <= max_start_per_row
    valid_mask &= _episode_filter_mask(
        row_episode_idx,
        episode_mod=int(cfg.eval.get("episode_mod", 0)),
        episode_remainder=int(cfg.eval.get("episode_remainder", 0)),
        episode_filter=str(cfg.eval.get("episode_filter", "all")),
    )
    start_step_mode = str(cfg.eval.get("start_step_mode", "all"))
    if start_step_mode == "zero":
        valid_mask &= row_step_idx == 0
    elif start_step_mode == "nonzero":
        valid_mask &= row_step_idx > 0
    elif start_step_mode != "all":
        raise ValueError(f"Unknown eval.start_step_mode: {start_step_mode}")
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices), size=cfg.eval.num_eval, replace=False
    )
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    goal_rows = build_goal_rows(
        dataset,
        eval_episodes,
        eval_start_idx,
        cfg.eval.goal_offset_steps,
    )

    # Wrap world.step to collect rewards
    collector = MetricsCollector(world, goal_rows=goal_rows)

    start_time = time.time()
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video_path=results_path,
    )
    end_time = time.time()

    # Compute continuous metrics
    continuous = collector.get_metrics(metrics['episode_successes'])
    collector.restore()

    print(f"Success rate: {metrics['success_rate']:.1f}%")
    print(f"Final distance:  mean={continuous['final_distance_mean']:.2f}  median={continuous['final_distance_median']:.2f}  std={continuous['final_distance_std']:.2f}")
    print(f"Min distance:    mean={continuous['min_distance_mean']:.2f}  median={continuous['min_distance_median']:.2f}  std={continuous['min_distance_std']:.2f}")
    print(f"Mean distance:   mean={continuous['mean_distance_mean']:.2f}  std={continuous['mean_distance_std']:.2f}")

    # Save results
    out_path = results_path / cfg.output.filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("a") as f:
        f.write("\n==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n==== RESULTS ====\n")
        f.write(f"success_rate: {metrics['success_rate']}\n")
        f.write(f"final_distance_mean: {continuous['final_distance_mean']}\n")
        f.write(f"final_distance_median: {continuous['final_distance_median']}\n")
        f.write(f"min_distance_mean: {continuous['min_distance_mean']}\n")
        f.write(f"min_distance_median: {continuous['min_distance_median']}\n")
        f.write(f"mean_distance_mean: {continuous['mean_distance_mean']}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")

    # Save full data as JSON for plotting
    json_path = out_path.with_suffix(".json")
    json_data = {
        "success_rate": metrics["success_rate"],
        **{k: v for k, v in continuous.items()},
    }
    with json_path.open("w") as f:
        json.dump(json_data, f, indent=2)

    print(f"Results saved to {out_path}")
    print(f"JSON data saved to {json_path}")


if __name__ == "__main__":
    run()
