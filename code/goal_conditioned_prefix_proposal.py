from pathlib import Path
from typing import Any

import gymnasium as gym
import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from gymnasium.spaces import Box
from sklearn import preprocessing
from torch import nn
from torchvision.transforms import v2 as transforms


class GoalConditionedPrefixNet(nn.Module):
    """Predict normalized local action chunks from current and waypoint state."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        prefix_steps: int,
        hidden_dim: int = 512,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        layers = []
        dim = int(input_dim)
        for _ in range(max(1, int(num_layers))):
            layers.extend(
                [
                    nn.Linear(dim, int(hidden_dim)),
                    nn.LayerNorm(int(hidden_dim)),
                    nn.GELU(),
                ]
            )
            dim = int(hidden_dim)
        layers.append(nn.Linear(dim, int(prefix_steps) * int(action_dim)))
        self.net = nn.Sequential(*layers)
        self.action_dim = int(action_dim)
        self.prefix_steps = int(prefix_steps)

    def forward(self, current: torch.Tensor, waypoint: torch.Tensor) -> torch.Tensor:
        out = self.net(torch.cat([current, waypoint], dim=-1))
        return out.reshape(*current.shape[:-1], self.prefix_steps, self.action_dim)


def _resolve_checkpoint(path: str | Path, cache_dir: str | Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    cache_root = Path(cache_dir or swm.data.utils.get_cache_dir())
    candidate = cache_root / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find goal-conditioned proposal checkpoint: {path}")


def load_goal_conditioned_prefix_proposal(
    checkpoint: str | Path,
    *,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[GoalConditionedPrefixNet, dict[str, Any]]:
    ckpt_path = _resolve_checkpoint(checkpoint, cache_dir=cache_dir)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    net = GoalConditionedPrefixNet(
        input_dim=config["input_dim"],
        action_dim=config["action_dim"],
        prefix_steps=config["prefix_steps"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
    )
    net.load_state_dict(payload["state_dict"])
    net = net.to(device)
    net.eval()
    return net, payload


def _pixel_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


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


def _normalize_from_checkpoint_stats(
    values: np.ndarray,
    stats: dict[str, Any],
    prefix: str,
) -> np.ndarray | None:
    mean_key = f"{prefix}_mean"
    scale_key = f"{prefix}_scale"
    if mean_key not in stats and prefix == stats.get("state_key"):
        mean_key = "feature_mean"
        scale_key = "feature_scale"
    if mean_key not in stats or scale_key not in stats:
        return None
    mean = np.asarray(stats[mean_key], dtype=np.float32)
    scale = np.asarray(stats[scale_key], dtype=np.float32)
    return ((values - mean) / scale).astype(np.float32)


class WaypointPrefixSolver:
    """Select a reachable waypoint with LeWM, then execute a local controller.

    The waypoint library contains expert future states K chunks ahead of nearby
    current states. LeWM is used only to choose the waypoint; the low-level
    controller maps (current, waypoint) to the next K action chunks.
    """

    def __init__(
        self,
        model: Any,
        batch_size: int = 1,
        num_samples: int = 300,
        var_scale: float = 1.0,
        n_steps: int = 30,
        topk: int = 30,
        device: str | torch.device = "cpu",
        seed: int = 1234,
        proposal_checkpoint: str | Path | None = None,
        dataset_name: str = "tworoom_far_door_v2_expert",
        cache_dir: str | None = None,
        waypoint_samples: int = 128,
        neighbor_pool: int = 1024,
        waypoint_score_mode: str = "control_metric",
        img_size: int = 224,
        library_fraction: float = 1.0,
        max_library_size: int | None = None,
        library_seed: int | None = None,
        library_episode_mod: int = 0,
        library_episode_remainder: int = 0,
        library_episode_filter: str = "all",
        state_key: str | None = None,
        graph_neighbors: int = 16,
        graph_hops: int = 4,
        graph_gap_weight: float = 1.0,
        graph_edge_weight: float = 0.0,
        graph_build_batch_size: int = 512,
        graph_encode_batch_size: int = 512,
        graph_value_current_weight: float | None = None,
    ) -> None:
        if proposal_checkpoint is None:
            raise ValueError("proposal_checkpoint must be set")

        self.model = model
        self.batch_size = int(batch_size)
        self.num_samples = int(num_samples)
        self.var_scale = float(var_scale)
        self.n_steps = int(n_steps)
        self.topk = int(topk)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.torch_gen = torch.Generator(device=self.device).manual_seed(self.seed)

        self.proposal_checkpoint = proposal_checkpoint
        self.dataset_name = dataset_name
        self.cache_dir = cache_dir
        self.waypoint_samples = int(waypoint_samples)
        self.neighbor_pool = int(neighbor_pool)
        self.waypoint_score_mode = str(waypoint_score_mode)
        self.img_size = int(img_size)
        self.library_fraction = float(library_fraction)
        self.max_library_size = None if max_library_size is None else int(max_library_size)
        self.library_seed = self.seed if library_seed is None else int(library_seed)
        self.library_episode_mod = int(library_episode_mod)
        self.library_episode_remainder = int(library_episode_remainder)
        self.library_episode_filter = str(library_episode_filter)
        self.state_key = state_key
        self.graph_neighbors = int(graph_neighbors)
        self.graph_hops = int(graph_hops)
        self.graph_gap_weight = float(graph_gap_weight)
        self.graph_edge_weight = float(graph_edge_weight)
        self.graph_build_batch_size = int(graph_build_batch_size)
        self.graph_encode_batch_size = int(graph_encode_batch_size)
        self.graph_value_current_weight = (
            self.graph_gap_weight
            if graph_value_current_weight is None
            else float(graph_value_current_weight)
        )

        self.proposal_model = None
        self.proposal_payload = None
        self._pixel_transform = _pixel_transform(self.img_size)
        self._graph_neighbor_idx = None
        self._graph_neighbor_gap = None
        self._graph_edge_cost = None
        self._lib_waypoint_emb = None
        self._lib_waypoint_metric = None

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        self._configured = True

        if not isinstance(action_space, Box):
            raise TypeError(
                f"WaypointPrefixSolver requires continuous Box actions, got {type(action_space)}"
            )

        self.proposal_model, self.proposal_payload = load_goal_conditioned_prefix_proposal(
            self.proposal_checkpoint,
            cache_dir=self.cache_dir,
            device=self.device,
        )
        expected_action_dim = int(self.proposal_payload["config"]["action_dim"])
        if expected_action_dim != self.action_dim:
            raise ValueError(
                f"Proposal action_dim={expected_action_dim} but planner action_dim={self.action_dim}"
            )
        self._build_waypoint_library()

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        return self._config.horizon

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    def init_action_distrib(
        self, actions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        var = self.var_scale * torch.ones([self.n_envs, self.horizon, self.action_dim])
        mean = torch.zeros([self.n_envs, 0, self.action_dim]) if actions is None else actions

        remaining = self.horizon - mean.shape[1]
        if remaining > 0:
            device = mean.device
            new_mean = torch.zeros([self.n_envs, remaining, self.action_dim])
            mean = torch.cat([mean, new_mean], dim=1).to(device)

        return mean, var

    def _build_waypoint_library(self) -> None:
        cache_dir = Path(self.cache_dir or swm.data.utils.get_cache_dir())
        dataset_path = cache_dir / f"{self.dataset_name}.h5"
        action_block = int(self._config.action_block)
        prefix_steps = int(self.proposal_payload["config"]["prefix_steps"])
        waypoint_action_steps = int(self.proposal_payload["config"]["waypoint_action_steps"])
        state_key = self.state_key or self.proposal_payload["config"].get("state_key", "proprio")
        self.state_key = state_key
        required_action_steps = max(prefix_steps * action_block, waypoint_action_steps)

        with h5py.File(dataset_path, "r") as f:
            feature_state = np.asarray(f[state_key], dtype=np.float32)
            pixels = f["pixels"]
            ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
            episode_idx = np.asarray(f[ep_key])
            step_idx = np.asarray(f["step_idx"])

            stats = self.proposal_payload.get("stats", {})
            norm_state = _normalize_from_checkpoint_stats(feature_state, stats, state_key)
            if norm_state is None:
                state_scaler = preprocessing.StandardScaler()
                state_fit = feature_state[~np.isnan(feature_state).any(axis=1)]
                norm_state = state_scaler.fit(state_fit).transform(feature_state).astype(
                    np.float32
                )
            episode_mask = _episode_filter_mask(
                episode_idx,
                episode_mod=self.library_episode_mod,
                episode_remainder=self.library_episode_remainder,
                episode_filter=self.library_episode_filter,
            )

            current_rows = []
            waypoint_rows = []
            action_prefix_rows = []
            for ep_id in np.unique(episode_idx[episode_mask]):
                row_idx = np.nonzero(episode_idx == ep_id)[0]
                order = np.argsort(step_idx[row_idx])
                row_idx = row_idx[order]
                steps = step_idx[row_idx]
                for start in range(0, len(row_idx) - required_action_steps):
                    end = start + required_action_steps + 1
                    expected = np.arange(steps[start], steps[start] + required_action_steps + 1)
                    if not np.array_equal(steps[start:end], expected):
                        continue
                    current_row = row_idx[start]
                    waypoint_row = row_idx[start + waypoint_action_steps]
                    if (
                        np.isnan(norm_state[current_row]).any()
                        or np.isnan(norm_state[waypoint_row]).any()
                    ):
                        continue
                    current_rows.append(current_row)
                    waypoint_rows.append(waypoint_row)
                    action_prefix_rows.append(
                        row_idx[start : start + prefix_steps * action_block]
                    )

            if not current_rows:
                raise RuntimeError(f"No valid waypoint rows found in {dataset_path}")

            current_rows = np.asarray(current_rows, dtype=np.int64)
            waypoint_rows = np.asarray(waypoint_rows, dtype=np.int64)
            action_prefix_rows = np.asarray(action_prefix_rows, dtype=np.int64)
            original_size = len(current_rows)
            keep_size = original_size
            if self.library_fraction < 1.0:
                keep_size = min(keep_size, max(1, int(round(original_size * self.library_fraction))))
            if self.max_library_size is not None:
                keep_size = min(keep_size, self.max_library_size)
            if keep_size < original_size:
                rng = np.random.default_rng(self.library_seed)
                keep = np.sort(rng.choice(original_size, size=keep_size, replace=False))
                current_rows = current_rows[keep]
                waypoint_rows = waypoint_rows[keep]
                action_prefix_rows = action_prefix_rows[keep]
            order = np.argsort(waypoint_rows)
            waypoint_pixels_sorted = np.asarray(pixels[waypoint_rows[order]])
            inverse = np.empty_like(order)
            inverse[order] = np.arange(len(order))
            waypoint_pixels = waypoint_pixels_sorted[inverse]

        self._lib_current = torch.from_numpy(norm_state[current_rows]).float()
        self._lib_waypoint = torch.from_numpy(norm_state[waypoint_rows]).float()
        self._lib_waypoint_pixels = waypoint_pixels
        self._lib_current_rows = current_rows
        self._lib_waypoint_rows = waypoint_rows
        self._lib_action_rows = action_prefix_rows
        self._lib_episode_idx = episode_idx[current_rows]
        self._lib_current_step_idx = step_idx[current_rows]
        self._lib_waypoint_step_idx = step_idx[waypoint_rows]
        print(
            "WaypointPrefixSolver library: "
            f"{len(current_rows)} waypoints, score_mode={self.waypoint_score_mode}, "
            f"library_fraction={self.library_fraction}, max_library_size={self.max_library_size}, "
            f"state_key={self.state_key}, "
            f"episode_filter={self.library_episode_filter}, "
            f"episode_mod={self.library_episode_mod}, "
            f"episode_remainder={self.library_episode_remainder}",
            flush=True,
        )

    def _flatten_info_tensor(self, value: Any, start_idx: int, end_idx: int) -> torch.Tensor:
        if value is None:
            raise KeyError("info_dict does not contain required proprio tensor")
        value = value[start_idx:end_idx]
        if torch.is_tensor(value):
            tensor = value.detach().float().cpu()
        else:
            tensor = torch.as_tensor(np.asarray(value), dtype=torch.float32)
        if tensor.ndim >= 3:
            tensor = tensor[:, -1]
        return tensor.reshape(tensor.shape[0], -1)

    def _candidate_indices(self, current: torch.Tensor) -> torch.Tensor:
        distances = torch.cdist(current.cpu(), self._lib_current).pow(2)
        candidate_count = min(
            max(self.waypoint_samples, self.neighbor_pool),
            self._lib_current.shape[0],
        )
        return torch.topk(
            distances, k=candidate_count, dim=1, largest=False
        ).indices

    def _encode_goal(self, info_dict: dict, start_idx: int, end_idx: int) -> torch.Tensor:
        goal = info_dict["goal"][start_idx:end_idx].to(self.device)
        if goal.ndim == 4:
            goal = goal[:, None]
        emb = self.model.encode({"pixels": goal})["emb"]
        return emb[:, -1]

    def _encode_waypoints(self, indices: torch.Tensor) -> torch.Tensor:
        flat_indices = indices.reshape(-1).cpu().numpy()
        emb_chunks = []
        batch_size = max(1, int(self.graph_encode_batch_size))
        for start in range(0, len(flat_indices), batch_size):
            chunk_indices = flat_indices[start : start + batch_size]
            frames = [
                self._pixel_transform(self._lib_waypoint_pixels[int(idx)])
                for idx in chunk_indices
            ]
            pixels = torch.stack(frames, dim=0).to(self.device)[:, None]
            emb = self.model.encode({"pixels": pixels})["emb"][:, 0]
            emb_chunks.append(emb)
        emb = torch.cat(emb_chunks, dim=0)
        return emb.reshape(indices.shape[0], indices.shape[1], -1)

    def _is_graph_mode(self) -> bool:
        return self.waypoint_score_mode in {
            "graph_state",
            "graph_latent",
            "graph_control_metric",
        }

    def _ensure_graph_cache(self) -> None:
        if self._graph_neighbor_idx is not None:
            return

        k = min(max(1, self.graph_neighbors), self._lib_current.shape[0])
        idx_chunks = []
        gap_chunks = []
        for start in range(0, self._lib_waypoint.shape[0], self.graph_build_batch_size):
            end = min(start + self.graph_build_batch_size, self._lib_waypoint.shape[0])
            dists = torch.cdist(self._lib_waypoint[start:end], self._lib_current)
            gaps, indices = torch.topk(dists, k=k, dim=1, largest=False)
            idx_chunks.append(indices.cpu())
            gap_chunks.append(gaps.cpu())

        self._graph_neighbor_idx = torch.cat(idx_chunks, dim=0).long()
        self._graph_neighbor_gap = torch.cat(gap_chunks, dim=0).float()
        edge_len = torch.linalg.vector_norm(
            self._lib_waypoint - self._lib_current,
            dim=-1,
        )
        self._graph_edge_cost = self.graph_edge_weight * edge_len.float()
        print(
            "Waypoint graph cache: "
            f"nodes={self._lib_current.shape[0]}, neighbors={k}, "
            f"hops={self.graph_hops}, gap_weight={self.graph_gap_weight}, "
            f"edge_weight={self.graph_edge_weight}",
            flush=True,
        )

    @torch.inference_mode()
    def _ensure_waypoint_embedding_cache(self, *, control_metric: bool = False) -> None:
        if self._lib_waypoint_emb is None:
            emb_chunks = []
            for start in range(
                0,
                len(self._lib_waypoint_pixels),
                self.graph_encode_batch_size,
            ):
                frames = [
                    self._pixel_transform(frame)
                    for frame in self._lib_waypoint_pixels[
                        start : start + self.graph_encode_batch_size
                    ]
                ]
                pixels = torch.stack(frames, dim=0).to(self.device)[:, None]
                emb = self.model.encode({"pixels": pixels})["emb"][:, 0]
                emb_chunks.append(emb.detach().cpu().float())
            self._lib_waypoint_emb = torch.cat(emb_chunks, dim=0)

        if control_metric and self._lib_waypoint_metric is None:
            if not getattr(self.model, "has_control_metric_head", lambda: False)():
                raise ValueError(
                    "graph_control_metric requested but model has no control metric head"
                )
            metric_chunks = []
            for start in range(0, self._lib_waypoint_emb.shape[0], self.graph_encode_batch_size):
                emb = self._lib_waypoint_emb[
                    start : start + self.graph_encode_batch_size
                ].to(self.device)
                metric = self.model.project_control_metric(emb)
                metric_chunks.append(metric.detach().cpu().float())
            self._lib_waypoint_metric = torch.cat(metric_chunks, dim=0)

    @torch.inference_mode()
    def _graph_distances_to_goal(
        self,
        info_dict: dict,
        start_idx: int,
        end_idx: int,
    ) -> torch.Tensor:
        self._ensure_graph_cache()

        if self.waypoint_score_mode == "graph_state":
            goal = self._flatten_info_tensor(
                info_dict.get(f"goal_{self.state_key}"), start_idx, end_idx
            )
            dist = torch.cdist(goal.cpu(), self._lib_waypoint)
        elif self.waypoint_score_mode == "graph_latent":
            self._ensure_waypoint_embedding_cache(control_metric=False)
            goal_emb = self._encode_goal(info_dict, start_idx, end_idx).detach().cpu().float()
            dist = torch.cdist(goal_emb, self._lib_waypoint_emb)
        elif self.waypoint_score_mode == "graph_control_metric":
            self._ensure_waypoint_embedding_cache(control_metric=True)
            goal_emb = self._encode_goal(info_dict, start_idx, end_idx)
            goal_metric = self.model.project_control_metric(goal_emb).detach().cpu().float()
            dist = torch.cdist(goal_metric, self._lib_waypoint_metric)
        else:
            raise ValueError(f"Unknown graph waypoint mode: {self.waypoint_score_mode}")

        graph_idx = self._graph_neighbor_idx
        graph_gap = self.graph_gap_weight * self._graph_neighbor_gap
        graph_edge = self._graph_edge_cost
        costs = dist
        for _ in range(max(0, self.graph_hops)):
            next_costs = costs[:, graph_idx]
            transition_costs = (
                next_costs
                + graph_gap.unsqueeze(0)
                + graph_edge[graph_idx].unsqueeze(0)
            )
            costs = torch.minimum(costs, transition_costs.min(dim=-1).values)
        return costs

    def _select_graph_waypoints(
        self,
        info_dict: dict,
        start_idx: int,
        end_idx: int,
        current: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        path_costs = self._graph_distances_to_goal(info_dict, start_idx, end_idx)
        candidate_costs = path_costs.gather(1, candidates)
        current_gap = torch.linalg.vector_norm(
            self._lib_current[candidates] - current[:, None],
            dim=-1,
        )
        first_edge_cost = self._graph_edge_cost[candidates]
        scores = (
            candidate_costs
            + self.graph_gap_weight * current_gap
            + first_edge_cost
        )
        return candidates[torch.arange(candidates.shape[0]), scores.argmin(dim=1)]

    @torch.inference_mode()
    def _select_waypoints_with_indices(
        self,
        info_dict: dict,
        start_idx: int,
        end_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current = self._flatten_info_tensor(info_dict.get(self.state_key), start_idx, end_idx)
        candidates = self._candidate_indices(current)

        if self.waypoint_score_mode == "nearest":
            chosen = candidates[:, 0]
        elif self.waypoint_score_mode == "random":
            rand = torch.randint(
                candidates.shape[1],
                (candidates.shape[0],),
                generator=torch.Generator(device="cpu").manual_seed(self.seed),
            )
            chosen = candidates[torch.arange(candidates.shape[0]), rand]
        elif self.waypoint_score_mode == "direct_goal":
            goal = self._flatten_info_tensor(
                info_dict.get(f"goal_{self.state_key}"), start_idx, end_idx
            )
            chosen = torch.full(
                (current.shape[0],),
                -1,
                dtype=torch.long,
            )
            return current.to(self.device), goal.to(self.device), chosen
        elif self.waypoint_score_mode == "proprio_goal":
            goal = self._flatten_info_tensor(
                info_dict.get(f"goal_{self.state_key}"), start_idx, end_idx
            )
            waypoint = self._lib_waypoint[candidates]
            scores = (waypoint - goal[:, None]).pow(2).sum(dim=-1)
            chosen = candidates[torch.arange(candidates.shape[0]), scores.argmin(dim=1)]
        elif self.waypoint_score_mode in {"latent", "control_metric"}:
            goal_emb = self._encode_goal(info_dict, start_idx, end_idx)
            waypoint_emb = self._encode_waypoints(candidates)
            if self.waypoint_score_mode == "control_metric":
                if not getattr(self.model, "has_control_metric_head", lambda: False)():
                    raise ValueError("control_metric score requested but model has no control metric head")
                goal_proj = self.model.project_control_metric(goal_emb)
                waypoint_proj = self.model.project_control_metric(waypoint_emb)
                scores = torch.linalg.vector_norm(
                    waypoint_proj - goal_proj[:, None],
                    dim=-1,
                )
            else:
                scores = (waypoint_emb - goal_emb[:, None]).pow(2).sum(dim=-1)
            chosen = candidates[torch.arange(candidates.shape[0]), scores.cpu().argmin(dim=1)]
        elif self.waypoint_score_mode == "graph_value":
            if not getattr(self.model, "has_value_head", lambda: False)():
                raise ValueError("graph_value score requested but model has no value head")
            goal_emb = self._encode_goal(info_dict, start_idx, end_idx)
            waypoint_emb = self._encode_waypoints(candidates)
            goal_expand = goal_emb[:, None].expand(-1, waypoint_emb.shape[1], -1)
            scores = self.model.predict_value(waypoint_emb, goal_expand).detach().cpu()
            if self.graph_value_current_weight != 0.0:
                current_gap = torch.linalg.vector_norm(
                    self._lib_current[candidates] - current[:, None],
                    dim=-1,
                )
                scores = scores + self.graph_value_current_weight * current_gap
            if self.graph_edge_weight != 0.0:
                edge_cost = self.graph_edge_weight * torch.linalg.vector_norm(
                    self._lib_waypoint - self._lib_current,
                    dim=-1,
                )
                scores = scores + edge_cost[candidates]
            chosen = candidates[torch.arange(candidates.shape[0]), scores.argmin(dim=1)]
        elif self._is_graph_mode():
            chosen = self._select_graph_waypoints(
                info_dict,
                start_idx,
                end_idx,
                current,
                candidates,
            )
        else:
            raise ValueError(f"Unknown waypoint_score_mode: {self.waypoint_score_mode}")

        return (
            current.to(self.device),
            self._lib_waypoint[chosen].to(self.device),
            chosen,
        )

    def _select_waypoints(
        self,
        info_dict: dict,
        start_idx: int,
        end_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current, waypoint, _ = self._select_waypoints_with_indices(
            info_dict,
            start_idx,
            end_idx,
        )
        return current, waypoint

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        for start_idx in range(0, self.n_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.n_envs)
            current, waypoint = self._select_waypoints(info_dict, start_idx, end_idx)
            prefix = self.proposal_model(current, waypoint)
            prefix_steps = min(prefix.shape[1], self.horizon)
            mean[start_idx:end_idx, :prefix_steps] = prefix[:, :prefix_steps]

        return {
            "actions": mean.detach().cpu(),
            "costs": [0.0 for _ in range(self.n_envs)],
            "mean": [mean.detach().cpu()],
            "var": [var.detach().cpu()],
        }


class WaypointActionReplaySolver(WaypointPrefixSolver):
    """Waypoint solver that executes the selected library edge's action chunk.

    This is an oracle/nonparametric local-actuator diagnostic: waypoint selection
    is unchanged, but the learned MLP local controller is replaced by the
    recorded demonstration actions attached to the selected library edge.
    """

    def _build_waypoint_library(self) -> None:
        super()._build_waypoint_library()

        cache_dir = Path(self.cache_dir or swm.data.utils.get_cache_dir())
        dataset_path = cache_dir / f"{self.dataset_name}.h5"
        action_block = int(self._config.action_block)
        prefix_steps = int(self.proposal_payload["config"]["prefix_steps"])
        prefix_action_steps = prefix_steps * action_block

        with h5py.File(dataset_path, "r") as f:
            action = np.asarray(f["action"], dtype=np.float32)

        stats = self.proposal_payload.get("stats", {})
        if "action_mean" not in stats or "action_scale" not in stats:
            raise KeyError(
                "WaypointActionReplaySolver requires action_mean/action_scale "
                "in the proposal checkpoint stats."
            )
        action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
        action_scale = np.asarray(stats["action_scale"], dtype=np.float32)
        norm_action = (action - action_mean) / action_scale

        action_rows = getattr(self, "_lib_action_rows", None)
        if action_rows is None:
            raise RuntimeError("Waypoint library did not record action prefix rows")
        if action_rows.shape[1] != prefix_action_steps:
            raise RuntimeError(
                "Waypoint library action rows do not match prefix/action-block "
                f"configuration: got {action_rows.shape[1]}, expected {prefix_action_steps}"
            )

        chunks = norm_action[action_rows].reshape(
            action_rows.shape[0],
            prefix_steps,
            action_block * norm_action.shape[-1],
        )
        self._lib_action_prefix = torch.from_numpy(chunks.astype(np.float32)).float()

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        for start_idx in range(0, self.n_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.n_envs)
            _, _, chosen = self._select_waypoints_with_indices(
                info_dict,
                start_idx,
                end_idx,
            )
            if torch.any(chosen < 0):
                raise ValueError(
                    "WaypointActionReplaySolver needs a library-selected "
                    "waypoint mode; direct_goal is not supported."
                )
            prefix = self._lib_action_prefix[chosen].to(self.device)
            prefix_steps = min(prefix.shape[1], self.horizon)
            mean[start_idx:end_idx, :prefix_steps] = prefix[:, :prefix_steps]

        return {
            "actions": mean.detach().cpu(),
            "costs": [0.0 for _ in range(self.n_envs)],
            "mean": [mean.detach().cpu()],
            "var": [var.detach().cpu()],
        }
