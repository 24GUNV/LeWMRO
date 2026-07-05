from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import stable_worldmodel as swm
import torch
from gymnasium.spaces import Box
from torch import nn


class PrefixProposalNet(nn.Module):
    """Predict normalized action chunks from normalized current/history state."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        prefix_steps: int,
        hidden_dim: int = 256,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.reshape(*x.shape[:-1], self.prefix_steps, self.action_dim)


def _resolve_checkpoint(path: str | Path, cache_dir: str | Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    cache_root = Path(cache_dir or swm.data.utils.get_cache_dir())
    candidate = cache_root / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find prefix proposal checkpoint: {path}")


def load_prefix_proposal(
    checkpoint: str | Path,
    *,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[PrefixProposalNet, dict[str, Any]]:
    ckpt_path = _resolve_checkpoint(checkpoint, cache_dir=cache_dir)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    net = PrefixProposalNet(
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


class LearnedPrefixBase:
    """Shared mechanics for learned local-prefix proposal solvers."""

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
        cache_dir: str | None = None,
        proposal_samples: int = 96,
        proposal_noise: float = 0.10,
        standardize_input: bool = False,
    ) -> None:
        if proposal_checkpoint is None:
            raise ValueError("proposal_checkpoint must be set")

        self.model = model
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.var_scale = var_scale
        self.n_steps = n_steps
        self.topk = topk
        self.device = torch.device(device)
        self.seed = int(seed)
        self.torch_gen = torch.Generator(device=self.device).manual_seed(self.seed)

        self.proposal_checkpoint = proposal_checkpoint
        self.cache_dir = cache_dir
        self.proposal_samples = int(proposal_samples)
        self.proposal_noise = float(proposal_noise)
        self.standardize_input = bool(standardize_input)

        self.proposal_model = None
        self.proposal_payload = None

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        self._configured = True

        if not isinstance(action_space, Box):
            raise TypeError(
                f"Learned prefix solvers require continuous Box actions, got {type(action_space)}"
            )

        self.proposal_model, self.proposal_payload = load_prefix_proposal(
            self.proposal_checkpoint,
            cache_dir=self.cache_dir,
            device=self.device,
        )
        expected_action_dim = int(self.proposal_payload["config"]["action_dim"])
        if expected_action_dim != self.action_dim:
            raise ValueError(
                f"Proposal action_dim={expected_action_dim} but planner action_dim={self.action_dim}"
            )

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

    def _flatten_info_tensor(self, value: Any, start_idx: int, end_idx: int) -> torch.Tensor:
        if value is None:
            raise KeyError("info_dict does not contain proprio for learned prefix proposal")
        value = value[start_idx:end_idx]
        if torch.is_tensor(value):
            tensor = value.detach().float().cpu()
        else:
            tensor = torch.as_tensor(np.asarray(value), dtype=torch.float32)
        if tensor.ndim >= 3:
            history_steps = int(self.proposal_payload["config"].get("history_steps", 1))
            tensor = tensor[:, -history_steps:]
        return tensor.reshape(tensor.shape[0], -1)

    def _standardize_current(self, current: torch.Tensor) -> torch.Tensor:
        if not self.standardize_input:
            return current
        stats = self.proposal_payload["stats"]
        mean = torch.as_tensor(stats["proprio_mean"], dtype=current.dtype)
        scale = torch.as_tensor(stats["proprio_scale"], dtype=current.dtype).clamp_min(1e-6)
        return (current - mean) / scale

    @torch.inference_mode()
    def _predict_prefix(
        self,
        info_dict: dict,
        start_idx: int,
        end_idx: int,
        n_samples: int = 1,
    ) -> torch.Tensor:
        current = self._flatten_info_tensor(info_dict.get("proprio"), start_idx, end_idx)
        features = self._standardize_current(current).to(self.device)
        mean = self.proposal_model(features)
        prefix_steps = min(mean.shape[1], self.horizon)
        mean = mean[:, :prefix_steps]

        if n_samples <= 1:
            return mean[:, None]

        noise = torch.randn(
            mean.shape[0],
            n_samples,
            prefix_steps,
            mean.shape[-1],
            generator=self.torch_gen,
            device=self.device,
        )
        return mean[:, None] + self.proposal_noise * noise


class LearnedPrefixSolver(LearnedPrefixBase):
    """Proposal-only policy: execute the learned local action prefix directly."""

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        for start_idx in range(0, self.n_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.n_envs)
            prefixes = self._predict_prefix(info_dict, start_idx, end_idx, n_samples=1)
            prefix = prefixes[:, 0]
            mean[start_idx:end_idx, : prefix.shape[1]] = prefix

        return {
            "actions": mean.detach().cpu(),
            "costs": [0.0 for _ in range(self.n_envs)],
            "mean": [mean.detach().cpu()],
            "var": [var.detach().cpu()],
        }


class LearnedPrefixCEMSolver(LearnedPrefixBase):
    """CEM where part of the candidate population is seeded by a learned prefix proposal."""

    def _inject_prefixes(
        self,
        candidates: torch.Tensor,
        info_dict: dict,
        start_idx: int,
        end_idx: int,
    ) -> torch.Tensor:
        n_prop = min(self.proposal_samples, self.num_samples - 1)
        if n_prop <= 0:
            return candidates

        prefixes = self._predict_prefix(info_dict, start_idx, end_idx, n_samples=n_prop)
        candidates[:, 1 : 1 + n_prop, : prefixes.shape[2]] = prefixes
        return candidates

    @torch.inference_mode()
    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        outputs = {"costs": [], "mean": [], "var": []}

        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        for start_idx in range(0, self.n_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.n_envs)
            current_bs = end_idx - start_idx

            batch_mean = mean[start_idx:end_idx]
            batch_var = var[start_idx:end_idx]

            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    v_batch = v_batch.unsqueeze(1)
                    v_batch = v_batch.expand(current_bs, self.num_samples, *v_batch.shape[2:])
                elif isinstance(v, np.ndarray):
                    v_batch = np.repeat(v_batch[:, None, ...], self.num_samples, axis=1)
                expanded_infos[k] = v_batch

            final_batch_cost = None
            for _ in range(self.n_steps):
                candidates = torch.randn(
                    current_bs,
                    self.num_samples,
                    self.horizon,
                    self.action_dim,
                    generator=self.torch_gen,
                    device=self.device,
                )
                candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean
                candidates = self._inject_prefixes(
                    candidates,
                    info_dict,
                    start_idx,
                    end_idx,
                )

                costs = self.model.get_cost(expanded_infos.copy(), candidates)
                if not torch.is_tensor(costs):
                    raise TypeError(f"Expected tensor costs, got {type(costs)}")
                if costs.shape != (current_bs, self.num_samples):
                    raise ValueError(
                        f"Expected costs shape {(current_bs, self.num_samples)}, got {costs.shape}"
                    )

                topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = torch.arange(current_bs, device=self.device).unsqueeze(1)
                batch_indices = batch_indices.expand(-1, self.topk)
                topk_candidates = candidates[batch_indices, topk_inds]
                batch_mean = topk_candidates.mean(dim=1)
                batch_var = topk_candidates.std(dim=1)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx] = batch_var
            outputs["costs"].extend(final_batch_cost)

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"] = [mean.detach().cpu()]
        outputs["var"] = [var.detach().cpu()]
        return outputs
