"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from rollout_ranker import RolloutCostHead

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.cost_discount = 0.0  # 0 = terminal cost; >0 = discounted running cost
        self.cost_mode = "auto"
        self.cost_prefix_step = None
        self.cost_mix_alpha = 0.5
        self.cost_value_alpha = 1.0
        self.value_head = None
        self.value_embed_dim = None
        self.control_metric_head = None
        self.control_metric_embed_dim = None
        self.control_metric_projection_dim = None
        self.rollout_cost_head = None
        self.rollout_cost_embed_dim = None
        self.rollout_cost_horizon = None

    def init_value_head(self, embed_dim: int, hidden_dim: int = 512):
        """Attach a goal-conditioned value head for bootstrapped planning."""
        embed_dim = int(embed_dim)
        hidden_dim = int(hidden_dim)
        self.value_embed_dim = embed_dim
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        return self.value_head

    def has_value_head(self) -> bool:
        return getattr(self, "value_head", None) is not None

    def value_features(self, state_emb: torch.Tensor, goal_emb: torch.Tensor):
        return torch.cat([state_emb, goal_emb, goal_emb - state_emb], dim=-1)

    def predict_value(self, state_emb: torch.Tensor, goal_emb: torch.Tensor):
        """Predict a non-negative cost-to-go from a latent state to a latent goal."""
        value_head = getattr(self, "value_head", None)
        if value_head is None:
            raise ValueError("value_head is not initialized on this JEPA model")

        feats = self.value_features(state_emb, goal_emb)
        values = value_head(feats.reshape(-1, feats.shape[-1])).reshape(
            *feats.shape[:-1], 1
        )
        return F.softplus(values.squeeze(-1))

    def init_control_metric_head(
        self,
        embed_dim: int,
        projection_dim: int = 64,
        hidden_dim: int = 512,
        num_layers: int = 2,
    ):
        """Attach a projection head whose Euclidean distance is a control metric."""
        embed_dim = int(embed_dim)
        projection_dim = int(projection_dim)
        hidden_dim = int(hidden_dim)
        self.control_metric_embed_dim = embed_dim
        self.control_metric_projection_dim = projection_dim

        layers = []
        dim = embed_dim
        for _ in range(max(1, int(num_layers))):
            layers.extend(
                [
                    nn.Linear(dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                ]
            )
            dim = hidden_dim
        layers.append(nn.Linear(dim, projection_dim))
        self.control_metric_head = nn.Sequential(*layers)
        return self.control_metric_head

    def has_control_metric_head(self) -> bool:
        return getattr(self, "control_metric_head", None) is not None

    def project_control_metric(self, emb: torch.Tensor) -> torch.Tensor:
        control_metric_head = getattr(self, "control_metric_head", None)
        if control_metric_head is None:
            raise ValueError("control_metric_head is not initialized on this JEPA model")
        flat = emb.reshape(-1, emb.shape[-1])
        out = control_metric_head(flat)
        return out.reshape(*emb.shape[:-1], out.shape[-1])

    def control_metric_distance(
        self,
        state_emb: torch.Tensor,
        goal_emb: torch.Tensor,
    ) -> torch.Tensor:
        state_proj = self.project_control_metric(state_emb)
        goal_proj = self.project_control_metric(goal_emb)
        return torch.linalg.vector_norm(state_proj - goal_proj, dim=-1)

    def init_rollout_cost_head(
        self,
        embed_dim: int,
        horizon: int,
        hidden_dim: int = 512,
    ):
        """Attach a learned cost head over predicted latent rollouts."""
        self.rollout_cost_embed_dim = int(embed_dim)
        self.rollout_cost_horizon = int(horizon)
        self.rollout_cost_head = RolloutCostHead(
            embed_dim=embed_dim,
            horizon=horizon,
            hidden_dim=hidden_dim,
        )
        return self.rollout_cost_head

    def has_rollout_cost_head(self) -> bool:
        return getattr(self, "rollout_cost_head", None) is not None

    def predict_rollout_cost(
        self,
        pred_steps: torch.Tensor,
        goal_steps: torch.Tensor,
    ):
        rollout_cost_head = getattr(self, "rollout_cost_head", None)
        if rollout_cost_head is None:
            raise ValueError("rollout_cost_head is not initialized on this JEPA model")
        return rollout_cost_head(pred_steps, goal_steps)

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """

        pixels = info['pixels'].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...") # flatten for encoding
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        return preds

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # copy and encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        # rollout predictor autoregressively for n_steps
        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout
        info["num_history_frames"] = H

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings.

        When self.cost_discount <= 0 (default): terminal cost only (last step).
        When self.cost_discount > 0: discounted running cost over all predicted
        steps, with gamma = cost_discount.  Earlier predictions receive higher
        weight, matching standard MPC / RL discounting.
        """
        pred_emb = info_dict["predicted_emb"]  # (B, S, T+1, dim)
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        gamma = getattr(self, "cost_discount", 0.0)
        mode = getattr(self, "cost_mode", "auto")

        # Predicted rollout steps only (skip history frames).
        H = info_dict.get("num_history_frames", 1)
        pred_steps = pred_emb[..., H:, :]   # (B, S, n_pred, D)
        goal_steps = goal_emb[..., H:, :]

        # Per-step squared error summed over embedding dim: (B, S, n_pred)
        step_costs = (pred_steps - goal_steps.detach()).pow(2).sum(dim=-1)
        terminal_cost = step_costs[..., -1]
        metric_step_costs = None

        def control_metric_costs():
            nonlocal metric_step_costs
            if metric_step_costs is None:
                metric_step_costs = self.control_metric_distance(
                    pred_steps,
                    goal_steps.detach(),
                )
            return metric_step_costs

        def running_cost():
            n_pred = step_costs.shape[-1]
            local_gamma = gamma if gamma > 0.0 else 1.0
            weights = local_gamma ** torch.arange(
                n_pred, device=pred_emb.device, dtype=pred_emb.dtype
            )
            weights = weights / weights.sum()  # normalize for consistent scale
            return (step_costs * weights).sum(dim=-1)

        def metric_running_cost():
            local_step_costs = control_metric_costs()
            n_pred = local_step_costs.shape[-1]
            local_gamma = gamma if gamma > 0.0 else 1.0
            weights = local_gamma ** torch.arange(
                n_pred, device=pred_emb.device, dtype=pred_emb.dtype
            )
            weights = weights / weights.sum()
            return (local_step_costs * weights).sum(dim=-1)

        def standardize_candidates(cost):
            mean = cost.mean(dim=1, keepdim=True)
            std = cost.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
            return (cost - mean) / std

        def blend_candidate_costs(latent_cost, value_cost):
            alpha = float(getattr(self, "cost_mix_alpha", 0.5))
            return (
                alpha * standardize_candidates(latent_cost)
                + (1.0 - alpha) * standardize_candidates(value_cost)
            )

        if mode == "auto":
            mode = "running" if gamma > 0.0 else "terminal"

        if mode == "running":
            cost = running_cost()
        elif mode == "metric_terminal":
            cost = control_metric_costs()[..., -1]
        elif mode == "metric_prefix_terminal":
            prefix_step = getattr(self, "cost_prefix_step", None)
            if prefix_step is None:
                raise ValueError("cost_prefix_step must be set for metric_prefix_terminal mode")
            step_idx = max(0, min(int(prefix_step) - 1, step_costs.shape[-1] - 1))
            cost = control_metric_costs()[..., step_idx]
        elif mode == "metric_running":
            cost = metric_running_cost()
        elif mode == "metric_terminal_blend":
            metric_terminal = control_metric_costs()[..., -1]
            cost = blend_candidate_costs(terminal_cost, metric_terminal)
        elif mode == "metric_prefix_blend":
            prefix_step = getattr(self, "cost_prefix_step", None)
            if prefix_step is None:
                raise ValueError("cost_prefix_step must be set for metric_prefix_blend mode")
            step_idx = max(0, min(int(prefix_step) - 1, step_costs.shape[-1] - 1))
            cost = blend_candidate_costs(
                step_costs[..., step_idx],
                control_metric_costs()[..., step_idx],
            )
        elif mode == "metric_running_blend":
            cost = blend_candidate_costs(running_cost(), metric_running_cost())
        elif mode == "prefix_terminal":
            prefix_step = getattr(self, "cost_prefix_step", None)
            if prefix_step is None:
                raise ValueError("cost_prefix_step must be set for prefix_terminal mode")
            step_idx = max(0, min(int(prefix_step) - 1, step_costs.shape[-1] - 1))
            cost = step_costs[..., step_idx]
        elif mode == "prefix_value":
            prefix_step = getattr(self, "cost_prefix_step", None)
            if prefix_step is None:
                raise ValueError("cost_prefix_step must be set for prefix_value mode")
            step_idx = max(0, min(int(prefix_step) - 1, step_costs.shape[-1] - 1))
            prefix_cost = step_costs[..., step_idx]
            tail_state = pred_steps[..., step_idx, :]
            tail_goal = goal_steps[..., step_idx, :]
            value_alpha = float(getattr(self, "cost_value_alpha", 1.0))
            tail_value = self.predict_value(tail_state, tail_goal)
            cost = prefix_cost + value_alpha * tail_value
        elif mode == "terminal_value":
            value_alpha = float(getattr(self, "cost_value_alpha", 1.0))
            terminal_value = self.predict_value(
                pred_steps[..., -1, :],
                goal_steps[..., -1, :],
            )
            cost = terminal_cost + value_alpha * terminal_value
        elif mode == "value_terminal_blend":
            terminal_value = self.predict_value(
                pred_steps[..., -1, :],
                goal_steps[..., -1, :],
            )
            cost = blend_candidate_costs(terminal_cost, terminal_value)
        elif mode == "value_prefix_blend":
            prefix_step = getattr(self, "cost_prefix_step", None)
            if prefix_step is None:
                raise ValueError("cost_prefix_step must be set for value_prefix_blend mode")
            step_idx = max(0, min(int(prefix_step) - 1, step_costs.shape[-1] - 1))
            prefix_cost = step_costs[..., step_idx]
            prefix_value = self.predict_value(
                pred_steps[..., step_idx, :],
                goal_steps[..., step_idx, :],
            )
            cost = blend_candidate_costs(prefix_cost, prefix_value)
        elif mode == "value_running_blend":
            n_pred = step_costs.shape[-1]
            values = self.predict_value(pred_steps, goal_steps)
            local_gamma = gamma if gamma > 0.0 else 1.0
            weights = local_gamma ** torch.arange(
                n_pred, device=pred_emb.device, dtype=pred_emb.dtype
            )
            weights = weights / weights.sum()
            value_cost = (values * weights).sum(dim=-1)
            cost = blend_candidate_costs(running_cost(), value_cost)
        elif mode == "value_terminal":
            cost = self.predict_value(pred_steps[..., -1, :], goal_steps[..., -1, :])
        elif mode == "value_prefix":
            prefix_step = getattr(self, "cost_prefix_step", None)
            if prefix_step is None:
                raise ValueError("cost_prefix_step must be set for value_prefix mode")
            step_idx = max(0, min(int(prefix_step) - 1, step_costs.shape[-1] - 1))
            cost = self.predict_value(
                pred_steps[..., step_idx, :],
                goal_steps[..., step_idx, :],
            )
        elif mode == "value_running":
            n_pred = step_costs.shape[-1]
            values = self.predict_value(pred_steps, goal_steps)
            local_gamma = gamma if gamma > 0.0 else 1.0
            weights = local_gamma ** torch.arange(
                n_pred, device=pred_emb.device, dtype=pred_emb.dtype
            )
            weights = weights / weights.sum()
            cost = (values * weights).sum(dim=-1)
        elif mode == "rollout_ranker":
            cost = self.predict_rollout_cost(pred_steps, goal_steps)
        elif mode == "mix":
            alpha = float(getattr(self, "cost_mix_alpha", 0.5))
            cost = alpha * running_cost() + (1.0 - alpha) * terminal_cost
        elif mode == "terminal":
            cost = terminal_cost
        else:
            raise ValueError(f"Unknown cost_mode: {mode}")

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """ Compute the cost of action candidates given an info dict with goal and initial state."""

        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        goal.pop("action", None)
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)

        cost = self.criterion(info_dict)
        
        return cost
