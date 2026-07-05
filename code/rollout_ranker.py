import torch
from torch import nn


def rollout_ranker_features(pred_steps: torch.Tensor, goal_steps: torch.Tensor) -> torch.Tensor:
    """Build per-candidate features from predicted latent rollout and goal.

    Args:
        pred_steps: predicted latent states, shape (..., T, D)
        goal_steps: goal latent states broadcastable to pred_steps, shape (..., T, D)

    Returns:
        Flattened rollout features, shape (..., T * D + T)
    """
    goal_steps = goal_steps.expand_as(pred_steps)
    diff = pred_steps - goal_steps.detach()
    step_costs = diff.pow(2).mean(dim=-1)
    return torch.cat([diff.flatten(start_dim=-2), step_costs], dim=-1)


class RolloutCostHead(nn.Module):
    """Small learned cost over imagined LeWM latent rollouts."""

    def __init__(self, embed_dim: int, horizon: int, hidden_dim: int = 512):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.horizon = int(horizon)
        input_dim = self.horizon * self.embed_dim + self.horizon
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def cost_from_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)

    def forward(self, pred_steps: torch.Tensor, goal_steps: torch.Tensor) -> torch.Tensor:
        if pred_steps.shape[-2] != self.horizon:
            raise ValueError(
                f"RolloutCostHead was trained for horizon={self.horizon}, "
                f"got {pred_steps.shape[-2]}"
            )
        if pred_steps.shape[-1] != self.embed_dim:
            raise ValueError(
                f"RolloutCostHead was trained for embed_dim={self.embed_dim}, "
                f"got {pred_steps.shape[-1]}"
            )
        return self.cost_from_features(rollout_ranker_features(pred_steps, goal_steps))
