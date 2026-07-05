import pytest
import torch

from rollout_ranker import RolloutCostHead, rollout_ranker_features


def test_rollout_ranker_features_shape_values_and_goal_detach():
    pred_steps = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[-1.0, 0.0], [2.0, 6.0]],
        ],
        requires_grad=True,
    )
    goal_steps = torch.tensor([[[1.0, 1.0], [2.0, 2.0]]], requires_grad=True)

    features = rollout_ranker_features(pred_steps, goal_steps)

    expected_diff = pred_steps.detach() - goal_steps.detach().expand_as(pred_steps)
    expected_step_costs = expected_diff.pow(2).mean(dim=-1)
    expected = torch.cat(
        [expected_diff.flatten(start_dim=-2), expected_step_costs],
        dim=-1,
    )

    assert features.shape == (2, 6)
    torch.testing.assert_close(features, expected)

    features.sum().backward()
    assert pred_steps.grad is not None
    assert goal_steps.grad is None


def test_rollout_cost_head_accepts_leading_candidate_dimensions():
    torch.manual_seed(0)
    head = RolloutCostHead(embed_dim=3, horizon=4, hidden_dim=8)

    pred_steps = torch.randn(2, 5, 4, 3)
    goal_steps = torch.randn(2, 1, 4, 3)

    costs = head(pred_steps, goal_steps)

    assert costs.shape == (2, 5)
    assert torch.isfinite(costs).all()


def test_rollout_cost_head_validates_horizon_and_embedding_dim():
    head = RolloutCostHead(embed_dim=3, horizon=4, hidden_dim=8)

    with pytest.raises(ValueError, match="horizon=4"):
        head(torch.randn(2, 3, 3), torch.randn(2, 3, 3))

    with pytest.raises(ValueError, match="embed_dim=3"):
        head(torch.randn(2, 4, 2), torch.randn(2, 4, 2))
