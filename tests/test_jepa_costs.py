import pytest
import torch
from torch import nn

from jepa import JEPA


def _criterion_inputs():
    predicted_emb = torch.tensor(
        [
            [
                [[9.0, 9.0], [1.0, 1.0], [2.0, 1.0], [4.0, 1.0]],
                [[8.0, 8.0], [2.0, 1.0], [1.0, 1.0], [0.0, 1.0]],
            ]
        ]
    )
    goal_emb = torch.full_like(predicted_emb, 7.0)
    goal_emb[..., -1, :] = torch.tensor([1.0, 1.0])
    return {
        "predicted_emb": predicted_emb,
        "goal_emb": goal_emb,
        "num_history_frames": 1,
    }


def test_jepa_terminal_running_and_prefix_cost_modes_are_indexed_correctly():
    model = JEPA(nn.Identity(), nn.Identity(), nn.Identity())
    info = _criterion_inputs()

    model.cost_mode = "terminal"
    torch.testing.assert_close(model.criterion(info), torch.tensor([[9.0, 1.0]]))

    model.cost_mode = "running"
    model.cost_discount = 1.0
    torch.testing.assert_close(
        model.criterion(info),
        torch.tensor([[10.0 / 3.0, 2.0 / 3.0]]),
    )

    model.cost_mode = "prefix_terminal"
    model.cost_prefix_step = 2
    torch.testing.assert_close(model.criterion(info), torch.tensor([[1.0, 0.0]]))

    model.cost_prefix_step = None
    with pytest.raises(ValueError, match="cost_prefix_step"):
        model.criterion(info)


def test_jepa_prefix_value_bootstrap_uses_prefix_state_not_terminal_state():
    class SumValueJEPA(JEPA):
        def predict_value(self, state_emb, goal_emb):
            return state_emb.sum(dim=-1)

    model = SumValueJEPA(nn.Identity(), nn.Identity(), nn.Identity())
    model.cost_mode = "prefix_value"
    model.cost_prefix_step = 2
    model.cost_value_alpha = 0.5

    torch.testing.assert_close(
        model.criterion(_criterion_inputs()),
        torch.tensor([[2.5, 1.0]]),
    )


def test_jepa_auxiliary_heads_have_expected_shapes_and_guards():
    model = JEPA(nn.Identity(), nn.Identity(), nn.Identity())
    states = torch.randn(2, 4, 3)
    goals = torch.randn(2, 4, 3)

    with pytest.raises(ValueError, match="value_head"):
        model.predict_value(states, goals)
    model.init_value_head(embed_dim=3, hidden_dim=8)
    values = model.predict_value(states, goals)
    assert values.shape == (2, 4)
    assert torch.isfinite(values).all()
    assert (values >= 0).all()

    with pytest.raises(ValueError, match="control_metric_head"):
        JEPA(nn.Identity(), nn.Identity(), nn.Identity()).project_control_metric(states)
    model.init_control_metric_head(embed_dim=3, projection_dim=2, hidden_dim=8)
    distances = model.control_metric_distance(states, states)
    assert distances.shape == (2, 4)
    torch.testing.assert_close(distances, torch.zeros_like(distances))

    with pytest.raises(ValueError, match="rollout_cost_head"):
        JEPA(nn.Identity(), nn.Identity(), nn.Identity()).predict_rollout_cost(
            torch.randn(2, 5, 2, 3),
            torch.randn(2, 1, 2, 3),
        )
    model.init_rollout_cost_head(embed_dim=3, horizon=2, hidden_dim=8)
    costs = model.predict_rollout_cost(
        torch.randn(2, 5, 2, 3),
        torch.randn(2, 1, 2, 3),
    )
    assert costs.shape == (2, 5)
    assert torch.isfinite(costs).all()
