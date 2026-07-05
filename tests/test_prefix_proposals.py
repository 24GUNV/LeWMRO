from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box, Discrete

from goal_conditioned_prefix_proposal import (
    GoalConditionedPrefixNet,
    _episode_filter_mask,
    _normalize_from_checkpoint_stats,
    load_goal_conditioned_prefix_proposal,
)
from learned_prefix_proposal import (
    LearnedPrefixSolver,
    PrefixProposalNet,
    load_prefix_proposal,
)


def _save_prefix_checkpoint(tmp_path, input_dim=5, action_dim=3, prefix_steps=2):
    torch.manual_seed(0)
    net = PrefixProposalNet(
        input_dim=input_dim,
        action_dim=action_dim,
        prefix_steps=prefix_steps,
        hidden_dim=8,
        num_layers=2,
    )
    payload = {
        "config": {
            "input_dim": input_dim,
            "action_dim": action_dim,
            "prefix_steps": prefix_steps,
            "hidden_dim": 8,
            "num_layers": 2,
            "history_steps": 1,
        },
        "state_dict": net.state_dict(),
        "stats": {
            "proprio_mean": np.zeros(input_dim, dtype=np.float32),
            "proprio_scale": np.ones(input_dim, dtype=np.float32),
        },
    }
    checkpoint = tmp_path / "prefix.pt"
    torch.save(payload, checkpoint)
    return checkpoint


def _save_goal_conditioned_checkpoint(
    tmp_path,
    input_dim=10,
    action_dim=3,
    prefix_steps=2,
):
    torch.manual_seed(0)
    net = GoalConditionedPrefixNet(
        input_dim=input_dim,
        action_dim=action_dim,
        prefix_steps=prefix_steps,
        hidden_dim=8,
        num_layers=2,
    )
    payload = {
        "config": {
            "input_dim": input_dim,
            "action_dim": action_dim,
            "prefix_steps": prefix_steps,
            "hidden_dim": 8,
            "num_layers": 2,
            "waypoint_action_steps": prefix_steps,
            "state_key": "proprio",
        },
        "state_dict": net.state_dict(),
        "stats": {},
    }
    checkpoint = tmp_path / "goal_conditioned.pt"
    torch.save(payload, checkpoint)
    return checkpoint


def test_prefix_proposal_net_and_checkpoint_round_trip(tmp_path):
    checkpoint = _save_prefix_checkpoint(tmp_path)

    net, payload = load_prefix_proposal(checkpoint)
    out = net(torch.randn(4, 5))

    assert payload["config"]["action_dim"] == 3
    assert out.shape == (4, 2, 3)
    assert not net.training


def test_learned_prefix_solver_runs_with_synthetic_proprio(tmp_path):
    checkpoint = _save_prefix_checkpoint(tmp_path)
    solver = LearnedPrefixSolver(
        model=object(),
        batch_size=1,
        num_samples=4,
        var_scale=0.25,
        n_steps=1,
        topk=1,
        device="cpu",
        seed=0,
        proposal_checkpoint=checkpoint,
        standardize_input=True,
    )
    solver.configure(
        action_space=Box(low=-1.0, high=1.0, shape=(2, 3), dtype=np.float32),
        n_envs=2,
        config=SimpleNamespace(action_block=1, horizon=4),
    )

    info_dict = {"proprio": torch.randn(2, 5)}
    outputs = solver.solve(info_dict)
    expected_prefix = solver.proposal_model(info_dict["proprio"])[:, :2].detach().cpu()

    assert outputs["actions"].shape == (2, 4, 3)
    torch.testing.assert_close(outputs["actions"][:, :2], expected_prefix)
    torch.testing.assert_close(outputs["actions"][:, 2:], torch.zeros(2, 2, 3))
    assert outputs["costs"] == [0.0, 0.0]


def test_learned_prefix_solver_rejects_discrete_actions(tmp_path):
    checkpoint = _save_prefix_checkpoint(tmp_path)
    solver = LearnedPrefixSolver(
        model=object(),
        proposal_checkpoint=checkpoint,
    )

    with pytest.raises(TypeError, match="continuous Box actions"):
        solver.configure(
            action_space=Discrete(3),
            n_envs=1,
            config=SimpleNamespace(action_block=1, horizon=2),
        )


def test_goal_conditioned_prefix_net_and_checkpoint_round_trip(tmp_path):
    checkpoint = _save_goal_conditioned_checkpoint(tmp_path)

    net, payload = load_goal_conditioned_prefix_proposal(checkpoint)
    current = torch.randn(4, 5)
    waypoint = torch.randn(4, 5)

    assert payload["config"]["state_key"] == "proprio"
    assert net(current, waypoint).shape == (4, 2, 3)
    assert not net.training


def test_goal_conditioned_helpers_are_deterministic():
    episodes = np.arange(6)

    np.testing.assert_array_equal(
        _episode_filter_mask(
            episodes,
            episode_mod=2,
            episode_remainder=1,
            episode_filter="include",
        ),
        np.array([False, True, False, True, False, True]),
    )
    np.testing.assert_array_equal(
        _episode_filter_mask(
            episodes,
            episode_mod=2,
            episode_remainder=1,
            episode_filter="exclude",
        ),
        np.array([True, False, True, False, True, False]),
    )
    assert _episode_filter_mask(
        episodes,
        episode_mod=0,
        episode_remainder=0,
        episode_filter="all",
    ).all()

    with pytest.raises(ValueError, match="Unknown episode_filter"):
        _episode_filter_mask(
            episodes,
            episode_mod=2,
            episode_remainder=0,
            episode_filter="bad",
        )

    values = np.array([[2.0, 6.0], [4.0, 10.0]], dtype=np.float32)
    stats = {
        "state_key": "proprio",
        "feature_mean": np.array([1.0, 2.0], dtype=np.float32),
        "feature_scale": np.array([1.0, 2.0], dtype=np.float32),
    }
    normalized = _normalize_from_checkpoint_stats(values, stats, "proprio")
    np.testing.assert_allclose(normalized, np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert _normalize_from_checkpoint_stats(values, {}, "missing") is None
