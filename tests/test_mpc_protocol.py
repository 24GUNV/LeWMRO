from types import SimpleNamespace

import h5py
import numpy as np
import torch
from gymnasium.spaces import Box

import stable_worldmodel as swm
from goal_conditioned_prefix_proposal import (
    GoalConditionedPrefixNet,
    WaypointActionReplaySolver,
)


class DummyMpcSolver:
    def __init__(self):
        self.calls = 0
        self.init_actions = []

    def configure(self, *, action_space, n_envs, config):
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:])) * config.action_block

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def action_dim(self):
        return self._action_dim

    @property
    def horizon(self):
        return self._config.horizon

    def solve(self, info_dict, init_action=None):
        return self(info_dict, init_action=init_action)

    def __call__(self, info_dict, init_action=None):
        self.init_actions.append(None if init_action is None else init_action.clone())
        base = self.calls * 100
        self.calls += 1
        actions = torch.arange(
            base,
            base + self.n_envs * self.horizon * self.action_dim,
            dtype=torch.float32,
        )
        return {"actions": actions.reshape(self.n_envs, self.horizon, self.action_dim)}


class DummyEnv:
    num_envs = 1
    action_space = Box(low=-100.0, high=100.0, shape=(1, 1), dtype=np.float32)


def _policy_info():
    return {
        "pixels": np.zeros((1, 1, 2, 2, 3), dtype=np.uint8),
        "goal": np.zeros((1, 1, 2, 2, 3), dtype=np.uint8),
    }


def test_world_model_policy_executes_only_receding_horizon_prefix_and_warm_starts():
    solver = DummyMpcSolver()
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(
            horizon=4,
            receding_horizon=2,
            action_block=2,
            warm_start=True,
        ),
    )
    policy.set_env(DummyEnv())

    executed = [policy.get_action(_policy_info()).item() for _ in range(4)]

    assert executed == [0.0, 1.0, 2.0, 3.0]
    assert solver.calls == 1
    assert solver.init_actions[0] is None

    fifth_action = policy.get_action(_policy_info()).item()

    assert fifth_action == 100.0
    assert solver.calls == 2
    torch.testing.assert_close(
        solver.init_actions[1],
        torch.tensor([[[4.0, 5.0], [6.0, 7.0]]]),
    )


def _write_goal_conditioned_checkpoint(path):
    net = GoalConditionedPrefixNet(
        input_dim=4,
        action_dim=2,
        prefix_steps=2,
        hidden_dim=4,
        num_layers=1,
    )
    torch.save(
        {
            "config": {
                "input_dim": 4,
                "action_dim": 2,
                "prefix_steps": 2,
                "hidden_dim": 4,
                "num_layers": 1,
                "waypoint_action_steps": 2,
                "state_key": "proprio",
            },
            "state_dict": net.state_dict(),
            "stats": {
                "state_key": "proprio",
                "feature_mean": np.zeros(2, dtype=np.float32),
                "feature_scale": np.ones(2, dtype=np.float32),
                "action_mean": np.zeros(2, dtype=np.float32),
                "action_scale": np.ones(2, dtype=np.float32),
            },
        },
        path,
    )


def _write_interleaved_waypoint_dataset(path):
    with h5py.File(path, "w") as f:
        f.create_dataset("episode_idx", data=np.array([0, 1, 0, 1, 0, 1]))
        f.create_dataset("step_idx", data=np.array([0, 0, 1, 1, 2, 2]))
        f.create_dataset(
            "proprio",
            data=np.array(
                [
                    [0.0, 0.0],
                    [10.0, 10.0],
                    [1.0, 1.0],
                    [11.0, 11.0],
                    [2.0, 2.0],
                    [12.0, 12.0],
                ],
                dtype=np.float32,
            ),
        )
        f.create_dataset(
            "action",
            data=np.array(
                [
                    [0.0, 0.0],
                    [10.0, 10.0],
                    [1.0, 1.0],
                    [11.0, 11.0],
                    [2.0, 2.0],
                    [12.0, 12.0],
                ],
                dtype=np.float32,
            ),
        )
        f.create_dataset("pixels", data=np.zeros((6, 2, 2, 3), dtype=np.uint8))


def test_waypoint_action_replay_uses_episode_sorted_rows_not_table_slices(tmp_path):
    checkpoint = tmp_path / "proposal.pt"
    dataset_path = tmp_path / "toy_waypoints.h5"
    _write_goal_conditioned_checkpoint(checkpoint)
    _write_interleaved_waypoint_dataset(dataset_path)

    solver = WaypointActionReplaySolver(
        model=object(),
        proposal_checkpoint=checkpoint,
        dataset_name="toy_waypoints",
        cache_dir=str(tmp_path),
        waypoint_score_mode="nearest",
        device="cpu",
    )
    solver.configure(
        action_space=Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32),
        n_envs=1,
        config=SimpleNamespace(action_block=1, horizon=3),
    )

    torch.testing.assert_close(
        solver._lib_action_prefix,
        torch.tensor(
            [
                [[0.0, 0.0], [1.0, 1.0]],
                [[10.0, 10.0], [11.0, 11.0]],
            ]
        ),
    )

    outputs = solver.solve({"proprio": torch.tensor([[0.0, 0.0]])})

    torch.testing.assert_close(
        outputs["actions"][0],
        torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]),
    )
