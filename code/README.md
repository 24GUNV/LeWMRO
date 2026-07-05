# Supplementary Code

This folder contains the code needed to inspect and rerun the paper's main
planning diagnostics.

## Main Entry Points

- `jepa.py`, `module.py`, `utils.py`: LeWM model and network components.
- `eval_continuous.py`, `eval.py`: evaluation entry points for continuous and
  standard planning runs.
- `goal_conditioned_prefix_proposal.py`, `learned_prefix_proposal.py`,
  `rollout_ranker.py`: local-prefix, waypoint, and ranking planners used by
  the deceptive-navigation experiments.
- `train_*.py`: auxiliary head and prefix-proposal training scripts.
- `generate_deceptive_datasets.py`, `filter_successful_dataset.py`: dataset
  generation and filtering utilities for the deceptive diagnostics.
- `analyze_*.py`: analysis scripts used to inspect score alignment, waypoint
  overlap, topology, proposal interference, and replay diagnostics.
- `config/`: Hydra configs for training and evaluation.
- `lewm_envs/`: custom PushT and TwoRoom variants used by the diagnostics.

## Dependencies

The frozen local environment is recorded in `requirements.txt`. The code also
expects datasets and checkpoints outside this public package; those are omitted
because they are large binary artifacts.

## Smoke Tests

From the public package root:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q tests
```

The tests exercise the internal model cost modes, MPC prefix execution protocol,
prefix proposal loaders, rollout-ranker helpers, imports, and module shape
contracts.
