# Hidden Failure Modes in Latent World-Model Planning from Offline Data

[![OpenReview](https://img.shields.io/badge/OpenReview-kS01rTyQ9s-8C1B13.svg)](https://openreview.net/forum?id=kS01rTyQ9s)
[![Paper](https://img.shields.io/badge/paper-PDF-B31B1B.svg)](paper.pdf)
[![ICML 2026 Workshop](https://img.shields.io/badge/ICML%202026%20O2O%20Workshop-Oral-4B6FE8.svg)](https://decision-making-offline2online-icml2026.github.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3EAA3E.svg)](#setup)

Kanpat Vesessook\* and Kevin Yang\* (Brown University)

**[ICML 2026 Workshop on Decision-Making from Offline Datasets to Online Adaptation](https://decision-making-offline2online-icml2026.github.io/)** — oral presentation.

[`paper.pdf`](paper.pdf) · [`results_manifest.json`](results_manifest.json) (all aggregate values, machine-readable)

## TL;DR

We evaluate LeWorldModel-style latent planners under closed-loop receding-horizon MPC, where the planner optimizes a horizon-*H* action sequence but executes only a prefix *K* < *H* before replanning. Two hidden failure modes emerge:

1. **Time-index mismatch.** Terminal-at-*H* scoring evaluates a time index the controller never executes. On standard tasks it is consistently weak under closed-loop MPC (e.g. PushT 17.0% success), while time-aligned objectives repair it: prefix-terminal-at-*K* reaches 94.5% on PushT and running latent cost repairs the broader standard-task set. A low terminal@H score under closed-loop MPC is a scoring-time mismatch, not model failure — until prefix@K and running-cost controls are checked.
2. **Controllability mismatch.** On a deceptive TwoRoom Far Door task that requires moving *away* from the Euclidean goal direction, aligned scalar latent objectives remain insufficient (best scalar/value-bootstrapped: 26.5%). A hierarchical waypoint/local-actuator interface reaches 78.8–92.7% on held-out folds, with nearest retrieval remaining a strong control. The missing piece is a controllability/proposal interface, not another scalar shaping term.

**Reporting recommendation:** offline-to-online latent planning benchmarks should report not only model quality but also the replanning interval *K*, the scoring time index, and the controllability interface.

<p align="center">
  <img src="figures/fig_two_findings_overview.png" width="90%" alt="Overview of the two main diagnostics: objective time-index mismatch and latent-controllability mismatch">
</p>

## Key results

Standard tasks at H=15, K=3 (success %, N=200; Cube N=100):

| Task | terminal@H | prefix@K | running (γ=0.95) |
|:---|---:|---:|---:|
| PushT | 17.0 | 94.5 | 86.5 |
| TwoRoom | 52.0 | 83.5 | 88.0 |
| Reacher | 20.5 | – | 100.0 |
| Cube | 54.0 | – | 67.0 |

<p align="center">
  <img src="figures/fig_interval_sweep_h15.png" width="90%" alt="Replanning-interval sweep at H=15: terminal@H degrades under partial replanning while running cost stays strong">
</p>

TwoRoom Far Door (deceptive navigation), five held-out folds with same-episode leakage removed:

| Interface / selector | Mean success | Std |
|:---|---:|---:|
| Best scalar/value-bootstrapped latent | 26.5 | – |
| Waypoint + direct final goal | 78.8 | 2.5 |
| Waypoint + nearest retrieval | 92.7 | 0.9 |
| Waypoint + raw LeWM latent | 90.3 | 4.4 |
| Waypoint + learned control metric | 88.5 | 3.0 |

<p align="center">
  <img src="figures/fig_deceptive_dataset_overview.png" width="90%" alt="Deceptive dataset geometry: TwoRoom Far Door and PushT Gate expert trajectories with example rollout frames">
</p>

Print every paper table directly from the manifest (standard library only):

```bash
python3 make_tables.py
```

## Repository map

| Path | Contents |
|:---|:---|
| `paper.pdf` | The workshop paper |
| `results_manifest.json` | Every aggregate value reported in the paper, with fold-level detail |
| `code/jepa.py` | LeWM model + all planning cost modes (terminal / prefix / running / value-bootstrapped) |
| `code/eval_continuous.py` | Closed-loop MPC evaluation with continuous metrics |
| `code/goal_conditioned_prefix_proposal.py` | Waypoint/local-actuator interface (`WaypointPrefixSolver`) |
| `code/lewm_envs/` | Deceptive task environments (TwoRoom Far Door, PushT Gate) |
| `code/generate_deceptive_datasets.py` | Scripted-expert dataset generation for the deceptive tasks |
| `code/analyze_*.py` | Diagnostics (dataset replay, latent topology, score alignment, waypoint overlap) |
| `code/train_*.py` | Value heads, control metric, prefix proposals, graph value head |
| `code/config/eval/` | Hydra evaluation configs (CEM settings, budgets, task setups) |
| `tests/` | Smoke/unit tests for the released code (`pytest -q`) |
| `figures/` | Paper figures |

## Protocol summary

Optimize a length-15 action-chunk sequence with CEM (300 candidates, 30 iterations, top 30), execute the first *K*=3 chunks (5 primitive steps each), observe, replan; budget 75 primitive steps, max episode length 150. Success is the environment termination signal, evaluated from row-sampled dataset starts. Deceptive-task waypoint results use five held-out episode folds (`episode_id mod 5`): the local actuator and waypoint library are built excluding the evaluation fold.

Example evaluation invocation (requires datasets/checkpoints, not included in this release):

```bash
python code/eval_continuous.py --config-name=pusht \
    policy=<checkpoint> \
    plan_config.horizon=15 plan_config.receding_horizon=3 \
    +plan_config.cost_mode=prefix_terminal +plan_config.cost_prefix_step=3
```

## Setup

```bash
uv venv --python=3.10
source .venv/bin/activate
uv pip install stable-worldmodel[train,env]
pytest -q   # smoke tests, no datasets required
```

## Base model and acknowledgments

This work builds on **LeWorldModel (LeWM)** ([Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026](https://arxiv.org/pdf/2603.19312v1)) and its ecosystem: [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) for environments/planning/evaluation and [stable-pretraining](https://github.com/galilai-group/stable-pretraining) for training. Upstream datasets: [HuggingFace](https://huggingface.co/collections/quentinll/lewm) · [website](https://le-wm.github.io/).

## Citation

```bibtex
@inproceedings{vesessook2026hidden,
  title={Hidden Failure Modes in Latent World-Model Planning from Offline Data},
  author={Vesessook, Kanpat and Yang, Kevin},
  booktitle={ICML 2026 Workshop on Decision-Making from Offline Datasets to Online Adaptation},
  year={2026}
}

@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}
```
