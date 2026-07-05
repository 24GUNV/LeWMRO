import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

import lewm_envs  # noqa: F401
import stable_worldmodel as swm
from analyze_deceptive_failures import (
    evaluate_prefix_plan,
    make_solver_and_policy,
    metric_keys,
    parse_objective,
    summarize_episode_metrics,
)
from analyze_score_alignment import inverse_transform_actions, prepare_info
from eval_continuous import build_goal_rows, get_dataset, img_transform


@dataclass(frozen=True)
class InjectionResult:
    selected_idx: int
    best_injected_idx: int
    selected_score: float
    best_injected_score: float
    best_injected_combined_rank: int
    best_injected_percentile: float
    injected_beats_selected: float
    paired_injected_better_frac: float
    mean_injected_minus_original_score: float


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--objective", action="append", required=True)
    parser.add_argument("--num-eval", type=int, default=24)
    parser.add_argument("--num-candidates", type=int, default=96)
    parser.add_argument("--solver-steps", type=int, default=20)
    parser.add_argument("--topk", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--receding-horizon", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_cfg(args, policy):
    config_dir = Path(__file__).resolve().parent / "config" / "eval"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(
            config_name=args.config_name,
            overrides=[
                f"policy={policy}",
                f"seed={args.seed}",
                f"plan_config.horizon={args.horizon}",
                f"plan_config.receding_horizon={args.receding_horizon}",
                f"eval.num_eval={args.num_eval}",
            ],
        )
    return cfg


def build_process(cfg, dataset):
    from sklearn import preprocessing

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]
    return process


def build_eval_rows(cfg, dataset, num_eval: int, seed: int):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)
    step_idx = dataset.get_col_data("step_idx")
    episode_idx = dataset.get_col_data(col_name)

    episode_len = np.asarray(
        [np.max(step_idx[episode_idx == ep_id]) + 1 for ep_id in ep_indices]
    )
    min_required = max(cfg.eval.goal_offset_steps, cfg.plan_config.receding_horizon * cfg.plan_config.action_block)
    max_start_idx = episode_len - min_required - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.asarray([max_start_idx_dict[ep_id] for ep_id in episode_idx])
    valid_indices = np.nonzero(step_idx <= max_start_per_row)[0]

    rng = np.random.default_rng(seed)
    chosen = np.sort(
        valid_indices[rng.choice(len(valid_indices), size=num_eval, replace=False)]
    )
    rows = dataset.get_row_data(chosen)
    return chosen, rows[col_name], rows["step_idx"]


def get_expert_prefix_chunks(dataset, process, episode_idx, start_step, k_chunks, action_block):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_col = dataset.get_col_data(col_name)
    step_col = dataset.get_col_data("step_idx")
    action_col = dataset.get_col_data("action")

    lo = int(start_step)
    hi = lo + int(k_chunks) * int(action_block)
    indices = np.nonzero((ep_col == int(episode_idx)) & (step_col >= lo) & (step_col < hi))[0]
    if len(indices) != (hi - lo):
        raise ValueError(
            f"Need {hi - lo} expert actions for ep={episode_idx} start={start_step}, got {len(indices)}"
        )
    order = np.argsort(step_col[indices])
    raw_actions = np.asarray(action_col[indices[order]], dtype=np.float32)

    if "action" in process:
        norm_actions = process["action"].transform(raw_actions)
    else:
        norm_actions = raw_actions

    expert_chunks = norm_actions.reshape(k_chunks, action_block * raw_actions.shape[-1])
    return expert_chunks.astype(np.float32), raw_actions.astype(np.float32)


def expanded_info(info, num_samples):
    out = {}
    for key, value in info.items():
        if torch.is_tensor(value):
            out[key] = value.unsqueeze(1).expand(value.shape[0], num_samples, *value.shape[1:])
        elif isinstance(value, np.ndarray):
            out[key] = np.repeat(value[:, None, ...], num_samples, axis=1)
        else:
            out[key] = value
    return out


@torch.inference_mode()
def score_candidates(model, info, candidates):
    if not torch.is_tensor(candidates):
        candidates = torch.as_tensor(candidates, dtype=torch.float32)
    candidates = candidates.to(next(model.parameters()).device)
    costs = model.get_cost(expanded_info(info, candidates.shape[0]), candidates.unsqueeze(0))
    return costs[0].detach().cpu().numpy()


def analyze_injection(original_scores, injected_scores):
    selected_idx = int(np.argmin(original_scores))
    best_injected_idx = int(np.argmin(injected_scores))
    combined = np.concatenate([original_scores, injected_scores])
    best_injected_score = float(injected_scores[best_injected_idx])
    rank = int(np.sum(combined < best_injected_score) + 1)
    return InjectionResult(
        selected_idx=selected_idx,
        best_injected_idx=best_injected_idx,
        selected_score=float(original_scores[selected_idx]),
        best_injected_score=best_injected_score,
        best_injected_combined_rank=rank,
        best_injected_percentile=float(rank / len(combined)),
        injected_beats_selected=float(best_injected_score < original_scores[selected_idx]),
        paired_injected_better_frac=float(np.mean(injected_scores < original_scores)),
        mean_injected_minus_original_score=float(np.mean(injected_scores - original_scores)),
    )


def summarize_records(records, keys):
    out = {"per_episode": records}
    scalar_fields = [
        "best_injected_percentile",
        "injected_beats_selected",
        "paired_injected_better_frac",
        "mean_injected_minus_original_score",
    ]
    for field in scalar_fields:
        out[f"mean_{field}"] = float(np.mean([r[field] for r in records]))

    for prefix in ["selected", "expert"]:
        for key in keys:
            out[f"mean_{prefix}_{key}"] = float(np.mean([r[f"{prefix}_metrics"][key] for r in records]))

    return out


def main():
    args = parse_args()
    specs = [parse_objective(spec) for spec in args.objective]
    cfg = make_cfg(args, specs[0].policy)

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    process = build_process(cfg, dataset)
    transform = {"pixels": img_transform(cfg), "goal": img_transform(cfg)}
    plan_cfg = swm.PlanConfig(
        horizon=args.horizon,
        receding_horizon=args.receding_horizon,
        history_len=cfg.plan_config.get("history_len", 1),
        action_block=cfg.plan_config.action_block,
        warm_start=cfg.plan_config.get("warm_start", True),
    )

    prefix_budget = args.receding_horizon * cfg.plan_config.action_block
    world_cfg = OmegaConf.to_container(cfg.world, resolve=True)
    world_cfg["num_envs"] = 1
    world_cfg["max_episode_steps"] = max(prefix_budget + 5, prefix_budget * 2)
    world = swm.World(**world_cfg, image_shape=(224, 224))

    objectives = {}
    for spec in specs:
        objectives[spec.label] = {
            "spec": spec,
            "model_solver_policy": make_solver_and_policy(
                args, cfg, spec, process, transform, plan_cfg, world
            ),
            "records": [],
        }

    chosen_rows, episodes, start_steps = build_eval_rows(
        cfg, dataset, args.num_eval, args.seed
    )
    action_dim = int(np.prod(world.action_space.shape[1:]))
    keys = metric_keys(args.config_name)

    for row_idx, episode_idx, start_step in zip(chosen_rows, episodes, start_steps):
        row_data = dataset.get_row_data(np.asarray([row_idx]))
        goal_rows = build_goal_rows(
            dataset,
            [int(episode_idx)],
            [int(start_step)],
            cfg.eval.goal_offset_steps,
        )
        expert_chunks, expert_raw_prefix = get_expert_prefix_chunks(
            dataset=dataset,
            process=process,
            episode_idx=int(episode_idx),
            start_step=int(start_step),
            k_chunks=args.receding_horizon,
            action_block=cfg.plan_config.action_block,
        )

        for label, obj in objectives.items():
            model, solver, policy = obj["model_solver_policy"]
            info = prepare_info(policy, row_data, goal_rows)
            solver.solve(info)

            original = solver.last_candidates.numpy()
            original_scores = solver.last_costs.numpy()
            injected = original.copy()
            injected[:, : args.receding_horizon, :] = expert_chunks[None, :, :]
            injected_scores = score_candidates(model, info, injected)
            result = analyze_injection(original_scores, injected_scores)

            selected_prefix = original[result.selected_idx : result.selected_idx + 1, : args.receding_horizon]
            selected_prefix = selected_prefix.reshape(
                1,
                args.receding_horizon * cfg.plan_config.action_block,
                action_dim,
            )
            selected_env_plan = inverse_transform_actions(process, selected_prefix)[0]

            selected_info, selected_success, selected_contacts = evaluate_prefix_plan(
                world=world,
                dataset=dataset,
                cfg=cfg,
                plan=selected_env_plan,
                episode_idx=int(episode_idx),
                start_step=int(start_step),
            )
            expert_info, expert_success, expert_contacts = evaluate_prefix_plan(
                world=world,
                dataset=dataset,
                cfg=cfg,
                plan=expert_raw_prefix,
                episode_idx=int(episode_idx),
                start_step=int(start_step),
            )

            record = {
                "episode_idx": int(episode_idx),
                "start_step": int(start_step),
                **result.__dict__,
                "selected_metrics": summarize_episode_metrics(
                    args.config_name,
                    row_data,
                    goal_rows,
                    selected_info,
                    selected_success,
                    selected_contacts,
                ),
                "expert_metrics": summarize_episode_metrics(
                    args.config_name,
                    row_data,
                    goal_rows,
                    expert_info,
                    expert_success,
                    expert_contacts,
                ),
            }
            obj["records"].append(record)
            print(
                f"{label} episode={int(episode_idx)} start={int(start_step)} "
                f"expert_rank_pct={result.best_injected_percentile:.3f} "
                f"beats_selected={result.injected_beats_selected}",
                flush=True,
            )

    summary = {
        "config_name": args.config_name,
        "horizon": args.horizon,
        "receding_horizon": args.receding_horizon,
        "num_eval": args.num_eval,
        "num_candidates": args.num_candidates,
        "solver_steps": args.solver_steps,
        "topk": args.topk,
        "gamma": args.gamma,
        "objectives": {
            label: {
                "policy": obj["spec"].policy,
                "mode": obj["spec"].mode,
                "alpha": obj["spec"].alpha,
                **summarize_records(obj["records"], keys),
            }
            for label, obj in objectives.items()
        },
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved expert-prefix injection analysis to {out_path}")


if __name__ == "__main__":
    main()
