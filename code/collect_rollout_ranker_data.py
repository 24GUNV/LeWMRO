import argparse
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

import lewm_envs  # noqa: F401
import stable_worldmodel as swm
from analyze_deceptive_failures import (
    ObjectiveSpec,
    build_eval_rows,
    build_process,
    evaluate_prefix_plan,
    make_solver_and_policy,
    summarize_episode_metrics,
)
from analyze_score_alignment import inverse_transform_actions, prepare_info
from eval_continuous import build_goal_rows, get_dataset, img_transform
from rollout_ranker import rollout_ranker_features


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", default="tworoom_far_door_v2")
    parser.add_argument("--policy", default="lewm_tworoom_far_door_v2_baseline_epoch_10")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--collection-mode", default="prefix_terminal")
    parser.add_argument("--num-eval", type=int, default=96)
    parser.add_argument("--num-candidates", type=int, default=96)
    parser.add_argument("--solver-steps", type=int, default=16)
    parser.add_argument("--topk", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--receding-horizon", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--wall-crossed-weight", type=float, default=20.0)
    parser.add_argument("--door-progress-weight", type=float, default=0.5)
    parser.add_argument("--x-progress-weight", type=float, default=0.1)
    return parser.parse_args()


def make_cfg(args):
    config_dir = Path(__file__).resolve().parent / "config" / "eval"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(
            config_name=args.config_name,
            overrides=[
                f"policy={args.policy}",
                f"seed={args.seed}",
                f"plan_config.horizon={args.horizon}",
                f"plan_config.receding_horizon={args.receding_horizon}",
                f"eval.num_eval={args.num_eval}",
            ],
        )
    return cfg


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
def extract_rollout_features(model, info, candidates):
    device = next(model.parameters()).device
    if not torch.is_tensor(candidates):
        candidates = torch.as_tensor(candidates, dtype=torch.float32)
    candidates = candidates.to(device)

    info_for_rollout = expanded_info(info, candidates.shape[0])
    model.get_cost(info_for_rollout, candidates.unsqueeze(0))
    history = int(info_for_rollout["num_history_frames"])
    pred_steps = info_for_rollout["predicted_emb"][0, :, history:, :]
    goal_vec = info_for_rollout["goal_emb"][0, -1, :]
    goal_steps = goal_vec.view(1, 1, -1).expand_as(pred_steps)
    return rollout_ranker_features(pred_steps, goal_steps).detach().cpu()


def tworoom_task_score(metrics, args):
    return (
        float(metrics["target_dist_improvement"])
        + args.door_progress_weight * float(metrics["door_dist_improvement"])
        + args.x_progress_weight * float(metrics["x_progress_to_wall"])
        + args.wall_crossed_weight * float(metrics["wall_crossed"])
    )


def main():
    args = parse_args()
    if "tworoom" not in args.config_name:
        raise ValueError("This first rollout-ranker collector is intentionally TwoRoom-only")

    cfg = make_cfg(args)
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
    action_dim = int(np.prod(world.action_space.shape[1:]))

    spec = ObjectiveSpec(
        label="collect",
        policy=args.policy,
        mode=args.collection_mode,
        alpha=0.0,
    )
    model, solver, policy = make_solver_and_policy(
        args, cfg, spec, process, transform, plan_cfg, world
    )

    chosen_rows, episodes, start_steps = build_eval_rows(
        cfg, dataset, args.num_eval, args.seed
    )

    all_features = []
    all_labels = []
    all_model_scores = []
    groups = []
    records = []

    for group_idx, (row_idx, episode_idx, start_step) in enumerate(
        zip(chosen_rows, episodes, start_steps)
    ):
        row_data = dataset.get_row_data(np.asarray([row_idx]))
        goal_rows = build_goal_rows(
            dataset,
            [int(episode_idx)],
            [int(start_step)],
            cfg.eval.goal_offset_steps,
        )
        info = prepare_info(policy, row_data, goal_rows)
        solver.solve(info)

        candidates = solver.last_candidates.numpy()
        model_scores = solver.last_costs.numpy()
        features = extract_rollout_features(model, info, candidates)

        prefix_plans = candidates[:, : args.receding_horizon]
        prefix_plans = prefix_plans.reshape(
            args.num_candidates,
            args.receding_horizon * cfg.plan_config.action_block,
            action_dim,
        )
        env_action_plans = inverse_transform_actions(process, prefix_plans)

        metrics = []
        labels = []
        for plan in env_action_plans:
            final_info, success, max_contacts = evaluate_prefix_plan(
                world=world,
                dataset=dataset,
                cfg=cfg,
                plan=plan,
                episode_idx=int(episode_idx),
                start_step=int(start_step),
            )
            item_metrics = summarize_episode_metrics(
                args.config_name,
                row_data,
                goal_rows,
                final_info,
                success,
                max_contacts,
            )
            metrics.append(item_metrics)
            labels.append(tworoom_task_score(item_metrics, args))

        labels = torch.as_tensor(labels, dtype=torch.float32)
        all_features.append(features)
        all_labels.append(labels)
        all_model_scores.append(torch.as_tensor(model_scores, dtype=torch.float32))
        groups.append(
            {
                "episode_idx": int(episode_idx),
                "start_step": int(start_step),
                "row_idx": int(row_idx),
            }
        )
        records.append(
            {
                "episode_idx": int(episode_idx),
                "start_step": int(start_step),
                "best_label": float(labels.max()),
                "selected_label": float(labels[int(np.argmin(model_scores))]),
                "selected_idx": int(np.argmin(model_scores)),
                "oracle_idx": int(torch.argmax(labels)),
                "candidate_metrics": metrics,
            }
        )
        print(
            f"group={group_idx + 1}/{len(chosen_rows)} ep={int(episode_idx)} "
            f"start={int(start_step)} selected_label={records[-1]['selected_label']:.3f} "
            f"best_label={records[-1]['best_label']:.3f}",
            flush=True,
        )

    output = {
        "features": torch.stack(all_features, dim=0),
        "labels": torch.stack(all_labels, dim=0),
        "model_scores": torch.stack(all_model_scores, dim=0),
        "groups": groups,
        "meta": {
            "config_name": args.config_name,
            "policy": args.policy,
            "collection_mode": args.collection_mode,
            "num_eval": args.num_eval,
            "num_candidates": args.num_candidates,
            "solver_steps": args.solver_steps,
            "topk": args.topk,
            "horizon": args.horizon,
            "receding_horizon": args.receding_horizon,
            "gamma": args.gamma,
            "seed": args.seed,
            "label": {
                "wall_crossed_weight": args.wall_crossed_weight,
                "door_progress_weight": args.door_progress_weight,
                "x_progress_weight": args.x_progress_weight,
            },
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, out_path)
    print(f"Saved rollout-ranker dataset to {out_path}")

    summary_path = Path(args.summary_json) if args.summary_json else out_path.with_suffix(".json")
    summary = {
        **output["meta"],
        "num_groups": len(groups),
        "num_examples": int(output["features"].shape[0] * output["features"].shape[1]),
        "feature_dim": int(output["features"].shape[-1]),
        "mean_selected_label": float(np.mean([r["selected_label"] for r in records])),
        "mean_best_label": float(np.mean([r["best_label"] for r in records])),
        "records": records,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved rollout-ranker summary to {summary_path}")


if __name__ == "__main__":
    main()
