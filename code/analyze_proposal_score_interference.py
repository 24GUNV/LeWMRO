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
    build_eval_rows,
    build_process,
    evaluate_prefix_plan,
    metric_keys,
    parse_objective,
    summarize_episode_metrics,
)
from analyze_score_alignment import inverse_transform_actions, prepare_info, spearman_corr
from eval_continuous import build_goal_rows, get_dataset, img_transform, load_cost_model
from learned_prefix_proposal import load_prefix_proposal


@dataclass(frozen=True)
class ScoredObjective:
    label: str
    policy: str
    mode: str
    alpha: float


def door_geodesic(
    p: np.ndarray,
    q: np.ndarray,
    door_y: float,
    wall_x: float = 112.0,
    door_half_extent: float = 10.0,
) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    same_side = (p[0] < wall_x) == (q[0] < wall_x)
    direct = float(np.linalg.norm(p - q))
    if same_side:
        return direct

    ys = np.linspace(door_y - door_half_extent, door_y + door_half_extent, 81)
    door_points = np.stack([np.full_like(ys, wall_x), ys], axis=-1)
    via = np.linalg.norm(door_points - p[None, :], axis=-1) + np.linalg.norm(
        door_points - q[None, :],
        axis=-1,
    )
    return float(via.min())


def make_cfg(config_name: str, policy: str, seed: int, horizon: int, receding_horizon: int, num_eval: int):
    config_dir = Path(__file__).resolve().parent / "config" / "eval"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(
            config_name=config_name,
            overrides=[
                f"policy={policy}",
                f"seed={seed}",
                f"plan_config.horizon={horizon}",
                f"plan_config.receding_horizon={receding_horizon}",
                f"eval.num_eval={num_eval}",
            ],
        )
    return cfg


def set_objective(model, spec: ScoredObjective, gamma: float, prefix_step: int):
    model.cost_mode = spec.mode
    model.cost_prefix_step = prefix_step
    model.cost_value_alpha = spec.alpha
    model.cost_mix_alpha = spec.alpha
    model.cost_discount = gamma if spec.mode in {"running", "metric_running"} else 0.0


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
    candidates = torch.as_tensor(
        candidates,
        dtype=torch.float32,
        device=next(model.parameters()).device,
    )
    costs = model.get_cost(expanded_info(info, candidates.shape[0]), candidates.unsqueeze(0))
    return costs[0].detach().cpu().numpy()


def make_policy_for_info(model, cfg, process, transform, plan_cfg):
    # The solver is never called; WorldModelPolicy is used only for its
    # preprocessing path so candidate scoring matches eval_continuous.py.
    solver = swm.solver.CEMSolver(
        model=model,
        batch_size=1,
        num_samples=1,
        n_steps=1,
        topk=1,
        device=cfg.solver.device,
        seed=int(cfg.seed),
    )
    return swm.policy.WorldModelPolicy(
        solver=solver,
        config=plan_cfg,
        process=process,
        transform=transform,
    )


def add_processed_proprio(info, row_data, goal_rows, process):
    if "proprio" in row_data:
        proprio = np.asarray(row_data["proprio"], dtype=np.float32)
        if "proprio" in process:
            proprio = process["proprio"].transform(proprio)
        info["proprio"] = torch.as_tensor(proprio, dtype=torch.float32)

    if "goal_proprio" in goal_rows:
        goal_proprio = np.asarray(goal_rows["goal_proprio"], dtype=np.float32)
    elif "proprio" in goal_rows:
        goal_proprio = np.asarray(goal_rows["proprio"], dtype=np.float32)
    else:
        goal_proprio = None

    if goal_proprio is not None:
        if "goal_proprio" in process:
            goal_proprio = process["goal_proprio"].transform(goal_proprio)
        elif "proprio" in process:
            goal_proprio = process["proprio"].transform(goal_proprio)
        info["goal_proprio"] = torch.as_tensor(goal_proprio, dtype=torch.float32)

    return info


def flatten_proprio(info, proposal_payload):
    if "proprio" not in info:
        raise KeyError("Prepared info is missing proprio; learned proposal needs proprio")
    value = info["proprio"]
    if torch.is_tensor(value):
        tensor = value.detach().float().cpu()
    else:
        tensor = torch.as_tensor(np.asarray(value), dtype=torch.float32)
    if tensor.ndim >= 3:
        history_steps = int(proposal_payload["config"].get("history_steps", 1))
        tensor = tensor[:, -history_steps:]
    return tensor.reshape(tensor.shape[0], -1)


@torch.inference_mode()
def build_proposal_candidates(
    proposal_model,
    proposal_payload,
    info,
    *,
    num_candidates: int,
    horizon: int,
    receding_horizon: int,
    action_dim: int,
    proposal_noise: float,
    tail_mode: str,
    generator: torch.Generator,
    device: torch.device,
) -> np.ndarray:
    features = flatten_proprio(info, proposal_payload).to(device)
    mean_prefix = proposal_model(features)[0, :receding_horizon]
    if mean_prefix.shape[-1] != action_dim:
        raise ValueError(
            f"Proposal action dim {mean_prefix.shape[-1]} does not match planner action dim {action_dim}"
        )

    noise = torch.randn(
        num_candidates,
        receding_horizon,
        action_dim,
        generator=generator,
        device=device,
    )
    prefixes = mean_prefix[None] + float(proposal_noise) * noise
    prefixes[0] = mean_prefix

    candidates = torch.zeros(num_candidates, horizon, action_dim, device=device)
    candidates[:, :receding_horizon] = prefixes
    if tail_mode == "zero":
        pass
    elif tail_mode == "repeat_last":
        candidates[:, receding_horizon:] = prefixes[:, -1:, :]
    elif tail_mode == "random":
        candidates[:, receding_horizon:] = torch.randn(
            num_candidates,
            horizon - receding_horizon,
            action_dim,
            generator=generator,
            device=device,
        )
    else:
        raise ValueError(f"Unknown tail_mode: {tail_mode}")

    return candidates.detach().cpu().numpy()


def add_tworoom_geodesic_metrics(row_data, goal_rows, final_info, metrics):
    start_state = np.squeeze(np.asarray(row_data["state"], dtype=np.float64))
    final_state = np.squeeze(np.asarray(final_info["state"], dtype=np.float64))
    goal_state = np.squeeze(
        np.asarray(goal_rows.get("goal_state", row_data["goal_state"]), dtype=np.float64)
    )
    door_y = float(np.squeeze(np.asarray(row_data["door_center_y"])))
    start_geo = door_geodesic(start_state, goal_state, door_y)
    final_geo = door_geodesic(final_state, goal_state, door_y)
    metrics["final_geodesic_dist"] = final_geo
    metrics["geodesic_dist_improvement"] = start_geo - final_geo
    return metrics


def primary_metric(config_name: str) -> tuple[str, str]:
    if "tworoom" in config_name:
        return "final_geodesic_dist", "min"
    if "pusht" in config_name:
        return "final_block_goal_dist", "min"
    raise ValueError(f"No primary metric for {config_name}")


def best_index(values: np.ndarray, direction: str) -> int:
    if direction == "min":
        return int(np.nanargmin(values))
    if direction == "max":
        return int(np.nanargmax(values))
    raise ValueError(direction)


def summarize_objective(records, metric_names, primary_name, primary_direction):
    out = {"per_episode": records}
    for key in metric_names:
        values = {
            "selected": [],
            "oracle": [],
            "all": [],
            "score_spearman": [],
        }
        for record in records:
            candidate_values = np.asarray(record["candidate_metric_values"][key], dtype=np.float64)
            selected_idx = int(record["selected_idx"])
            if key.startswith("final_") or key in {"gate_y_error"}:
                oracle_idx = int(np.nanargmin(candidate_values))
            else:
                oracle_idx = int(np.nanargmax(candidate_values))
            values["selected"].append(float(candidate_values[selected_idx]))
            values["oracle"].append(float(candidate_values[oracle_idx]))
            values["all"].append(float(np.nanmean(candidate_values)))
            values["score_spearman"].append(
                spearman_corr(np.asarray(record["scores"], dtype=np.float64), candidate_values)
            )

        out[f"selected_{key}_mean"] = float(np.nanmean(values["selected"]))
        out[f"oracle_{key}_mean"] = float(np.nanmean(values["oracle"]))
        out[f"all_{key}_mean"] = float(np.nanmean(values["all"]))
        out[f"score_{key}_spearman_mean"] = float(np.nanmean(values["score_spearman"]))

    selected_primary = []
    oracle_primary = []
    selected_rank_pct = []
    selected_matches_oracle = []
    for record in records:
        primary_values = np.asarray(
            record["candidate_metric_values"][primary_name],
            dtype=np.float64,
        )
        selected_idx = int(record["selected_idx"])
        oracle_idx = best_index(primary_values, primary_direction)
        selected_primary.append(float(primary_values[selected_idx]))
        oracle_primary.append(float(primary_values[oracle_idx]))
        if primary_direction == "min":
            rank = int(np.sum(primary_values < primary_values[selected_idx]) + 1)
        else:
            rank = int(np.sum(primary_values > primary_values[selected_idx]) + 1)
        selected_rank_pct.append(float(rank / len(primary_values)))
        selected_matches_oracle.append(float(selected_idx == oracle_idx))

    out[f"selected_{primary_name}_regret_mean"] = float(
        np.nanmean(np.asarray(selected_primary) - np.asarray(oracle_primary))
    )
    out[f"selected_{primary_name}_rank_percentile_mean"] = float(
        np.nanmean(selected_rank_pct)
    )
    out["selected_matches_primary_oracle_rate"] = float(np.mean(selected_matches_oracle))
    return out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--proposal-checkpoint", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--objective", action="append", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--num-eval", type=int, default=24)
    parser.add_argument("--num-candidates", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--receding-horizon", type=int, default=3)
    parser.add_argument("--proposal-noise", type=float, default=0.10)
    parser.add_argument("--tail-mode", choices=("zero", "repeat_last", "random"), default="zero")
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    specs = []
    for raw_spec in args.objective:
        parsed = parse_objective(raw_spec)
        specs.append(
            ScoredObjective(
                label=parsed.label,
                policy=parsed.policy,
                mode=parsed.mode,
                alpha=parsed.alpha,
            )
        )
    cfg = make_cfg(
        args.config_name,
        specs[0].policy,
        args.seed,
        args.horizon,
        args.receding_horizon,
        args.num_eval,
    )
    if args.cache_dir is not None:
        cfg.cache_dir = args.cache_dir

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
    action_dim = int(np.prod(world.action_space.shape[1:])) * cfg.plan_config.action_block
    raw_action_dim = int(np.prod(world.action_space.shape[1:]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proposal_model, proposal_payload = load_prefix_proposal(
        args.proposal_checkpoint,
        cache_dir=cfg.get("cache_dir"),
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)

    objectives = {}
    for spec in specs:
        model = load_cost_model(spec.policy, cache_dir=cfg.get("cache_dir"))
        model = model.to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        set_objective(model, spec, args.gamma, args.receding_horizon)
        policy = make_policy_for_info(model, cfg, process, transform, plan_cfg)
        objectives[spec.label] = {
            "spec": spec,
            "model": model,
            "policy": policy,
            "records": [],
        }

    chosen_rows, episodes, start_steps = build_eval_rows(
        cfg,
        dataset,
        args.num_eval,
        args.seed,
    )
    base_policy = next(iter(objectives.values()))["policy"]
    primary_name, primary_direction = primary_metric(args.config_name)
    metrics_for_summary = metric_keys(args.config_name)
    if "tworoom" in args.config_name:
        metrics_for_summary = metrics_for_summary + [
            "final_geodesic_dist",
            "geodesic_dist_improvement",
        ]

    candidate_records = []
    for row_idx, episode_idx, start_step in zip(chosen_rows, episodes, start_steps):
        row_data = dataset.get_row_data(np.asarray([row_idx]))
        goal_rows = build_goal_rows(
            dataset,
            [int(episode_idx)],
            [int(start_step)],
            cfg.eval.goal_offset_steps,
        )
        base_info = prepare_info(base_policy, row_data, goal_rows)
        base_info = add_processed_proprio(base_info, row_data, goal_rows, process)
        candidates = build_proposal_candidates(
            proposal_model,
            proposal_payload,
            base_info,
            num_candidates=args.num_candidates,
            horizon=args.horizon,
            receding_horizon=args.receding_horizon,
            action_dim=action_dim,
            proposal_noise=args.proposal_noise,
            tail_mode=args.tail_mode,
            generator=generator,
            device=device,
        )

        prefix_plans = candidates[:, : args.receding_horizon].reshape(
            args.num_candidates,
            args.receding_horizon * cfg.plan_config.action_block,
            raw_action_dim,
        )
        env_action_plans = inverse_transform_actions(process, prefix_plans)

        candidate_metrics = []
        for plan in env_action_plans:
            final_info, success, max_contacts = evaluate_prefix_plan(
                world=world,
                dataset=dataset,
                cfg=cfg,
                plan=plan,
                episode_idx=int(episode_idx),
                start_step=int(start_step),
            )
            metrics = summarize_episode_metrics(
                args.config_name,
                row_data,
                goal_rows,
                final_info,
                success,
                max_contacts,
            )
            if "tworoom" in args.config_name:
                metrics = add_tworoom_geodesic_metrics(
                    row_data,
                    goal_rows,
                    final_info,
                    metrics,
                )
            candidate_metrics.append(metrics)

        candidate_metric_values = {
            key: [float(m[key]) for m in candidate_metrics]
            for key in metrics_for_summary
        }
        oracle_idx = best_index(
            np.asarray(candidate_metric_values[primary_name], dtype=np.float64),
            primary_direction,
        )
        candidate_record = {
            "episode_idx": int(episode_idx),
            "start_step": int(start_step),
            "oracle_idx": oracle_idx,
            "candidate_metric_values": candidate_metric_values,
        }
        candidate_records.append(candidate_record)

        for label, obj in objectives.items():
            spec = obj["spec"]
            set_objective(obj["model"], spec, args.gamma, args.receding_horizon)
            info = prepare_info(obj["policy"], row_data, goal_rows)
            info = add_processed_proprio(info, row_data, goal_rows, process)
            scores = score_candidates(obj["model"], info, candidates)
            selected_idx = int(np.argmin(scores))
            obj["records"].append(
                {
                    "episode_idx": int(episode_idx),
                    "start_step": int(start_step),
                    "selected_idx": selected_idx,
                    "oracle_idx": oracle_idx,
                    "scores": scores.tolist(),
                    "candidate_metric_values": candidate_metric_values,
                }
            )
            print(
                f"{label} episode={int(episode_idx)} start={int(start_step)} "
                f"selected={selected_idx} oracle={oracle_idx}",
                flush=True,
            )

    summary = {
        "config_name": args.config_name,
        "dataset_name": cfg.eval.dataset_name,
        "proposal_checkpoint": args.proposal_checkpoint,
        "horizon": args.horizon,
        "receding_horizon": args.receding_horizon,
        "num_eval": args.num_eval,
        "num_candidates": args.num_candidates,
        "proposal_noise": args.proposal_noise,
        "tail_mode": args.tail_mode,
        "gamma": args.gamma,
        "primary_metric": primary_name,
        "primary_direction": primary_direction,
        "candidate_records": candidate_records,
        "objectives": {
            label: {
                "policy": obj["spec"].policy,
                "mode": obj["spec"].mode,
                "alpha": obj["spec"].alpha,
                **summarize_objective(
                    obj["records"],
                    metrics_for_summary,
                    primary_name,
                    primary_direction,
                ),
            }
            for label, obj in objectives.items()
        },
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved proposal-score interference analysis to {out_path}")


if __name__ == "__main__":
    main()
