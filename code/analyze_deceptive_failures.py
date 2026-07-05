import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

import lewm_envs  # noqa: F401
import stable_worldmodel as swm
from analyze_score_alignment import (
    LoggingCEMSolver,
    OpenLoopPlanPolicy,
    inverse_transform_actions,
    prepare_info,
    spearman_corr,
)
from eval_continuous import build_goal_rows, get_dataset, img_transform, load_cost_model


@dataclass(frozen=True)
class ObjectiveSpec:
    label: str
    policy: str
    mode: str
    alpha: float


class FinalInfoCollector:
    """Collect per-step infos while preserving World.evaluate_from_dataset()."""

    def __init__(self, world):
        self.world = world
        self.step_infos = []
        self._original_step = world.step

        def step_with_infos():
            self._original_step()
            self.step_infos.append(copy_info_dict(self.world.infos))

        world.step = step_with_infos

    def restore(self):
        self.world.step = self._original_step

    def final_info(self):
        if self.step_infos:
            return self.step_infos[-1]
        return copy_info_dict(self.world.infos)

    def max_contacts(self) -> float:
        values = []
        for infos in self.step_infos:
            if "n_contacts" in infos:
                values.append(float(np.asarray(infos["n_contacts"]).reshape(-1)[0]))
        return float(max(values)) if values else 0.0


def copy_info_dict(infos):
    copied = {}
    for key, value in infos.items():
        if torch.is_tensor(value):
            copied[key] = value.detach().cpu().numpy().copy()
        elif isinstance(value, np.ndarray):
            copied[key] = value.copy()
        else:
            copied[key] = value
    return copied


def first_array(value):
    arr = np.asarray(value)
    return np.squeeze(arr)


def parse_objective(spec: str) -> ObjectiveSpec:
    parts = spec.split(",")
    if len(parts) != 4:
        raise ValueError(
            "--objective entries must be label,policy,mode,alpha; "
            f"got {spec!r}"
        )
    label, policy, mode, alpha = parts
    return ObjectiveSpec(label=label, policy=policy, mode=mode, alpha=float(alpha))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--objective", action="append", required=True)
    parser.add_argument("--num-eval", type=int, default=12)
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


def set_objective(model, spec: ObjectiveSpec, gamma: float, prefix_step: int):
    model.cost_mode = spec.mode
    model.cost_prefix_step = prefix_step
    model.cost_value_alpha = spec.alpha
    model.cost_discount = (
        gamma if spec.mode in {"running", "value_running", "value_running_blend"} else 0.0
    )
    model.cost_mix_alpha = spec.alpha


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
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.asarray([max_start_idx_dict[ep_id] for ep_id in episode_idx])
    valid_indices = np.nonzero(step_idx <= max_start_per_row)[0]

    rng = np.random.default_rng(seed)
    chosen = np.sort(
        valid_indices[rng.choice(len(valid_indices), size=num_eval, replace=False)]
    )
    rows = dataset.get_row_data(chosen)
    return chosen, rows[col_name], rows["step_idx"]


def make_solver_and_policy(args, cfg, spec, process, transform, plan_cfg, world):
    model = load_cost_model(spec.policy, cache_dir=cfg.get("cache_dir"))
    model = model.to("cuda").eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    set_objective(model, spec, args.gamma, args.receding_horizon)

    solver = LoggingCEMSolver(
        model=model,
        batch_size=1,
        num_samples=args.num_candidates,
        var_scale=float(cfg.solver.var_scale),
        n_steps=args.solver_steps,
        topk=args.topk,
        device=cfg.solver.device,
        seed=args.seed,
    )
    solver.configure(action_space=world.action_space, n_envs=1, config=plan_cfg)
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=plan_cfg,
        process=process,
        transform=transform,
    )
    return model, solver, policy


def evaluate_prefix_plan(world, dataset, cfg, plan, episode_idx, start_step):
    repeated_episode = [int(episode_idx)]
    repeated_start = [int(start_step)]
    collector = FinalInfoCollector(world)
    world.set_policy(OpenLoopPlanPolicy(plan[None, ...]))
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=repeated_start,
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=plan.shape[0],
        episodes_idx=repeated_episode,
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        save_video=False,
    )
    final_info = collector.final_info()
    max_contacts = collector.max_contacts()
    collector.restore()
    success = float(np.asarray(metrics["episode_successes"]).reshape(-1)[0]) * 100.0
    return final_info, success, max_contacts


def summarize_episode_metrics(config_name, row_data, goal_rows, final_info, success, max_contacts):
    if "tworoom" in config_name:
        return tworoom_metrics(row_data, goal_rows, final_info, success)
    if "pusht" in config_name:
        return pusht_gate_metrics(row_data, goal_rows, final_info, success, max_contacts)
    raise ValueError(f"No deceptive diagnostic metrics for config {config_name}")


def tworoom_metrics(row_data, goal_rows, final_info, success):
    start_state = first_array(row_data["state"]).astype(np.float64)
    final_state = first_array(final_info["state"]).astype(np.float64)
    goal_state = first_array(goal_rows.get("goal_state", row_data["goal_state"])).astype(
        np.float64
    )
    door_y = float(first_array(row_data["door_center_y"]))
    door = np.asarray([112.0, door_y], dtype=np.float64)

    start_target_dist = float(np.linalg.norm(start_state - goal_state))
    final_target_dist = float(np.linalg.norm(final_state - goal_state))
    start_door_dist = float(np.linalg.norm(start_state - door))
    final_door_dist = float(np.linalg.norm(final_state - door))

    return {
        "success": success,
        "final_target_dist": final_target_dist,
        "target_dist_improvement": start_target_dist - final_target_dist,
        "final_door_dist": final_door_dist,
        "door_dist_improvement": start_door_dist - final_door_dist,
        "y_to_door_improvement": abs(start_state[1] - door_y) - abs(final_state[1] - door_y),
        "x_progress_to_wall": final_state[0] - start_state[0],
        "wall_crossed": float(final_state[0] > 112.0),
    }


def pusht_gate_metrics(row_data, goal_rows, final_info, success, max_contacts):
    start_state = first_array(row_data["state"]).astype(np.float64)
    goal_state = first_array(goal_rows.get("goal_state", row_data["goal_state"])).astype(
        np.float64
    )
    final_block = first_array(final_info["block_pose"]).astype(np.float64)
    goal_pose = first_array(final_info.get("goal_pose", goal_state[2:5])).astype(np.float64)
    gate_x = float(first_array(final_info.get("gate_x", row_data["gate_x"])))
    gate_center = float(first_array(final_info.get("gate_center", row_data["gate_center"])))
    gate_half = float(first_array(final_info.get("gate_half_height", row_data["gate_half_height"])))

    start_block = start_state[2:4]
    goal_block = goal_pose[:2]
    gate_point = np.asarray([gate_x, gate_center], dtype=np.float64)
    start_gate_dist = float(np.linalg.norm(start_block - gate_point))
    final_gate_dist = float(np.linalg.norm(final_block[:2] - gate_point))
    start_goal_dist = float(np.linalg.norm(start_block - goal_block))
    final_goal_dist = float(np.linalg.norm(final_block[:2] - goal_block))
    gate_y_error = float(abs(final_block[1] - gate_center))

    return {
        "success": success,
        "final_block_goal_dist": final_goal_dist,
        "block_goal_dist_improvement": start_goal_dist - final_goal_dist,
        "final_gate_dist": final_gate_dist,
        "gate_dist_improvement": start_gate_dist - final_gate_dist,
        "block_x_progress": float(final_block[0] - start_block[0]),
        "gate_y_error": gate_y_error,
        "in_gate_band": float(gate_y_error <= gate_half),
        "block_crossed_barrier": float(final_block[0] > gate_x),
        "block_crossed_gate": float(final_block[0] > gate_x and gate_y_error <= gate_half),
        "max_contacts": max_contacts,
    }


def summarize_records(records, candidate_metric_keys):
    out = {"per_episode": records}
    selected = {key: [] for key in candidate_metric_keys}
    oracle_best = {key: [] for key in candidate_metric_keys}
    all_mean = {key: [] for key in candidate_metric_keys}
    score_corr = {key: [] for key in candidate_metric_keys}

    for record in records:
        candidates = record["candidate_metrics"]
        scores = np.asarray(record["scores"], dtype=np.float64)
        selected_idx = int(record["selected_idx"])
        for key in candidate_metric_keys:
            values = np.asarray([c[key] for c in candidates], dtype=np.float64)
            selected[key].append(float(values[selected_idx]))
            all_mean[key].append(float(np.mean(values)))
            if key.startswith("final_") or key in {"gate_y_error"}:
                oracle_best[key].append(float(np.min(values)))
            else:
                oracle_best[key].append(float(np.max(values)))
            score_corr[key].append(spearman_corr(scores, values))

    for key in candidate_metric_keys:
        out[f"selected_{key}_mean"] = float(np.nanmean(selected[key]))
        out[f"all_{key}_mean"] = float(np.nanmean(all_mean[key]))
        out[f"oracle_best_{key}_mean"] = float(np.nanmean(oracle_best[key]))
        out[f"score_{key}_spearman_mean"] = float(np.nanmean(score_corr[key]))
    return out


def metric_keys(config_name):
    if "tworoom" in config_name:
        return [
            "success",
            "final_target_dist",
            "target_dist_improvement",
            "final_door_dist",
            "door_dist_improvement",
            "y_to_door_improvement",
            "x_progress_to_wall",
            "wall_crossed",
        ]
    if "pusht" in config_name:
        return [
            "success",
            "final_block_goal_dist",
            "block_goal_dist_improvement",
            "final_gate_dist",
            "gate_dist_improvement",
            "block_x_progress",
            "gate_y_error",
            "in_gate_band",
            "block_crossed_barrier",
            "block_crossed_gate",
            "max_contacts",
        ]
    raise ValueError(f"No metric keys for config {config_name}")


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

    for row_idx, episode_idx, start_step in zip(chosen_rows, episodes, start_steps):
        row_data = dataset.get_row_data(np.asarray([row_idx]))
        goal_rows = build_goal_rows(
            dataset,
            [int(episode_idx)],
            [int(start_step)],
            cfg.eval.goal_offset_steps,
        )

        for label, obj in objectives.items():
            spec = obj["spec"]
            model, solver, policy = obj["model_solver_policy"]
            set_objective(model, spec, args.gamma, args.receding_horizon)
            info = prepare_info(policy, row_data, goal_rows)
            solver.solve(info)

            candidates = solver.last_candidates.numpy()
            scores = solver.last_costs.numpy()
            prefix_plans = candidates[:, : args.receding_horizon]
            prefix_plans = prefix_plans.reshape(
                args.num_candidates,
                args.receding_horizon * cfg.plan_config.action_block,
                action_dim,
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
                candidate_metrics.append(
                    summarize_episode_metrics(
                        args.config_name,
                        row_data,
                        goal_rows,
                        final_info,
                        success,
                        max_contacts,
                    )
                )

            selected_idx = int(np.argmin(scores))
            obj["records"].append(
                {
                    "episode_idx": int(episode_idx),
                    "start_step": int(start_step),
                    "selected_idx": selected_idx,
                    "scores": scores.tolist(),
                    "candidate_metrics": candidate_metrics,
                }
            )
            print(
                f"{label} episode={int(episode_idx)} start={int(start_step)} "
                f"selected={selected_idx}",
                flush=True,
            )

    keys = metric_keys(args.config_name)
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
    print(f"Saved deceptive failure analysis to {out_path}")


if __name__ == "__main__":
    main()
