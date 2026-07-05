import argparse
import json
import math
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

import stable_worldmodel as swm
import lewm_envs  # noqa: F401
from eval_continuous import (
    MetricsCollector,
    build_goal_rows,
    get_dataset,
    img_transform,
    load_cost_model,
)


class LoggingCEMSolver(swm.solver.CEMSolver):
    """CEM solver that exposes the final candidate pool and scores."""

    @torch.inference_mode()
    def __call__(self, *args, **kwargs):
        return self.solve(*args, **kwargs)

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:  # type: ignore[override]
        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)

        current_bs = info_dict["pixels"].shape[0]
        assert current_bs == 1, "LoggingCEMSolver only supports n_envs=1 for alignment analysis"

        expanded_infos = {}
        for k, v in info_dict.items():
            if torch.is_tensor(v):
                expanded_infos[k] = v.unsqueeze(1).expand(
                    current_bs, self.num_samples, *v.shape[1:]
                )
            elif isinstance(v, np.ndarray):
                expanded_infos[k] = np.repeat(v[:, None, ...], self.num_samples, axis=1)
            else:
                expanded_infos[k] = v

        batch_mean = mean
        batch_var = var
        final_cost = None

        for _ in range(self.n_steps):
            candidates = torch.randn(
                current_bs,
                self.num_samples,
                self.horizon,
                self.action_dim,
                generator=self.torch_gen,
                device=self.device,
            )
            candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
            candidates[:, 0] = batch_mean

            costs = self.model.get_cost(expanded_infos.copy(), candidates)
            topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
            batch_indices = torch.arange(current_bs, device=self.device).unsqueeze(1)
            topk_candidates = candidates[batch_indices, topk_inds]
            batch_mean = topk_candidates.mean(dim=1)
            batch_var = topk_candidates.std(dim=1)
            final_cost = topk_vals.mean(dim=1).cpu().tolist()

            self.last_candidates = candidates[0].detach().cpu()
            self.last_costs = costs[0].detach().cpu()

        return {
            "actions": batch_mean.detach().cpu(),
            "costs": final_cost,
            "mean": [batch_mean.detach().cpu()],
            "var": [batch_var.detach().cpu()],
        }


class OpenLoopPlanPolicy(swm.policy.BasePolicy):
    """Execute a fixed per-env action plan without replanning."""

    def __init__(self, plans: np.ndarray):
        super().__init__()
        self.plans = np.asarray(plans, dtype=np.float32)
        self.t = 0
        self.type = "open_loop"

    def set_env(self, env):
        self.env = env
        self.t = 0

    def get_action(self, obs, **kwargs):
        idx = min(self.t, self.plans.shape[1] - 1)
        action = self.plans[:, idx]
        self.t += 1
        return action


def average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = rank
        i = j + 1
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = average_rank(np.asarray(x, dtype=np.float64))
    ry = average_rank(np.asarray(y, dtype=np.float64))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--num-eval", type=int, default=24)
    parser.add_argument("--num-candidates", type=int, default=96)
    parser.add_argument("--solver-steps", type=int, default=20)
    parser.add_argument("--topk", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--receding-horizon", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--mix-alpha", type=float, default=0.5)
    parser.add_argument(
        "--objectives",
        nargs="+",
        default=["terminal", "running"],
        help="Objective modes to compare. Supported: terminal, running, prefix_terminal, mix",
    )
    parser.add_argument("--seed", type=int, default=42)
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


def set_objective(model, mode: str, gamma: float, prefix_step: int, mix_alpha: float):
    model.cost_prefix_step = prefix_step
    model.cost_mix_alpha = mix_alpha
    if mode == "terminal":
        model.cost_mode = "terminal"
        model.cost_discount = 0.0
    elif mode == "running":
        model.cost_mode = "running"
        model.cost_discount = gamma
    elif mode == "prefix_terminal":
        model.cost_mode = "prefix_terminal"
        model.cost_discount = 0.0
    elif mode == "mix":
        model.cost_mode = "mix"
        model.cost_discount = gamma
    else:
        raise ValueError(f"Unknown objective mode: {mode}")


def prepare_info(policy, row_data, goal_rows):
    pixels = row_data["pixels"]
    goal = goal_rows["goal"]
    action = row_data.get("action")

    if torch.is_tensor(pixels):
        pixels = pixels.detach().cpu().numpy()
    if torch.is_tensor(goal):
        goal = goal.detach().cpu().numpy()
    if torch.is_tensor(action):
        action = action.detach().cpu().numpy()

    # Match the channel-last image layout expected by BasePolicy._prepare_info(),
    # which will move image tensors to channel-first before normalization.
    if pixels.ndim >= 4 and pixels.shape[-3] in (1, 3, 4) and pixels.shape[-1] not in (1, 3, 4):
        pixels = np.moveaxis(pixels, -3, -1)
    if goal.ndim >= 4 and goal.shape[-3] in (1, 3, 4) and goal.shape[-1] not in (1, 3, 4):
        goal = np.moveaxis(goal, -3, -1)

    info = {
        "pixels": pixels[:, None, ...],
        "goal": goal[:, None, ...],
    }
    if action is not None:
        info["action"] = action[:, None, ...]
    return policy._prepare_info(info)


def inverse_transform_actions(process, plans):
    if "action" not in process:
        return plans
    action_shape = plans.shape
    flat = plans.reshape(-1, action_shape[-1])
    flat = process["action"].inverse_transform(flat)
    return flat.reshape(action_shape)


def evaluate_candidate_prefixes(
    world,
    dataset,
    cfg,
    env_action_plans,
    episode_idx,
    start_step,
):
    repeated_episode = [int(episode_idx)]
    repeated_start = [int(start_step)]
    goal_rows = build_goal_rows(
        dataset,
        repeated_episode,
        repeated_start,
        cfg.eval.goal_offset_steps,
    )

    final_dist = []
    successes = []
    for plan in env_action_plans:
        collector = MetricsCollector(world, goal_rows=goal_rows)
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
        continuous = collector.get_metrics(metrics["episode_successes"])
        collector.restore()
        final_dist.append(float(continuous["per_episode_final_dist"][0]))
        successes.append(float(continuous["per_episode_success"][0]) * 100.0)

    return {
        "per_episode_final_dist": np.asarray(final_dist, dtype=np.float64),
        "per_episode_success": np.asarray(successes, dtype=np.float64),
    }


def summarize_objective(records):
    correlations = np.array([r["score_final_distance_spearman"] for r in records], dtype=np.float64)
    top_success = np.array([r["top_decile_success_rate"] for r in records], dtype=np.float64)
    selected_success = np.array([r["selected_success"] for r in records], dtype=np.float64)
    selected_final_distance = np.array(
        [r["selected_final_distance"] for r in records], dtype=np.float64
    )
    return {
        "mean_spearman": float(np.nanmean(correlations)),
        "std_spearman": float(np.nanstd(correlations)),
        "mean_top_decile_success_rate": float(np.mean(top_success)),
        "mean_selected_success": float(np.mean(selected_success)),
        "mean_selected_final_distance": float(np.mean(selected_final_distance)),
        "per_episode": records,
    }


def normalize_objective_name(mode: str) -> str:
    aliases = {
        "terminal": "terminal",
        "running": "running",
        "prefix": "prefix_terminal",
        "prefix_terminal": "prefix_terminal",
        "mix": "mix",
    }
    if mode not in aliases:
        raise ValueError(f"Unknown objective mode: {mode}")
    return aliases[mode]


def main():
    args = parse_args()
    cfg = make_cfg(args)

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    transform = {"pixels": img_transform(cfg), "goal": img_transform(cfg)}

    # Reuse the exact preprocessing setup from eval_continuous.
    from sklearn import preprocessing  # local import to keep this script self-contained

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

    model = load_cost_model(cfg.policy, cache_dir=cfg.get("cache_dir"))
    model = model.to("cuda").eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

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
    plan_cfg = swm.PlanConfig(
        horizon=args.horizon,
        receding_horizon=args.receding_horizon,
        history_len=cfg.plan_config.get("history_len", 1),
        action_block=cfg.plan_config.action_block,
        warm_start=cfg.plan_config.get("warm_start", True),
    )

    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=plan_cfg,
        process=process,
        transform=transform,
    )

    prefix_budget = args.receding_horizon * cfg.plan_config.action_block
    world_cfg = OmegaConf.to_container(cfg.world, resolve=True)
    world_cfg["num_envs"] = 1
    world_cfg["max_episode_steps"] = max(prefix_budget + 5, prefix_budget * 2)
    world = swm.World(**world_cfg, image_shape=(224, 224))

    solver.configure(
        action_space=world.action_space,
        n_envs=1,
        config=plan_cfg,
    )

    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)
    step_idx = dataset.get_col_data("step_idx")
    episode_len = []
    for ep_id in ep_indices:
        episode_len.append(np.max(step_idx[dataset.get_col_data(col_name) == ep_id]) + 1)
    episode_len = np.asarray(episode_len)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array([max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)])
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]

    rng = np.random.default_rng(args.seed)
    chosen_rows = np.sort(
        valid_indices[rng.choice(len(valid_indices), size=args.num_eval, replace=False)]
    )
    start_rows = dataset.get_row_data(chosen_rows)
    episodes = start_rows[col_name]
    start_steps = start_rows["step_idx"]

    objective_names = [normalize_objective_name(mode) for mode in args.objectives]
    objectives = {objective: [] for objective in objective_names}

    action_dim = int(np.prod(world.action_space.shape[1:]))
    top_decile = max(1, math.ceil(args.num_candidates * 0.1))

    for row_idx, episode_idx, start_step in zip(chosen_rows, episodes, start_steps):
        row_data = dataset.get_row_data(np.asarray([row_idx]))
        goal_rows = build_goal_rows(dataset, [int(episode_idx)], [int(start_step)], cfg.eval.goal_offset_steps)
        info = prepare_info(policy, row_data, goal_rows)

        for objective in objectives:
            set_objective(
                model,
                objective,
                args.gamma,
                args.receding_horizon,
                args.mix_alpha,
            )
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

            continuous = evaluate_candidate_prefixes(
                world=world,
                dataset=dataset,
                cfg=cfg,
                env_action_plans=env_action_plans,
                episode_idx=int(episode_idx),
                start_step=int(start_step),
            )

            final_dist = np.asarray(continuous["per_episode_final_dist"], dtype=np.float64)
            successes = np.asarray(continuous["per_episode_success"], dtype=np.float64)
            order = np.argsort(scores)
            selected = int(order[0])
            top_idx = order[:top_decile]

            objectives[objective].append(
                {
                    "episode_idx": int(episode_idx),
                    "start_step": int(start_step),
                    "score_final_distance_spearman": spearman_corr(scores, final_dist),
                    "top_decile_success_rate": float(np.mean(successes[top_idx])),
                    "top_decile_final_distance": float(np.mean(final_dist[top_idx])),
                    "all_candidates_final_distance": float(np.mean(final_dist)),
                    "selected_success": float(successes[selected]),
                    "selected_final_distance": float(final_dist[selected]),
                }
            )

    summary = {
        "config_name": args.config_name,
        "policy": args.policy,
        "horizon": args.horizon,
        "receding_horizon": args.receding_horizon,
        "num_eval": args.num_eval,
        "num_candidates": args.num_candidates,
        "solver_steps": args.solver_steps,
        "topk": args.topk,
        "gamma": args.gamma,
        "mix_alpha": args.mix_alpha,
        "objectives": objective_names,
    }
    for objective, records in objectives.items():
        summary[objective] = summarize_objective(records)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Saved score-alignment analysis to {out_path}")


if __name__ == "__main__":
    main()
