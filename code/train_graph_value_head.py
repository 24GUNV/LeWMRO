import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2 as transforms


def resolve_policy_path(policy_name: str, cache_dir: Path) -> Path:
    policy_path = Path(policy_name)
    if policy_path.is_dir():
        candidates = sorted(policy_path.glob("*_object.ckpt"))
        if not candidates:
            raise FileNotFoundError(f"No *_object.ckpt found in {policy_path}")
        return candidates[-1]

    if policy_path.exists():
        return policy_path

    candidate = cache_dir / f"{policy_name}_object.ckpt"
    if candidate.exists():
        return candidate

    raise FileNotFoundError(f"Could not resolve policy checkpoint for {policy_name}")


def episode_filter_mask(
    episode_idx: np.ndarray,
    *,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
) -> np.ndarray:
    if episode_filter == "all" or episode_mod <= 0:
        return np.ones_like(episode_idx, dtype=bool)

    remainder_mask = (episode_idx.astype(np.int64) % int(episode_mod)) == int(
        episode_remainder
    )
    if episode_filter == "include":
        return remainder_mask
    if episode_filter == "exclude":
        return ~remainder_mask
    raise ValueError(f"Unknown episode_filter: {episode_filter}")


def pixel_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


@torch.inference_mode()
def encode_pixels(
    model,
    pixels: np.ndarray,
    *,
    batch_size: int,
    img_size: int,
    device: torch.device,
) -> torch.Tensor:
    transform = pixel_transform(img_size)
    outs = []
    for start in range(0, len(pixels), batch_size):
        chunk = pixels[start : start + batch_size]
        frames = [transform(frame) for frame in chunk]
        tensor = torch.stack(frames, dim=0).to(device)[:, None]
        emb = model.encode({"pixels": tensor})["emb"][:, 0]
        outs.append(emb.detach().cpu().float())
    return torch.cat(outs, dim=0)


def load_waypoint_rows(
    dataset_path: Path,
    *,
    state_key: str,
    waypoint_action_steps: int,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
    max_graph_nodes: int | None,
    seed: int,
) -> dict[str, Any]:
    with h5py.File(dataset_path, "r") as f:
        feature_state = np.asarray(f[state_key], dtype=np.float32)
        ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
        episode_idx = np.asarray(f[ep_key])
        step_idx = np.asarray(f["step_idx"])

        row_mask = episode_filter_mask(
            episode_idx,
            episode_mod=episode_mod,
            episode_remainder=episode_remainder,
            episode_filter=episode_filter,
        )
        fit_mask = row_mask & ~np.isnan(feature_state).any(axis=1)
        if not np.any(fit_mask):
            raise RuntimeError(
                f"No rows left after episode filter {episode_filter} "
                f"mod={episode_mod} remainder={episode_remainder}"
            )

        state_scaler = preprocessing.StandardScaler()
        state_scaler.fit(feature_state[fit_mask])
        norm_state = state_scaler.transform(feature_state).astype(np.float32)

        current_rows = []
        waypoint_rows = []
        included_episodes = np.unique(episode_idx[row_mask])
        for ep_id in included_episodes:
            row_idx = np.nonzero(episode_idx == ep_id)[0]
            order = np.argsort(step_idx[row_idx])
            row_idx = row_idx[order]
            steps = step_idx[row_idx]
            for start in range(0, len(row_idx) - int(waypoint_action_steps)):
                end = start + int(waypoint_action_steps) + 1
                expected = np.arange(
                    steps[start],
                    steps[start] + int(waypoint_action_steps) + 1,
                )
                if not np.array_equal(steps[start:end], expected):
                    continue
                current_row = row_idx[start]
                waypoint_row = row_idx[start + int(waypoint_action_steps)]
                if (
                    np.isnan(norm_state[current_row]).any()
                    or np.isnan(norm_state[waypoint_row]).any()
                ):
                    continue
                current_rows.append(current_row)
                waypoint_rows.append(waypoint_row)

        if not current_rows:
            raise RuntimeError(f"No valid waypoint rows found in {dataset_path}")

        current_rows = np.asarray(current_rows, dtype=np.int64)
        waypoint_rows = np.asarray(waypoint_rows, dtype=np.int64)
        original_nodes = int(len(current_rows))
        if max_graph_nodes is not None and len(current_rows) > int(max_graph_nodes):
            rng = np.random.default_rng(seed)
            keep = np.sort(
                rng.choice(len(current_rows), size=int(max_graph_nodes), replace=False)
            )
            current_rows = current_rows[keep]
            waypoint_rows = waypoint_rows[keep]

        order = np.argsort(waypoint_rows)
        waypoint_pixels_sorted = np.asarray(f["pixels"][waypoint_rows[order]])
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        waypoint_pixels = waypoint_pixels_sorted[inverse]

    return {
        "current_state": torch.from_numpy(norm_state[current_rows]).float(),
        "waypoint_state": torch.from_numpy(norm_state[waypoint_rows]).float(),
        "waypoint_pixels": waypoint_pixels,
        "current_rows": current_rows,
        "waypoint_rows": waypoint_rows,
        "num_nodes_before_subsample": original_nodes,
        "num_nodes": int(len(current_rows)),
        "num_episodes": int(len(included_episodes)),
        "state_stats": {
            "state_key": state_key,
            "feature_mean": state_scaler.mean_.astype(np.float32).tolist(),
            "feature_scale": state_scaler.scale_.astype(np.float32).tolist(),
            f"{state_key}_mean": state_scaler.mean_.astype(np.float32).tolist(),
            f"{state_key}_scale": state_scaler.scale_.astype(np.float32).tolist(),
        },
    }


def build_knn_graph(
    current_state: torch.Tensor,
    waypoint_state: torch.Tensor,
    *,
    neighbors: int,
    build_batch_size: int,
    edge_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k = min(max(1, int(neighbors)), current_state.shape[0])
    idx_chunks = []
    gap_chunks = []
    for start in range(0, waypoint_state.shape[0], int(build_batch_size)):
        end = min(start + int(build_batch_size), waypoint_state.shape[0])
        dists = torch.cdist(waypoint_state[start:end], current_state)
        gaps, indices = torch.topk(dists, k=k, dim=1, largest=False)
        idx_chunks.append(indices.cpu().long())
        gap_chunks.append(gaps.cpu().float())

    neighbor_idx = torch.cat(idx_chunks, dim=0)
    neighbor_gap = torch.cat(gap_chunks, dim=0)
    edge_cost = float(edge_weight) * torch.linalg.vector_norm(
        waypoint_state - current_state,
        dim=-1,
    ).float()
    return neighbor_idx, neighbor_gap, edge_cost


def graph_costs_to_go(
    goal_state: torch.Tensor,
    waypoint_state: torch.Tensor,
    neighbor_idx: torch.Tensor,
    neighbor_gap: torch.Tensor,
    edge_cost: torch.Tensor,
    *,
    hops: int,
    gap_weight: float,
) -> torch.Tensor:
    costs = torch.cdist(goal_state, waypoint_state)
    transition_gap = float(gap_weight) * neighbor_gap
    for _ in range(max(0, int(hops))):
        next_costs = costs[:, neighbor_idx]
        transition_costs = (
            next_costs
            + transition_gap.unsqueeze(0)
            + edge_cost[neighbor_idx].unsqueeze(0)
        )
        costs = torch.minimum(costs, transition_costs.min(dim=-1).values)
    return costs


def build_pair_dataset(
    *,
    waypoint_state: torch.Tensor,
    goal_nodes: np.ndarray,
    neighbor_idx: torch.Tensor,
    neighbor_gap: torch.Tensor,
    edge_cost: torch.Tensor,
    pairs_per_goal: int,
    goal_batch_size: int,
    graph_hops: int,
    graph_gap_weight: float,
    target_scale: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    state_indices = []
    goal_indices = []
    targets = []

    num_nodes = waypoint_state.shape[0]
    replace = int(pairs_per_goal) > num_nodes
    for start in range(0, len(goal_nodes), int(goal_batch_size)):
        goals = np.asarray(goal_nodes[start : start + int(goal_batch_size)], dtype=np.int64)
        goal_state = waypoint_state[torch.from_numpy(goals)]
        costs = graph_costs_to_go(
            goal_state,
            waypoint_state,
            neighbor_idx,
            neighbor_gap,
            edge_cost,
            hops=graph_hops,
            gap_weight=graph_gap_weight,
        )
        for row_idx, goal_idx in enumerate(goals):
            candidates = rng.choice(num_nodes, size=int(pairs_per_goal), replace=replace)
            # Always include the exact goal node so the value head learns the zero-cost anchor.
            if len(candidates) > 0:
                candidates[0] = int(goal_idx)
            state_indices.append(candidates.astype(np.int64))
            goal_indices.append(
                np.full(int(pairs_per_goal), int(goal_idx), dtype=np.int64)
            )
            targets.append(costs[row_idx, candidates].numpy().astype(np.float32))

    state_idx = np.concatenate(state_indices)
    goal_idx = np.concatenate(goal_indices)
    target = np.concatenate(targets) / float(target_scale)
    stats = {
        "num_pairs": int(len(target)),
        "num_goals": int(len(goal_nodes)),
        "pairs_per_goal": int(pairs_per_goal),
        "target_mean": float(target.mean()),
        "target_std": float(target.std()),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
    }
    return (
        torch.from_numpy(state_idx).long(),
        torch.from_numpy(goal_idx).long(),
        torch.from_numpy(target).float(),
        stats,
    )


def run_epoch(
    loader: DataLoader,
    model,
    latents: torch.Tensor,
    optimizer,
    device: torch.device,
    *,
    train: bool,
) -> float:
    model.value_head.train(train)
    total_loss = 0.0
    total_examples = 0

    for state_idx, goal_idx, target in loader:
        state_idx = state_idx.to(device)
        goal_idx = goal_idx.to(device)
        target = target.to(device)

        pred = model.predict_value(latents[state_idx], latents[goal_idx])
        loss = F.smooth_l1_loss(pred, target)

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
            optimizer.step()

        batch_size = int(target.shape[0])
        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-policy", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--state-key", default="proprio")
    parser.add_argument("--waypoint-action-steps", type=int, default=15)
    parser.add_argument("--max-graph-nodes", type=int, default=30000)
    parser.add_argument("--graph-neighbors", type=int, default=16)
    parser.add_argument("--graph-hops", type=int, default=4)
    parser.add_argument("--graph-gap-weight", type=float, default=1.0)
    parser.add_argument("--graph-edge-weight", type=float, default=0.0)
    parser.add_argument("--graph-build-batch-size", type=int, default=512)
    parser.add_argument("--goal-batch-size", type=int, default=32)
    parser.add_argument("--num-goals", type=int, default=512)
    parser.add_argument("--pairs-per-goal", type=int, default=512)
    parser.add_argument("--target-scale", type=float, default=1.0)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--value-hidden-dim", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--episode-mod", type=int, default=0)
    parser.add_argument("--episode-remainder", type=int, default=0)
    parser.add_argument(
        "--episode-filter",
        choices=["all", "include", "exclude"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_scale <= 0:
        raise ValueError("--target-scale must be positive")

    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = cache_dir / f"{args.dataset_name}.h5"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    graph_data = load_waypoint_rows(
        dataset_path,
        state_key=args.state_key,
        waypoint_action_steps=args.waypoint_action_steps,
        episode_mod=args.episode_mod,
        episode_remainder=args.episode_remainder,
        episode_filter=args.episode_filter,
        max_graph_nodes=args.max_graph_nodes,
        seed=args.seed,
    )
    current_state = graph_data["current_state"]
    waypoint_state = graph_data["waypoint_state"]
    print(
        "Graph-value library: "
        f"{graph_data['num_nodes']} nodes "
        f"(before_subsample={graph_data['num_nodes_before_subsample']}), "
        f"episodes={graph_data['num_episodes']}",
        flush=True,
    )

    neighbor_idx, neighbor_gap, edge_cost = build_knn_graph(
        current_state,
        waypoint_state,
        neighbors=args.graph_neighbors,
        build_batch_size=args.graph_build_batch_size,
        edge_weight=args.graph_edge_weight,
    )
    print(
        "Graph-value target graph: "
        f"neighbors={neighbor_idx.shape[1]}, hops={args.graph_hops}, "
        f"gap_weight={args.graph_gap_weight}, edge_weight={args.graph_edge_weight}",
        flush=True,
    )

    num_nodes = waypoint_state.shape[0]
    rng = np.random.default_rng(args.seed + 1)
    goal_count = min(int(args.num_goals), num_nodes)
    goals = rng.choice(num_nodes, size=goal_count, replace=False).astype(np.int64)
    rng.shuffle(goals)
    train_goal_count = max(1, int(round(goal_count * float(args.train_split))))
    train_goal_count = min(train_goal_count, goal_count - 1) if goal_count > 1 else 1
    train_goals = goals[:train_goal_count]
    val_goals = goals[train_goal_count:] if goal_count > 1 else goals[:1]

    train_pairs = build_pair_dataset(
        waypoint_state=waypoint_state,
        goal_nodes=train_goals,
        neighbor_idx=neighbor_idx,
        neighbor_gap=neighbor_gap,
        edge_cost=edge_cost,
        pairs_per_goal=args.pairs_per_goal,
        goal_batch_size=args.goal_batch_size,
        graph_hops=args.graph_hops,
        graph_gap_weight=args.graph_gap_weight,
        target_scale=args.target_scale,
        seed=args.seed + 2,
    )
    val_pairs = build_pair_dataset(
        waypoint_state=waypoint_state,
        goal_nodes=val_goals,
        neighbor_idx=neighbor_idx,
        neighbor_gap=neighbor_gap,
        edge_cost=edge_cost,
        pairs_per_goal=args.pairs_per_goal,
        goal_batch_size=args.goal_batch_size,
        graph_hops=args.graph_hops,
        graph_gap_weight=args.graph_gap_weight,
        target_scale=args.target_scale,
        seed=args.seed + 3,
    )

    train_dataset = TensorDataset(*train_pairs[:3])
    val_dataset = TensorDataset(*val_pairs[:3])
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
    )

    model_path = resolve_policy_path(args.policy, cache_dir)
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    latents = encode_pixels(
        model,
        graph_data["waypoint_pixels"],
        batch_size=args.encode_batch_size,
        img_size=args.img_size,
        device=device,
    ).to(device)

    model.init_value_head(embed_dim=latents.shape[-1], hidden_dim=args.value_hidden_dim)
    model.value_head = model.value_head.to(device)
    for param in model.value_head.parameters():
        param.requires_grad_(True)
    model.graph_value_training_info = {
        "target": "train_only_waypoint_graph_cost_to_goal",
        "dataset_name": args.dataset_name,
        "state_key": args.state_key,
        "waypoint_action_steps": int(args.waypoint_action_steps),
        "graph_neighbors": int(args.graph_neighbors),
        "graph_hops": int(args.graph_hops),
        "graph_gap_weight": float(args.graph_gap_weight),
        "graph_edge_weight": float(args.graph_edge_weight),
        "target_scale": float(args.target_scale),
        "episode_filter": args.episode_filter,
        "episode_mod": int(args.episode_mod),
        "episode_remainder": int(args.episode_remainder),
    }

    optimizer = torch.optim.AdamW(
        model.value_head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val = float("inf")
    history = []
    out_prefix = cache_dir / args.output_policy
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            train_loader,
            model,
            latents,
            optimizer,
            device,
            train=True,
        )
        val_loss = run_epoch(
            val_loader,
            model,
            latents,
            optimizer,
            device,
            train=False,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        print(
            f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.cpu(), f"{out_prefix}_object.ckpt")
            model = model.to(device)

    metrics = {
        "policy": args.policy,
        "dataset_name": args.dataset_name,
        "output_policy": args.output_policy,
        "num_nodes": graph_data["num_nodes"],
        "num_nodes_before_subsample": graph_data["num_nodes_before_subsample"],
        "num_episodes": graph_data["num_episodes"],
        "train_pairs": train_pairs[3],
        "val_pairs": val_pairs[3],
        "graph_neighbors": int(args.graph_neighbors),
        "graph_hops": int(args.graph_hops),
        "graph_gap_weight": float(args.graph_gap_weight),
        "graph_edge_weight": float(args.graph_edge_weight),
        "target_scale": float(args.target_scale),
        "episode_filter": args.episode_filter,
        "episode_mod": int(args.episode_mod),
        "episode_remainder": int(args.episode_remainder),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "best_val_loss": float(best_val),
        "history": history,
    }
    metrics_path = cache_dir / f"{args.output_policy}_graph_value_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved graph-value model to {out_prefix}_object.ckpt")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
