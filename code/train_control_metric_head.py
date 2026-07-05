import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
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


def door_geodesic(
    p: np.ndarray,
    q: np.ndarray,
    door_y: float,
    wall_x: float = 112.0,
    door_half_extent: float = 10.0,
    num_door_samples: int = 81,
) -> np.ndarray:
    same_side = (p[:, 0] < wall_x) == (q[:, 0] < wall_x)
    direct = np.linalg.norm(p - q, axis=1)
    out = direct.copy()
    if np.any(~same_side):
        ys = np.linspace(
            door_y - door_half_extent,
            door_y + door_half_extent,
            num_door_samples,
            dtype=np.float64,
        )
        door_points = np.stack(
            [np.full_like(ys, wall_x, dtype=np.float64), ys],
            axis=-1,
        )
        pc = p[~same_side]
        qc = q[~same_side]
        via = (
            np.linalg.norm(pc[:, None, :] - door_points[None, :, :], axis=-1)
            + np.linalg.norm(qc[:, None, :] - door_points[None, :, :], axis=-1)
        )
        out[~same_side] = via.min(axis=1)
    return out


def transform_pixels(batch: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )
    frames = [transform(img) for img in batch]
    return torch.stack(frames, dim=0).to(device)


@torch.inference_mode()
def encode_pixels(
    model,
    pixels: np.ndarray,
    batch_size: int,
    img_size: int,
    device: torch.device,
) -> torch.Tensor:
    outs = []
    for start in range(0, len(pixels), batch_size):
        chunk = pixels[start : start + batch_size]
        tensor = transform_pixels(chunk, img_size=img_size, device=device)
        info = {"pixels": tensor[:, None]}
        emb = model.encode(info)["emb"][:, 0]
        outs.append(emb.detach().cpu().float())
    return torch.cat(outs, dim=0)


def load_sampled_states(
    dataset_path: Path,
    max_states_per_door: int,
    min_states_per_door: int,
    seed: int,
    episode_mod: int,
    episode_remainder: int,
    episode_filter: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    with h5py.File(dataset_path, "r") as f:
        door_y_all = np.asarray(f["door_center_y"]).reshape(-1).astype(np.int64)
        row_mask = np.ones_like(door_y_all, dtype=bool)
        if episode_filter != "all" and episode_mod > 0:
            ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
            episode_idx = np.asarray(f[ep_key]).astype(np.int64)
            remainder_mask = (episode_idx % int(episode_mod)) == int(episode_remainder)
            if episode_filter == "include":
                row_mask &= remainder_mask
            elif episode_filter == "exclude":
                row_mask &= ~remainder_mask
            else:
                raise ValueError(f"Unknown episode_filter: {episode_filter}")

        selected = []
        per_door_counts = {}
        for door_y in sorted(np.unique(door_y_all[row_mask]).tolist()):
            idx = np.nonzero((door_y_all == door_y) & row_mask)[0]
            if len(idx) < min_states_per_door:
                continue
            n = min(max_states_per_door, len(idx))
            chosen = np.sort(rng.choice(idx, size=n, replace=False))
            selected.append(chosen)
            per_door_counts[int(door_y)] = int(n)
        if not selected:
            raise RuntimeError(f"No usable door groups in {dataset_path}")
        selected = np.sort(np.concatenate(selected))
        pixels = np.asarray(f["pixels"][selected])
        states = np.asarray(f["state"][selected], dtype=np.float32)
        door_y = np.asarray(f["door_center_y"][selected]).reshape(-1).astype(np.int64)

    return pixels, states, door_y, per_door_counts


def split_indices_by_door(
    door_y: np.ndarray,
    train_split: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_mask = np.zeros(len(door_y), dtype=bool)
    val_mask = np.zeros(len(door_y), dtype=bool)
    for dy in sorted(np.unique(door_y).tolist()):
        idx = np.nonzero(door_y == dy)[0]
        rng.shuffle(idx)
        n_train = max(2, int(len(idx) * train_split))
        n_train = min(n_train, len(idx) - 1)
        train_mask[idx[:n_train]] = True
        val_mask[idx[n_train:]] = True
    return train_mask, val_mask


def build_pair_tensors(
    states: np.ndarray,
    door_y: np.ndarray,
    mask: np.ndarray,
    wall_x: float,
    door_half_extent: float,
    target_scale: float,
    detour_weight: float,
    max_pairs: int | None,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    rng = np.random.default_rng(seed)
    all_i = []
    all_j = []
    all_targets = []
    all_weights = []
    stats = {
        "num_pairs_before_subsample": 0,
        "num_cross_wall_pairs": 0,
        "mean_target": None,
        "mean_weight": None,
    }

    for dy in sorted(np.unique(door_y[mask]).tolist()):
        local = np.nonzero(mask & (door_y == dy))[0]
        if len(local) < 2:
            continue

        ii, jj = np.triu_indices(len(local), k=1)
        rows_i = local[ii]
        rows_j = local[jj]
        p = states[rows_i].astype(np.float64)
        q = states[rows_j].astype(np.float64)
        euclid = np.linalg.norm(p - q, axis=1)
        geodesic = door_geodesic(
            p,
            q,
            door_y=float(dy),
            wall_x=wall_x,
            door_half_extent=door_half_extent,
        )
        same_side = (p[:, 0] < wall_x) == (q[:, 0] < wall_x)
        detour = np.maximum(geodesic - euclid, 0.0)
        max_detour = max(float(detour.max()), 1.0)
        weights = 1.0 + float(detour_weight) * (detour / max_detour) ** 2

        all_i.append(rows_i.astype(np.int64))
        all_j.append(rows_j.astype(np.int64))
        all_targets.append((geodesic / float(target_scale)).astype(np.float32))
        all_weights.append(weights.astype(np.float32))
        stats["num_cross_wall_pairs"] += int((~same_side).sum())

    if not all_i:
        raise RuntimeError("No valid same-door state pairs were built")

    pair_i = np.concatenate(all_i)
    pair_j = np.concatenate(all_j)
    targets = np.concatenate(all_targets)
    weights = np.concatenate(all_weights)
    stats["num_pairs_before_subsample"] = int(len(pair_i))

    if max_pairs is not None and len(pair_i) > max_pairs:
        keep = rng.choice(len(pair_i), size=int(max_pairs), replace=False)
        pair_i = pair_i[keep]
        pair_j = pair_j[keep]
        targets = targets[keep]
        weights = weights[keep]

    stats["num_pairs"] = int(len(pair_i))
    stats["mean_target"] = float(targets.mean())
    stats["mean_weight"] = float(weights.mean())
    return (
        torch.from_numpy(pair_i),
        torch.from_numpy(pair_j),
        torch.from_numpy(targets),
        torch.from_numpy(weights),
        stats,
    )


def run_epoch(
    loader: DataLoader,
    model,
    latents: torch.Tensor,
    optimizer,
    device: torch.device,
    train: bool,
) -> float:
    model.control_metric_head.train(train)
    total_loss = 0.0
    total_examples = 0

    for pair_i, pair_j, target, weight in loader:
        pair_i = pair_i.to(device)
        pair_j = pair_j.to(device)
        target = target.to(device)
        weight = weight.to(device)

        zi = model.project_control_metric(latents[pair_i])
        zj = model.project_control_metric(latents[pair_j])
        pred = torch.linalg.vector_norm(zi - zj, dim=-1)
        loss_per_pair = F.smooth_l1_loss(pred, target, reduction="none")
        loss = (loss_per_pair * weight).sum() / weight.sum().clamp_min(1.0)

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.control_metric_head.parameters(), 1.0)
            optimizer.step()

        batch_size = int(pair_i.shape[0])
        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-policy", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-states-per-door", type=int, default=256)
    parser.add_argument("--min-states-per-door", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--max-train-pairs", type=int, default=1500000)
    parser.add_argument("--max-val-pairs", type=int, default=200000)
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--target-scale", type=float, default=224.0)
    parser.add_argument("--detour-weight", type=float, default=3.0)
    parser.add_argument("--wall-x", type=float, default=112.0)
    parser.add_argument("--door-half-extent", type=float, default=10.0)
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
    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = cache_dir / f"{args.dataset_name}.h5"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pixels, states, door_y, per_door_counts = load_sampled_states(
        dataset_path=dataset_path,
        max_states_per_door=args.max_states_per_door,
        min_states_per_door=args.min_states_per_door,
        seed=args.seed,
        episode_mod=args.episode_mod,
        episode_remainder=args.episode_remainder,
        episode_filter=args.episode_filter,
    )
    train_mask, val_mask = split_indices_by_door(
        door_y,
        train_split=args.train_split,
        seed=args.seed + 1,
    )

    train_pairs = build_pair_tensors(
        states,
        door_y,
        train_mask,
        wall_x=args.wall_x,
        door_half_extent=args.door_half_extent,
        target_scale=args.target_scale,
        detour_weight=args.detour_weight,
        max_pairs=args.max_train_pairs,
        seed=args.seed + 2,
    )
    val_pairs = build_pair_tensors(
        states,
        door_y,
        val_mask,
        wall_x=args.wall_x,
        door_half_extent=args.door_half_extent,
        target_scale=args.target_scale,
        detour_weight=args.detour_weight,
        max_pairs=args.max_val_pairs,
        seed=args.seed + 3,
    )

    train_dataset = TensorDataset(*train_pairs[:4])
    val_dataset = TensorDataset(*val_pairs[:4])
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
        pixels,
        batch_size=args.encode_batch_size,
        img_size=args.img_size,
        device=device,
    ).to(device)

    model.init_control_metric_head(
        embed_dim=latents.shape[-1],
        projection_dim=args.projection_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )
    model.control_metric_head = model.control_metric_head.to(device)
    for param in model.control_metric_head.parameters():
        param.requires_grad_(True)
    model.control_metric_training_info = {
        "target": "door_aware_geodesic_distance",
        "target_scale": float(args.target_scale),
        "detour_weight": float(args.detour_weight),
        "wall_x": float(args.wall_x),
        "door_half_extent": float(args.door_half_extent),
        "dataset_name": args.dataset_name,
    }

    optimizer = torch.optim.AdamW(
        model.control_metric_head.parameters(),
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
        "per_door_counts": per_door_counts,
        "train_pairs": train_pairs[4],
        "val_pairs": val_pairs[4],
        "num_states": int(len(states)),
        "num_train_states": int(train_mask.sum()),
        "num_val_states": int(val_mask.sum()),
        "projection_dim": int(args.projection_dim),
        "hidden_dim": int(args.hidden_dim),
        "num_layers": int(args.num_layers),
        "target_scale": float(args.target_scale),
        "detour_weight": float(args.detour_weight),
        "episode_filter": args.episode_filter,
        "episode_mod": int(args.episode_mod),
        "episode_remainder": int(args.episode_remainder),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "best_val_loss": float(best_val),
        "history": history,
    }
    metrics_path = cache_dir / f"{args.output_policy}_control_metric_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved control-metric model to {out_prefix}_object.ckpt")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
