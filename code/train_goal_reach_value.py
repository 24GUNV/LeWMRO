import argparse
import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from utils import get_img_preprocessor


def resolve_policy_path(policy_name: str, cache_dir: Path) -> Path:
    policy_path = Path(policy_name)
    if policy_path.is_file():
        return policy_path
    if policy_path.is_dir():
        candidates = sorted(policy_path.glob("*_object.ckpt"))
        if not candidates:
            raise FileNotFoundError(f"No *_object.ckpt found in {policy_path}")
        return candidates[-1]
    candidate = cache_dir / f"{policy_name}_object.ckpt"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not resolve policy checkpoint for {policy_name}")


@torch.no_grad()
def encode_sequence(model, pixels: torch.Tensor):
    return model.encode({"pixels": pixels})["emb"]


def future_pairs(emb: torch.Tensor, target_scale: float):
    """All HER-style pairs (s_t, g=s_j) for j >= t within a sequence."""
    batch_size, seq_len, dim = emb.shape
    i, j = torch.triu_indices(seq_len, seq_len, device=emb.device)
    state = emb[:, i, :].reshape(batch_size * len(i), dim)
    goal = emb[:, j, :].reshape(batch_size * len(i), dim)
    denom = max(seq_len - 1, 1)
    targets = ((j - i).to(emb.dtype) / denom) * float(target_scale)
    targets = targets.unsqueeze(0).expand(batch_size, -1).reshape(-1)
    return state, goal, targets, i, j


def shuffled_negative_goals(
    emb: torch.Tensor,
    count: int,
    generator: torch.Generator | None,
):
    flat = emb.reshape(-1, emb.shape[-1])
    perm = torch.randperm(flat.shape[0], device=emb.device, generator=generator)
    if count > flat.shape[0]:
        repeats = int(np.ceil(count / flat.shape[0]))
        perm = perm.repeat(repeats)
    return flat[perm[:count]]


def run_epoch(
    loader,
    model,
    optimizer,
    device,
    target_scale,
    negative_weight,
    ranking_weight,
    bellman_weight,
    ranking_margin,
    num_negative_repeats,
    max_batches=None,
    train=True,
):
    model.eval()
    model.value_head.train(train)

    totals = {
        "loss": 0.0,
        "pos_loss": 0.0,
        "neg_loss": 0.0,
        "rank_loss": 0.0,
        "bellman_loss": 0.0,
    }
    total_examples = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        pixels = batch["pixels"].to(device)
        emb = encode_sequence(model, pixels)
        state, goal, targets, i_idx, j_idx = future_pairs(emb, target_scale)
        preds = model.predict_value(state, goal)
        pos_loss = F.smooth_l1_loss(preds, targets)

        neg_loss = preds.new_tensor(0.0)
        rank_loss = preds.new_tensor(0.0)
        if num_negative_repeats > 0 and state.shape[0] > 1:
            neg_state = state.detach().repeat(num_negative_repeats, 1)
            neg_goal = shuffled_negative_goals(
                emb.detach(),
                neg_state.shape[0],
                generator=None,
            )
            neg_targets = torch.full(
                (neg_state.shape[0],),
                float(target_scale),
                device=device,
                dtype=emb.dtype,
            )
            neg_preds = model.predict_value(neg_state, neg_goal)
            neg_loss = F.smooth_l1_loss(neg_preds, neg_targets)
            pos_for_rank = preds.detach().repeat(num_negative_repeats)
            rank_loss = F.relu(pos_for_rank - neg_preds + ranking_margin).mean()

        bellman_loss = preds.new_tensor(0.0)
        if bellman_weight > 0:
            seq_len = emb.shape[1]
            step = float(target_scale) / max(seq_len - 1, 1)
            valid = i_idx < j_idx
            if torch.any(valid):
                batch_size, _, dim = emb.shape
                next_state = emb[:, i_idx[valid] + 1, :].reshape(-1, dim)
                bell_goal = emb[:, j_idx[valid], :].reshape(-1, dim)
                cur_state = emb[:, i_idx[valid], :].reshape(-1, dim)
                cur_val = model.predict_value(cur_state, bell_goal)
                next_val = model.predict_value(next_state, bell_goal).detach()
                bellman_loss = F.smooth_l1_loss(cur_val, next_val + step)

        loss = (
            pos_loss
            + negative_weight * neg_loss
            + ranking_weight * rank_loss
            + bellman_weight * bellman_loss
        )

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
            optimizer.step()

        batch_examples = pixels.shape[0]
        totals["loss"] += float(loss.detach()) * batch_examples
        totals["pos_loss"] += float(pos_loss.detach()) * batch_examples
        totals["neg_loss"] += float(neg_loss.detach()) * batch_examples
        totals["rank_loss"] += float(rank_loss.detach()) * batch_examples
        totals["bellman_loss"] += float(bellman_loss.detach()) * batch_examples
        total_examples += batch_examples

    denom = max(total_examples, 1)
    return {key: value / denom for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-policy", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-hidden-dim", type=int, default=512)
    parser.add_argument("--target-scale", type=float, default=10.0)
    parser.add_argument("--negative-weight", type=float, default=0.5)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--bellman-weight", type=float, default=0.25)
    parser.add_argument("--ranking-margin", type=float, default=1.0)
    parser.add_argument("--num-negative-repeats", type=int, default=1)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model_path = resolve_policy_path(args.policy, cache_dir)
    model = torch.load(model_path, map_location="cpu", weights_only=False)

    transform = get_img_preprocessor("pixels", "pixels", img_size=args.img_size)
    dataset = swm.data.HDF5Dataset(
        args.dataset_name,
        frameskip=args.frameskip,
        num_steps=args.seq_len,
        transform=transform,
        keys_to_load=["pixels"],
        cache_dir=cache_dir,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_len = int(len(dataset) * args.train_split)
    val_len = len(dataset) - train_len
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=generator)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    sample_batch = next(iter(train_loader))
    sample_emb = encode_sequence(model, sample_batch["pixels"][:1].to(device))
    embed_dim = sample_emb.shape[-1]

    model.init_value_head(embed_dim=embed_dim, hidden_dim=args.value_hidden_dim)
    model.value_head = model.value_head.to(device)
    for param in model.value_head.parameters():
        param.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        model.value_head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            train_loader,
            model,
            optimizer,
            device,
            target_scale=args.target_scale,
            negative_weight=args.negative_weight,
            ranking_weight=args.ranking_weight,
            bellman_weight=args.bellman_weight,
            ranking_margin=args.ranking_margin,
            num_negative_repeats=args.num_negative_repeats,
            max_batches=args.max_train_batches,
            train=True,
        )
        val_metrics = run_epoch(
            val_loader,
            model,
            optimizer,
            device,
            target_scale=args.target_scale,
            negative_weight=args.negative_weight,
            ranking_weight=args.ranking_weight,
            bellman_weight=args.bellman_weight,
            ranking_margin=args.ranking_margin,
            num_negative_repeats=args.num_negative_repeats,
            max_batches=args.max_val_batches,
            train=False,
        )
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        print(json.dumps(record), flush=True)

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            out_prefix = cache_dir / args.output_policy
            torch.save(model.cpu(), f"{out_prefix}_object.ckpt")
            model = model.to(device)

    metrics = {
        "policy": args.policy,
        "dataset_name": args.dataset_name,
        "output_policy": args.output_policy,
        "frameskip": args.frameskip,
        "seq_len": args.seq_len,
        "target_scale": args.target_scale,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "best_val_loss": best_val,
        "history": history,
    }
    metrics_path = cache_dir / f"{args.output_policy}_goal_reach_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved goal-reach value model to {cache_dir / (args.output_policy + '_object.ckpt')}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
