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


def encode_sequence(model, pixels: torch.Tensor):
    with torch.no_grad():
        output = model.encode({"pixels": pixels})
    return output["emb"]


def positive_time_to_go_targets(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    target_scale: float,
):
    remaining = torch.arange(seq_len - 1, -1, -1, device=device, dtype=dtype)
    remaining = remaining / max(seq_len - 1, 1)
    targets = target_scale * remaining
    return targets.unsqueeze(0).expand(batch_size, -1)


def run_epoch(
    loader,
    model,
    optimizer,
    device,
    target_scale,
    negative_weight,
    ranking_weight,
    ranking_margin,
    max_batches=None,
    train=True,
):
    model.eval()
    model.value_head.train(train)

    total_loss = 0.0
    total_pos_loss = 0.0
    total_neg_loss = 0.0
    total_rank_loss = 0.0
    total_examples = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        pixels = batch["pixels"].to(device)
        emb = encode_sequence(model, pixels)
        batch_size, seq_len, _ = emb.shape

        goal_emb = emb[:, -1:, :].detach()
        goal_expand = goal_emb.expand(-1, seq_len, -1)
        pos_targets = positive_time_to_go_targets(
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            dtype=emb.dtype,
            target_scale=target_scale,
        )

        pos_preds = model.predict_value(emb, goal_expand)
        pos_loss = F.smooth_l1_loss(pos_preds, pos_targets)

        if batch_size > 1:
            # Mismatched goals provide cheap off-goal negatives from the same
            # expert dataset without running additional environments.
            perm = torch.randperm(batch_size, device=device)
            same = perm == torch.arange(batch_size, device=device)
            if same.any():
                perm[same] = (perm[same] + 1) % batch_size
            neg_goal = goal_emb[perm].detach()
            neg_goal_expand = neg_goal.expand(-1, seq_len, -1)
            neg_targets = torch.full_like(pos_targets, float(target_scale))
            neg_preds = model.predict_value(emb.detach(), neg_goal_expand)
            neg_loss = F.smooth_l1_loss(neg_preds, neg_targets)
            rank_loss = F.relu(pos_preds - neg_preds + ranking_margin).mean()
        else:
            neg_loss = pos_loss.new_tensor(0.0)
            rank_loss = pos_loss.new_tensor(0.0)

        loss = pos_loss + negative_weight * neg_loss + ranking_weight * rank_loss

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
            optimizer.step()

        total_loss += float(loss.detach()) * batch_size
        total_pos_loss += float(pos_loss.detach()) * batch_size
        total_neg_loss += float(neg_loss.detach()) * batch_size
        total_rank_loss += float(rank_loss.detach()) * batch_size
        total_examples += batch_size

    denom = max(total_examples, 1)
    return {
        "loss": total_loss / denom,
        "pos_loss": total_pos_loss / denom,
        "neg_loss": total_neg_loss / denom,
        "rank_loss": total_rank_loss / denom,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-policy", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--value-hidden-dim", type=int, default=512)
    parser.add_argument("--target-scale", type=float, default=50.0)
    parser.add_argument("--negative-weight", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--ranking-margin", type=float, default=5.0)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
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
    sample_pixels = sample_batch["pixels"][:1].to(device)
    sample_emb = encode_sequence(model, sample_pixels)
    embed_dim = sample_emb.shape[-1]

    model.init_value_head(embed_dim=embed_dim, hidden_dim=args.value_hidden_dim)
    model.value_head = model.value_head.to(device)
    for param in model.value_head.parameters():
        param.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        model.value_head.parameters(), lr=args.lr, weight_decay=1e-4
    )

    best_val = float("inf")
    history = []

    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            train_loader,
            model,
            optimizer,
            device,
            args.target_scale,
            args.negative_weight,
            args.ranking_weight,
            args.ranking_margin,
            max_batches=args.max_train_batches,
            train=True,
        )
        val_metrics = run_epoch(
            val_loader,
            model,
            optimizer,
            device,
            args.target_scale,
            args.negative_weight,
            args.ranking_weight,
            args.ranking_margin,
            max_batches=args.max_val_batches,
            train=False,
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        print(
            "epoch={epoch} train_loss={train:.6f} val_loss={val:.6f} "
            "val_pos={val_pos:.6f} val_neg={val_neg:.6f} val_rank={val_rank:.6f}".format(
                epoch=epoch + 1,
                train=train_metrics["loss"],
                val=val_metrics["loss"],
                val_pos=val_metrics["pos_loss"],
                val_neg=val_metrics["neg_loss"],
                val_rank=val_metrics["rank_loss"],
            ),
            flush=True,
        )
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
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "target_scale": args.target_scale,
        "negative_weight": args.negative_weight,
        "ranking_weight": args.ranking_weight,
        "ranking_margin": args.ranking_margin,
        "best_val_loss": best_val,
        "history": history,
    }
    metrics_path = cache_dir / f"{args.output_policy}_task_value_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved task-value model to {cache_dir / (args.output_policy + '_object.ckpt')}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
