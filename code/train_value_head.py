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


def discounted_tail_targets(step_costs: torch.Tensor, gamma: float):
    """Compute discounted suffix costs for every current step in a chunk."""
    targets = []
    for start in range(step_costs.shape[1]):
        suffix = step_costs[:, start:]
        weights = gamma ** torch.arange(
            suffix.shape[1], device=suffix.device, dtype=suffix.dtype
        )
        weights = weights / weights.sum()
        targets.append((suffix * weights).sum(dim=-1))
    return torch.stack(targets, dim=1)


def encode_sequence(model, pixels: torch.Tensor):
    with torch.no_grad():
        output = model.encode({"pixels": pixels})
    return output["emb"]


def run_epoch(loader, model, optimizer, device, gamma, max_batches=None, train=True):
    model.eval()
    model.value_head.train(train)

    total_loss = 0.0
    total_examples = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        pixels = batch["pixels"].to(device)
        emb = encode_sequence(model, pixels)

        goal_emb = emb[:, -1:, :].detach()
        state_emb = emb[:, :-1, :]
        goal_expand = goal_emb.expand(-1, state_emb.shape[1], -1)

        future_costs = (emb[:, 1:, :] - goal_emb).pow(2).sum(dim=-1)
        targets = discounted_tail_targets(future_costs, gamma).detach()

        preds = model.predict_value(state_emb, goal_expand)
        loss = F.smooth_l1_loss(preds, targets)

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
            optimizer.step()

        batch_size = pixels.shape[0]
        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output-policy", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--value-hidden-dim", type=int, default=512)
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

    optimizer = torch.optim.AdamW(model.value_head.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = float("inf")
    history = []

    for epoch in range(args.epochs):
        train_loss = run_epoch(
            train_loader,
            model,
            optimizer,
            device,
            args.gamma,
            max_batches=args.max_train_batches,
            train=True,
        )
        val_loss = run_epoch(
            val_loader,
            model,
            optimizer,
            device,
            args.gamma,
            max_batches=args.max_val_batches,
            train=False,
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        print(
            f"epoch={epoch + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f}",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            out_prefix = cache_dir / args.output_policy
            torch.save(model.cpu(), f"{out_prefix}_object.ckpt")
            model = model.to(device)

    metrics = {
        "policy": args.policy,
        "dataset_name": args.dataset_name,
        "output_policy": args.output_policy,
        "frameskip": args.frameskip,
        "seq_len": args.seq_len,
        "gamma": args.gamma,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "best_val_loss": best_val,
        "history": history,
    }
    metrics_path = cache_dir / f"{args.output_policy}_value_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved value-head model to {cache_dir / (args.output_policy + '_object.ckpt')}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
