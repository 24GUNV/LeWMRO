import argparse
import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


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


def split_groups(num_groups: int, train_split: float, seed: int):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_groups)
    train_len = int(num_groups * train_split)
    return perm[:train_len], perm[train_len:]


def normalize_labels(labels: torch.Tensor):
    mean = labels.mean(dim=1, keepdim=True)
    std = labels.std(dim=1, keepdim=True).clamp_min(1e-6)
    return (labels - mean) / std


def pairwise_rank_loss(costs: torch.Tensor, labels: torch.Tensor):
    pred_score = -costs
    label_diff = labels.unsqueeze(2) - labels.unsqueeze(1)
    pred_diff = pred_score.unsqueeze(2) - pred_score.unsqueeze(1)
    mask = label_diff.abs() > 1e-4
    if not torch.any(mask):
        return costs.new_tensor(0.0)
    target = torch.sign(label_diff[mask])
    return F.softplus(-target * pred_diff[mask]).mean()


def evaluate(head, features, labels, batch_size, device):
    head.eval()
    selected_labels = []
    oracle_labels = []
    rank_percentiles = []
    losses = []
    with torch.no_grad():
        loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size)
        for feat, lab in loader:
            feat = feat.to(device)
            lab = lab.to(device)
            norm_lab = normalize_labels(lab)
            costs = head.cost_from_features(feat)
            losses.append(float(pairwise_rank_loss(costs, norm_lab).detach()))
            selected = torch.argmin(costs, dim=1)
            oracle = torch.argmax(lab, dim=1)
            batch_indices = torch.arange(lab.shape[0], device=device)
            selected_labels.extend(lab[batch_indices, selected].detach().cpu().tolist())
            oracle_labels.extend(lab[batch_indices, oracle].detach().cpu().tolist())
            for row_costs, oracle_idx in zip(costs.detach().cpu(), oracle.detach().cpu()):
                oracle_cost = row_costs[int(oracle_idx)]
                rank = int(torch.sum(row_costs < oracle_cost).item()) + 1
                rank_percentiles.append(rank / row_costs.numel())
    return {
        "pairwise_loss": float(np.mean(losses)) if losses else float("nan"),
        "mean_selected_label": float(np.mean(selected_labels)),
        "mean_oracle_label": float(np.mean(oracle_labels)),
        "mean_oracle_rank_percentile": float(np.mean(rank_percentiles)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--base-policy", default="lewm_tworoom_far_door_v2_baseline_epoch_10")
    parser.add_argument("--output-policy", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-split", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--regression-weight", type=float, default=0.1)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    features = data["features"].float()
    labels = data["labels"].float()
    meta = data["meta"]
    horizon = int(meta["horizon"])
    feature_dim = int(features.shape[-1])
    embed_dim = int((feature_dim - horizon) // horizon)
    if feature_dim != horizon * embed_dim + horizon:
        raise ValueError(f"Unexpected feature_dim={feature_dim} for horizon={horizon}")

    train_idx, val_idx = split_groups(features.shape[0], args.train_split, args.seed)
    train_features = features[train_idx]
    train_labels = labels[train_idx]
    val_features = features[val_idx]
    val_labels = labels[val_idx]

    model_path = resolve_policy_path(args.base_policy, cache_dir)
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    model.init_rollout_cost_head(
        embed_dim=embed_dim,
        horizon=horizon,
        hidden_dim=args.hidden_dim,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.rollout_cost_head.parameters():
        param.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        model.rollout_cost_head.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )

    history = []
    best_metric = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.rollout_cost_head.train()
        train_losses = []
        for feat, lab in train_loader:
            feat = feat.to(device)
            lab = lab.to(device)
            norm_lab = normalize_labels(lab)
            costs = model.rollout_cost_head.cost_from_features(feat)
            rank_loss = pairwise_rank_loss(costs, norm_lab)
            pred_score = -costs
            pred_norm = (pred_score - pred_score.mean(dim=1, keepdim=True)) / (
                pred_score.std(dim=1, keepdim=True).clamp_min(1e-6)
            )
            reg_loss = F.smooth_l1_loss(pred_norm, norm_lab)
            loss = rank_loss + args.regression_weight * reg_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.rollout_cost_head.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        train_eval = evaluate(
            model.rollout_cost_head,
            train_features,
            train_labels,
            args.batch_size,
            device,
        )
        val_eval = evaluate(
            model.rollout_cost_head,
            val_features,
            val_labels,
            args.batch_size,
            device,
        )
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "train": train_eval,
            "val": val_eval,
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        if val_eval["mean_oracle_rank_percentile"] < best_metric:
            best_metric = val_eval["mean_oracle_rank_percentile"]
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.rollout_cost_head.state_dict().items()
            }

    if best_state is not None:
        model.rollout_cost_head.load_state_dict(best_state)

    out_prefix = cache_dir / args.output_policy
    torch.save(model.cpu(), f"{out_prefix}_object.ckpt")
    metrics = {
        "base_policy": args.base_policy,
        "output_policy": args.output_policy,
        "data": args.data,
        "horizon": horizon,
        "embed_dim": embed_dim,
        "feature_dim": feature_dim,
        "num_groups": int(features.shape[0]),
        "num_candidates": int(features.shape[1]),
        "train_groups": int(len(train_idx)),
        "val_groups": int(len(val_idx)),
        "best_val_oracle_rank_percentile": best_metric,
        "history": history,
    }
    metrics_path = cache_dir / f"{args.output_policy}_rollout_ranker_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved rollout-ranker model to {out_prefix}_object.ckpt")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
