import argparse
import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from torch.utils.data import DataLoader, TensorDataset, random_split

from learned_prefix_proposal import PrefixProposalNet


def build_examples(
    dataset_name: str,
    cache_dir: Path,
    action_block: int,
    prefix_steps: int,
    history_steps: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=["action", "proprio"],
        cache_dir=cache_dir,
    )

    action = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
    proprio = np.asarray(dataset.get_col_data("proprio"), dtype=np.float32)

    action_scaler = preprocessing.StandardScaler()
    proprio_scaler = preprocessing.StandardScaler()
    action_fit = action[~np.isnan(action).any(axis=1)]
    proprio_fit = proprio[~np.isnan(proprio).any(axis=1)]
    norm_action = action_scaler.fit(action_fit).transform(action).astype(np.float32)
    norm_proprio = proprio_scaler.fit(proprio_fit).transform(proprio).astype(np.float32)

    ep_key = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = np.asarray(dataset.get_col_data(ep_key))
    step_idx = np.asarray(dataset.get_col_data("step_idx"))

    action_block = int(action_block)
    prefix_steps = int(prefix_steps)
    history_steps = int(history_steps)
    prefix_action_steps = prefix_steps * action_block

    features = []
    targets = []
    for ep_id in np.unique(episode_idx):
        row_idx = np.nonzero(episode_idx == ep_id)[0]
        order = np.argsort(step_idx[row_idx])
        row_idx = row_idx[order]
        steps = step_idx[row_idx]
        if len(row_idx) < prefix_action_steps:
            continue

        for start in range(0, len(row_idx) - prefix_action_steps + 1):
            end = start + prefix_action_steps
            expected = np.arange(steps[start], steps[start] + prefix_action_steps)
            if not np.array_equal(steps[start:end], expected):
                continue
            hist_start = start - history_steps + 1
            if hist_start < 0:
                continue
            hist_expected = np.arange(steps[hist_start], steps[start] + 1)
            if not np.array_equal(steps[hist_start : start + 1], hist_expected):
                continue

            action_rows = row_idx[start:end]
            history_rows = row_idx[hist_start : start + 1]
            if (
                np.isnan(norm_action[action_rows]).any()
                or np.isnan(norm_proprio[history_rows]).any()
            ):
                continue

            feature = norm_proprio[history_rows].reshape(-1)
            target = norm_action[action_rows].reshape(
                prefix_steps,
                action_block * norm_action.shape[-1],
            )
            features.append(feature)
            targets.append(target)

    if not features:
        raise RuntimeError(
            f"No valid prefix-proposal examples for {dataset_name} "
            f"with prefix_steps={prefix_steps}, action_block={action_block}, "
            f"history_steps={history_steps}"
        )

    stats = {
        "proprio_mean": np.tile(proprio_scaler.mean_, history_steps).astype(np.float32).tolist(),
        "proprio_scale": np.tile(proprio_scaler.scale_, history_steps).astype(np.float32).tolist(),
        "action_mean": action_scaler.mean_.astype(np.float32).tolist(),
        "action_scale": action_scaler.scale_.astype(np.float32).tolist(),
        "raw_proprio_dim": int(proprio.shape[-1]),
        "raw_action_dim": int(action.shape[-1]),
        "num_examples": int(len(features)),
    }
    return np.stack(features).astype(np.float32), np.stack(targets).astype(np.float32), stats


def run_epoch(loader, model, optimizer, device, train: bool) -> float:
    model.train(train)
    total_loss = 0.0
    total_examples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x)
        loss = F.mse_loss(pred, y)

        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        batch_size = x.shape[0]
        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--prefix-steps", type=int, default=3)
    parser.add_argument("--history-steps", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    features, targets, stats = build_examples(
        dataset_name=args.dataset_name,
        cache_dir=cache_dir,
        action_block=args.action_block,
        prefix_steps=args.prefix_steps,
        history_steps=args.history_steps,
    )

    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(targets))
    generator = torch.Generator().manual_seed(args.seed)
    train_len = int(len(dataset) * args.train_split)
    val_len = len(dataset) - train_len
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=generator)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PrefixProposalNet(
        input_dim=features.shape[-1],
        action_dim=targets.shape[-1],
        prefix_steps=targets.shape[1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(train_loader, model, optimizer, device, train=True)
        val_loss = run_epoch(val_loader, model, optimizer, device, train=False)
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
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    config = {
        "dataset_name": args.dataset_name,
        "input_dim": int(features.shape[-1]),
        "action_dim": int(targets.shape[-1]),
        "prefix_steps": int(targets.shape[1]),
        "action_block": int(args.action_block),
        "history_steps": int(args.history_steps),
        "hidden_dim": int(args.hidden_dim),
        "num_layers": int(args.num_layers),
    }
    payload = {
        "state_dict": best_state,
        "config": config,
        "stats": stats,
        "metrics": {
            "best_val_loss": best_val,
            "history": history,
        },
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = cache_dir / output
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)

    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(
            {
                "config": config,
                "stats": stats,
                "best_val_loss": best_val,
                "history": history,
            },
            indent=2,
        )
    )
    print(f"Saved prefix proposal to {output}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
