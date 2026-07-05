import argparse
import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from sklearn import preprocessing
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split

from goal_conditioned_prefix_proposal import GoalConditionedPrefixNet


def _episode_filter_mask(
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


def build_examples(
    dataset_name: str,
    cache_dir: Path,
    action_block: int,
    prefix_steps: int,
    waypoint_action_steps: int,
    state_key: str = "proprio",
    episode_mod: int = 0,
    episode_remainder: int = 0,
    episode_filter: str = "all",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=["action", state_key],
        cache_dir=cache_dir,
    )

    action = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
    feature_state = np.asarray(dataset.get_col_data(state_key), dtype=np.float32)
    ep_key = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = np.asarray(dataset.get_col_data(ep_key))
    step_idx = np.asarray(dataset.get_col_data("step_idx"))
    episode_mask = _episode_filter_mask(
        episode_idx,
        episode_mod=episode_mod,
        episode_remainder=episode_remainder,
        episode_filter=episode_filter,
    )

    action_scaler = preprocessing.StandardScaler()
    state_scaler = preprocessing.StandardScaler()
    action_fit = action[episode_mask & ~np.isnan(action).any(axis=1)]
    state_fit = feature_state[episode_mask & ~np.isnan(feature_state).any(axis=1)]
    if len(action_fit) == 0 or len(state_fit) == 0:
        raise RuntimeError(
            f"No rows left after episode filter {episode_filter} "
            f"mod={episode_mod} remainder={episode_remainder}"
        )
    norm_action = action_scaler.fit(action_fit).transform(action).astype(np.float32)
    norm_state = state_scaler.fit(state_fit).transform(feature_state).astype(np.float32)
    included_episodes = np.unique(episode_idx[episode_mask])

    prefix_action_steps = int(prefix_steps) * int(action_block)
    waypoint_action_steps = int(waypoint_action_steps)
    required_action_steps = max(prefix_action_steps, waypoint_action_steps)

    features = []
    targets = []
    example_episodes = []
    for ep_id in included_episodes:
        row_idx = np.nonzero(episode_idx == ep_id)[0]
        order = np.argsort(step_idx[row_idx])
        row_idx = row_idx[order]
        steps = step_idx[row_idx]
        for start in range(0, len(row_idx) - required_action_steps):
            end = start + required_action_steps + 1
            expected = np.arange(steps[start], steps[start] + required_action_steps + 1)
            if not np.array_equal(steps[start:end], expected):
                continue
            action_rows = row_idx[start : start + prefix_action_steps]
            current_row = row_idx[start]
            waypoint_row = row_idx[start + waypoint_action_steps]
            if (
                np.isnan(norm_action[action_rows]).any()
                or np.isnan(norm_state[current_row]).any()
                or np.isnan(norm_state[waypoint_row]).any()
            ):
                continue
            feature = np.concatenate(
                [norm_state[current_row], norm_state[waypoint_row]],
                axis=0,
            )
            target = norm_action[action_rows].reshape(
                prefix_steps,
                action_block * norm_action.shape[-1],
            )
            features.append(feature)
            targets.append(target)
            example_episodes.append(ep_id)

    if not features:
        raise RuntimeError(
            f"No valid goal-conditioned prefix examples for {dataset_name}"
        )

    stats = {
        "state_key": state_key,
        "feature_mean": state_scaler.mean_.astype(np.float32).tolist(),
        "feature_scale": state_scaler.scale_.astype(np.float32).tolist(),
        f"{state_key}_mean": state_scaler.mean_.astype(np.float32).tolist(),
        f"{state_key}_scale": state_scaler.scale_.astype(np.float32).tolist(),
        "action_mean": action_scaler.mean_.astype(np.float32).tolist(),
        "action_scale": action_scaler.scale_.astype(np.float32).tolist(),
        "raw_state_dim": int(feature_state.shape[-1]),
        "raw_action_dim": int(action.shape[-1]),
        "num_examples": int(len(features)),
        "num_episodes": int(len(included_episodes)),
        "episode_filter": episode_filter,
        "episode_mod": int(episode_mod),
        "episode_remainder": int(episode_remainder),
    }
    return (
        np.stack(features).astype(np.float32),
        np.stack(targets).astype(np.float32),
        np.asarray(example_episodes),
        stats,
    )


def run_epoch(loader, model, optimizer, device, train: bool) -> float:
    model.train(train)
    total_loss = 0.0
    total_examples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        split = x.shape[-1] // 2
        pred = model(x[..., :split], x[..., split:])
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--prefix-steps", type=int, default=3)
    parser.add_argument("--waypoint-action-steps", type=int, default=15)
    parser.add_argument("--state-key", default="proprio")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument("--val-by-episode", action="store_true")
    parser.add_argument("--episode-mod", type=int, default=0)
    parser.add_argument("--episode-remainder", type=int, default=0)
    parser.add_argument(
        "--episode-filter",
        choices=["all", "include", "exclude"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    features, targets, example_episodes, stats = build_examples(
        dataset_name=args.dataset_name,
        cache_dir=cache_dir,
        action_block=args.action_block,
        prefix_steps=args.prefix_steps,
        waypoint_action_steps=args.waypoint_action_steps,
        state_key=args.state_key,
        episode_mod=args.episode_mod,
        episode_remainder=args.episode_remainder,
        episode_filter=args.episode_filter,
    )

    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(targets))
    generator = torch.Generator().manual_seed(args.seed)
    if args.val_by_episode:
        unique_episodes = np.unique(example_episodes)
        rng = np.random.default_rng(args.seed)
        rng.shuffle(unique_episodes)
        val_episode_count = max(
            1, int(round(len(unique_episodes) * (1.0 - args.train_split)))
        )
        val_episodes = set(unique_episodes[:val_episode_count].tolist())
        val_indices = [
            i for i, ep_id in enumerate(example_episodes) if ep_id in val_episodes
        ]
        train_indices = [
            i for i, ep_id in enumerate(example_episodes) if ep_id not in val_episodes
        ]
        train_set = Subset(dataset, train_indices)
        val_set = Subset(dataset, val_indices)
    else:
        train_len = int(len(dataset) * args.train_split)
        val_len = len(dataset) - train_len
        train_set, val_set = random_split(
            dataset, [train_len, val_len], generator=generator
        )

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
    model = GoalConditionedPrefixNet(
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
        "waypoint_action_steps": int(args.waypoint_action_steps),
        "state_key": args.state_key,
        "hidden_dim": int(args.hidden_dim),
        "num_layers": int(args.num_layers),
        "episode_filter": args.episode_filter,
        "episode_mod": int(args.episode_mod),
        "episode_remainder": int(args.episode_remainder),
        "val_by_episode": bool(args.val_by_episode),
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
    print(f"Saved goal-conditioned prefix proposal to {output}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
