import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import stable_worldmodel as swm
import torch
from torchvision.transforms import v2 as transforms
import stable_pretraining as spt

from eval_continuous import load_cost_model


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.square(x).sum() * np.square(y).sum())
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def maybe_float(value: float | np.floating | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def safe_mean(x: np.ndarray) -> float | None:
    return maybe_float(x.mean()) if len(x) > 0 else None


def safe_corr(fn, x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    return maybe_float(fn(x, y))


def euclid_matched_wall_metrics(
    latent_dist: np.ndarray,
    euclid: np.ndarray,
    geodesic: np.ndarray,
    same_side: np.ndarray,
    num_bins: int = 12,
) -> dict:
    """Compare cross-wall and same-side latent distances at matched Euclidean scale."""
    if len(euclid) == 0 or np.all(same_side) or not np.any(same_side):
        return {
            "euclid_matched_bin_count": 0,
            "euclid_matched_cross_wall_count": 0,
            "euclid_matched_same_side_count": 0,
            "euclid_matched_latent_cross_wall_mean": None,
            "euclid_matched_latent_same_side_mean": None,
            "euclid_matched_latent_wall_penalty": None,
            "euclid_matched_latent_cross_over_same": None,
            "euclid_matched_euclid_cross_wall_mean": None,
            "euclid_matched_euclid_same_side_mean": None,
            "euclid_matched_geodesic_cross_wall_mean": None,
            "euclid_matched_geodesic_same_side_mean": None,
        }

    edges = np.unique(np.quantile(euclid, np.linspace(0.0, 1.0, num_bins + 1)))
    if len(edges) < 2:
        return {
            "euclid_matched_bin_count": 0,
            "euclid_matched_cross_wall_count": 0,
            "euclid_matched_same_side_count": 0,
            "euclid_matched_latent_cross_wall_mean": None,
            "euclid_matched_latent_same_side_mean": None,
            "euclid_matched_latent_wall_penalty": None,
            "euclid_matched_latent_cross_over_same": None,
            "euclid_matched_euclid_cross_wall_mean": None,
            "euclid_matched_euclid_same_side_mean": None,
            "euclid_matched_geodesic_cross_wall_mean": None,
            "euclid_matched_geodesic_same_side_mean": None,
        }

    weight_sum = 0.0
    cross_count = 0
    same_count = 0
    bin_count = 0
    weighted = {
        "latent_cross": 0.0,
        "latent_same": 0.0,
        "euclid_cross": 0.0,
        "euclid_same": 0.0,
        "geodesic_cross": 0.0,
        "geodesic_same": 0.0,
    }
    for bin_idx in range(len(edges) - 1):
        lo = edges[bin_idx]
        hi = edges[bin_idx + 1]
        if bin_idx == len(edges) - 2:
            in_bin = (euclid >= lo) & (euclid <= hi)
        else:
            in_bin = (euclid >= lo) & (euclid < hi)
        cross = in_bin & (~same_side)
        same = in_bin & same_side
        if not np.any(cross) or not np.any(same):
            continue

        # Equalize effective sample weight within each bin so dense same-side
        # regions do not swamp the cross-wall comparison.
        weight = float(min(int(cross.sum()), int(same.sum())))
        weight_sum += weight
        cross_count += int(cross.sum())
        same_count += int(same.sum())
        bin_count += 1
        weighted["latent_cross"] += float(latent_dist[cross].mean()) * weight
        weighted["latent_same"] += float(latent_dist[same].mean()) * weight
        weighted["euclid_cross"] += float(euclid[cross].mean()) * weight
        weighted["euclid_same"] += float(euclid[same].mean()) * weight
        weighted["geodesic_cross"] += float(geodesic[cross].mean()) * weight
        weighted["geodesic_same"] += float(geodesic[same].mean()) * weight

    if weight_sum <= 0:
        return {
            "euclid_matched_bin_count": 0,
            "euclid_matched_cross_wall_count": cross_count,
            "euclid_matched_same_side_count": same_count,
            "euclid_matched_latent_cross_wall_mean": None,
            "euclid_matched_latent_same_side_mean": None,
            "euclid_matched_latent_wall_penalty": None,
            "euclid_matched_latent_cross_over_same": None,
            "euclid_matched_euclid_cross_wall_mean": None,
            "euclid_matched_euclid_same_side_mean": None,
            "euclid_matched_geodesic_cross_wall_mean": None,
            "euclid_matched_geodesic_same_side_mean": None,
        }

    latent_cross = weighted["latent_cross"] / weight_sum
    latent_same = weighted["latent_same"] / weight_sum
    return {
        "euclid_matched_bin_count": bin_count,
        "euclid_matched_cross_wall_count": cross_count,
        "euclid_matched_same_side_count": same_count,
        "euclid_matched_latent_cross_wall_mean": maybe_float(latent_cross),
        "euclid_matched_latent_same_side_mean": maybe_float(latent_same),
        "euclid_matched_latent_wall_penalty": maybe_float(latent_cross - latent_same),
        "euclid_matched_latent_cross_over_same": maybe_float(
            latent_cross / latent_same if latent_same > 0 else None
        ),
        "euclid_matched_euclid_cross_wall_mean": maybe_float(
            weighted["euclid_cross"] / weight_sum
        ),
        "euclid_matched_euclid_same_side_mean": maybe_float(
            weighted["euclid_same"] / weight_sum
        ),
        "euclid_matched_geodesic_cross_wall_mean": maybe_float(
            weighted["geodesic_cross"] / weight_sum
        ),
        "euclid_matched_geodesic_same_side_mean": maybe_float(
            weighted["geodesic_same"] / weight_sum
        ),
    }


def summarize_distance_arrays(
    latent_dist: np.ndarray,
    euclid: np.ndarray,
    geodesic: np.ndarray,
    same_side: np.ndarray,
) -> dict:
    detour = geodesic - euclid
    cross = ~same_side
    high_detour = np.zeros_like(same_side, dtype=bool)
    if np.any(cross):
        high_detour_cut = np.quantile(detour[cross], 0.75)
        high_detour = cross & (detour >= high_detour_cut)
    matched_high_detour = np.zeros_like(same_side, dtype=bool)
    if np.any(high_detour):
        hard_euclid = euclid[high_detour]
        matched_high_detour = (
            same_side
            & (euclid >= hard_euclid.min())
            & (euclid <= hard_euclid.max())
        )

    summary = {
        "num_pairs": int(len(euclid)),
        "num_cross_wall_pairs": int(cross.sum()),
        "spearman_latent_euclid": safe_corr(spearman, latent_dist, euclid),
        "spearman_latent_geodesic": safe_corr(spearman, latent_dist, geodesic),
        "pearson_latent_euclid": safe_corr(pearson, latent_dist, euclid),
        "pearson_latent_geodesic": safe_corr(pearson, latent_dist, geodesic),
        "cross_wall_spearman_latent_detour": safe_corr(
            spearman, latent_dist[cross], detour[cross]
        ),
        "cross_wall_pearson_latent_detour": safe_corr(
            pearson, latent_dist[cross], detour[cross]
        ),
        "mean_latent_same_side": safe_mean(latent_dist[same_side]),
        "mean_latent_cross_wall": safe_mean(latent_dist[cross]),
        "mean_euclid_same_side": safe_mean(euclid[same_side]),
        "mean_euclid_cross_wall": safe_mean(euclid[cross]),
        "mean_geodesic_same_side": safe_mean(geodesic[same_side]),
        "mean_geodesic_cross_wall": safe_mean(geodesic[cross]),
        "high_detour_cross_wall_count": int(high_detour.sum()),
        "high_detour_cross_wall_latent_mean": safe_mean(latent_dist[high_detour]),
        "high_detour_cross_wall_euclid_mean": safe_mean(euclid[high_detour]),
        "high_detour_cross_wall_geodesic_mean": safe_mean(geodesic[high_detour]),
        "high_detour_matched_same_side_count": int(matched_high_detour.sum()),
        "high_detour_matched_same_side_latent_mean": safe_mean(
            latent_dist[matched_high_detour]
        ),
        "high_detour_latent_over_matched_same_side": maybe_float(
            safe_mean(latent_dist[high_detour])
            / safe_mean(latent_dist[matched_high_detour])
            if np.any(high_detour)
            and np.any(matched_high_detour)
            and safe_mean(latent_dist[matched_high_detour]) not in (None, 0.0)
            else None
        ),
    }
    summary.update(
        euclid_matched_wall_metrics(latent_dist, euclid, geodesic, same_side)
    )
    return summary


def pair_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, k=1)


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
    embedding_space: str = "raw",
) -> np.ndarray:
    outs = []
    for start in range(0, len(pixels), batch_size):
        chunk = pixels[start : start + batch_size]
        tensor = transform_pixels(chunk, img_size=img_size, device=device)
        info = {"pixels": tensor[:, None]}
        emb = model.encode(info)["emb"][:, 0]
        if embedding_space == "control_metric":
            emb = model.project_control_metric(emb)
        outs.append(emb.detach().cpu().float().numpy())
    return np.concatenate(outs, axis=0)


def summarize_pairs(
    latent: np.ndarray,
    states: np.ndarray,
    door_y: float,
    wall_x: float,
    door_half_extent: float,
) -> dict:
    i, j = pair_indices(len(states))
    p = states[i].astype(np.float64)
    q = states[j].astype(np.float64)
    latent_dist = np.linalg.norm(latent[i] - latent[j], axis=1)
    euclid = np.linalg.norm(p - q, axis=1)
    geodesic = door_geodesic(
        p,
        q,
        door_y=door_y,
        wall_x=wall_x,
        door_half_extent=door_half_extent,
    )
    same_side = (p[:, 0] < wall_x) == (q[:, 0] < wall_x)
    return summarize_distance_arrays(latent_dist, euclid, geodesic, same_side)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="lewm_tworoom_far_door_v2_baseline_epoch_10")
    parser.add_argument("--dataset-name", default="tworoom_far_door_v2_expert")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--max-states-per-door", type=int, default=128)
    parser.add_argument("--min-states-per-door", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wall-x", type=float, default=112.0)
    parser.add_argument("--door-half-extent", type=float, default=10.0)
    parser.add_argument(
        "--embedding-space",
        choices=("raw", "control_metric"),
        default="raw",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir or swm.data.utils.get_cache_dir())
    dataset_path = cache_dir / f"{args.dataset_name}.h5"
    rng = np.random.default_rng(args.seed)

    with h5py.File(dataset_path, "r") as f:
        door_y_all = np.asarray(f["door_center_y"]).reshape(-1).astype(np.int64)
        selected = []
        per_door_counts = {}
        for door_y in sorted(np.unique(door_y_all).tolist()):
            idx = np.nonzero(door_y_all == door_y)[0]
            if len(idx) < args.min_states_per_door:
                continue
            n = min(args.max_states_per_door, len(idx))
            chosen = np.sort(rng.choice(idx, size=n, replace=False))
            selected.append(chosen)
            per_door_counts[int(door_y)] = int(n)
        selected = np.sort(np.concatenate(selected))
        pixels = np.asarray(f["pixels"][selected])
        states = np.asarray(f["state"][selected], dtype=np.float32)
        door_y = np.asarray(f["door_center_y"][selected]).reshape(-1).astype(np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_cost_model(args.policy, cache_dir=cache_dir).to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    latent = encode_pixels(
        model,
        pixels,
        batch_size=args.batch_size,
        img_size=args.img_size,
        device=device,
        embedding_space=args.embedding_space,
    )

    group_summaries = []
    pair_latent = []
    pair_euclid = []
    pair_geodesic = []
    pair_same_side = []

    for dy in sorted(np.unique(door_y).tolist()):
        mask = door_y == dy
        summary = summarize_pairs(
            latent[mask],
            states[mask],
            door_y=float(dy),
            wall_x=args.wall_x,
            door_half_extent=args.door_half_extent,
        )
        summary["door_y"] = int(dy)
        group_summaries.append(summary)

        i, j = pair_indices(int(mask.sum()))
        local_states = states[mask].astype(np.float64)
        local_latent = latent[mask]
        p = local_states[i]
        q = local_states[j]
        ld = np.linalg.norm(local_latent[i] - local_latent[j], axis=1)
        eu = np.linalg.norm(p - q, axis=1)
        gd = door_geodesic(
            p,
            q,
            door_y=float(dy),
            wall_x=args.wall_x,
            door_half_extent=args.door_half_extent,
        )
        same = (p[:, 0] < args.wall_x) == (q[:, 0] < args.wall_x)
        pair_latent.append(ld)
        pair_euclid.append(eu)
        pair_geodesic.append(gd)
        pair_same_side.append(same)

    pair_latent = np.concatenate(pair_latent)
    pair_euclid = np.concatenate(pair_euclid)
    pair_geodesic = np.concatenate(pair_geodesic)
    pair_same_side = np.concatenate(pair_same_side)
    overall = summarize_distance_arrays(
        pair_latent,
        pair_euclid,
        pair_geodesic,
        pair_same_side,
    )
    overall["num_states"] = int(len(states))
    overall["num_doors"] = int(len(per_door_counts))

    result = {
        "policy": args.policy,
        "dataset_name": args.dataset_name,
        "embedding_space": args.embedding_space,
        "per_door_counts": per_door_counts,
        "overall": overall,
        "per_door": group_summaries,
        "interpretation": {
            "high_detour_definition": (
                "same door_y, cross-wall pairs in the top quartile of "
                "door-route detour"
            ),
            "euclid_matched_definition": (
                "cross-wall and same-side pairs are compared inside Euclidean "
                "distance bins, with equalized effective bin weights"
            ),
            "desired_control_metric_behavior": (
                "latent distance should correlate with cross-wall detour and "
                "cross-wall latent distance should remain larger than same-side "
                "latent distance after Euclidean matching"
            ),
        },
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"overall": overall}, indent=2))
    print(f"Saved topology audit to {out}")


if __name__ == "__main__":
    main()
