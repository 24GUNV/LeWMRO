from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Filter an HDF5 rollout dataset down to successful episodes."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    with h5py.File(args.input, "r") as src:
        ep_idx = src["ep_idx"][:]
        terminated = src["terminated"][:]
        truncated = src["truncated"][:]
        ep_len = src["ep_len"][:]

        n_ep = int(ep_idx.max()) + 1
        success_eps = []
        for ep in range(n_ep):
            mask = ep_idx == ep
            if not np.any(mask):
                continue
            if bool(terminated[mask][-1]) and not bool(truncated[mask][-1]):
                success_eps.append(ep)

        if args.max_episodes is not None:
            success_eps = success_eps[: args.max_episodes]

        if not success_eps:
            raise RuntimeError(
                f"No successful episodes found in {args.input}"
            )

        selected_rows = np.concatenate(
            [np.nonzero(ep_idx == ep)[0] for ep in success_eps]
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            args.output.unlink()

        with h5py.File(args.output, "w") as dst:
            selected_lengths = ep_len[success_eps].astype(np.int64)
            ep_offset = np.zeros(len(success_eps), dtype=np.int64)
            if len(success_eps) > 1:
                ep_offset[1:] = np.cumsum(selected_lengths[:-1])
            step_idx = np.concatenate(
                [np.arange(length, dtype=np.int64) for length in selected_lengths]
            )
            new_ep_idx = np.concatenate(
                [
                    np.full(length, i, dtype=np.int64)
                    for i, length in enumerate(selected_lengths)
                ]
            )

            for key in src.keys():
                if key == "ep_len":
                    dst.create_dataset(key, data=selected_lengths)
                elif key == "ep_offset":
                    dst.create_dataset(key, data=ep_offset)
                elif key == "ep_idx":
                    dst.create_dataset(key, data=new_ep_idx)
                elif key == "step_idx":
                    dst.create_dataset(key, data=step_idx)
                else:
                    data = src[key][()]
                    if (
                        hasattr(data, "shape")
                        and len(data.shape) > 0
                        and data.shape[0] == len(ep_idx)
                    ):
                        data = data[selected_rows]
                    elif (
                        hasattr(data, "shape")
                        and len(data.shape) > 0
                        and data.shape[0] == len(ep_len)
                    ):
                        data = data[success_eps]
                    dst.create_dataset(key, data=data)

        print(
            f"Wrote {len(success_eps)} successful episodes to {args.output}"
        )


if __name__ == "__main__":
    main()
