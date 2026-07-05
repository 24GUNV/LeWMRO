#!/usr/bin/env python3
"""Print paper result tables from the anonymous aggregate manifest."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results_manifest.json"


def fmt(value):
    if value is None:
        return "--"
    if isinstance(value, list):
        return " / ".join(f"{x:.1f}" for x in value)
    return f"{value:.1f}"


def print_table(title, headers, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")


def main():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))

    print(f"# {data['artifact']['name']}")
    print(f"\nArtifact type: {data['artifact']['type']}")
    print(f"Units: {data['artifact']['units']}")

    print_table(
        "Standard Objectives",
        ["Task", "N", "terminal@H", "prefix@K", "running"],
        [
            [
                row["task"],
                row["n"],
                fmt(row["terminal_at_h"]),
                fmt(row["prefix_at_k"]),
                fmt(row["running_gamma_0_95"]),
            ]
            for row in data["standard_objectives"]
        ],
    )

    print_table(
        "Interval Sweep H=15",
        ["Task", "K=1", "K=3", "K=5", "K=H"],
        [
            [row["task"], fmt(row["k1"]), fmt(row["k3"]), fmt(row["k5"]), fmt(row["k15"])]
            for row in data["interval_sweep_h15"]
        ],
    )

    scalar = data["tworoom_far_door_v2_scalar"]
    print_table(
        "TwoRoom Far Door v2 Scalar and Value-Bootstrapped Results",
        ["Objective", "Success"],
        [[row["objective"], fmt(row["success"])] for row in scalar["results"]],
    )

    waypoints = data["tworoom_far_door_v2_waypoints"]
    print_table(
        "TwoRoom Far Door v2 Held-Out Waypoint Results",
        ["Selector", "Fold Successes", "Mean", "Std."],
        [
            [row["selector"], ", ".join(fmt(x) for x in row["fold_successes"]), fmt(row["mean"]), fmt(row["std"])]
            for row in waypoints["results"]
        ],
    )

    graph_value = data["tworoom_far_door_v2_graph_value"]
    print_table(
        "TwoRoom Far Door v2 Graph-Value Ablations",
        ["Setting", "Selector", "Fold Successes", "Mean", "Std."],
        [
            [
                row["setting"],
                row["selector"],
                ", ".join(fmt(x) for x in row["fold_successes"]),
                fmt(row["mean"]),
                fmt(row["std"]),
            ]
            for row in graph_value["results"]
        ],
    )

    gate = data["pusht_gate_v2"]
    print_table(
        "PushT Gate v2 Expert Replay Diagnostic",
        ["Start Rows", "N", "Expert Replay Success"],
        [
            [row["start_rows"], row["n"], fmt(row["expert_replay_success"])]
            for row in gate["expert_replay_diagnostic"]
        ],
    )

    print_table(
        "PushT Gate v2 Step-Zero Episode-Start Evaluation",
        ["Method", "Success"],
        [
            [row["method"], fmt(row["success"])]
            for row in gate["step_zero_episode_start_evaluation"]["results"]
        ],
    )


if __name__ == "__main__":
    main()
