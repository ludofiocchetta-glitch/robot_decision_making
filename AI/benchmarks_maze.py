import argparse
import os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gen_maze import MazeInstance, gen_maze, get_reference_maze, save_maze_json
from online_nav import plot_trajectory, run_online_navigation
from search import HEURISTICS, astar, gbfs, ucs, validate_plan

SEARCH_SIZES: Tuple[Tuple[int, int], ...] = (
    (8, 8), (9, 9), (10, 10), (12, 16), (25, 25), (50, 50), (100, 100)
)
HEURISTIC_ORDER: Tuple[str, ...] = ("chebyshev", "euclidean", "manhattan")


def ordered_sizes(df: pd.DataFrame) -> List[str]:
    pairs = (
        df[["size_label", "height", "width"]]
        .drop_duplicates()
        .sort_values(["height", "width"])
    )
    return pairs["size_label"].tolist()


def build_maze_suite(seeds: Tuple[int, ...], loop_prob: float) -> List[MazeInstance]:
    """Generate one reproducible suite shared across algorithm and heuristic benchmarks."""
    suite: List[MazeInstance] = [get_reference_maze()]
    for h, w in SEARCH_SIZES:
        for seed in seeds:
            suite.append(gen_maze(h, w, seed=seed, loop_prob=loop_prob))
    return suite


def draw_expansion_panels(
    maze: MazeInstance,
    panels: List[Tuple[str, object]],
    suptitle: str,
    out_path: str
) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.3 * n_panels, 4.6), dpi=150)
    if n_panels == 1:
        axes = [axes]
    cmap = mcolors.ListedColormap(["#f5f5f5", "#2f2f2f", "#91a7ff", "#d670be"])

    for ax, (title, res) in zip(axes, panels):
        canvas = np.array(maze.grid, dtype=int)
        if res.expanded_order:
            for er, ec in res.expanded_order:
                if canvas[er, ec] == 0:
                    canvas[er, ec] = 2
        for pr, pc in res.path:
            if canvas[pr, pc] != 1:
                canvas[pr, pc] = 3
        ax.imshow(canvas, cmap=cmap, vmin=0, vmax=3)
        ax.scatter([maze.start[1]], [maze.start[0]], c="#0b7285", s=42, marker="s", zorder=5)
        ax.scatter([maze.goal[1]], [maze.goal[0]], c="#0C4317", s=48, marker="D", zorder=5)
        ax.set_title(
            f"{title} | cost={res.cost}\n"
            f"expanded={res.expanded_nodes} | time={res.runtime_s * 1000:.2f} ms",
            fontsize=9.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(f"{suptitle} on {maze.name} (blue=expanded, magenta=path)", fontsize=11, y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path)
    plt.close(fig)


def plot_search_expansion_demo(maze: MazeInstance, out_path: str) -> None:
    """Side-by-side visualization of nodes expanded by UCS, A* (Manhattan), and GBFS."""
    panels = [
        ("UCS (h=0)", ucs(maze.grid, maze.start, maze.goal, record_expanded=True)),
        ("A* (Manhattan)", astar(maze.grid, maze.start, maze.goal, heuristic="manhattan", record_expanded=True)),
        ("GBFS (Manhattan)", gbfs(maze.grid, maze.start, maze.goal, heuristic="manhattan", record_expanded=True)),
    ]
    draw_expansion_panels(maze, panels, "Expanded Nodes Comparison (Algorithms)", out_path)


def plot_heuristics_expansion_demo(maze: MazeInstance, out_path: str) -> None:
    """Side-by-side visualization of nodes expanded by UCS and A* across the three heuristics."""
    panels = [
        ("UCS (h=0)", ucs(maze.grid, maze.start, maze.goal, record_expanded=True)),
        ("A* (Chebyshev)", astar(maze.grid, maze.start, maze.goal, heuristic="chebyshev", record_expanded=True)),
        ("A* (Euclidean)", astar(maze.grid, maze.start, maze.goal, heuristic="euclidean", record_expanded=True)),
        ("A* (Manhattan)", astar(maze.grid, maze.start, maze.goal, heuristic="manhattan", record_expanded=True)),
    ]
    draw_expansion_panels(maze, panels, "Expanded Nodes Comparison (Heuristics)", out_path)


def run_search_benchmarks(
    suite: List[MazeInstance],
    out_dir: str,
    mazes_dir: str,
    seeds: Tuple[int, ...],
    demo_maze: MazeInstance
) -> pd.DataFrame:
    algos = [("astar", astar), ("ucs", ucs), ("gbfs", gbfs)]
    rows = []

    print(f"\n=== [1/4] Search Algorithms Benchmark ({len(suite)} mazes) ===")
    for inst in suite:
        # Save OGBench-sized examples + reference for reproducibility / MuJoCo export
        if max(inst.height, inst.width) <= 16 and inst.seed in (0, seeds[0]):
            save_maze_json(inst, os.path.join(mazes_dir, f"{inst.name}.json"))

        res_map = {}
        for name, fn in algos:
            res = fn(inst.grid, inst.start, inst.goal)
            valid, vmsg = (
                validate_plan(inst.grid, inst.start, inst.goal, res.actions)
                if res.found
                else (False, "NO_PLAN")
            )
            res_map[name] = (res, valid, vmsg)

        opt_cost = res_map["astar"][0].cost
        assert res_map["ucs"][0].cost == opt_cost, (
            f"Optimality mismatch on {inst.name}: A*={opt_cost}, UCS={res_map['ucs'][0].cost}"
        )

        for name, _ in algos:
            res, valid, vmsg = res_map[name]
            rows.append({
                "maze": inst.name,
                "size_label": f"{inst.height}x{inst.width}",
                "height": inst.height,
                "width": inst.width,
                "num_cells": inst.height * inst.width,
                "seed": inst.seed,
                "num_cycles": inst.num_cycles,
                "algorithm": name,
                "found": res.found,
                "valid": valid,
                "valid_status": vmsg,
                "cost": res.cost,
                "optimal_cost": opt_cost,
                "subopt_gap": (res.cost - opt_cost) if (res.found and opt_cost is not None) else None,
                "expanded_nodes": res.expanded_nodes,
                "generated_nodes": res.generated_nodes,
                "runtime_ms": round(res.runtime_s * 1000.0, 4)
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "search_results.csv"), index=False)

    summary = (
        df.groupby(["height", "width", "size_label", "algorithm"])
        .agg(
            instances=("found", "count"),
            solved=("found", "sum"),
            valid=("valid", "sum"),
            avg_cost=("cost", "mean"),
            avg_opt_cost=("optimal_cost", "mean"),
            avg_subopt_gap=("subopt_gap", "mean"),
            avg_expanded=("expanded_nodes", "mean"),
            avg_runtime_ms=("runtime_ms", "mean")
        ).reset_index()
    )
    summary.to_csv(os.path.join(out_dir, "search_summary.csv"), index=False)
    gbfs_df = df[df["algorithm"] == "gbfs"]
    print(f"GBFS suboptimal instances: {(gbfs_df['subopt_gap'] > 0).sum()} / {len(gbfs_df)}")

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    plot_df = df[df["maze"] != "ref_9x9"].copy()
    size_order = ordered_sizes(plot_df)
    plot_df["size_label"] = pd.Categorical(plot_df["size_label"], categories=size_order, ordered=True)
    palette = {"astar": "#172d73", "ucs": "#495057", "gbfs": "#d670be"}
    labels = {"astar": "A* (Manhattan)", "ucs": "UCS (h=0)", "gbfs": "GBFS (Manhattan)"}
    col_order = ["ucs", "astar", "gbfs"]

    # 1. Expanded nodes (log scale)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    exp_grp = plot_df.groupby(["size_label", "algorithm"], observed=False)["expanded_nodes"].mean().unstack()
    exp_grp = exp_grp[[c for c in col_order if c in exp_grp.columns]]
    exp_grp.rename(columns=labels).plot(
        kind="bar", ax=ax, color=[palette[c] for c in exp_grp.columns], edgecolor="black", linewidth=0.6
    )
    ax.set_yscale("log")
    ax.set_ylabel("Average expanded nodes (log scale)")
    ax.set_xlabel("Maze size (H x W)")
    ax.set_title("Search Algorithms")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Algorithm", frameon=True)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "search_expanded_nodes.png"))
    plt.close()

    # 2. Runtime (log scale)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    time_grp = plot_df.groupby(["size_label", "algorithm"], observed=False)["runtime_ms"].mean().unstack()
    time_grp = time_grp[[c for c in col_order if c in time_grp.columns]]
    time_grp.rename(columns=labels).plot(
        kind="bar", ax=ax, color=[palette[c] for c in time_grp.columns], edgecolor="black", linewidth=0.6
    )
    ax.set_yscale("log")
    ax.set_ylabel("Average runtime [ms] (log scale)")
    ax.set_xlabel("Maze size (H x W)")
    ax.set_title("Search Algorithms")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Algorithm", frameon=True)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "search_runtime_ms.png"))
    plt.close()

    # 3. Path cost comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    cost_grp = plot_df.groupby(["size_label", "algorithm"], observed=False)["cost"].mean().unstack()
    cost_grp = cost_grp[[c for c in col_order if c in cost_grp.columns]]
    cost_grp.rename(columns=labels).plot(
        kind="bar", ax=ax, color=[palette[c] for c in cost_grp.columns], edgecolor="black", linewidth=0.6
    )
    ax.set_ylabel("# Moves")
    ax.set_xlabel("Maze size (H x W)")
    ax.set_title("Average Path Cost ")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Algorithm", frameon=True)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "search_path_cost.png"))
    plt.close()

    # 4. Visual expansion overlay on representative 25x25 maze
    plot_search_expansion_demo(demo_maze, os.path.join(plots_dir, "search_expansion_demo_25x25.png"))

    return df


def run_heuristics_benchmarks(
    suite: List[MazeInstance],
    out_dir: str,
    demo_maze: MazeInstance
) -> pd.DataFrame:
    missing = [h for h in HEURISTIC_ORDER if h not in HEURISTICS]
    if missing:
        raise ValueError(f"Heuristics missing from search.HEURISTICS: {missing}")

    rows = []
    print(f"\n=== [2/4] Heuristics Comparison Benchmark (A* + UCS baseline, {len(suite)} mazes) ===")
    for inst in suite:
        res_ucs = ucs(inst.grid, inst.start, inst.goal)
        ucs_valid, ucs_vmsg = (
            validate_plan(inst.grid, inst.start, inst.goal, res_ucs.actions)
            if res_ucs.found
            else (False, "NO_PLAN")
        )
        opt_cost = res_ucs.cost
        ucs_exp = res_ucs.expanded_nodes

        rows.append({
            "maze": inst.name,
            "size_label": f"{inst.height}x{inst.width}",
            "height": inst.height,
            "width": inst.width,
            "num_cells": inst.height * inst.width,
            "seed": inst.seed,
            "num_cycles": inst.num_cycles,
            "config": "ucs",
            "found": res_ucs.found,
            "valid": ucs_valid,
            "valid_status": ucs_vmsg,
            "cost": res_ucs.cost,
            "optimal_cost": opt_cost,
            "expanded_nodes": res_ucs.expanded_nodes,
            "generated_nodes": res_ucs.generated_nodes,
            "exp_pct_of_ucs": 100.0 if ucs_exp > 0 else None,
            "runtime_ms": round(res_ucs.runtime_s * 1000.0, 4)
        })

        for h_name in HEURISTIC_ORDER:
            res = astar(inst.grid, inst.start, inst.goal, heuristic=h_name)
            valid, vmsg = (
                validate_plan(inst.grid, inst.start, inst.goal, res.actions)
                if res.found
                else (False, "NO_PLAN")
            )
            assert res.cost == opt_cost, (
                f"Optimality mismatch on {inst.name} with {h_name}: cost={res.cost}, UCS={opt_cost}"
            )
            rows.append({
                "maze": inst.name,
                "size_label": f"{inst.height}x{inst.width}",
                "height": inst.height,
                "width": inst.width,
                "num_cells": inst.height * inst.width,
                "seed": inst.seed,
                "num_cycles": inst.num_cycles,
                "config": h_name,
                "found": res.found,
                "valid": valid,
                "valid_status": vmsg,
                "cost": res.cost,
                "optimal_cost": opt_cost,
                "expanded_nodes": res.expanded_nodes,
                "generated_nodes": res.generated_nodes,
                "exp_pct_of_ucs": (100.0 * res.expanded_nodes / ucs_exp) if ucs_exp > 0 else None,
                "runtime_ms": round(res.runtime_s * 1000.0, 4)
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "heuristics_results.csv"), index=False)

    summary = (
        df.groupby(["height", "width", "size_label", "config"])
        .agg(
            instances=("found", "count"),
            solved=("found", "sum"),
            valid=("valid", "sum"),
            avg_cost=("cost", "mean"),
            avg_expanded=("expanded_nodes", "mean"),
            avg_generated=("generated_nodes", "mean"),
            avg_exp_pct_of_ucs=("exp_pct_of_ucs", "mean"),
            avg_runtime_ms=("runtime_ms", "mean")
        ).reset_index()
    )
    summary.to_csv(os.path.join(out_dir, "heuristics_summary.csv"), index=False)

    largest = summary[summary["size_label"] == "100x100"].set_index("config")
    if not largest.empty:
        print(
            "Mean expanded nodes @ 100x100 -> "
            + " | ".join(
                f"{cfg}: {largest.loc[cfg, 'avg_expanded']:.1f} ({largest.loc[cfg, 'avg_exp_pct_of_ucs']:.1f}% of UCS)"
                for cfg in ("manhattan", "euclidean", "chebyshev", "ucs")
                if cfg in largest.index
            )
        )

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    plot_df = df[df["maze"] != "ref_9x9"].copy()
    size_order = ordered_sizes(plot_df)
    plot_df["size_label"] = pd.Categorical(plot_df["size_label"], categories=size_order, ordered=True)

    palette = {
        "ucs": "#495057",
        "chebyshev": "#e689e3",
        "euclidean": "#0e472d",
        "manhattan": "#172d73",
    }
    labels = {
        "ucs": "UCS (h=0)",
        "chebyshev": "A* (Chebyshev)",
        "euclidean": "A* (Euclidean)",
        "manhattan": "A* (Manhattan)"
    }
    col_order = ["ucs", "chebyshev", "euclidean", "manhattan"]

    # 1. Expanded nodes (log scale)
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    exp_grp = plot_df.groupby(["size_label", "config"], observed=False)["expanded_nodes"].mean().unstack()
    exp_grp = exp_grp[[c for c in col_order if c in exp_grp.columns]]
    exp_grp.rename(columns=labels).plot(
        kind="bar", ax=ax, color=[palette[c] for c in exp_grp.columns], edgecolor="black", linewidth=0.6
    )
    ax.set_yscale("log")
    ax.set_ylabel("Average expanded nodes (log scale)")
    ax.set_xlabel("Maze size (H x W)")
    ax.set_title("A* Heuristics Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Configuration", frameon=True)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "heuristics_expanded_nodes.png"))
    plt.close()

    # 2. Expanded nodes as % of UCS (linear scale — highlights dominance clearly)
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    pct_order = list(HEURISTIC_ORDER)
    pct_grp = plot_df.groupby(["size_label", "config"], observed=False)["exp_pct_of_ucs"].mean().unstack()
    pct_grp = pct_grp[[c for c in pct_order if c in pct_grp.columns]]
    pct_grp.rename(columns=labels).plot(
        kind="bar", ax=ax, color=[palette[c] for c in pct_grp.columns], edgecolor="black", linewidth=0.6
    )
    ax.axhline(100.0, color=palette["ucs"], linestyle="--", linewidth=1.2, label="UCS baseline (100%)")
    ax.set_ylim(0, 125)
    ax.set_ylabel("Expanded nodes (% of UCS)")
    ax.set_xlabel("Maze size (H x W)")
    ax.set_title("A* Heuristics Efficiency")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title=None, loc="upper center", ncol=4, frameon=True, fontsize=8.8)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "heuristics_pct_of_ucs.png"))
    plt.close()

    # 3. Runtime (log scale)
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    time_grp = plot_df.groupby(["size_label", "config"], observed=False)["runtime_ms"].mean().unstack()
    time_grp = time_grp[[c for c in col_order if c in time_grp.columns]]
    time_grp.rename(columns=labels).plot(
        kind="bar", ax=ax, color=[palette[c] for c in time_grp.columns], edgecolor="black", linewidth=0.6
    )
    ax.set_yscale("log")
    ax.set_ylabel("Average runtime [ms] (log scale)")
    ax.set_xlabel("Maze size (H x W)")
    ax.set_title("A* Heuristics Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Configuration", frameon=True)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "heuristics_runtime_ms.png"))
    plt.close()

    # 4. Visual 4-panel expansion overlay on the exact same 25x25 maze
    plot_heuristics_expansion_demo(demo_maze, os.path.join(plots_dir, "heuristics_expansion_demo_25x25.png"))

    return df


def run_online_known_benchmarks(
    out_dir: str,
    seeds: Tuple[int, ...],
    loop_prob: float
) -> pd.DataFrame:
    og_sizes = [(8, 8), (9, 9), (10, 10), (12, 16)]
    slip_probs = (0.0, 0.1, 0.2, 0.3)
    rows = []

    print("\n=== [3/4] Online Known-Maze Execution Benchmark ===")
    for h, w in og_sizes:
        for sp in slip_probs:
            for seed in seeds:
                maze = gen_maze(h, w, seed=seed, loop_prob=loop_prob)
                rep = run_online_navigation(
                    maze=maze,
                    unknown_maze=False,
                    slip_prob=sp,
                    seed=1000 + seed + int(sp * 100)
                )
                rows.append({
                    "maze": maze.name,
                    "size_label": f"{h}x{w}",
                    "height": h,
                    "width": w,
                    "seed": seed,
                    "slip_prob": sp,
                    "success": rep["success"],
                    "first_plan_len": rep["first_plan_len"],
                    "executed_actions": rep["executed_actions"],
                    "ratio_vs_first_plan": rep["ratio_vs_first_plan"],
                    "replans": rep["replans"],
                    "planning_time_ms": round(rep["total_planning_time_s"] * 1000.0, 4)
                })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "online_known_results.csv"), index=False)

    summary = (
        df.groupby(["height", "width", "size_label", "slip_prob"])
        .agg(
            runs=("success", "count"),
            success_rate=("success", "mean"),
            avg_first_plan=("first_plan_len", "mean"),
            avg_executed=("executed_actions", "mean"),
            avg_ratio=("ratio_vs_first_plan", "mean"),
            avg_replans=("replans", "mean")
        ).reset_index()
    )
    summary.to_csv(os.path.join(out_dir, "online_known_summary.csv"), index=False)

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    size_order = ordered_sizes(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    line_colors = ["#172d73", "#0e472d", "#894595", "#d670be"]
    for i, sl in enumerate(size_order):
        sub = summary[summary["size_label"] == sl].sort_values("slip_prob")
        color = line_colors[i % len(line_colors)]
        ax1.plot(sub["slip_prob"], sub["avg_ratio"], marker="o", linewidth=2.0, color=color, label=sl)
        ax2.plot(sub["slip_prob"], sub["avg_replans"], marker="s", linewidth=2.0, color=color, label=sl)
    ax1.set_xlabel("Slip / drift probability")
    ax1.set_ylabel("Executed actions / first plan length")
    ax1.set_title("Execution Overhead vs Slip Probability")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(title="Maze size", frameon=True)

    ax2.set_xlabel("Slip / drift probability")
    ax2.set_ylabel("Average number of replans")
    ax2.set_title("Replans vs Slip Probability")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(title="Maze size", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "online_known_slip.png"))
    plt.close()

    return df


def run_unknown_maze_benchmarks(
    out_dir: str,
    seeds: Tuple[int, ...],
    loop_prob: float,
    sensor_mode: str
) -> pd.DataFrame:
    sizes = [(8, 8), (9, 9), (10, 10), (12, 16), (25, 25), (50, 50)]
    rows = []

    print(f"\n=== [4/4] Unknown-Maze Navigation Benchmark (sensor={sensor_mode}) ===")
    for h, w in sizes:
        for seed in seeds:
            maze = gen_maze(h, w, seed=seed, loop_prob=loop_prob)
            rep = run_online_navigation(
                maze=maze,
                unknown_maze=True,
                slip_prob=0.0,
                sensor_mode=sensor_mode,
                seed=seed
            )
            rows.append({
                "maze": maze.name,
                "size_label": f"{h}x{w}",
                "height": h,
                "width": w,
                "seed": seed,
                "success": rep["success"],
                "optimal_known_len": rep["optimal_known_len"],
                "travelled_len": rep["executed_actions"],
                "extra_steps": (
                    rep["executed_actions"] - rep["optimal_known_len"]
                    if (rep["success"] and rep["optimal_known_len"] is not None)
                    else None
                ),
                "stretch_vs_optimal": rep["stretch_vs_optimal"],
                "replans": rep["replans"],
                "planning_time_ms": round(rep["total_planning_time_s"] * 1000.0, 4)
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "unknown_maze_results.csv"), index=False)

    summary = (
        df.groupby(["height", "width", "size_label"])
        .agg(
            runs=("success", "count"),
            success_rate=("success", "mean"),
            avg_opt_known=("optimal_known_len", "mean"),
            avg_travelled=("travelled_len", "mean"),
            avg_stretch=("stretch_vs_optimal", "mean"),
            avg_replans=("replans", "mean"),
            avg_plan_time_ms=("planning_time_ms", "mean")
        ).reset_index()
    )
    summary.to_csv(os.path.join(out_dir, "unknown_maze_summary.csv"), index=False)

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    size_order = ordered_sizes(df)
    summary_ord = summary.set_index("size_label").loc[size_order].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    x = np.arange(len(size_order))
    w_bar = 0.36
    ax1.bar(
        x - w_bar / 2, summary_ord["avg_opt_known"], width=w_bar,
        label="Shortest path (known)", color="#104C1C", edgecolor="black", linewidth=0.6
    )
    ax1.bar(
        x + w_bar / 2, summary_ord["avg_travelled"], width=w_bar,
        label="Travelled (unknown)", color="#894595", edgecolor="black", linewidth=0.6
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(size_order)
    ax1.set_xlabel("Maze size (H x W)")
    ax1.set_ylabel("Average path length")
    ax1.set_title("Unknown Maze vs Known Shortest Path")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(frameon=True)

    ax2.bar(x, summary_ord["avg_replans"], color="#172d73", edgecolor="black", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(size_order)
    ax2.set_xlabel("Maze size (H x W)")
    ax2.set_ylabel("Average number of replans")
    ax2.set_title("Replans in Unknown Maze vs Maze Size")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "unknown_maze_comparison.png"))
    plt.close()

    # Representative trajectory visualization (12x16 OGBench-scale maze)
    demo_maze = gen_maze(12, 16, seed=seeds[0], loop_prob=loop_prob)
    demo_rep = run_online_navigation(demo_maze, unknown_maze=True, sensor_mode=sensor_mode, seed=seeds[0])
    plot_trajectory(demo_maze, demo_rep, os.path.join(plots_dir, "unknown_maze_demo_12x16.png"))

    return df


def main():
    parser = argparse.ArgumentParser(description="Benchmark suite for Task 2 AI (Maze Navigation)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--loop-prob", type=float, default=0.20)
    parser.add_argument("--sensor-mode", type=str, default="cardinal", choices=["cardinal", "moore"])
    parser.add_argument("--out-dir", type=str, default="benchmarks_maze")
    parser.add_argument("--mazes-dir", type=str, default="mazes")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.mazes_dir, exist_ok=True)

    seeds = tuple(args.seeds)
    suite = build_maze_suite(seeds, args.loop_prob)
    demo_maze = gen_maze(25, 25, seed=seeds[0], loop_prob=args.loop_prob)

    run_search_benchmarks(suite, args.out_dir, args.mazes_dir, seeds, demo_maze)
    run_heuristics_benchmarks(suite, args.out_dir, demo_maze)
    run_online_known_benchmarks(args.out_dir, seeds, args.loop_prob)
    run_unknown_maze_benchmarks(args.out_dir, seeds, args.loop_prob, args.sensor_mode)

    print(f"\n=== COMPLETED ===")
    print(f"CSV summaries & results : {args.out_dir}/")
    print(f"Plots                   : {args.out_dir}/plots/")
    print(f"Saved sample mazes      : {args.mazes_dir}/")


if __name__ == "__main__":
    main()