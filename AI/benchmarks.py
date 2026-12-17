import argparse
import csv
import os
import re
import time
import warnings
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import unified_planning as up
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, PlanValidator

# Disable verbose Unified Planning engine credits
up.shortcuts.get_environment().credits_stream = None
warnings.filterwarnings("ignore")

from generate_problems import (
    DIRS,
    LEFT_OF,
    RIGHT_OF,
    SokobanInstance,
    generate_instance,
    get_reference_instance,
    write_layout_json,
    write_pddl_problem
)


def count_turns(d_from: str, d_to: str) -> int:
    """Minimum number of 90-degree turns required to change from d_from to d_to."""
    if d_from == d_to:
        return 0
    if LEFT_OF[d_from] == d_to or RIGHT_OF[d_from] == d_to:
        return 1
    return 2


def compute_model_a_with_turns(plan_actions, initial_facing: str) -> Tuple[int, int]:
    """
    Translates a Model A plan into Model B by inserting minimum turns.
    Returns: (total_cost_A_with_turns, number_of_turns_added).
    """
    facing = initial_facing
    turns_added = 0
    for act in plan_actions:
        name = act.action.name
        params = [str(p) for p in act.actual_parameters]
        # move(from, to, d) -> d = params[2]
        # push(rpos, bpos, tpos, d, b) -> d = params[3]
        # push-remove(rpos, bpos, tpos, d, b) -> d = params[3]
        if name == "move":
            d = params[2]
        elif name in ("push", "push-remove"):
            d = params[3]
        else:
            continue
        turns_added += count_turns(facing, d)
        facing = d
    return len(plan_actions) + turns_added, turns_added


def extract_expanded_states(result) -> Optional[int]:
    """
    Attempts to extract the number of expanded states from Fast Downward logs
    captured by Unified Planning (result.log_messages).
    """
    if not hasattr(result, "log_messages") or not result.log_messages:
        return None
    text = "\n".join(str(m.message) for m in result.log_messages)
    # Typical Fast Downward pattern: "Expanded 1234 state(s)."
    matches = re.findall(r"Expanded\s+(\d+)\s+state", text)
    if matches:
        return int(matches[-1])
    return None


def run_single_solve(
    domain_path: str,
    problem_path: str,
    planner_name: str,
    timeout: float,
    memory_limit_mb: Optional[int] = None
) -> Dict:
    """Runs a single solve followed by independent plan validation."""
    reader = PDDLReader()
    problem = reader.parse_problem(domain_path, problem_path)

    planner_kwargs = {"name": planner_name}
    t0 = time.perf_counter()
    result = None
    error_msg = ""
    try:
        with OneshotPlanner(**planner_kwargs) as planner:
            result = planner.solve(problem, timeout=timeout)
    except Exception as e:
        error_msg = str(e)
    elapsed = time.perf_counter() - t0

    if result is None or result.plan is None:
        status_str = str(result.status.name) if (result and hasattr(result, "status")) else "ERROR"
        return {
            "solved": False,
            "status": status_str,
            "cost": None,
            "time_s": round(elapsed, 4),
            "valid": False,
            "expanded_states": extract_expanded_states(result) if result else None,
            "actions": None,
            "error": error_msg,
        }

    actions = result.plan.actions
    cost = len(actions)
    expanded = extract_expanded_states(result)

    # Independent validation
    valid = False
    try:
        with PlanValidator(name="sequential_plan_validator") as validator:
            val_res = validator.validate(problem, result.plan)
            valid = "VALID" in str(val_res.status).upper()
    except Exception:
        valid = False

    return {
        "solved": True,
        "status": str(result.status.name),
        "cost": cost,
        "time_s": round(elapsed, 4),
        "valid": valid,
        "expanded_states": expanded,
        "actions": actions,
        "error": ""
    }


def build_benchmark_suite(include_large: bool = False, seeds: Tuple[int, ...] = (1, 2, 3)) -> List[SokobanInstance]:
    """Builds the benchmark instance suite of increasing difficulty."""
    suite: List[SokobanInstance] = [get_reference_instance()]

    configs = [
        # (width, height, scenario, boxes)
        (5, 5, 1, 1),
        (5, 5, 2, 2),
        (5, 5, 3, 2),
        (7, 7, 1, 1),
        (7, 7, 2, 2),
        (7, 7, 2, 3),
        (7, 7, 3, 2),
        (7, 7, 3, 3),
        (10, 10, 1, 1),
        (10, 10, 2, 2),
        (10, 10, 2, 3),
        (10, 10, 3, 2),
        (10, 10, 3, 3)
    ]
    if include_large:
        configs.extend([
            (15, 15, 1, 1),
            (15, 15, 3, 2),
            (15, 15, 3, 3)
        ])

    for w, h, scen, boxes in configs:
        for seed in seeds:
            try:
                inst = generate_instance(
                    width=w,
                    height=h,
                    scenario=scen,
                    num_boxes=boxes,
                    seed=seed
                )
                suite.append(inst)
            except Exception as e:
                print(f"[SKIP] Unable to generate {w}x{h} s={scen} b={boxes} seed={seed}: {e}")

    return suite


def generate_plots(df: pd.DataFrame, out_dir: str) -> None:
    """Generates the main plots for the PDF report."""
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # Readable label for each (model, planner) combination
    df["config"] = df["model"].str.upper() + " | " + df["planner"].replace(
        {"fast-downward-opt": "Opt (LM-cut)", "fast-downward": "Sat (LAMA-first)"}
    )
    configs = sorted(df["config"].unique())
    palette = {
        "A | Opt (LM-cut)": "#172d73",
        "A | Sat (LAMA-first)": "#648abd",
        "B | Opt (LM-cut)": "#0c4e32",
        "B | Sat (LAMA-first)": "#a764ad",
    }

    # 1. Success rate (Solved Instances) by map size
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped = df.groupby(["map_size", "config"])["solved"].mean().unstack() * 100.0
    grouped.plot(
        kind="bar",
        ax=ax,
        color=[palette.get(c, None) for c in grouped.columns],
        edgecolor="black",
        linewidth=0.6
    )
    ax.set_ylabel("Solved instances (%)")
    ax.set_xlabel("Map size")
    ax.set_title("Percentage of solved instances")
    ax.set_ylim(0, 108)
    ax.legend(title="Configuration", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "solved_instances.png"))
    plt.close()

    # Filter only solved instances for cost, runtime, and expanded states
    solved_df = df[df["solved"]].copy()
    if solved_df.empty:
        return

    # 2. Average plan cost vs map size
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cost_grp = solved_df.groupby(["map_size", "config"])["cost"].mean().unstack()
    cost_grp.plot(
        kind="bar",
        ax=ax,
        color=[palette.get(c, None) for c in cost_grp.columns],
        edgecolor="black",
        linewidth=0.6
    )
    ax.set_ylabel("Average plan cost (# actions)")
    ax.set_xlabel("Map size")
    ax.set_title("Model A vs B, Optimal vs Satisficing")
    ax.legend(title="Configuration", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plan_cost_comparison.png"))
    plt.close()

    # 3. Runtime (log scale) vs map size
    fig, ax = plt.subplots(figsize=(8, 4.5))
    time_grp = solved_df.groupby(["map_size", "config"])["time_s"].mean().unstack()
    time_grp.plot(
        kind="bar",
        ax=ax,
        color=[palette.get(c, None) for c in time_grp.columns],
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Average runtime [s] (log scale)")
    ax.set_xlabel("Map size")
    ax.set_title("Runtime as map size grows")
    ax.legend(title="Configuration", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "runtime_comparison.png"))
    plt.close()

    # 4. Expanded states (only if present in logs)
    exp_df = solved_df.dropna(subset=["expanded_states"])
    if not exp_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        exp_grp = exp_df.groupby(["map_size", "config"])["expanded_states"].mean().unstack()
        exp_grp.plot(
            kind="bar",
            ax=ax,
            color=[palette.get(c, None) for c in exp_grp.columns],
            edgecolor="black",
            linewidth=0.6
        )
        ax.set_yscale("log")
        ax.set_ylabel("Average expanded states (log scale)")
        ax.set_xlabel("Map size")
        ax.set_title("Model A vs B, Optimal vs Satisficing")
        ax.legend(title="Configuration", frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "expanded_states.png"))
        plt.close()

    # 5. Comparison: (A_opt + turns) vs B_opt
    comp_df = solved_df[solved_df["planner"] == "fast-downward-opt"]
    a_opt = comp_df[(comp_df["model"] == "a") & comp_df["a_plus_turns_cost"].notna()].set_index("instance")
    b_opt = comp_df[comp_df["model"] == "b"].set_index("instance")
    common = a_opt.index.intersection(b_opt.index)
    if len(common) > 0:
        x = np.arange(len(common))
        width = 0.36
        fig, ax = plt.subplots(figsize=(max(8, len(common) * 0.6), 4.5))
        ax.bar(x - width / 2, a_opt.loc[common, "a_plus_turns_cost"], width, label="A* optimal + turns", color="#1f77b4", edgecolor="black", linewidth=0.5)
        ax.bar(x + width / 2, b_opt.loc[common, "cost"], width, label="B* optimal", color="#7E1313", edgecolor="black", linewidth=0.5)
        ax.set_ylabel("Number of actions in Model B")
        ax.set_title("Comparison of the models")
        ax.set_xticks(x)
        ax.set_xticklabels(list(common), rotation=45, ha="right", fontsize=8)
        ax.legend(frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "a_plus_turns_vs_b_opt.png"))
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Benchmark AI Task 1 (Sokoban)")
    parser.add_argument("--domain-a", type=str, default="sokoban_model_a.pddl")
    parser.add_argument("--domain-b", type=str, default="sokoban_model_b.pddl")
    parser.add_argument("--timeout", type=float, default=30.0, help="Time limit [s] per single instance/planner")
    parser.add_argument("--out-dir", type=str, default="benchmarks")
    parser.add_argument("--problems-dir", type=str, default="problems_bench")
    parser.add_argument("--large", action="store_true", help="Also include 15x15 maps")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.problems_dir, exist_ok=True)
    plots_dir = os.path.join(args.out_dir, "plots")

    suite = build_benchmark_suite(include_large=args.large, seeds=tuple(args.seeds))
    planners = ["fast-downward-opt", "fast-downward"]
    rows = []

    print(f"Starting benchmark on {len(suite)} instances (timeout={args.timeout}s)...")
    for idx, inst in enumerate(suite, 1):
        pddl_a = os.path.join(args.problems_dir, f"{inst.name}_model_a.pddl")
        pddl_b = os.path.join(args.problems_dir, f"{inst.name}_model_b.pddl")
        layout_json = os.path.join(args.problems_dir, f"{inst.name}_layout.json")

        write_pddl_problem(inst, "a", pddl_a)
        write_pddl_problem(inst, "b", pddl_b)
        write_layout_json(inst, layout_json)

        print(f"\n[{idx}/{len(suite)}] {inst.name} (map={inst.width}x{inst.height}, s={inst.scenario}, boxes={len(inst.boxes)})")

        for model, dom, prob in [("a", args.domain_a, pddl_a), ("b", args.domain_b, pddl_b)]:
            for planner_name in planners:
                res = run_single_solve(dom, prob, planner_name, timeout=args.timeout)

                a_plus_turns = None
                turns_added = None
                if model == "a" and res["solved"] and res["actions"] is not None:
                    a_plus_turns, turns_added = compute_model_a_with_turns(res["actions"], inst.robot_facing)

                row = {
                    "instance": inst.name,
                    "map_size": f"{inst.width}x{inst.height}",
                    "width": inst.width,
                    "scenario": inst.scenario,
                    "num_boxes": len(inst.boxes),
                    "seed": inst.seed,
                    "model": model,
                    "planner": planner_name,
                    "timeout_s": args.timeout,
                    "solved": res["solved"],
                    "status": res["status"],
                    "valid": res["valid"],
                    "cost": res["cost"],
                    "a_plus_turns_cost": a_plus_turns,
                    "turns_added": turns_added,
                    "time_s": res["time_s"],
                    "expanded_states": res["expanded_states"]
                }
                rows.append(row)

                status_lbl = f"OK cost={res['cost']} valid={res['valid']} t={res['time_s']:.3f}s" if res["solved"] else f"FAIL ({res['status']}) t={res['time_s']:.3f}s"
                if a_plus_turns is not None:
                    status_lbl += f" | A+turns={a_plus_turns}"
                print(f"  Model {model.upper()} | {planner_name:17s} -> {status_lbl}")

    # Save raw CSV
    csv_path = os.path.join(args.out_dir, "results.csv")
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    # Save summary CSV
    summary_path = os.path.join(args.out_dir, "summary.csv")
    summary = (
        df.groupby(["map_size", "scenario", "num_boxes", "model", "planner"])
        .agg(
            instances=("solved", "count"),
            solved_count=("solved", "sum"),
            valid_count=("valid", "sum"),
            avg_cost=("cost", "mean"),
            avg_time_s=("time_s", "mean"),
            avg_expanded=("expanded_states", "mean")
        )
        .reset_index()
    )
    summary.to_csv(summary_path, index=False)

    # Generate plots
    generate_plots(df, plots_dir)

    print("\n=== COMPLETED ===")
    print(f"Full data : {csv_path}")
    print(f"Summary   : {summary_path}")
    print(f"Plots     : {plots_dir}")


if __name__ == "__main__":
    main()