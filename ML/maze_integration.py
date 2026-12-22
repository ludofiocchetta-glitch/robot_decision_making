import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent          
ROOT_DIR = THIS_DIR.parent                         
AI_DIR = ROOT_DIR / "AI"                           
ML_DIR = THIS_DIR                                   

for p in (AI_DIR, ML_DIR):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gen_maze import gen_maze, get_reference_maze
from online_nav import MuJoCoAntAdapter, run_online_navigation


def resolve_policy_path(ml_dir: Path, filename: str) -> Path:
    for candidate in (ml_dir / filename, ml_dir / "checkpoints" / filename):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Policy '{filename}' non trovata in {ml_dir} o {ml_dir / 'checkpoints'}")


def plot_continuous_maze(maze, report: dict, out_path: Path, cell_size: float = 1.0) -> None:
    """Sovrappone la traiettoria continua (x,y) di MuJoCo allo shortest path discreto A*."""
    true_arr = np.asarray(maze.grid, dtype=float)
    opt_path = report["optimal_known_path"]
    mm = report.get("mujoco_metrics", {})
    cont_xy = np.asarray(mm.get("continuous_trajectory", []), dtype=float)

    has_bel = report.get("unknown_maze") and report.get("belief_grid") is not None
    fig, axes = plt.subplots(1, 2 if has_bel else 1, figsize=(11.6, 5.2) if has_bel else (6.4, 5.6), dpi=150)
    axes_list = list(axes) if has_bel else [axes]

    def draw_overlays(ax):
        if opt_path:
            ax.plot(
                [p[1] for p in opt_path], [p[0] for p in opt_path],
                color="#10471b", linewidth=2.2, linestyle="--",
                label=f"A* opt ({report['optimal_known_len']} steps)",
            )
        if len(cont_xy) > 0:
            rows_f = (maze.height - 1) / 2.0 - cont_xy[:, 0] / cell_size
            cols_f = (maze.width - 1) / 2.0 - cont_xy[:, 1] / cell_size
            ax.plot(
                cols_f, rows_f,
                color="#4900bf", linewidth=1.8, alpha=0.92,
                label=f"Ant ({report['executed_actions']} acts, {mm.get('continuous_dist_m', 0):.2f} m)",
            )
        ax.scatter([maze.start[1]], [maze.start[0]], c="#0b7285", s=90, marker="s", zorder=5, label="Start")
        ax.scatter([maze.goal[1]], [maze.goal[0]], c="#187318", s=95, marker="D", zorder=5, label="Goal")
        ax.set_xticks([])
        ax.set_yticks([])

    axes_list[0].imshow(true_arr, cmap=mcolors.ListedColormap(["#f7f7f7", "#3d3d3d"]), vmin=0, vmax=1)
    draw_overlays(axes_list[0])
    mode_lbl = "Unknown Maze" if report["unknown_maze"] else "Known Maze"
    axes_list[0].set_title(
        f"{maze.name} — {mode_lbl}\n"
        f"ok={report['success']} | replans={report['replans']} | "
        f"wall_coll={mm.get('wall_collision_actions', 0)} | t={mm.get('total_sim_time_s', 0):.1f}s"
    )
    axes_list[0].legend(loc="best", fontsize=8, frameon=True)

    if has_bel:
        bel_arr = np.asarray(report["belief_grid"], dtype=float)
        axes_list[1].imshow(bel_arr, cmap=mcolors.ListedColormap(["#51729b", "#ffffff", "#3d3d3d"]), vmin=-1, vmax=1)
        draw_overlays(axes_list[1])
        axes_list[1].set_title("Mappa scoperta (blu=ignota, bianca=libera, grigia=muro)")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=str, default="best_walk_tune_policy.pt")
    parser.add_argument("--out-dir", type=str, default=str(THIS_DIR / "results_ai_ml_maze"))
    parser.add_argument("--loop-prob", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sensor-mode", type=str, default="cardinal", choices=["cardinal", "moore"])
    parser.add_argument("--camera", type=str, default="top_down", choices=["top_down", "track"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_path = resolve_policy_path(ML_DIR, args.policy)
    print(f"Using policy: {policy_path}")

    mazes = [
        get_reference_maze(),
        gen_maze(8, 8, seed=args.seed, loop_prob=args.loop_prob),
        gen_maze(9, 9, seed=args.seed, loop_prob=args.loop_prob),
        gen_maze(10, 10, seed=args.seed, loop_prob=args.loop_prob),
        gen_maze(12, 16, seed=args.seed, loop_prob=args.loop_prob)
    ]

    rows = []
    for maze in mazes:
        for unknown in (False, True):
            tag = f"{maze.name}_{'unknown' if unknown else 'known'}"
            # Saved video
            record_video = maze.name == "ref_9x9" or (maze.height, maze.width) == (12, 16)
            print(f"\n>>> Running {tag} (video={record_video}) ...")

            adapter = MuJoCoAntAdapter(
                maze=maze,
                policy_path=str(policy_path),
                ml_dir=str(ML_DIR),
                cell_size=1.0,
                action_duration=12.0,
                camera=args.camera,
                record_video=record_video
            )
            try:
                report = run_online_navigation(
                    maze=maze,
                    unknown_maze=unknown,
                    sensor_mode=args.sensor_mode,
                    save_log_path=str(out_dir / f"{tag}_log.json"),
                    verbose=True,
                    adapter=adapter
                )
                if record_video:
                    adapter.save_video(str(out_dir / f"{tag}.mp4"))
                plot_continuous_maze(maze, report, out_dir / f"{tag}_continuous.png")
            finally:
                adapter.close()

            mm = report.get("mujoco_metrics", {})
            rows.append({
                "maze": maze.name,
                "size": f"{maze.height}x{maze.width}",
                "mode": "unknown" if unknown else "known",
                "success": report["success"],
                "flipped": mm.get("flipped"),
                "opt_known_len": report["optimal_known_len"],
                "first_plan_len": report["first_plan_len"],
                "executed_actions": report["executed_actions"],
                "ratio_vs_first": report["ratio_vs_first_plan"],
                "stretch_vs_opt": report["stretch_vs_optimal"],
                "replans": report["replans"],
                "wall_coll_actions": mm.get("wall_collision_actions"),
                "continuous_dist_m": mm.get("continuous_dist_m"),
                "sim_time_s": mm.get("total_sim_time_s"),
                "stop_reason": report["stop_reason"]
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "integration_summary.csv", index=False)
    print("\n=== SUMMARY ===")
    print(df.to_string(index=False))
    print(f"\nSaved logs, plots, CSV and videos in {out_dir}")


if __name__ == "__main__":
    main()