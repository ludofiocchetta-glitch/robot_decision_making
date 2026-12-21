import os
os.environ.setdefault("MUJOCO_GL", "egl")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy as media
import mujoco
import numpy as np
import torch

from maze_train import CKPT_DIR, RESULTS_DIR, build_model
from maze_env import (  
    encode_state,
    load_ant_maze,
    reset_ant,
    run_action,
    set_target_marker
)

BASE_COLOR = "#65b1e8"
BEST_COLOR = "#4900bf"

# +X = north, +Y = west
DIRECTIONS = {
    "N": np.array([1.0, 0.0]),
    "W": np.array([0.0, 1.0]),
    "S": np.array([-1.0, 0.0]),
    "E": np.array([0.0, -1.0])
}


class WalkPolicyController:
    def __init__(self, ckpt_path: Path, device: torch.device):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.cfg = dict(ckpt["config"])
        self.name = self.cfg.get("name", ckpt_path.stem)
        self.device = device
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
        std = np.asarray(ckpt["std"], dtype=np.float32)
        self.std = np.where(np.abs(std) < 1e-8, 1.0, std)

        input_dim = int(ckpt.get("input_dim", self.mean.shape[0]))
        output_dim = int(ckpt.get("output_dim", 8))
        self.model = build_model(self.cfg, input_dim=input_dim, output_dim=output_dim).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def step(self, state, info) -> np.ndarray:
        x = (np.asarray(state, dtype=np.float32) - self.mean) / self.std
        x_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        act = self.model(x_t).squeeze(0).cpu().numpy()
        return np.clip(act, -1.0, 1.0)


def record_episode_frames(
    model, data, controller, target_xy, renderer,
    camera="top_down", duration=10.0, reach_tol=0.15, flip_up_z=0.2,
    fps=25, after_delay=0.5,
) -> list[np.ndarray]:
    """Mini helper for unify N/E/S/W in one MP4 without download 4 different files."""
    set_target_marker(model, data, target_xy)
    dt = model.opt.timestep
    sim_steps = max(1, int(round(duration / dt)))
    every = max(1, int(round(1.0 / (fps * dt))))
    frames = []

    for step in range(sim_steps):
        if step % every == 0:
            state, info = encode_state(model, data, target_xy)
            if info["target_dist"] <= reach_tol or state[5] < flip_up_z:
                break
            data.ctrl[:] = np.asarray(controller.step(state, info), dtype=float)
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render().copy())
        mujoco.mj_step(model, data)

    renderer.update_scene(data, camera=camera)
    frames.extend([renderer.render().copy()] * max(1, int(round(after_delay * fps))))
    return frames


def save_trajectories_plot(results: dict, cell_size: float, reach_tol: float, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 9.2))
    colors = [BASE_COLOR, BEST_COLOR]
    styles = ["--", "-"]

    for ax, d in zip(axes.flat, ("N", "E", "S", "W")):
        target_xy = DIRECTIONS[d] * cell_size
        # horizontal axis = East (-Y), vertical = North (+X)
        ax.add_patch(plt.Circle((-target_xy[1], target_xy[0]), reach_tol, color="#187318", alpha=0.22, label=f"Tol ({reach_tol} m)"))
        ax.scatter([0], [0], c="black", marker="x", s=70, zorder=5, label="Start")
        ax.scatter([-target_xy[1]], [target_xy[0]], c="#187318", marker="*", s=95, zorder=5)

        for idx, (label, data) in enumerate(results.items()):
            for ep in data["episodes"]:
                if ep["direction"] != d:
                    continue
                traj = np.asarray(ep["trajectory"])
                is_zero = abs(ep["yaw_deg"]) < 1e-6
                ax.plot(
                    -traj[:, 1], traj[:, 0],
                    color=colors[idx % 2], linestyle=styles[idx % 2],
                    linewidth=2.2 if is_zero else 1.1,
                    alpha=0.95 if is_zero else 0.4,
                    label=label if is_zero else None,
                )
        ax.set_title(f"Direction {d} (cell={cell_size} m)")
        ax.set_xlabel("East = -Y (m)")
        ax.set_ylabel("North = +X (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def resolve_checkpoints() -> list[tuple[str, Path]]:
    search_dirs = [Path(__file__).resolve().parent, CKPT_DIR]

    def find_first(names: tuple[str, ...]) -> Path | None:
        for d in search_dirs:
            for name in names:
                p = d / name
                if p.exists():
                    return p
        return None

    pairs = []
    base = find_first(("best_walk_policy.pt",))
    if base is not None:
        pairs.append(("baseline", base))
    tuned = find_first(("best_walk_tune_policy.pt", "best_walk_policy_tuned.pt"))
    if tuned is not None:
        pairs.append(("tuned", tuned))
    return pairs


def main():
    cell_size = 1.0
    reach_tol = 0.15
    duration = 10.0
    yaws = [0.0, 90.0, 180.0, -90.0] 
    fps = 25
    camera = "top_down"  

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RESULTS_DIR / "mujoco_walk_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Open arena with target_site and camere top_down/track ready (without walls)
    model, data, meta = load_ant_maze(
        n_rows=3, n_cols=3, add_border=False, cell_size=cell_size, fix_floor=False
    )
    renderer = mujoco.Renderer(model, height=480, width=640)

    ckpts = resolve_checkpoints()
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint found in {Path(__file__).resolve().parent} or {CKPT_DIR}")

    results = {}
    for label, ckpt_path in ckpts:
        ctrl = WalkPolicyController(ckpt_path, device)
        print(f"\n=== [{label}] {ctrl.name} ({ckpt_path.name}) ===")
        episodes, frames = [], []

        for d, unit in DIRECTIONS.items():
            target_xy = unit * cell_size
            perp = np.array([-unit[1], unit[0]])

            for yaw in yaws:
                reset_ant(model, data, pos_xy=(0.0, 0.0), yaw_deg=yaw, target_xy=target_xy)
                res = run_action(
                    model, data, ctrl, target_xy,
                    duration=duration, reach_tol=reach_tol,
                    stop_on_reach=True, stop_on_flip=True
                )
                traj = res["trajectory"]
                max_lat = float(np.max(np.abs(traj @ perp)))
                episodes.append({
                    "direction": d,
                    "yaw_deg": yaw,
                    "reached": res["reached"],
                    "flipped": res["flipped"],
                    "steps": res["steps"],
                    "duration_s": round(res["duration_s"], 3),
                    "final_dist": round(float(res["final_dist"]), 4),
                    "max_lat_drift": round(max_lat, 4),
                    "trajectory": np.round(traj, 4).tolist()
                })
                print(
                    f"  {d} | yaw={yaw:+5.0f}° | reached={str(res['reached']):5s} | "
                    f"flip={str(res['flipped']):5s} | t={res['duration_s']:.2f}s | "
                    f"err={res['final_dist']:.3f}m | lat={max_lat:.3f}m"
                )

                # Video with yaw=0 for all the 4 directions
                if abs(yaw) < 1e-6:
                    reset_ant(model, data, pos_xy=(0.0, 0.0), yaw_deg=yaw, target_xy=target_xy)
                    frames.extend(record_episode_frames(
                        model, data, ctrl, target_xy, renderer,
                        camera=camera, duration=duration, reach_tol=reach_tol, fps=fps,
                    ))

        video_path = out_dir / f"walk_{label}_4dir.mp4"
        media.write_video(str(video_path), frames, fps=fps)

        summary = {
            "success_rate": float(np.mean([e["reached"] for e in episodes])),
            "flip_rate": float(np.mean([e["flipped"] for e in episodes])),
            "mean_final_dist": float(np.mean([e["final_dist"] for e in episodes])),
            "mean_max_lat_drift": float(np.mean([e["max_lat_drift"] for e in episodes])),
            "mean_duration_s": float(np.mean([e["duration_s"] for e in episodes]))
        }
        print(f"  -> SUMMARY: {summary}")
        results[label] = {"model_name": ctrl.name, "summary": summary, "episodes": episodes}

    renderer.close()
    save_trajectories_plot(results, cell_size, reach_tol, out_dir / "eval_trajectories_xy.png")

    json_path = out_dir / "eval_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved videos, plots and JSON in {out_dir}")


if __name__ == "__main__":
    main()