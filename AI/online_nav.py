import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from gen_maze import DIRS, MazeInstance, get_reference_maze, load_maze_json
from search import CELL_FREE, CELL_UNKNOWN, CELL_WALL, astar


class BaseAntAdapter:
    """Interface between the online grid executive and the Ant walk policy."""

    def get_cell(self) -> Tuple[int, int]:
        raise NotImplementedError

    def sense_walls(self, sensor_mode: str = "cardinal") -> Dict[Tuple[int, int], int]:
        raise NotImplementedError

    def execute_action(self, action: str) -> Tuple[bool, str]:
        raise NotImplementedError


class MockAntAdapter(BaseAntAdapter):
    """
    Grid-level simulator adapter for testing online monitoring, stochastic slip,
    and unknown-maze wall perception without launching MuJoCo.
    """

    def __init__(
        self,
        grid: List[List[int]],
        start: Tuple[int, int],
        slip_prob: float = 0.0,
        seed: int = 0
    ):
        self.grid = grid
        self.h = len(grid)
        self.w = len(grid[0])
        self.pos = start
        self.slip_prob = slip_prob
        self.rng = random.Random(seed)

    def get_cell(self) -> Tuple[int, int]:
        return self.pos

    def sense_walls(self, sensor_mode: str = "cardinal") -> Dict[Tuple[int, int], int]:
        r, c = self.pos
        if sensor_mode == "cardinal":
            offsets = list(DIRS.values())
        elif sensor_mode == "moore":
            offsets = [
                (dr, dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0)
            ]
        else:
            raise ValueError(f"Unknown sensor_mode: {sensor_mode}")

        sensed: Dict[Tuple[int, int], int] = {}
        for dr, dc in offsets:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.h and 0 <= nc < self.w:
                sensed[(nr, nc)] = self.grid[nr][nc]
        return sensed

    def execute_action(self, action: str) -> Tuple[bool, str]:
        if action not in DIRS:
            return False, f"Invalid action '{action}'."

        dr, dc = DIRS[action]
        r, c = self.pos
        intended = (r + dr, c + dc)

        if self.slip_prob > 0.0 and self.rng.random() < self.slip_prob:
            # Disturbance: either stumble (stay in place) or drift to another valid free neighbor
            alternatives = [self.pos]
            for alt_act, (d2r, d2c) in DIRS.items():
                if alt_act == action:
                    continue
                nr, nc = r + d2r, c + d2c
                if 0 <= nr < self.h and 0 <= nc < self.w and self.grid[nr][nc] == CELL_FREE:
                    alternatives.append((nr, nc))
            self.pos = self.rng.choice(alternatives)
            return False, f"Slip/drift on '{action}': ended at {self.pos} instead of {intended}."

        if 0 <= intended[0] < self.h and 0 <= intended[1] < self.w and self.grid[intended[0]][intended[1]] == CELL_FREE:
            self.pos = intended
            return True, "OK"
        return False, f"Blocked by wall/boundary when executing '{action}' from {self.pos}."


class MuJoCoAntAdapter(BaseAntAdapter):
    """
    MuJoCo adapter connecting the online A* executive to the trained ML Ant walk policy.
    Uses fix_floor=False (dataset physics) and hides the duplicate unnamed plane visually only.
    """

    def __init__(
        self,
        maze: MazeInstance,
        policy_path: str,
        ml_dir: Optional[str] = None,
        cell_size: float = 1.0,
        wall_height: float = 0.35,
        yaw_deg: float = 0.0,
        action_duration: float = 10.0,
        reach_tol: float = 0.15,
        flip_up_z: float = 0.2,
        fps: int = 25,
        camera: str = "top_down",
        record_video: bool = True,
        render_size: Tuple[int, int] = (640, 480),
        before_delay: float = 0.5,
        device: Optional[str] = None,
    ):
        import sys
        from pathlib import Path

        if ml_dir is not None and str(ml_dir) not in sys.path:
            sys.path.insert(0, str(ml_dir))

        import mujoco
        import torch
        from maze_env import (
            build_ant_maze_xml,
            cell_to_world,
            check_wall_collision,
            encode_state,
            get_wall_geom_ids,
            set_target_marker,
            world_to_cell,
        )
        from maze_mujoco import WalkPolicyController

        self._mujoco = mujoco
        self._cell_to_world = cell_to_world
        self._world_to_cell = world_to_cell
        self._encode_state = encode_state
        self._check_wall_collision = check_wall_collision
        self._set_target_marker = set_target_marker

        self.maze = maze
        self.h = maze.height
        self.w = maze.width
        self.cell_size = float(cell_size)
        self.wall_height = float(wall_height)
        self.action_duration = float(action_duration)
        self.reach_tol = float(reach_tol)
        self.flip_up_z = float(flip_up_z)
        self.fps = int(fps)
        self.camera = camera

        xml, meta = build_ant_maze_xml(
            grid=maze.grid,
            start_cell=maze.start,
            target_cell=maze.goal,
            cell_size=self.cell_size,
            wall_height=self.wall_height,
            yaw=yaw_deg,
            fix_floor=False,
        )
        gx, gy = meta["target_xy"]
        goal_site_xml = (
            f'        <site name="goal_site" type="box" '
            f'pos="{gx:.4f} {gy:.4f} 0.01" '
            f'size="{self.cell_size * 0.42:.4f} {self.cell_size * 0.42:.4f} 0.01" '
            f'rgba="0.1 0.85 0.2 0.35"/>\n'
        )
        xml = xml.replace("</worldbody>", goal_site_xml + "    </worldbody>", 1)

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # Hide duplicate unnamed floor plane visually only (contacts remain identical)
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE and not name:
                self.model.geom_rgba[gid, 3] = 0.0

        # Distinguish active 1-cell waypoint (amber) from final goal_site (green)
        target_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
        if target_site_id >= 0:
            self.model.site_rgba[target_site_id] = [0.95, 0.70, 0.10, 0.70]

        self.wall_geom_ids = get_wall_geom_ids(self.model)
        self.dt = float(self.model.opt.timestep)
        self.render_every = max(1, int(round(1.0 / (self.fps * self.dt))))
        self.ctrl_every = self.render_every  # 25 Hz control (matches dataset & maze_mujoco.py)

        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.controller = WalkPolicyController(Path(policy_path), dev)
        self.policy_name = self.controller.name

        self.renderer = (
            mujoco.Renderer(self.model, height=render_size[1], width=render_size[0])
            if record_video
            else None
        )
        self.frames: List[np.ndarray] = []
        if self.renderer is not None and before_delay > 0:
            f0 = self._render_frame()
            self.frames.extend([f0] * max(1, int(round(before_delay * self.fps))))

        xy0 = self.data.body("ant").xpos[:2].copy()
        self.continuous_traj: List[List[float]] = [xy0.tolist()]
        self.continuous_dist_m: float = 0.0
        self.total_sim_steps: int = 0
        self.wall_collision_steps: int = 0
        self.wall_collision_actions: int = 0
        self.flipped: bool = False

    def _render_frame(self) -> np.ndarray:
        if self.camera is not None:
            self.renderer.update_scene(self.data, camera=self.camera)
        else:
            self.renderer.update_scene(self.data)
        return self.renderer.render().copy()

    def get_cell(self) -> Tuple[int, int]:
        torso_xy = self.data.body("ant").xpos[:2]
        r, c = self._world_to_cell(float(torso_xy[0]), float(torso_xy[1]), self.h, self.w, self.cell_size)
        r = max(0, min(self.h - 1, r))
        c = max(0, min(self.w - 1, c))
        return (r, c)

    def sense_walls(self, sensor_mode: str = "cardinal") -> Dict[Tuple[int, int], int]:
        r, c = self.get_cell()
        sensed: Dict[Tuple[int, int], int] = {}
        geomid = np.array([-1], dtype=np.int32)

        if sensor_mode == "cardinal":
            torso_xy = self.data.body("ant").xpos[:2]
            pnt = np.array([float(torso_xy[0]), float(torso_xy[1]), 0.5 * self.wall_height], dtype=np.float64)
            for dr, dc in DIRS.values():
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.h and 0 <= nc < self.w):
                    continue
                nx, ny = self._cell_to_world(nr, nc, self.h, self.w, self.cell_size)
                vec = np.array([nx - pnt[0], ny - pnt[1], 0.0], dtype=np.float64)
                dist_to_center = float(np.linalg.norm(vec))
                if dist_to_center < 1e-6:
                    continue
                vec /= dist_to_center
                geomid[0] = -1
                # flg_static=1 ignores the dynamic Ant body and only hits static world walls
                hit_dist = self._mujoco.mj_ray(self.model, self.data, pnt, vec, None, 1, -1, geomid)
                is_wall = (
                    hit_dist >= 0.0
                    and hit_dist < dist_to_center
                    and int(geomid[0]) in self.wall_geom_ids
                )
                sensed[(nr, nc)] = CELL_WALL if is_wall else CELL_FREE
        elif sensor_mode == "moore":
            down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < self.h and 0 <= nc < self.w):
                        continue
                    nx, ny = self._cell_to_world(nr, nc, self.h, self.w, self.cell_size)
                    pnt = np.array([nx, ny, self.wall_height + 0.5], dtype=np.float64)
                    geomid[0] = -1
                    hit_dist = self._mujoco.mj_ray(self.model, self.data, pnt, down, None, 1, -1, geomid)
                    is_wall = hit_dist >= 0.0 and int(geomid[0]) in self.wall_geom_ids
                    sensed[(nr, nc)] = CELL_WALL if is_wall else CELL_FREE
        else:
            raise ValueError(f"Unknown sensor_mode: {sensor_mode}")

        return sensed

    def execute_action(self, action: str) -> Tuple[bool, str]:
        if action not in DIRS:
            return False, f"Invalid action '{action}'."
        if self.flipped:
            return False, "Robot already flipped."

        r, c = self.get_cell()
        dr, dc = DIRS[action]
        intended = (r + dr, c + dc)
        if not (0 <= intended[0] < self.h and 0 <= intended[1] < self.w):
            return False, f"Action '{action}' leaves grid bounds from {(r, c)}."

        target_xy = np.asarray(
            self._cell_to_world(intended[0], intended[1], self.h, self.w, self.cell_size),
            dtype=float,
        )
        self._set_target_marker(self.model, self.data, target_xy)
        if hasattr(self.controller, "reset"):
            self.controller.reset()

        sim_steps = max(1, int(round(self.action_duration / self.dt)))
        last_xy = self.data.body("ant").xpos[:2].copy()
        reached = False
        action_collided = False

        for step in range(sim_steps):
            if step % self.ctrl_every == 0:
                state, info = self._encode_state(self.model, self.data, target_xy)
                xy = info["robot_xy"].copy()
                self.continuous_dist_m += float(np.linalg.norm(xy - last_xy))
                last_xy = xy
                self.continuous_traj.append(xy.tolist())

                if info["target_dist"] <= self.reach_tol:
                    reached = True
                    break
                if state[5] < self.flip_up_z:
                    self.flipped = True
                    break
                p_state = state.copy()
                if p_state[0] > 0.90:
                    p_state[0] = 0.90
                self.data.ctrl[:] = np.asarray(self.controller.step(p_state, info), dtype=float)

            self._mujoco.mj_step(self.model, self.data)
            self.total_sim_steps += 1

            if self._check_wall_collision(self.model, self.data, self.wall_geom_ids):
                self.wall_collision_steps += 1
                action_collided = True

            if self.renderer is not None and step % self.render_every == 0:
                self.frames.append(self._render_frame())

        state, info = self._encode_state(self.model, self.data, target_xy)
        xy = info["robot_xy"].copy()
        self.continuous_dist_m += float(np.linalg.norm(xy - last_xy))
        self.continuous_traj.append(xy.tolist())

        if info["target_dist"] <= self.reach_tol:
            reached = True
        if state[5] < self.flip_up_z:
            self.flipped = True
        if action_collided:
            self.wall_collision_actions += 1

        observed = self.get_cell()
        if self.flipped:
            return False, f"Robot flipped during '{action}' at {observed}."
        if not reached:
            return False, (
                f"Timeout on '{action}': dist={info['target_dist']:.3f}m, "
                f"xy=({xy[0]:.3f},{xy[1]:.3f}), up_z={state[5]:.2f}, "
                f"collided={action_collided}, cell={observed}."
            )
        if observed != intended:
            return False, f"Drifted on '{action}': ended at {observed} instead of {intended}."
        return True, "OK"

    def save_video(self, out_path: str, after_delay: float = 0.8) -> None:
        if self.renderer is None or not self.frames:
            return
        import mediapy as media

        frames = list(self.frames)
        if after_delay > 0:
            self._mujoco.mj_forward(self.model, self.data)
            end_frame = self._render_frame()
            frames.extend([end_frame] * max(1, int(round(after_delay * self.fps))))
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        media.write_video(out_path, frames, fps=self.fps)

    def get_metrics(self) -> Dict:
        return {
            "policy_name": self.policy_name,
            "flipped": self.flipped,
            "wall_collision_actions": self.wall_collision_actions,
            "wall_collision_steps": self.wall_collision_steps,
            "total_sim_steps": self.total_sim_steps,
            "total_sim_time_s": round(self.total_sim_steps * self.dt, 3),
            "continuous_dist_m": round(self.continuous_dist_m, 4),
            "continuous_trajectory": [[round(p[0], 4), round(p[1], 4)] for p in self.continuous_traj],
        }

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

def run_online_navigation(
    maze: MazeInstance,
    unknown_maze: bool = False,
    slip_prob: float = 0.0,
    sensor_mode: str = "cardinal",
    max_actions: Optional[int] = None,
    seed: int = 0,
    save_log_path: Optional[str] = None,
    verbose: bool = False,
    adapter: Optional[BaseAntAdapter] = None
) -> Dict:
    """
    Execute closed-loop online navigation with A*:
      - Known maze (unknown_maze=False): executes one action at a time; if the
        observed cell differs from the expected cell, replans from current cell.
      - Unknown maze (unknown_maze=True): uses the freespace assumption (unknown
        cells treated as free), senses walls around the current cell, and replans
        with A* whenever a newly discovered wall lies on the remaining planned path.
    """
    if max_actions is None:
        max_actions = max(50, maze.height * maze.width * 6)

    sim = adapter if adapter is not None else MockAntAdapter(maze.grid, maze.start, slip_prob=slip_prob, seed=seed)
    opt_known = astar(maze.grid, maze.start, maze.goal)
    opt_known_len = opt_known.cost
    opt_known_path = opt_known.path

    if unknown_maze:
        belief = [[CELL_UNKNOWN for _ in range(maze.width)] for _ in range(maze.height)]
        belief[maze.start[0]][maze.start[1]] = CELL_FREE
        for (sr, sc), val in sim.sense_walls(sensor_mode).items():
            belief[sr][sc] = val
    else:
        belief = [row[:] for row in maze.grid]

    cur = sim.get_cell()
    init_res = astar(belief, cur, maze.goal)
    if not init_res.found:
        report = {
            "maze": maze.name,
            "height": maze.height,
            "width": maze.width,
            "unknown_maze": unknown_maze,
            "slip_prob": slip_prob,
            "sensor_mode": sensor_mode,
            "success": False,
            "stop_reason": "No initial plan found.",
            "first_plan_len": None,
            "optimal_known_len": opt_known_len,
            "executed_actions": 0,
            "ratio_vs_first_plan": None,
            "stretch_vs_optimal": None,
            "replans": 0,
            "total_planning_time_s": round(init_res.runtime_s, 6),
            "total_expanded_nodes": init_res.expanded_nodes,
            "trajectory": [list(cur)],
            "optimal_known_path": [list(p) for p in opt_known_path],
            "history": []
        }
        if save_log_path:
            _save_json(save_log_path, report)
        return report

    actions = init_res.actions
    path = init_res.path
    first_plan_len = init_res.cost
    total_plan_time = init_res.runtime_s
    total_expanded = init_res.expanded_nodes
    plan_idx = 0
    replans = 0
    steps = 0
    trajectory: List[Tuple[int, int]] = [cur]
    history: List[Dict] = []
    success = False
    stop_reason = ""

    if verbose:
        mode_lbl = "UNKNOWN" if unknown_maze else "KNOWN"
        print(f"=== Online Navigation [{mode_lbl}] | {maze.name} | slip={slip_prob} ===")
        print(f"[PLAN] Initial A* plan: {first_plan_len} steps (true opt={opt_known_len})")
    
    consecutive_timeouts = 0
    while steps < max_actions:
        if cur == maze.goal:
            success = True
            stop_reason = "Goal reached."
            if verbose:
                print(f"[SUCCESS] Goal reached in {steps} actions ({replans} replans).")
            break

        # In unknown maze mode, replan when a newly sensed wall blocks the remaining path
        if unknown_maze:
            remaining_path = path[plan_idx + 1:]
            if any(belief[pr][pc] == CELL_WALL for pr, pc in remaining_path):
                replans += 1
                res = astar(belief, cur, maze.goal)
                total_plan_time += res.runtime_s
                total_expanded += res.expanded_nodes
                if not res.found:
                    stop_reason = f"No path exists after wall discovery (replan #{replans})."
                    if verbose:
                        print(f"[STOP] {stop_reason}")
                    break
                actions, path, plan_idx = res.actions, res.path, 0
                if verbose:
                    print(f"[REPLAN #{replans}] Wall discovered on path at {cur} -> new plan len={res.cost}")
                continue

        if plan_idx >= len(actions):
            replans += 1
            res = astar(belief, cur, maze.goal)
            total_plan_time += res.runtime_s
            total_expanded += res.expanded_nodes
            if not res.found:
                stop_reason = f"No path exists after plan exhaustion (replan #{replans})."
                break
            actions, path, plan_idx = res.actions, res.path, 0
            continue

        act = actions[plan_idx]
        expected_cell = path[plan_idx + 1]
        ok, msg = sim.execute_action(act)
        observed_cell = sim.get_cell()
        steps += 1
        trajectory.append(observed_cell)
        cur = observed_cell

        if unknown_maze:
            for (sr, sc), val in sim.sense_walls(sensor_mode).items():
                belief[sr][sc] = val

        mismatch = observed_cell != expected_cell
        history.append({
            "step": steps,
            "action": act,
            "policy_ok": ok,
            "message": msg,
            "expected_cell": list(expected_cell),
            "observed_cell": list(observed_cell),
            "mismatch": mismatch
        })

        if getattr(sim, "flipped", False):
            stop_reason = f"Robot flipped during action '{act}' at {cur}."
            if verbose:
                print(f"[STOP] {stop_reason}")
            break

        if not ok and "Timeout" in msg:
            consecutive_timeouts += 1
            if consecutive_timeouts >= 3:
                stop_reason = f"Stuck after {consecutive_timeouts} consecutive timeouts at {cur}."
                if verbose:
                    print(f"[STOP] {stop_reason}")
                break
        else:
            consecutive_timeouts = 0

        if mismatch:
            replans += 1
            res = astar(belief, cur, maze.goal)
            total_plan_time += res.runtime_s
            total_expanded += res.expanded_nodes
            if not res.found:
                stop_reason = f"No path exists after mismatch at {cur} (replan #{replans})."
                if verbose:
                    print(f"[STOP] {stop_reason}")
                break
            actions, path, plan_idx = res.actions, res.path, 0
            if verbose:
                print(f"[STEP {steps:03d}] {act} -> MISMATCH ({msg}) | replan #{replans}, len={res.cost}")
        else:
            if verbose:
                print(f"[STEP {steps:03d}] {act} -> {cur} OK")
            plan_idx += 1

    if not success and not stop_reason:
        stop_reason = f"Max actions ({max_actions}) reached."
        if verbose:
            print(f"[STOP] {stop_reason}")

    ratio_first = (steps / first_plan_len) if (success and first_plan_len and first_plan_len > 0) else (1.0 if (success and first_plan_len == 0) else None)
    stretch_opt = (steps / opt_known_len) if (success and opt_known_len and opt_known_len > 0) else (1.0 if (success and opt_known_len == 0) else None)

    report = {
        "maze": maze.name,
        "height": maze.height,
        "width": maze.width,
        "unknown_maze": unknown_maze,
        "slip_prob": slip_prob,
        "sensor_mode": sensor_mode,
        "success": success,
        "stop_reason": stop_reason,
        "first_plan_len": first_plan_len,
        "optimal_known_len": opt_known_len,
        "executed_actions": steps,
        "ratio_vs_first_plan": round(ratio_first, 4) if ratio_first is not None else None,
        "stretch_vs_optimal": round(stretch_opt, 4) if stretch_opt is not None else None,
        "replans": replans,
        "total_planning_time_s": round(total_plan_time, 6),
        "total_expanded_nodes": total_expanded,
        "trajectory": [list(p) for p in trajectory],
        "optimal_known_path": [list(p) for p in opt_known_path],
        "belief_grid": belief if unknown_maze else None,
        "history": history
    }
    if hasattr(sim, "get_metrics"):
        report["mujoco_metrics"] = sim.get_metrics()
    if save_log_path:
        _save_json(save_log_path, report)
        if verbose:
            print(f"Log saved to: {save_log_path}")
    return report


def plot_trajectory(maze: MazeInstance, report: Dict, out_path: str) -> None:
    """Save a visual comparison of the executed trajectory vs the true shortest path."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    true_arr = np.array(maze.grid, dtype=float)
    cmap_true = mcolors.ListedColormap(["#f7f7f7", "#3d3d3d"])
    traj = report["trajectory"]
    opt_path = report["optimal_known_path"]

    if report.get("unknown_maze") and report.get("belief_grid") is not None:
        fig, (ax_true, ax_bel) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=150)
    else:
        fig, ax_true = plt.subplots(1, 1, figsize=(6.0, 5.6), dpi=150)
        ax_bel = None

    def draw_paths(ax):
        if opt_path:
            oy = [p[0] for p in opt_path]
            ox = [p[1] for p in opt_path]
            ax.plot(ox, oy, color="#10471b", linewidth=2.4, linestyle="--", label=f"Optimal known ({report['optimal_known_len']})")
        if traj:
            ty = [p[0] for p in traj]
            tx = [p[1] for p in traj]
            ax.plot(tx, ty, color="#111353", linewidth=2.0, alpha=0.88, label=f"Executed ({report['executed_actions']})")
        ax.scatter([maze.start[1]], [maze.start[0]], c="#0b7285", s=95, marker="s", zorder=5, label="Start")
        ax.scatter([maze.goal[1]], [maze.goal[0]], c="#862e9c", s=95, marker="D", zorder=5, label="Goal")
        ax.set_xticks([])
        ax.set_yticks([])

    ax_true.imshow(true_arr, cmap=cmap_true, vmin=0, vmax=1)
    draw_paths(ax_true)
    title_mode = "Unknown Maze" if report["unknown_maze"] else f"Known Maze (slip={report['slip_prob']})"
    ax_true.set_title(f"{maze.name} — {title_mode}\nreplans={report['replans']}, success={report['success']}")
    ax_true.legend(loc="lower left", fontsize=8, frameon=True)

    if ax_bel is not None:
        bel_arr = np.array(report["belief_grid"], dtype=float)
        cmap_bel = mcolors.ListedColormap(["#829fc3", "#ffffff", "#3d3d3d"])
        ax_bel.imshow(bel_arr, cmap=cmap_bel, vmin=-1, vmax=1)
        draw_paths(ax_bel)
        ax_bel.set_title("Discovered Map (light blu-grey=unknown, white=free, dark=wall)")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _save_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Online navigation & replanning for Task 2 (Maze)")
    parser.add_argument("--maze", type=str, default=None, help="Path to maze JSON (defaults to ref_9x9)")
    parser.add_argument("--unknown", action="store_true", help="Run in unknown-maze mode (freespace assumption)")
    parser.add_argument("--slip-prob", type=float, default=0.0, help="Probability of slip/drift per action")
    parser.add_argument("--sensor-mode", type=str, default="cardinal", choices=["cardinal", "moore"])
    parser.add_argument("--max-actions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", type=str, default="logs/maze_execution_log.json")
    parser.add_argument("--plot", type=str, default=None, help="Optional path to save trajectory comparison PNG")
    args = parser.parse_args()

    maze = load_maze_json(args.maze) if args.maze else get_reference_maze()
    report = run_online_navigation(
        maze=maze,
        unknown_maze=args.unknown,
        slip_prob=args.slip_prob,
        sensor_mode=args.sensor_mode,
        max_actions=args.max_actions,
        seed=args.seed,
        save_log_path=args.log,
        verbose=True
    )
    if args.plot:
        plot_trajectory(maze, report, args.plot)
        print(f"Plot saved to: {args.plot}")


if __name__ == "__main__":
    main()