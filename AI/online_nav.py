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
    Placeholder adapter for integrating the trained ML Ant walk policy (Colab2).
    Implement get_cell() by discretizing torso (x, y) into grid indices (row, col),
    sense_walls() using local wall queries/raycasts around the current cell, and
    execute_action() by running the goal-conditioned Ant gait policy for 1 cell.
    """

    def __init__(self, maze: MazeInstance, model_path: Optional[str] = None, policy_path: Optional[str] = None):
        self.maze = maze
        self.model_path = model_path
        self.policy_path = policy_path
        raise NotImplementedError(
            "Connect your MuJoCo Ant XML scene and trained PyTorch walk policy here."
        )


def run_online_navigation(
    maze: MazeInstance,
    unknown_maze: bool = False,
    slip_prob: float = 0.0,
    sensor_mode: str = "cardinal",
    max_actions: Optional[int] = None,
    seed: int = 0,
    save_log_path: Optional[str] = None,
    verbose: bool = False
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

    sim = MockAntAdapter(maze.grid, maze.start, slip_prob=slip_prob, seed=seed)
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