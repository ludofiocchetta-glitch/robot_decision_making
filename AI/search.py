import argparse
import heapq
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

from gen_maze import (
    ACTION_ORDER,
    DIRS,
    format_maze_ascii,
    get_reference_maze,
    load_maze_json,
)

CELL_UNKNOWN = -1
CELL_FREE = 0
CELL_WALL = 1

HeuristicFn = Callable[[Tuple[int, int], Tuple[int, int]], float]


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    actions: List[str]
    path: List[Tuple[int, int]]
    cost: Optional[int]
    expanded_nodes: int
    generated_nodes: int
    runtime_s: float
    expanded_order: Optional[List[Tuple[int, int]]] = None
    heuristic: Optional[str] = None


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """
    Manhattan distance heuristic: h((r, c), (rg, cg)) = |r - rg| + |c - cg|.

    On a 4-connected grid with unit step cost c(n, a, n') = 1:
    - h(goal) = 0 and h(n) >= 0.
    - Every move changes |r - rg| + |c - cg| by at most 1, so
      h(n) <= 1 + h(n') = c(n, a, n') + h(n')  (consistency).
    - Consistency + h(goal) = 0 implies admissibility: h(n) <= h*(n).
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Euclidean distance (admissible and consistent on a 4-connected unit grid)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def chebyshev(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Chebyshev distance (admissible and consistent, dominated by L2 and L1)."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


HEURISTICS: Dict[str, HeuristicFn] = {
    "manhattan": manhattan,
    "euclidean": euclidean,
    "chebyshev": chebyshev
}


def reconstruct_path(
    came_from: Dict[Tuple[int, int], Tuple[Tuple[int, int], str]],
    start: Tuple[int, int],
    goal: Tuple[int, int]
) -> Tuple[List[Tuple[int, int]], List[str]]:
    path = [goal]
    actions: List[str] = []
    cur = goal
    while cur != start:
        prev, act = came_from[cur]
        path.append(prev)
        actions.append(act)
        cur = prev
    path.reverse()
    actions.reverse()
    return path, actions


def best_first_search(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    algorithm: str,
    heuristic: str = "manhattan",
    record_expanded: bool = False
) -> SearchResult:
    """
    Pure-Python from-scratch best-first graph search (no path-finding libraries).
    Grid cells with value 1 are treated as walls; values 0 (free) and -1
    (unknown, used under the freespace assumption) are traversable.

    Priority keys (plus deterministic FIFO tie-break counter):
    - 'astar': (g + h, h)  — prefers larger g among equal f(n)
    - 'ucs'  : (g, 0)      — Dijkstra on unit-cost grid (ignores heuristic)
    - 'gbfs' : (h, g)      — expands nodes closest to goal according to h
    """
    if algorithm not in ("astar", "ucs", "gbfs"):
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if algorithm != "ucs" and heuristic not in HEURISTICS:
        raise ValueError(
            f"Unknown heuristic '{heuristic}'. Choose from {list(HEURISTICS.keys())}."
        )

    used_heuristic: Optional[str] = None if algorithm == "ucs" else heuristic
    h_fn: Optional[HeuristicFn] = None if algorithm == "ucs" else HEURISTICS[heuristic]

    h_rows, w_cols = len(grid), len(grid[0])
    if not (0 <= start[0] < h_rows and 0 <= start[1] < w_cols) or grid[start[0]][start[1]] == CELL_WALL:
        raise ValueError(f"Start cell {start} is out of bounds or blocked by a wall.")
    if not (0 <= goal[0] < h_rows and 0 <= goal[1] < w_cols) or grid[goal[0]][goal[1]] == CELL_WALL:
        return SearchResult(
            algorithm=algorithm,
            found=False,
            actions=[],
            path=[],
            cost=None,
            expanded_nodes=0,
            generated_nodes=0,
            runtime_s=0.0,
            expanded_order=[] if record_expanded else None,
            heuristic=used_heuristic
        )

    def priority(g_val: int, h_val: float) -> Tuple[float, float]:
        if algorithm == "astar":
            return (g_val + h_val, h_val)
        if algorithm == "ucs":
            return (float(g_val), 0.0)
        return (h_val, float(g_val))

    t0 = time.perf_counter()
    h0 = 0.0 if h_fn is None else float(h_fn(start, goal))
    counter = 0
    open_heap: List[Tuple[float, float, int, Tuple[int, int], int]] = []
    heapq.heappush(open_heap, (*priority(0, h0), counter, start, 0))

    came_from: Dict[Tuple[int, int], Tuple[Tuple[int, int], str]] = {}
    g_score: Dict[Tuple[int, int], int] = {start: 0}
    closed: Set[Tuple[int, int]] = set()
    expanded_order: Optional[List[Tuple[int, int]]] = [] if record_expanded else None
    expanded_nodes = 0
    generated_nodes = 1

    while open_heap:
        _, _, _, cur, cur_g = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded_nodes += 1
        if expanded_order is not None:
            expanded_order.append(cur)

        if cur == goal:
            elapsed = time.perf_counter() - t0
            path, actions = reconstruct_path(came_from, start, goal)
            return SearchResult(
                algorithm=algorithm,
                found=True,
                actions=actions,
                path=path,
                cost=len(actions),
                expanded_nodes=expanded_nodes,
                generated_nodes=generated_nodes,
                runtime_s=elapsed,
                expanded_order=expanded_order,
                heuristic=used_heuristic
            )

        cr, cc = cur
        for act in ACTION_ORDER:
            dr, dc = DIRS[act]
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < h_rows and 0 <= nc < w_cols):
                continue
            if grid[nr][nc] == CELL_WALL:
                continue
            nxt = (nr, nc)
            if nxt in closed:
                continue

            tentative_g = cur_g + 1
            if algorithm == "gbfs":
                # Standard GBFS graph search: enqueue each discovered state once
                if nxt in g_score:
                    continue
                g_score[nxt] = tentative_g
                came_from[nxt] = (cur, act)
                counter += 1
                h_val = float(h_fn(nxt, goal))  # type: ignore[misc]
                heapq.heappush(open_heap, (*priority(tentative_g, h_val), counter, nxt, tentative_g))
                generated_nodes += 1
            else:
                if tentative_g < g_score.get(nxt, float("inf")):
                    g_score[nxt] = tentative_g
                    came_from[nxt] = (cur, act)
                    counter += 1
                    h_val = 0.0 if h_fn is None else float(h_fn(nxt, goal))
                    heapq.heappush(open_heap, (*priority(tentative_g, h_val), counter, nxt, tentative_g))
                    generated_nodes += 1

    elapsed = time.perf_counter() - t0
    return SearchResult(
        algorithm=algorithm,
        found=False,
        actions=[],
        path=[],
        cost=None,
        expanded_nodes=expanded_nodes,
        generated_nodes=generated_nodes,
        runtime_s=elapsed,
        expanded_order=expanded_order,
        heuristic=used_heuristic
    )


def astar(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    heuristic: str = "manhattan",
    record_expanded: bool = False
) -> SearchResult:
    return best_first_search(
        grid, start, goal, "astar", heuristic=heuristic, record_expanded=record_expanded
    )


def ucs(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    record_expanded: bool = False
) -> SearchResult:
    return best_first_search(grid, start, goal, "ucs", record_expanded=record_expanded)


def gbfs(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    heuristic: str = "manhattan",
    record_expanded: bool = False
) -> SearchResult:
    return best_first_search(
        grid, start, goal, "gbfs", heuristic=heuristic, record_expanded=record_expanded
    )


def validate_plan(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    actions: List[str]
) -> Tuple[bool, str]:
    """Independently verify that a sequence of cardinal moves solves the maze."""
    h_rows, w_cols = len(grid), len(grid[0])
    if not (0 <= start[0] < h_rows and 0 <= start[1] < w_cols) or grid[start[0]][start[1]] == CELL_WALL:
        return False, f"Invalid start cell {start}."

    cur = start
    for step_idx, act in enumerate(actions):
        if act not in DIRS:
            return False, f"Step {step_idx}: unknown action '{act}'."
        dr, dc = DIRS[act]
        nxt = (cur[0] + dr, cur[1] + dc)
        if not (0 <= nxt[0] < h_rows and 0 <= nxt[1] < w_cols):
            return False, f"Step {step_idx}: action '{act}' leaves grid bounds to {nxt}."
        if grid[nxt[0]][nxt[1]] == CELL_WALL:
            return False, f"Step {step_idx}: action '{act}' collides with wall at {nxt}."
        cur = nxt

    if cur != goal:
        return False, f"Plan ends at {cur}, expected goal {goal}."
    return True, "VALID"


def main():
    parser = argparse.ArgumentParser(description="Run and validate A*, UCS, and GBFS on a maze JSON")
    parser.add_argument("--maze", type=str, default=None, help="Path to maze JSON (defaults to ref_9x9)")
    parser.add_argument("--algo", type=str, default="all", choices=["astar", "ucs", "gbfs", "all"])
    parser.add_argument(
        "--heuristic",
        type=str,
        default="manhattan",
        choices=list(HEURISTICS.keys()),
        help="Heuristic used by A* and GBFS (ignored by UCS)"
    )
    parser.add_argument("--compare-heuristics", action="store_true", help="Compare all heuristics inside A* plus UCS")
    parser.add_argument("--show-map", action="store_true", help="Print ASCII maze with first plan path")
    args = parser.parse_args()

    inst = load_maze_json(args.maze) if args.maze else get_reference_maze()

    if args.compare_heuristics:
        runs = [(f"astar ({h})", astar(inst.grid, inst.start, inst.goal, heuristic=h)) for h in HEURISTICS]
        runs.append(("ucs (h=0)", ucs(inst.grid, inst.start, inst.goal)))
    else:
        selected = ["astar", "ucs", "gbfs"] if args.algo == "all" else [args.algo]
        runs = []
        for name in selected:
            if name == "astar":
                runs.append((f"astar ({args.heuristic})", astar(inst.grid, inst.start, inst.goal, heuristic=args.heuristic)))
            elif name == "gbfs":
                runs.append((f"gbfs ({args.heuristic})", gbfs(inst.grid, inst.start, inst.goal, heuristic=args.heuristic)))
            else:
                runs.append(("ucs (h=0)", ucs(inst.grid, inst.start, inst.goal)))

    print(f"=== {inst.name} ({inst.height}x{inst.width}, cycles={inst.num_cycles}) ===")
    for label, res in runs:
        valid, vmsg = validate_plan(inst.grid, inst.start, inst.goal, res.actions) if res.found else (False, "NO_PLAN")
        print(
            f"  {label:18s} | found={res.found} | valid={valid} ({vmsg}) | "
            f"cost={res.cost} | expanded={res.expanded_nodes} | generated={res.generated_nodes} | "
            f"time={res.runtime_s * 1000:.3f} ms"
        )

    if args.show_map and runs and runs[0][1].found and max(inst.height, inst.width) <= 35:
        print()
        print(format_maze_ascii(inst, runs[0][1].path))
        print(f"\nActions: {' '.join(runs[0][1].actions)}")


if __name__ == "__main__":
    main()