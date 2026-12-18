import argparse
import json
import os
import random
from collections import deque
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

# Cardinal directions as (dr, dc): rows increase south, cols increase east
DIRS: Dict[str, Tuple[int, int]] = {
    "n": (-1, 0),
    "e": (0, 1),
    "s": (1, 0),
    "w": (0, -1)
}
ACTION_ORDER: Tuple[str, ...] = ("n", "e", "s", "w")


@dataclass
class MazeInstance:
    name: str
    height: int
    width: int
    grid: List[List[int]]          # 1 = wall, 0 = free (OGBench convention)
    start: Tuple[int, int]         # (row, col)
    goal: Tuple[int, int]          # (row, col)
    seed: Optional[int] = None
    loop_prob: float = 0.0
    num_cycles: int = 0


def count_independent_cycles(grid: List[List[int]]) -> int:
    """
    Compute the cyclomatic number (E - V + C) of the 4-connected free-cell graph.
    A maze contains loops if and only if num_cycles >= 1.
    """
    h, w = len(grid), len(grid[0])
    free_cells = [(r, c) for r in range(h) for c in range(w) if grid[r][c] == 0]
    if not free_cells:
        return 0

    v = len(free_cells)
    e = 0
    for r, c in free_cells:
        if r + 1 < h and grid[r + 1][c] == 0:
            e += 1
        if c + 1 < w and grid[r][c + 1] == 0:
            e += 1

    visited = set()
    components = 0
    for cell in free_cells:
        if cell in visited:
            continue
        components += 1
        q = deque([cell])
        visited.add(cell)
        while q:
            r, c = q.popleft()
            for dr, dc in DIRS.values():
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] == 0 and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    q.append((nr, nc))

    return e - v + components


def bfs_distances(grid: List[List[int]], src: Tuple[int, int]) -> Dict[Tuple[int, int], int]:
    """Compute shortest-path distances from src to all reachable free cells."""
    h, w = len(grid), len(grid[0])
    dist = {src: 0}
    q = deque([src])
    while q:
        r, c = q.popleft()
        d = dist[(r, c)]
        for dr, dc in DIRS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] == 0 and (nr, nc) not in dist:
                dist[(nr, nc)] = d + 1
                q.append((nr, nc))
    return dist


def get_reference_maze() -> MazeInstance:
    """
    Reference 9x9 OGBench-style maze from Slide 18 (AI+ML2026_HW_5.pdf).
    1 = wall, 0 = free; S = (1, 1), G = (7, 7).
    Contains loops; shortest path from S to G is 12 moves.
    """
    grid = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 1, 0, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
        [1, 0, 1, 0, 1, 0, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1]
    ]
    return MazeInstance(
        name="ref_9x9",
        height=9,
        width=9,
        grid=grid,
        start=(1, 1),
        goal=(7, 7),
        seed=0,
        loop_prob=0.0,
        num_cycles=count_independent_cycles(grid)
    )


def gen_maze(
    height: int,
    width: int,
    seed: int = 42,
    loop_prob: float = 0.20,
    border: bool = True,
    start_goal_mode: str = "opposite_corners"
) -> MazeInstance:
    """
    Generate a reproducible random maze (1 = wall, 0 = free) guaranteed to be
    connected and to contain loops (alternative paths between start and goal).

    Steps:
    1. Build a spanning-tree perfect maze via iterative randomized DFS on
       stride-2 interior nodes (safe for 100x100+ grids).
    2. For even interior spans (e.g., 8x8, 10x10, 12x16 with borders), open
       selected cells on the extra row/column so corridors stay balanced.
    3. Remove a fraction `loop_prob` of internal walls separating two opposite
       free cells (braiding), guaranteeing at least one independent cycle.
    4. Pick start and goal cells guaranteed mutually reachable.
    """
    if height < 5 or width < 5:
        raise ValueError("Maze dimensions must be at least 5x5.")
    if not (0.0 <= loop_prob <= 1.0):
        raise ValueError("loop_prob must lie in [0, 1].")

    rng = random.Random(seed)
    grid = [[1 for _ in range(width)] for _ in range(height)]

    min_r, max_r = (1, height - 2) if border else (0, height - 1)
    min_c, max_c = (1, width - 2) if border else (0, width - 1)

    node_rows = list(range(min_r, max_r + 1, 2))
    node_cols = list(range(min_c, max_c + 1, 2))

    # 1. Iterative randomized DFS (recursive backtracker without recursion limit)
    start_node = (node_rows[0], node_cols[0])
    grid[start_node[0]][start_node[1]] = 0
    stack = [start_node]
    visited = {start_node}

    while stack:
        r, c = stack[-1]
        neighbors = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nr, nc = r + dr, c + dc
            if min_r <= nr <= max_r and min_c <= nc <= max_c and (nr, nc) not in visited:
                neighbors.append((nr, nc, r + dr // 2, c + dc // 2))
        if neighbors:
            nr, nc, wr, wc = rng.choice(neighbors)
            grid[wr][wc] = 0
            grid[nr][nc] = 0
            visited.add((nr, nc))
            stack.append((nr, nc))
        else:
            stack.pop()

    # 2. Balance extra row/column when interior span is even
    if node_rows[-1] < max_r:
        r_extra = max_r
        for c in range(min_c, max_c + 1):
            if grid[r_extra - 1][c] == 0 and rng.random() < 0.55:
                grid[r_extra][c] = 0
        grid[r_extra][node_cols[-1]] = 0

    if node_cols[-1] < max_c:
        c_extra = max_c
        for r in range(min_r, max_r + 1):
            if grid[r][c_extra - 1] == 0 and rng.random() < 0.55:
                grid[r][c_extra] = 0
        grid[node_rows[-1]][c_extra] = 0

    # 3. Braiding: remove internal separating walls to create loops
    def collect_loop_candidates() -> List[Tuple[int, int]]:
        cands = []
        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if grid[r][c] != 1:
                    continue
                vert_sep = (
                    min_r <= r - 1 and r + 1 <= max_r
                    and grid[r - 1][c] == 0 and grid[r + 1][c] == 0
                )
                horiz_sep = (
                    min_c <= c - 1 and c + 1 <= max_c
                    and grid[r][c - 1] == 0 and grid[r][c + 1] == 0
                )
                if vert_sep or horiz_sep:
                    cands.append((r, c))
        return cands

    candidates = collect_loop_candidates()
    rng.shuffle(candidates)
    n_remove = int(round(len(candidates) * loop_prob))
    if loop_prob > 0.0 and n_remove == 0 and candidates:
        n_remove = 1
    for r, c in candidates[:n_remove]:
        grid[r][c] = 0

    if count_independent_cycles(grid) == 0:
        fallback = collect_loop_candidates()
        if fallback:
            rr, cc = rng.choice(fallback)
            grid[rr][cc] = 0

    # 4. Select mutually reachable start and goal cells
    free_cells = [(r, c) for r in range(height) for c in range(width) if grid[r][c] == 0]
    if start_goal_mode == "opposite_corners":
        start = min(free_cells, key=lambda p: p[0] + p[1])
        dist_s = bfs_distances(grid, start)
        goal = max(dist_s.keys(), key=lambda p: (p[0] + p[1], dist_s[p]))
    elif start_goal_mode == "farthest":
        seed_cell = rng.choice(free_cells)
        d0 = bfs_distances(grid, seed_cell)
        start = max(d0.keys(), key=lambda p: d0[p])
        d1 = bfs_distances(grid, start)
        goal = max(d1.keys(), key=lambda p: d1[p])
    elif start_goal_mode == "random":
        start = rng.choice(free_cells)
        d0 = bfs_distances(grid, start)
        min_sep = max(2, (height + width) // 4)
        cands_g = [p for p, d in d0.items() if d >= min_sep]
        goal = rng.choice(cands_g if cands_g else [p for p in d0 if p != start])
    else:
        raise ValueError(f"Unknown start_goal_mode: {start_goal_mode}")

    return MazeInstance(
        name=f"maze_{height}x{width}_seed{seed}",
        height=height,
        width=width,
        grid=grid,
        start=start,
        goal=goal,
        seed=seed,
        loop_prob=loop_prob,
        num_cycles=count_independent_cycles(grid)
    )


def save_maze_json(inst: MazeInstance, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    payload = asdict(inst)
    payload["start"] = list(inst.start)
    payload["goal"] = list(inst.goal)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_maze_json(path: str) -> MazeInstance:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return MazeInstance(
        name=data["name"],
        height=data["height"],
        width=data["width"],
        grid=data["grid"],
        start=tuple(data["start"]),
        goal=tuple(data["goal"]),
        seed=data.get("seed"),
        loop_prob=data.get("loop_prob", 0.0),
        num_cycles=data.get("num_cycles", count_independent_cycles(data["grid"]))
    )


def format_maze_ascii(inst: MazeInstance, path: Optional[List[Tuple[int, int]]] = None) -> str:
    path_set = set(path) if path else set()
    rows = []
    for r in range(inst.height):
        line = []
        for c in range(inst.width):
            pos = (r, c)
            if pos == inst.start:
                line.append("S")
            elif pos == inst.goal:
                line.append("G")
            elif inst.grid[r][c] == 1:
                line.append("#")
            elif pos in path_set:
                line.append("·")
            else:
                line.append(" ")
        rows.append("".join(line))
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate reproducible OGBench-style mazes with loops (Task 2 AI)")
    parser.add_argument("--reference", action="store_true", help="Export the 9x9 reference maze from Slide 18")
    parser.add_argument("--height", type=int, default=9)
    parser.add_argument("--width", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loop-prob", type=float, default=0.20, help="Fraction of separating walls removed to create loops")
    parser.add_argument("--no-border", action="store_true", help="Do not wrap the maze with an outer wall ring")
    parser.add_argument(
        "--start-goal-mode",
        type=str,
        default="opposite_corners",
        choices=["opposite_corners", "farthest", "random"]
    )
    parser.add_argument("--out-dir", type=str, default="mazes")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.reference:
        inst = get_reference_maze()
    else:
        inst = gen_maze(
            height=args.height,
            width=args.width,
            seed=args.seed,
            loop_prob=args.loop_prob,
            border=not args.no_border,
            start_goal_mode=args.start_goal_mode
        )

    out_path = os.path.join(args.out_dir, f"{inst.name}.json")
    save_maze_json(inst, out_path)

    print(
        f"Generated maze '{inst.name}' ({inst.height}x{inst.width}), "
        f"start={inst.start}, goal={inst.goal}, cycles={inst.num_cycles} -> {out_path}"
    )
    if not args.quiet and max(inst.height, inst.width) <= 35:
        print(format_maze_ascii(inst))


if __name__ == "__main__":
    main()