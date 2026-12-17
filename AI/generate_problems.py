import argparse
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple, Set, Optional

# cardinal direction: (dr, dc) with rows that grow on sud
DIRS = {
    "n": (-1, 0),
    "e": (0, 1),
    "s": (1, 0),
    "w": (0, -1)
}

LEFT_OF = {"n": "w", "w": "s", "s": "e", "e": "n"}
RIGHT_OF = {"n": "e", "e": "s", "s": "w", "w": "n"}


@dataclass
class SokobanInstance:
    name: str
    width: int
    height: int
    scenario: int
    walls: List[Tuple[int, int]]
    robot_start: Tuple[int, int]
    robot_facing: str
    boxes: List[Tuple[int, int]]
    targets: List[Tuple[int, int]]
    seed: Optional[int] = None
    reverse_steps: int = 0


def cell_name(r: int, c: int) -> str:
    return f"c_{r}_{c}"


def get_reference_instance() -> SokobanInstance:
    """
    5x5 istance (case 3):
    robot at (2,1) facing East, boxes at (1,1) and (3,1),
    target at (0,3) and (3,3), walls at (2,3) and (4,4).
    """
    return SokobanInstance(
        name="ref_5x5_s3",
        width=5,
        height=5,
        scenario=3,
        walls=[(2, 3), (4, 4)],
        robot_start=(2, 1),
        robot_facing="e",
        boxes=[(1, 1), (3, 1)],
        targets=[(0, 3), (3, 3)],
        seed=0,
        reverse_steps=0
    )


def generate_instance(
    width: int,
    height: int,
    scenario: int,
    num_boxes: int,
    seed: int,
    wall_prob: float = 0.12,
    reverse_steps: Optional[int] = None
) -> SokobanInstance:
    """
    generate an istance guaranteed solvable through Reverse Play (pulling):
    1. create a grid with some random internal walls.
    2. put the targets (1 for case 1 e 2; num_boxesfor case 3).
    3. put the boxes on the target and the robot on an adjacent empty cell.
    4. do K random moves casuali backwards (move o pull).
    """
    rng = random.Random(seed)
    if scenario == 1:
        num_boxes = 1

    if reverse_steps is None:
        reverse_steps = max(15, width * height * 2)

    all_cells = [(r, c) for r in range(height) for c in range(width)]

    # random internal walls (leave a margin of empty cells)
    walls: Set[Tuple[int, int]] = set()
    for r, c in all_cells:
        if 0 < r < height - 1 and 0 < c < width - 1 and rng.random() < wall_prob:
            walls.add((r, c))

    free_cells = [p for p in all_cells if p not in walls]
    num_targets = 1 if scenario in (1, 2) else num_boxes

    if len(free_cells) < num_boxes + 2:
        raise ValueError("Mappa troppo piccola o troppo piena di muri per il numero di scatole.")

    targets = rng.sample(free_cells, num_targets)

    # initial state for the reverse play: boxes already on target
    if scenario in (1, 3):
        box_positions = list(targets)
    else:
        # case 2: all the boxes start superimposed on the single target
        # and are extracted one at a time during the reverse play
        box_positions = [targets[0] for _ in range(num_boxes)]

    # Robot on a free cell different from target
    non_target_free = [p for p in free_cells if p not in targets]
    robot_pos = rng.choice(non_target_free)
    box_set = set(box_positions)

    # Reverse play: the robot move in d and can push the box in -d
    for _ in range(reverse_steps):
        r, c = robot_pos
        moves = []

        for d, (dr, dc) in DIRS.items():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            if (nr, nc) in walls or (nr, nc) in box_set:
                continue

            # only walking backwards
            moves.append(("walk", (nr, nc), None, None))

            # pull of a box on the opposite cell (r - dr, c - dc)
            pr, pc = r - dr, c - dc
            for idx, bp in enumerate(box_positions):
                if bp == (pr, pc):
                    # for case 2, allow the boxes to be pulled out of the target area
                    # only if the robot is free to make space
                    moves.append(("pull", (nr, nc), idx, (r, c)))
                    break

        if not moves:
            break

        # Slightly favor the pulls to better mix up the boxes.
        pulls = [m for m in moves if m[0] == "pull"]
        chosen = rng.choice(pulls) if (pulls and rng.random() < 0.45) else rng.choice(moves)

        action_type, new_robot, box_idx, new_box = chosen
        robot_pos = new_robot
        if action_type == "pull":
            old_box = box_positions[box_idx]
            box_positions[box_idx] = new_box
            # update the set of the cells fully by the boxes
            box_set = set(box_positions)

    robot_facing = rng.choice(list(DIRS.keys()))
    name = f"soko_{width}x{height}_s{scenario}_b{num_boxes}_seed{seed}"

    return SokobanInstance(
        name=name,
        width=width,
        height=height,
        scenario=scenario,
        walls=sorted(list(walls)),
        robot_start=robot_pos,
        robot_facing=robot_facing,
        boxes=box_positions,
        targets=targets,
        seed=seed,
        reverse_steps=reverse_steps
    )


def write_pddl_problem(inst: SokobanInstance, model: str, out_path: str) -> None:
    """
    Export the file PDDL for 'a' (sokoban_model_a) or 'b' (sokoban_model_b).
    """
    assert model in ("a", "b")
    domain_name = "sokoban-model-a" if model == "a" else "sokoban-model-b"
    walls_set = set(inst.walls)

    free_cells = [
        (r, c)
        for r in range(inst.height)
        for c in range(inst.width)
        if (r, c) not in walls_set
    ]
    box_names = [f"b{i+1}" for i in range(len(inst.boxes))]

    # Initially occupied cells (robot + boxes)
    occupied = {inst.robot_start} | set(inst.boxes)

    lines = [
        f"(define (problem {inst.name}-model-{model})",
        f"  (:domain {domain_name})",
        "",
        "  (:objects",
        "    " + " ".join(cell_name(r, c) for r, c in free_cells) + " - loc",
        "    n e s w - dir",
        "    " + " ".join(box_names) + " - box",
        "  )",
        "",
        "  (:init",
        "    (= (total-cost) 0)",
        f"    (robot-at {cell_name(*inst.robot_start)})",
    ]

    if model == "b":
        lines.append(f"    (facing {inst.robot_facing})")
        for d1, d2 in LEFT_OF.items():
            lines.append(f"    (left-dir {d1} {d2})")
        for d1, d2 in RIGHT_OF.items():
            lines.append(f"    (right-dir {d1} {d2})")

    # boxes positions
    for bn, (br, bc) in zip(box_names, inst.boxes):
        lines.append(f"    (box-at {bn} {cell_name(br, bc)})")

    # free cells
    for r, c in free_cells:
        if (r, c) not in occupied:
            lines.append(f"    (clear {cell_name(r, c)})")

    # target cells
    for tr, tc in inst.targets:
        lines.append(f"    (is-goal {cell_name(tr, tc)})")

    # Adjacencies between free cells
    for r, c in free_cells:
        for d, (dr, dc) in DIRS.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < inst.height and 0 <= nc < inst.width and (nr, nc) not in walls_set:
                lines.append(f"    (adj {cell_name(r, c)} {cell_name(nr, nc)} {d})")

    lines.append("  )")
    lines.append("")

    # Goal
    if inst.scenario == 2:
        goals = [f"(box-done {bn})" for bn in box_names]
    else:
        # case 1 and case 3 direct assignment box->target;
        goals = [f"(box-at {bn} {cell_name(*t)})" for bn, t in zip(box_names, inst.targets)]

    lines.append("  (:goal (and")
    for g in goals:
        lines.append(f"    {g}")
    lines.append("  ))")
    lines.append("  (:metric minimize (total-cost))")
    lines.append(")")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_layout_json(inst: SokobanInstance, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(asdict(inst), f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Generator of Sokoban instances (PDDL + JSON MuJoCo)")
    parser.add_argument("--reference", action="store_true", help="Generates the 5x5 grid from PDF")
    parser.add_argument("--width", type=int, default=5)
    parser.add_argument("--height", type=int, default=5)
    parser.add_argument("--scenario", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--boxes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="problems")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.reference:
        inst = get_reference_instance()
    else:
        inst = generate_instance(args.width, args.height, args.scenario, args.boxes, args.seed)

    pddl_a = os.path.join(args.out_dir, f"{inst.name}_model_a.pddl")
    pddl_b = os.path.join(args.out_dir, f"{inst.name}_model_b.pddl")
    json_path = os.path.join(args.out_dir, f"{inst.name}_layout.json")

    write_pddl_problem(inst, "a", pddl_a)
    write_pddl_problem(inst, "b", pddl_b)
    write_layout_json(inst, json_path)

    print(f"Generata istanza '{inst.name}':")
    print(f"  - PDDL Modello A: {pddl_a}")
    print(f"  - PDDL Modello B: {pddl_b}")
    print(f"  - Layout MuJoCo : {json_path}")


if __name__ == "__main__":
    main()