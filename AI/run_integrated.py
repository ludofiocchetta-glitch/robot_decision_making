import argparse
import json
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import unified_planning as up
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner

# Disable verbose Unified Planning engine credits
up.shortcuts.get_environment().credits_stream = None
warnings.filterwarnings("ignore")

from generate_problems import (
    DIRS,
    LEFT_OF,
    RIGHT_OF,
    SokobanInstance,
    write_pddl_problem
)

# Direction vectors on the grid: (dx, dy) where x is column and y is row
DIR_DELTA = DIRS

@dataclass
class SymbolicState:
    """Discrete symbolic state reconstructed from the simulator."""
    robot_cell: Tuple[int, int]
    robot_facing: str
    boxes: Dict[str, Tuple[int, int]]  # box_name -> (x, y)

    def matches(self, other: "SymbolicState") -> bool:
        return (
            self.robot_cell == other.robot_cell
            and self.robot_facing == other.robot_facing
            and self.boxes == other.boxes
        )

    def to_dict(self) -> Dict:
        return {
            "robot_cell": list(self.robot_cell),
            "robot_facing": self.robot_facing,
            "boxes": {k: list(v) for k, v in sorted(self.boxes.items())}
        }


def build_instance_from_layout(layout: Dict, state: SymbolicState) -> SokobanInstance:
    """Rebuilds a SokobanInstance from the static layout and the current symbolic state."""
    walls = {tuple(w) for w in layout["walls"]}
    targets = [tuple(t) for t in layout["targets"]]
    boxes_list = [state.boxes[name] for name in sorted(state.boxes.keys())]
    return SokobanInstance(
        name=layout["name"],
        width=layout["width"],
        height=layout["height"],
        scenario=layout["scenario"],
        seed=layout.get("seed", 0),
        walls=walls,
        robot_start=state.robot_cell,
        robot_facing=state.robot_facing,
        boxes=boxes_list,
        targets=targets
    )


def check_goal(state: SymbolicState, layout: Dict) -> bool:
    """Checks whether the current symbolic state satisfies the Sokoban goal."""
    targets = {tuple(t) for t in layout["targets"]}
    scenario = layout["scenario"]
    if scenario == 2:
        # case 2: all boxes removed by reaching the single target cell
        return len(state.boxes) == 0
    # case 1 and 3: every target cell must be occupied by a box
    box_positions = set(state.boxes.values())
    return targets.issubset(box_positions)


def compute_expected_state(
    state: SymbolicState,
    action_name: str,
    params: List[str],
    layout: Dict
) -> SymbolicState:
    """
    Computes the expected next symbolic state for a Model B action,
    assuming deterministic execution (no failed push).
    """
    new_robot = state.robot_cell
    new_facing = state.robot_facing
    new_boxes = dict(state.boxes)
    targets = {tuple(t) for t in layout["targets"]}

    if action_name in ("turn_left_90", "turn-left"):
        new_facing = LEFT_OF[state.robot_facing]
    elif action_name in ("turn_right_90","turn-right"):
        new_facing = RIGHT_OF[state.robot_facing]
    elif action_name in ("f", "move"):
        dx, dy = DIR_DELTA[state.robot_facing]
        new_robot = (state.robot_cell[0] + dx, state.robot_cell[1] + dy)
    elif action_name == "push":
        dx, dy = DIR_DELTA[state.robot_facing]
        bpos = (state.robot_cell[0] + dx, state.robot_cell[1] + dy)
        tpos = (bpos[0] + dx, bpos[1] + dy)
        new_robot = bpos
        # Find box at bpos
        for bname, pos in new_boxes.items():
            if pos == bpos:
                new_boxes[bname] = tpos
                break
    elif action_name in ("push_remove","push-remove"):
        dx, dy = DIR_DELTA[state.robot_facing]
        bpos = (state.robot_cell[0] + dx, state.robot_cell[1] + dy)
        new_robot = bpos
        for bname, pos in list(new_boxes.items()):
            if pos == bpos:
                del new_boxes[bname]
                break

    return SymbolicState(
        robot_cell=new_robot,
        robot_facing=new_facing,
        boxes=new_boxes
    )


def plan_from_state(
    domain_path: str,
    layout: Dict,
    state: SymbolicState,
    planner_name: str,
    timeout: float,
    tmp_problem_path: str = "logs/tmp_replan_problem.pddl"
) -> Tuple[Optional[List], float, str]:
    """Generates a PDDL problem from the current symbolic state and calls the planner."""
    inst = build_instance_from_layout(layout, state)
    os.makedirs(os.path.dirname(tmp_problem_path) or ".", exist_ok=True)
    write_pddl_problem(inst, "b", tmp_problem_path)

    reader = PDDLReader()
    problem = reader.parse_problem(domain_path, tmp_problem_path)

    t0 = time.perf_counter()
    with OneshotPlanner(name=planner_name) as planner:
        result = planner.solve(problem, timeout=timeout)
    elapsed = time.perf_counter() - t0

    if result is None or result.plan is None:
        status = str(result.status.name) if (result and hasattr(result, "status")) else "ERROR"
        return None, elapsed, status

    return list(result.plan.actions), elapsed, str(result.status.name)


class BaseSimulatorAdapter:
    """Interface between the symbolic executive and the low-level MuJoCo policies."""

    def get_symbolic_state(self) -> SymbolicState:
        raise NotImplementedError

    def execute_action(self, action_name: str, params: List[str]) -> Tuple[bool, str]:
        """Executes one Model B action via the corresponding low-level policy."""
        raise NotImplementedError


class MockSimulatorAdapter(BaseSimulatorAdapter):
    """
    Lightweight simulator adapter for testing execution monitoring and replanning.
    Supports injecting push failures (e.g., due to unknown heavy box weights).
    """

    def __init__(
        self,
        layout: Dict,
        fail_push_at_step: Optional[int] = None,
        heavy_boxes: Optional[Set[str]] = None
    ):
        self.layout = layout
        self.fail_push_at_step = fail_push_at_step
        self.heavy_boxes = heavy_boxes or set()
        self.step_count = 0

        boxes_dict = {f"b{i}": tuple(pos) for i, pos in enumerate(layout["boxes"])}
        self.state = SymbolicState(
            robot_cell=tuple(layout["robot_start"]),
            robot_facing=layout["robot_facing"],
            boxes=boxes_dict
        )

    def get_symbolic_state(self) -> SymbolicState:
        return SymbolicState(
            robot_cell=self.state.robot_cell,
            robot_facing=self.state.robot_facing,
            boxes=dict(self.state.boxes)
        )

    def execute_action(self, action_name: str, params: List[str]) -> Tuple[bool, str]:
        self.step_count += 1

        # Simulate a push failure due to unknown box weight / friction
        if action_name in ("push", "push-remove"):
            dx, dy = DIR_DELTA[self.state.robot_facing]
            bpos = (self.state.robot_cell[0] + dx, self.state.robot_cell[1] + dy)
            pushed_box = next((k for k, v in self.state.boxes.items() if v == bpos), None)

            if self.fail_push_at_step is not None and self.step_count == self.fail_push_at_step:
                # Only fail once on the specified step
                self.fail_push_at_step = None
                return False, f"Push failed at step {self.step_count}: box '{pushed_box}' slipped / did not move."

            if pushed_box in self.heavy_boxes:
                return False, f"Push failed: box '{pushed_box}' is too heavy for the robot."

        self.state = compute_expected_state(self.state, action_name, params, self.layout)
        return True, "OK"


class MuJoCoSimulatorAdapter(BaseSimulatorAdapter):
    """
    Placeholder adapter showing how to plug in the MuJoCo environment and the
    trained differential-drive push policy (plus drive/turn controllers).
    """

    def __init__(self, layout: Dict, model_path: Optional[str] = None, policy_path: Optional[str] = None):
        self.layout = layout
        self.model_path = model_path
        self.policy_path = policy_path
        raise NotImplementedError(
            "Connect your MuJoCo XML scene and trained PyTorch push policy here. "
            "Implement get_symbolic_state() by discretizing (robot_x, robot_y, robot_yaw) "
            "and each box (box_x, box_y) into grid coordinates."
        )


def run_executive(
    domain_path: str,
    layout_path: str,
    planner_name: str = "fast-downward-opt",
    timeout: float = 30.0,
    max_replans: int = 5,
    max_steps: int = 100,
    fail_push_at_step: Optional[int] = None,
    heavy_boxes: Optional[Set[str]] = None,
    log_path: str = "logs/execution_log.json"
) -> Dict:
    """Runs the closed-loop plan-execute-monitor-replan executive."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(layout_path, "r", encoding="utf-8") as f:
        layout = json.load(f)

    sim = MockSimulatorAdapter(
        layout=layout,
        fail_push_at_step=fail_push_at_step,
        heavy_boxes=heavy_boxes
    )

    state = sim.get_symbolic_state()
    replans = 0
    executed_actions = []
    history = []
    total_planning_time = 0.0
    success = False
    stop_reason = ""

    print(f"=== Starting Integrated Execution: {layout['name']} ===")
    print(f"Planner: {planner_name} | Timeout: {timeout}s | Max replans: {max_replans}")

    plan, plan_time, status = plan_from_state(domain_path, layout, state, planner_name, timeout)
    total_planning_time += plan_time
    if plan is None:
        stop_reason = f"No initial plan found ({status})."
        print(f"[STOP] {stop_reason}")
        return {"success": False, "stop_reason": stop_reason, "replans": replans, "steps": 0}

    print(f"[PLAN] Initial plan found: {len(plan)} actions ({plan_time:.3f}s)")
    plan_idx = 0
    step = 0

    while step < max_steps:
        if check_goal(state, layout):
            success = True
            stop_reason = "Goal reached."
            print(f"[SUCCESS] Goal reached in {step} executed actions ({replans} replans).")
            break

        if plan_idx >= len(plan):
            # Replan if plan ended before goal was reached
            if replans >= max_replans:
                stop_reason = "Max replans reached before achieving the goal."
                print(f"[STOP] {stop_reason}")
                break
            replans += 1
            plan, plan_time, status = plan_from_state(domain_path, layout, state, planner_name, timeout)
            total_planning_time += plan_time
            if plan is None:
                stop_reason = f"No plan exists after replan #{replans} ({status})."
                print(f"[STOP] {stop_reason}")
                break
            plan_idx = 0
            continue

        act = plan[plan_idx]
        act_name = act.action.name
        act_params = [str(p) for p in act.actual_parameters]
        expected_state = compute_expected_state(state, act_name, act_params, layout)

        ok, msg = sim.execute_action(act_name, act_params)
        observed_state = sim.get_symbolic_state()
        step += 1

        mismatch = not observed_state.matches(expected_state)
        event = {
            "step": step,
            "action": f"{act_name}({', '.join(act_params)})",
            "policy_ok": ok,
            "message": msg,
            "expected": expected_state.to_dict(),
            "observed": observed_state.to_dict(),
            "mismatch": mismatch
        }
        history.append(event)
        executed_actions.append(event["action"])

        if mismatch:
            print(f"[STEP {step:02d}] {act_name} -> MISMATCH ({msg}). Rebuilding state & replanning...")
            state = observed_state
            if replans >= max_replans:
                stop_reason = f"Max replans ({max_replans}) exceeded after mismatch."
                print(f"[STOP] {stop_reason}")
                break
            replans += 1
            plan, plan_time, status = plan_from_state(domain_path, layout, state, planner_name, timeout)
            total_planning_time += plan_time
            if plan is None:
                stop_reason = f"No valid plan exists from current state ({status})."
                print(f"[STOP] {stop_reason}")
                break
            print(f"[REPLAN #{replans}] New plan found: {len(plan)} actions ({plan_time:.3f}s)")
            plan_idx = 0
        else:
            print(f"[STEP {step:02d}] {act_name} -> OK")
            state = observed_state
            plan_idx += 1

    if not success and not stop_reason:
        stop_reason = f"Max steps ({max_steps}) reached."
        print(f"[STOP] {stop_reason}")

    report = {
        "instance": layout["name"],
        "planner": planner_name,
        "success": success,
        "stop_reason": stop_reason,
        "executed_steps": step,
        "replans": replans,
        "total_planning_time_s": round(total_planning_time, 4),
        "executed_actions": executed_actions,
        "history": history
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Execution log saved to: {log_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Integrated execution, monitoring & replanning for Sokoban (Task 1)")
    parser.add_argument("--domain", type=str, default="sokoban_model_b.pddl")
    parser.add_argument("--layout", type=str, default="problems_bench/ref_5x5_s3_layout.json")
    parser.add_argument("--planner", type=str, default="fast-downward-opt")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-replans", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--fail-push-at-step", type=int, default=None, help="Inject a one-time push failure at this step")
    parser.add_argument("--heavy-box", type=str, nargs="*", default=[], help="Box names that always fail to push (unsolvable test)")
    parser.add_argument("--log", type=str, default="logs/execution_log.json")
    args = parser.parse_args()

    run_executive(
        domain_path=args.domain,
        layout_path=args.layout,
        planner_name=args.planner,
        timeout=args.timeout,
        max_replans=args.max_replans,
        max_steps=args.max_steps,
        fail_push_at_step=args.fail_push_at_step,
        heavy_boxes=set(args.heavy_box),
        log_path=args.log
    )


if __name__ == "__main__":
    main()