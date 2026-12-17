import argparse
import time
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, PlanValidator


def solve_and_validate(domain_path: str, problem_path: str, planner_name: str, timeout: float = 60.0):
    reader = PDDLReader()
    problem = reader.parse_problem(domain_path, problem_path)

    t0 = time.perf_counter()
    with OneshotPlanner(name=planner_name) as planner:
        result = planner.solve(problem, timeout=timeout)
    elapsed = time.perf_counter() - t0

    print(f"\n=== {planner_name} | {problem_path} ===")
    print(f"Status : {result.status}")
    print(f"Time   : {elapsed:.4f} s")

    if result.plan is None:
        print("No plan found.")
        return None

    actions = result.plan.actions
    print(f"Length : {len(actions)} actions")

    # independent validation of the plan
    with PlanValidator(name="sequential_plan_validator") as validator:
        val_res = validator.validate(problem, result.plan)
    print(f"Valid? : {val_res.status}")

    print("\nPlan:")
    for i, a in enumerate(actions, 1):
        print(f"  {i:2d}. {a}")

    return result


def main():
    parser = argparse.ArgumentParser(description="solve and valid a Sokoban PDDL problem")
    parser.add_argument("--domain", type=str, required=True)
    parser.add_argument("--problem", type=str, required=True)
    parser.add_argument(
        "--planner",
        type=str,
        default="fast-downward-opt",
        choices=["fast-downward-opt", "fast-downward"],
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    solve_and_validate(args.domain, args.problem, args.planner, args.timeout)


if __name__ == "__main__":
    main()