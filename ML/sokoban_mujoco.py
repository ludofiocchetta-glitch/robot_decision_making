import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (SCRIPT_DIR, SCRIPT_DIR / "ML", SCRIPT_DIR.parent / "ML"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

# Import env before mujoco so MUJOCO_GL=egl is configured on Linux/Colab
from controllers import DriveController, PushController
from env import encode_state, wheel_base, wheel_radius, wrap_angle
from train import load_push_policy
import mujoco

CELL_SIZE = 1.0
BOX_HALF = 0.15
WALL_HEIGHT = 0.50
ROBOT_Z = 0.10
CHASSIS_HALF_WIDTH = wheel_base / 2.0 - 0.03

# Mapping (row, col) -> (x, y) world frame in MuJoCo, aligned with DIRS:
# n: (-1, 0) -> yaw = +pi/2 (+y)
# s: (+1, 0) -> yaw = -pi/2 (-y)
# e: (0, +1) -> yaw = 0     (+x)
# w: (0, -1) -> yaw = pi    (-x)
FACING_TO_YAW_DEG = {"e": 0.0, "n": 90.0, "w": 180.0, "s": -90.0}
FACING_TO_YAW = {"e": 0.0, "n": np.pi / 2.0, "w": np.pi, "s": -np.pi / 2.0}


def rc_to_xy(row: int, col: int, height: int) -> tuple[float, float]:
    """Convert grid (row, col) coordinates to MuJoCo (x, y) world coordinates."""
    return col * CELL_SIZE, (height - 1 - row) * CELL_SIZE


def parse_ai_plan(log_path: Path) -> list[tuple]:
    """Convert executed_actions from AI execution_log.json into action tuples."""
    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "executed_actions" not in data:
        raise KeyError(f"Missing 'executed_actions' field in log file: {log_path}")

    plan = []
    for act_str in data["executed_actions"]:
        name = act_str.split("(")[0].strip()
        if name in ("turn_left_90", "turn_right_90", "f"):
            plan.append((name,))
        elif name == "push":
            # e.g., push(c_2_1, c_1_1, c_0_1, n, b1) -> PDDL and XML share box names (b1, b2, ...)
            args = [a.strip() for a in act_str.split("(")[1].rstrip(")").split(",")]
            box_name = args[-1]
            plan.append(("push", box_name))
        else:
            raise ValueError(f"Unsupported action in execution log: {act_str}")
    return plan


def build_sokoban_xml(layout: dict, box_mass: float = 1.0, box_friction: float = 0.2) -> str:
    """Build the full Sokoban MJCF scene matching env.py physics."""
    H, W = layout["height"], layout["width"]
    r_row, r_col = layout["robot_start"]
    rx, ry = rc_to_xy(r_row, r_col, H)
    ryaw = FACING_TO_YAW_DEG[layout["robot_facing"]]

    bodies = []
    excludes = []

    # Targets (visual only, no collision)
    for i, (tr, tc) in enumerate(layout["targets"], start=1):
        tx, ty = rc_to_xy(tr, tc, H)
        bodies.append(f"""
        <body name="target_{i}" pos="{tx:.3f} {ty:.3f} 0.005">
            <geom type="box" size="0.30 0.30 0.005" rgba="0.3 0.8 0.3 0.45" contype="0" conaffinity="0"/>
        </body>""")

    # Internal walls
    for i, (wr, wc) in enumerate(layout["walls"], start=1):
        wx, wy = rc_to_xy(wr, wc, H)
        bodies.append(f"""
        <body name="wall_{i}" pos="{wx:.3f} {wy:.3f} {WALL_HEIGHT/2:.3f}">
            <geom type="box" size="{CELL_SIZE/2:.3f} {CELL_SIZE/2:.3f} {WALL_HEIGHT/2:.3f}" rgba="0.45 0.45 0.50 1"/>
        </body>""")

    # Boxes (named b1, b2, ... matching PDDL action parameters)
    for i, (br, bc) in enumerate(layout["boxes"], start=1):
        bx, by = rc_to_xy(br, bc, H)
        bname = f"b{i}"
        bodies.append(f"""
        <body name="{bname}" pos="{bx:.3f} {by:.3f} {BOX_HALF:.3f}">
            <freejoint name="{bname}_freejoint"/>
            <geom name="{bname}" type="box" size="{BOX_HALF} {BOX_HALF} {BOX_HALF}"
                  mass="{box_mass}" priority="1" friction="{box_friction} 0.001 0.001"
                  rgba="0.75 0.5 0.25 1"/>
        </body>""")
        excludes.append(f'<exclude body1="left_wheel" body2="{bname}"/>')
        excludes.append(f'<exclude body1="right_wheel" body2="{bname}"/>')

    center_x = (W - 1) * CELL_SIZE / 2.0
    center_y = (H - 1) * CELL_SIZE / 2.0

    return f"""
<mujoco model="sokoban_ai_ml">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>
    <visual><global offwidth="1280" offheight="720"/></visual>
    <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.3 0.3 0.4" rgb2="0.4 0.4 0.6"
                 width="300" height="300" mark="edge" markrgb=".9 .9 .9"/>
        <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>
    <worldbody>
        <light diffuse=".7 .7 .7" pos="{center_x:.2f} {center_y:.2f} 6" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="10 10 0.1" material="grid_mat" condim="3" friction="1.0 0.001 0.001"/>

        <body name="diffdrive" pos="{rx:.3f} {ry:.3f} {ROBOT_Z:.3f}" euler="0 0 {ryaw:.1f}">
            <joint type="free" name="root"/>
            <geom type="box" pos="-0.1 0 0" size="0.2 {CHASSIS_HALF_WIDTH:.4f} 0.05" rgba="0 0.9 0 1" density="1000"/>
            <body name="left_wheel" pos="0 {wheel_base/2:.4f} 0">
                <joint type="hinge" axis="0 1 0" name="left_wheel_joint"/>
                <geom type="cylinder" size="{wheel_radius} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="right_wheel" pos="0 {-wheel_base/2:.4f} 0">
                <joint type="hinge" axis="0 1 0" name="right_wheel_joint"/>
                <geom type="cylinder" size="{wheel_radius} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="caster" pos="-0.15 0 -0.05">
                <joint type="ball" name="caster_joint"/>
                <geom type="sphere" size="0.05" rgba="0.5 0.5 0.5 1" density="200"/>
            </body>
        </body>
        {''.join(bodies)}
    </worldbody>
    <contact>{''.join(excludes)}</contact>
    <actuator>
        <velocity joint="left_wheel_joint" ctrlrange="-5 5" kv="1.0" name="left_velocity_actuator"/>
        <velocity joint="right_wheel_joint" ctrlrange="-5 5" kv="1.0" name="right_velocity_actuator"/>
    </actuator>
</mujoco>
"""


def hold_frames(model, data, duration: float, fps: int, renderer, cam, frames: list) -> None:
    """Keep the robot stationary for a short duration while recording frames."""
    frame_interval = 1.0 / fps
    frame_skip = max(1, int(round(frame_interval / model.opt.timestep)))
    n_steps = int(round(duration / frame_interval))

    data.ctrl[0], data.ctrl[1] = 0.0, 0.0
    for _ in range(n_steps):
        mujoco.mj_step(model, data, frame_skip)
        if renderer is not None and frames is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())


def run_until_cam(
    model, data, controller, box_name, target_xy, done_fn,
    max_duration: float = 10.0, settle_duration: float = 0.0,
    fps: int = 25, renderer=None, cam=None, frames=None,
) -> bool:
    """Run closed-loop control until done_fn returns True or max_duration expires."""
    frame_interval = 1.0 / fps
    frame_skip = max(1, int(round(frame_interval / model.opt.timestep)))
    max_steps = int(round(max_duration / frame_interval))

    ok = False
    for _ in range(max_steps):
        state, info = encode_state(model, data, target_xy, box_name=box_name)
        if done_fn(state, info):
            ok = True
            break
        ctrl = controller.step(state, info)
        data.ctrl[0], data.ctrl[1] = ctrl[0], ctrl[1]
        mujoco.mj_step(model, data, frame_skip)
        if renderer is not None and frames is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    if settle_duration > 0.0:
        hold_frames(model, data, settle_duration, fps, renderer, cam, frames)

    return ok


def retreat_to_cell(
    model, data, drive_ctrl, retreat_xy, target_yaw: float,
    max_duration: float = 5.0, fps: int = 25, renderer=None, cam=None, frames=None,
) -> None:
    """Reverse straight back to the cell center to clear the box and reset distance (~1.0 m)."""
    frame_interval = 1.0 / fps
    frame_skip = max(1, int(round(frame_interval / model.opt.timestep)))
    max_steps = int(round(max_duration / frame_interval))
    forward_vec = np.array([np.cos(target_yaw), np.sin(target_yaw)], dtype=float)

    for _ in range(max_steps):
        _, info = encode_state(model, data, retreat_xy, box_name=None)
        back_err = float(np.dot(info["robot"]["robot_xy"] - retreat_xy, forward_vec))
        if back_err <= 0.02:
            break
        v_lin = -float(np.clip(1.5 * back_err, 0.15, 0.35))
        yaw_err = wrap_angle(target_yaw - info["robot"]["robot_yaw"])
        v_ang = float(np.clip(2.5 * yaw_err, -1.0, 1.0))
        data.ctrl[0], data.ctrl[1] = drive_ctrl.diffdrive(v_lin, v_ang)
        mujoco.mj_step(model, data, frame_skip)
        if renderer is not None and frames is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    hold_frames(model, data, 0.2, fps, renderer, cam, frames)


def execute_sokoban_plan(
    model, data, layout: dict, plan: list[tuple], drive_ctrl, push_ctrl,
    cell_size: float = CELL_SIZE, renderer=None, cam=None, fps: int = 25,
) -> list[np.ndarray]:
    """Execute the symbolic AI plan anchored to exact grid cell centers."""
    frames: list[np.ndarray] = []
    H = layout["height"]
    grid_xy = np.array(rc_to_xy(layout["robot_start"][0], layout["robot_start"][1], H), dtype=float)
    grid_yaw = FACING_TO_YAW[layout["robot_facing"]]

    # Brief pause at the initial configuration for video clarity
    hold_frames(model, data, 0.5, fps, renderer, cam, frames)

    for step_idx, action in enumerate(plan):
        kind = action[0]

        if kind in ("turn_left_90", "turn_right_90"):
            delta = np.pi / 2.0 if kind == "turn_left_90" else -np.pi / 2.0
            grid_yaw = wrap_angle(grid_yaw + delta)
            drive_ctrl.target_yaw = grid_yaw
            ok = run_until_cam(
                model, data, drive_ctrl, box_name=None, target_xy=grid_xy,
                done_fn=lambda s, i, y=grid_yaw: abs(wrap_angle(y - i["robot"]["robot_yaw"])) < 0.025,
                max_duration=4.0, settle_duration=0.2, fps=fps,
                renderer=renderer, cam=cam, frames=frames,
            )
            drive_ctrl.target_yaw = None
            print(f"[{step_idx:02d}] {action} -> {'OK' if ok else 'TIMEOUT'}")

        elif kind == "f":
            u = np.array([np.cos(grid_yaw), np.sin(grid_yaw)], dtype=float)
            grid_xy = np.round(grid_xy + cell_size * u, 4)
            ok = run_until_cam(
                model, data, drive_ctrl, box_name=None, target_xy=grid_xy,
                done_fn=lambda s, i, t=grid_xy: np.linalg.norm(t - i["robot"]["robot_xy"]) < 0.03,
                max_duration=6.0, settle_duration=0.2, fps=fps,
                renderer=renderer, cam=cam, frames=frames,
            )
            print(f"[{step_idx:02d}] {action} -> {'OK' if ok else 'TIMEOUT'}")

        elif kind == "push":
            bname = action[1]
            u = np.array([np.cos(grid_yaw), np.sin(grid_yaw)], dtype=float)
            box_cell_xy = np.round(grid_xy + cell_size * u, 4)
            box_target_xy = np.round(box_cell_xy + cell_size * u, 4)

            ok = run_until_cam(
                model, data, push_ctrl, box_name=bname, target_xy=box_target_xy,
                done_fn=lambda s, i, t=box_target_xy: np.linalg.norm(t - i["box"]["box_xy"]) < 0.03,
                max_duration=10.0, settle_duration=0.5, fps=fps,
                renderer=renderer, cam=cam, frames=frames,
            )
            final_err_cm = float(np.linalg.norm(box_target_xy - data.body(bname).xpos[:2]) * 100.0)

            # Update symbolic cell and reverse back to its center so subsequent turns/pushes stay in distribution
            grid_xy = box_cell_xy
            retreat_to_cell(
                model, data, drive_ctrl, grid_xy, grid_yaw,
                max_duration=5.0, fps=fps, renderer=renderer, cam=cam, frames=frames,
            )
            print(f"[{step_idx:02d}] {action} -> {'OK' if ok else 'TIMEOUT'} (err={final_err_cm:.1f} cm)")

        else:
            raise ValueError(f"Unsupported action: {action}")

    # Brief pause at the final configuration showing boxes on targets
    hold_frames(model, data, 1.0, fps, renderer, cam, frames)
    return frames


def main() -> None:
    layout_path = SCRIPT_DIR.parent / "AI" / "problems_bench" / "ref_5x5_s3_layout.json"
    log_path = SCRIPT_DIR.parent / "AI" / "logs" / "execution_log.json"
    ckpt_path = SCRIPT_DIR / "best_push_policy_tuned.pt"
    out_video = SCRIPT_DIR / "videos" / "sokoban_full_ai_ml.mp4"
    out_video.parent.mkdir(parents=True, exist_ok=True)

    for required_path in (layout_path, log_path, ckpt_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required file not found: {required_path}")

    with open(layout_path, "r", encoding="utf-8") as f:
        layout = json.load(f)

    plan = parse_ai_plan(log_path)
    print(f"Loaded AI plan with {len(plan)} actions.")

    model = mujoco.MjModel.from_xml_string(build_sokoban_xml(layout))
    data = mujoco.MjData(model)

    policy, mean, std = load_push_policy(ckpt_path, device="cpu")
    drive_ctrl = DriveController(wheel_base=wheel_base, wheel_radius=wheel_radius)
    push_ctrl = PushController(
        wheel_base=wheel_base, wheel_radius=wheel_radius,
        policy=policy, mean=mean, std=std,
    )

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [
        (layout["width"] - 1) * CELL_SIZE / 2.0,
        (layout["height"] - 1) * CELL_SIZE / 2.0,
        0.0,
    ]
    cam.distance = max(layout["width"], layout["height"]) * 1.45
    cam.elevation = -60.0
    cam.azimuth = 90.0

    fps = 25
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        frames = execute_sokoban_plan(
            model, data, layout, plan, drive_ctrl, push_ctrl,
            cell_size=CELL_SIZE, renderer=renderer, cam=cam, fps=fps,
        )
    finally:
        renderer.close()

    if not frames:
        raise RuntimeError("No frames were captured; cannot write output video.")

    imageio.mimsave(str(out_video), frames, fps=fps)
    print(f"Video saved to {out_video} ({len(frames)} frames)")

    target_xys = [np.array(rc_to_xy(tr, tc, layout["height"]), dtype=float) for tr, tc in layout["targets"]]
    for i in range(1, len(layout["boxes"]) + 1):
        bname = f"b{i}"
        bxy = data.body(bname).xpos[:2]
        min_d_cm = float(min(np.linalg.norm(bxy - txy) for txy in target_xys) * 100.0)
        print(f"Final distance of {bname} to nearest target: {min_d_cm:.1f} cm")


if __name__ == "__main__":
    main()