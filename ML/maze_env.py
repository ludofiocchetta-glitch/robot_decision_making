import os
# Force headless EGL if MUJOCO_GL isn't already set by the user/environment
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# helpers coordinates (right-handed: +X = North, +Y = West, +Z = Up)
# ---------------------------------------------------------------------------

def cell_to_world(row: int, col: int, n_rows: int, n_cols: int, cell_size: float = 1.0) -> tuple[float, float]:
    """Map grid index (row, col) to world (x, y) centered at (0, 0)."""
    x = ((n_rows - 1) / 2.0 - row) * cell_size
    y = ((n_cols - 1) / 2.0 - col) * cell_size
    return float(x), float(y)


def world_to_cell(x: float, y: float, n_rows: int, n_cols: int, cell_size: float = 1.0) -> tuple[int, int]:
    """Inverse of cell_to_world: snap world (x, y) to nearest grid index (row, col)."""
    row = int(round((n_rows - 1) / 2.0 - x / cell_size))
    col = int(round((n_cols - 1) / 2.0 - y / cell_size))
    return row, col


# ---------------------------------------------------------------------------
# MJCF builders
# ---------------------------------------------------------------------------

def grid_blocks_to_wall_xml(
    grid,
    cell_size: float = 1.0,
    wall_height: float = 0.35,
    rgba_str: str = "0.35 0.35 0.42 1",
    friction: str = "0.5 0.001 0.001"
) -> str:
    """Convert a 2D occupancy grid (1 = wall block, 0 = free) to MuJoCo box geoms."""
    arr = np.asarray(grid)
    n_rows, n_cols = arr.shape
    half_xy = cell_size / 2.0
    half_z = wall_height / 2.0
    lines = []
    for r in range(n_rows):
        for c in range(n_cols):
            if arr[r, c] != 0:
                cx, cy = cell_to_world(r, c, n_rows, n_cols, cell_size)
                lines.append(
                    f'        <geom name="wall_b_{r}_{c}" type="box" '
                    f'pos="{cx:.4f} {cy:.4f} {half_z:.4f}" '
                    f'size="{half_xy:.4f} {half_xy:.4f} {half_z:.4f}" '
                    f'rgba="{rgba_str}" condim="3" friction="{friction}"/>'
                )
    return "\n".join(lines)


def cell_edges_to_wall_xml(
    n_rows: int,
    n_cols: int,
    edges=(),
    cell_size: float = 1.0,
    wall_height: float = 0.35,
    wall_thickness: float = 0.06,
    add_border: bool = True,
    rgba_str: str = "0.35 0.35 0.42 1",
    friction: str = "0.5 0.001 0.001"
) -> str:
    """Convert thin walls on cell edges (row, col, 'N'|'S'|'E'|'W') to deduplicated box geoms."""
    all_edges = list(edges)
    if add_border:
        for c in range(n_cols):
            all_edges.append((0, c, "N"))
            all_edges.append((n_rows - 1, c, "S"))
        for r in range(n_rows):
            all_edges.append((r, 0, "W"))
            all_edges.append((r, n_cols - 1, "E"))

    half = cell_size / 2.0
    half_t = wall_thickness / 2.0
    half_z = wall_height / 2.0
    seen = set()
    lines = []

    for r, c, side in all_edges:
        side = side.upper()
        cx, cy = cell_to_world(r, c, n_rows, n_cols, cell_size)
        if side == "N":
            wx, wy, hx, hy, orient = cx + half, cy, half_t, half + half_t, "H"
        elif side == "S":
            wx, wy, hx, hy, orient = cx - half, cy, half_t, half + half_t, "H"
        elif side == "W":
            wx, wy, hx, hy, orient = cx, cy + half, half + half_t, half_t, "V"
        elif side == "E":
            wx, wy, hx, hy, orient = cx, cy - half, half + half_t, half_t, "V"
        else:
            raise ValueError(f"Invalid wall side '{side}'; expected N/S/E/W.")

        key = (orient, round(wx, 6), round(wy, 6))
        if key in seen:
            continue
        seen.add(key)

        lines.append(
            f'        <geom name="wall_e_{len(seen) - 1}" type="box" '
            f'pos="{wx:.4f} {wy:.4f} {half_z:.4f}" '
            f'size="{hx:.4f} {hy:.4f} {half_z:.4f}" '
            f'rgba="{rgba_str}" condim="3" friction="{friction}"/>'
        )
    return "\n".join(lines)


def build_ant_xml(
    pos=(0, 0, 0),
    yaw: float = 0.0,  # degrees (MJCF default compiler angle="degree")
    robot_body: str = "ant",
    body_density: float = 1500,
    rgba_str: str = "1 0 0 1",
    torso_r: float = 0.05,
    leg_l: float = 0.04,
    leg_r: float = 0.02,
    hip_range=(-30, 30),
    ankle_range=(0, 60),
    motor_gear: float = 1.0,
    ctrl_eff_range=(-1.0, 1.0),
    fix_floor: bool = False,
    floor_size: float = 10.0,
    extra_world_xml: str = "",
    add_track_camera: bool = False
) -> str:
    extra_plane = (
        "" if fix_floor else f'<geom type="plane" size="{floor_size} {floor_size} 0.1" rgba=".9 .9 .9 1"/>'
    )
    track_cam_xml = (
        '<camera name="track" mode="trackcom" pos="-0.6 -0.6 0.6" '
        'xyaxes="0.7071 -0.7071 0 0.4082 0.4082 0.8165"/>'
        if add_track_camera
        else ""
    )
    return f"""
<mujoco model="ant_robot">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>

    <asset>
      <texture name="grid" type="2d" builtin="checker" rgb1="0.3 0.3 0.4" rgb2="0.4 0.4 0.6"
        width="300" height="300" mark="edge" markrgb=".9 .9 .9"/>
      <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>

    <worldbody>
        <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
        {extra_plane}
        <geom name="floor" type="plane" size="{floor_size} {floor_size} 0.1"
              material="grid_mat" condim="3"
              friction="1.0 0.001 0.001" />
        {extra_world_xml}

        <body name="{robot_body}" pos="{pos[0]} {pos[1]} {pos[2] + leg_l * 2 + leg_r}" euler="0 0 {yaw}">
            {track_cam_xml}
            <geom name="{robot_body}_geom" pos="0 0 0" size="{torso_r}" type="sphere" rgba="{rgba_str}" density="{body_density}" />
            <geom name="eye1_geom" pos="{torso_r * 7 / 8} 0.02 {torso_r / 2}" size="{torso_r / 4}" type="sphere" rgba="0 0 0 1" mass="0.000001" />
            <geom name="eye2_geom" pos="{torso_r * 7 / 8} -0.02 {torso_r / 2}" size="{torso_r / 4}" type="sphere" rgba="0 0 0 1" mass="0.000001" />
            <joint armature="0" damping="0" limited="false" margin="0.01"
                name="ant_freejoint" pos="0 0 0" type="free"/>

            <body name="front_left_leg" pos="0 0 0">
              <geom fromto="0.0 0.0 0.0 {leg_l} {leg_l} 0.0" name="aux_1_geom" size="{leg_r}" type="capsule"/>
              <body name="aux_1" pos="{leg_l} {leg_l} 0">
                <joint axis="0 0 1" name="hip_fl" pos="0.0 0.0 0.0" limited="true" range="{hip_range[0]} {hip_range[1]}" type="hinge"/>
                <geom fromto="0.0 0.0 0.0 {leg_l} {leg_l} 0.0" name="fl_leg_geom" size="{leg_r}" type="capsule"/>
                <body pos="{leg_l} {leg_l} 0" euler="0 0 0">
                  <joint axis="1 -1 0" name="ankle_fl" pos="0.0 0.0 0.0" limited="true" range="{ankle_range[0]} {ankle_range[1]}" type="hinge"/>
                  <geom pos="0.0 0.0 {-leg_l}" euler="0 0 0" name="fl_ankle_geom" size="{leg_r} {leg_l}" type="capsule"/>
                  <geom pos="0.0 0.0 {-2 * leg_l - 0.001}" name="fl_tip" size="{leg_r}" type="sphere" rgba="0 0 0 1"/>
                </body>
              </body>
            </body>
            <body name="front_right_leg" pos="0 0 0">
              <geom fromto="0.0 0.0 0.0 {leg_l} {-leg_l} 0.0" name="aux_2_geom" size="{leg_r}" type="capsule"/>
              <body name="aux_2" pos="{leg_l} {-leg_l} 0">
                <joint axis="0 0 1" name="hip_fr" pos="0.0 0.0 0.0" limited="true" range="{hip_range[0]} {hip_range[1]}" type="hinge"/>
                <geom fromto="0.0 0.0 0.0 {leg_l} {-leg_l} 0.0" name="fr_leg_geom" size="{leg_r}" type="capsule"/>
                <body pos="{leg_l} {-leg_l} 0" euler="0 0 0">
                  <joint axis="-1 -1 0" name="ankle_fr" pos="0.0 0.0 0.0" limited="true" range="{ankle_range[0]} {ankle_range[1]}" type="hinge"/>
                  <geom pos="0.0 0.0 {-leg_l}" euler="0 0 0" name="fr_ankle_geom" size="{leg_r} {leg_l}" type="capsule"/>
                  <geom pos="0.0 0.0 {-2 * leg_l - 0.001}" name="fr_tip" size="{leg_r}" type="sphere" rgba="0 0 0 1"/>
                </body>
              </body>
            </body>
            <body name="back_left_leg" pos="0 0 0">
              <geom fromto="0.0 0.0 0.0 {-leg_l} {leg_l} 0.0" name="aux_3_geom" size="{leg_r}" type="capsule"/>
              <body name="aux_3" pos="{-leg_l} {leg_l} 0">
                <joint axis="0 0 1" name="hip_bl" pos="0.0 0.0 0.0" limited="true" range="{hip_range[0]} {hip_range[1]}" type="hinge"/>
                <geom fromto="0.0 0.0 0.0 {-leg_l} {leg_l} 0.0" name="bl_leg_geom" size="{leg_r}" type="capsule"/>
                <body pos="{-leg_l} {leg_l} 0" euler="0 0 0">
                  <joint axis="1 1 0" name="ankle_bl" pos="0.0 0.0 0.0" limited="true" range="{ankle_range[0]} {ankle_range[1]}" type="hinge"/>
                  <geom pos="0.0 0.0 {-leg_l}" euler="0 0 0" name="bl_ankle_geom" size="{leg_r} {leg_l}" type="capsule"/>
                  <geom pos="0.0 0.0 {-2 * leg_l - 0.001}" name="bl_tip" size="{leg_r}" type="sphere" rgba="0 0 0 1"/>
                </body>
              </body>
            </body>
            <body name="back_right_leg" pos="0 0 0">
              <geom fromto="0.0 0.0 0.0 {-leg_l} {-leg_l} 0.0" name="aux_4_geom" size="{leg_r}" type="capsule"/>
              <body name="aux_4" pos="{-leg_l} {-leg_l} 0">
                <joint axis="0 0 1" name="hip_br" pos="0.0 0.0 0.0" limited="true" range="{hip_range[0]} {hip_range[1]}" type="hinge"/>
                <geom fromto="0.0 0.0 0.0 {-leg_l} {-leg_l} 0.0" name="br_leg_geom" size="{leg_r}" type="capsule"/>
                <body pos="{-leg_l} {-leg_l} 0" euler="0 0 0">
                  <joint axis="-1 1 0" name="ankle_br" pos="0.0 0.0 0.0" limited="true" range="{ankle_range[0]} {ankle_range[1]}" type="hinge"/>
                  <geom pos="0.0 0.0 {-leg_l}" euler="0 0 0" name="br_ankle_geom" size="{leg_r} {leg_l}" type="capsule"/>
                  <geom pos="0.0 0.0 {-2 * leg_l - 0.001}" name="br_tip" size="{leg_r}" type="sphere" rgba="0 0 0 1"/>
                </body>
              </body>
            </body>
        </body>
    </worldbody>

    <actuator>
      <motor name="eff0" joint="hip_fl" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
      <motor name="eff1" joint="ankle_fl" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
      <motor name="eff2" joint="hip_fr" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
      <motor name="eff3" joint="ankle_fr" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
      <motor name="eff4" joint="hip_bl" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
      <motor name="eff5" joint="ankle_bl" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
      <motor name="eff6" joint="hip_br" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
      <motor name="eff7" joint="ankle_br" ctrllimited="true" ctrlrange="{ctrl_eff_range[0]} {ctrl_eff_range[1]}" gear="{motor_gear}" />
    </actuator>
</mujoco>
"""


def build_ant_maze_xml(
    grid=None,
    n_rows: int | None = None,
    n_cols: int | None = None,
    edges=(),
    start_cell: tuple[int, int] | None = None,
    target_cell: tuple[int, int] | None = None,
    pos=(0, 0, 0),
    yaw: float = 0.0,  # degrees
    cell_size: float = 1.0,
    wall_height: float = 0.35,
    wall_thickness: float = 0.06,
    add_border: bool | None = None,
    target_radius: float = 0.15,
    fix_floor: bool = False,
    **ant_kwargs,
) -> tuple[str, dict]:
    """Build MJCF XML for the ant inside a maze (occupancy grid and/or cell-edge walls)."""
    if grid is not None:
        arr = np.asarray(grid)
        if arr.ndim != 2:
            raise ValueError("grid must be a 2D array.")
        n_rows, n_cols = arr.shape
    elif n_rows is None or n_cols is None:
        raise ValueError("Provide either 'grid' or both 'n_rows' and 'n_cols'.")

    if add_border is None:
        add_border = grid is None

    wall_parts = []
    if grid is not None:
        wall_parts.append(grid_blocks_to_wall_xml(grid, cell_size=cell_size, wall_height=wall_height))
    if edges or add_border:
        wall_parts.append(
            cell_edges_to_wall_xml(
                n_rows, n_cols, edges=edges, cell_size=cell_size,
                wall_height=wall_height, wall_thickness=wall_thickness,
                add_border=add_border,
            )
        )

    spawn_pos = pos
    if start_cell is not None:
        sx, sy = cell_to_world(start_cell[0], start_cell[1], n_rows, n_cols, cell_size)
        spawn_pos = (sx, sy, pos[2])

    if target_cell is not None:
        target_xy = cell_to_world(target_cell[0], target_cell[1], n_rows, n_cols, cell_size)
    else:
        target_xy = (float(spawn_pos[0]), float(spawn_pos[1]))

    span_x = n_rows * cell_size
    span_y = n_cols * cell_size
    cam_z = max(1.35 * span_x, 1.05 * span_y, 2.0)
    floor_size = max(10.0, max(span_x, span_y) * 1.5)

    target_xml = (
        f'        <site name="target_site" type="cylinder" '
        f'pos="{target_xy[0]:.4f} {target_xy[1]:.4f} 0.005" '
        f'size="{target_radius:.4f} 0.005" rgba="0.1 0.85 0.2 0.55"/>'
    )
    top_cam_xml = (
        f'        <camera name="top_down" pos="0 0 {cam_z:.4f}" xyaxes="0 -1 0 1 0 0"/>'
    )
    extra_world_xml = "\n".join(p for p in [top_cam_xml, target_xml, *wall_parts] if p)

    xml = build_ant_xml(
        pos=spawn_pos,
        yaw=yaw,
        fix_floor=fix_floor,
        floor_size=floor_size,
        extra_world_xml=extra_world_xml,
        add_track_camera=True,
        **ant_kwargs
    )
    meta = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "cell_size": cell_size,
        "start_xy": (float(spawn_pos[0]), float(spawn_pos[1])),
        "target_xy": target_xy
    }
    return xml, meta


# ---------------------------------------------------------------------------
# Loaders & runtime utilities
# ---------------------------------------------------------------------------

def get_wall_geom_ids(model) -> frozenset[int]:
    ids = []
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if name and name.startswith("wall_"):
            ids.append(gid)
    return frozenset(ids)


def load_ant(pos=(0, 0, 0), yaw: float = 0.0, fix_floor: bool = False):
    xml = build_ant_xml(pos=pos, yaw=yaw, fix_floor=fix_floor)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def load_ant_maze(**kwargs):
    """Build and compile the ant-in-maze MuJoCo model. Returns (model, data, meta)."""
    xml, meta = build_ant_maze_xml(**kwargs)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    meta["wall_geom_ids"] = get_wall_geom_ids(model)
    meta["target_site_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
    return model, data, meta


def set_target_marker(model, data, target_xy, site_name: str = "target_site") -> None:
    """Move the visual target marker without recompiling the XML."""
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id >= 0:
        model.site_pos[site_id, :2] = np.asarray(target_xy, dtype=float)[:2]
    mujoco.mj_forward(model, data)


def reset_ant(
    model,
    data,
    pos_xy=None,
    yaw_deg: float | None = None,
    target_xy=None
) -> None:
    """Reset simulation state, optionally placing the ant and target."""
    mujoco.mj_resetData(model, data)
    if pos_xy is not None:
        data.qpos[0:2] = np.asarray(pos_xy, dtype=float)[:2]
    if yaw_deg is not None:
        half = np.deg2rad(yaw_deg) / 2.0
        data.qpos[3:7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
    if target_xy is not None:
        set_target_marker(model, data, target_xy)
    else:
        mujoco.mj_forward(model, data)


def check_wall_collision(model, data, wall_geom_ids=None) -> bool:
    """Return True if any active penetrating contact involves a wall geom."""
    if wall_geom_ids is None:
        wall_geom_ids = get_wall_geom_ids(model)
    if not wall_geom_ids:
        return False
    for i in range(data.ncon):
        c = data.contact[i]
        if c.dist <= 0.0 and (c.geom1 in wall_geom_ids or c.geom2 in wall_geom_ids):
            return True
    return False


def encode_state(model, data, target, robot_body: str = "ant"):
    """From mujoco data to 28-dim robot state + info dict."""
    target_xy = np.asarray(target[:2], dtype=float)
    torso = data.body(robot_body)

    torso_pos = torso.xpos[:2].copy()
    torso_rot = torso.xmat.reshape(3, 3)
    torso_yaw = float(np.arctan2(torso_rot[1, 0], torso_rot[0, 0]))

    torso_vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, torso.id, torso_vel, 1)

    joint_pos = data.qpos[7:15].copy()
    joint_vel = data.qvel[6:14].copy()

    to_target = target_xy - torso_pos
    target_dist = float(np.linalg.norm(to_target))
    target_angle = np.arctan2(to_target[1], to_target[0]) - torso_yaw

    up = torso_rot[2, :].copy()  # world +Z in torso frame (yaw-invariant)
    vel = torso_vel[3:].copy()
    ang_vel = torso_vel[:3].copy()

    state = np.concatenate([
        [target_dist, np.cos(target_angle), np.sin(target_angle)],
        up,
        vel,
        ang_vel,
        joint_pos,
        joint_vel
    ])

    info = {
        "robot_xy": torso_pos,
        "robot_yaw": torso_yaw,
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "target_xy": target_xy,
        "target_dist": target_dist
    }
    return state, info


# ---------------------------------------------------------------------------
# Control loop (notebook-compatible replacement for one_action)
# ---------------------------------------------------------------------------

def run_action(
    model,
    data,
    controller,
    target,
    duration: float = 10.0,
    control_substeps: int | None = None,  # None -> same cadence as render fps
    reach_tol: float = 0.15,
    stop_on_reach: bool = True,
    stop_on_flip: bool = False,
    flip_up_z: float = 0.2,
    wall_geom_ids=None,
    renderer=None,
    camera: str | None = None,
    fps: int = 25,
    before_delay: float = 0.0,
    after_delay: float = 0.0,
    show_video: bool = False,
    download_video: bool = False,
    video_path: str = "ant_simulation.mp4"
) -> dict:
    """Execute one target-reaching action and return diagnostics."""
    target_xy = np.asarray(target[:2], dtype=float)
    set_target_marker(model, data, target_xy)
    if hasattr(controller, "set_target"):
        controller.set_target(target_xy)

    if wall_geom_ids is None:
        wall_geom_ids = get_wall_geom_ids(model)

    dt = model.opt.timestep
    sim_steps = max(1, int(round(duration / dt)))
    render_every = max(1, int(round(1.0 / (fps * dt))))
    ctrl_every = render_every if control_substeps is None else max(1, int(control_substeps))

    frames = []

    def _render_frame():
        if camera is not None:
            renderer.update_scene(data, camera=camera)
        else:
            renderer.update_scene(data)
        return renderer.render()

    if renderer is not None and before_delay > 0:
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)
        init_frame = _render_frame()
        frames.extend([init_frame] * max(1, int(round(before_delay * fps))))

    trajectory = []
    reached = False
    flipped = False
    collided_wall = False
    steps_done = 0
    state, info = encode_state(model, data, target_xy)

    for step in range(sim_steps):
        if step % ctrl_every == 0:
            state, info = encode_state(model, data, target_xy)
            trajectory.append(info["robot_xy"].copy())
            if stop_on_reach and info["target_dist"] <= reach_tol:
                reached = True
                break
            if stop_on_flip and state[5] < flip_up_z:
                flipped = True
                break
            data.ctrl[:] = np.asarray(controller.step(state, info), dtype=float)

        mujoco.mj_step(model, data)
        steps_done += 1

        if not collided_wall and check_wall_collision(model, data, wall_geom_ids):
            collided_wall = True

        if renderer is not None and step % render_every == 0:
            frames.append(_render_frame())

    state, info = encode_state(model, data, target_xy)
    trajectory.append(info["robot_xy"].copy())
    if info["target_dist"] <= reach_tol:
        reached = True
    if state[5] < flip_up_z:
        flipped = True

    if renderer is not None:
        if after_delay > 0:
            mujoco.mj_forward(model, data)
            end_frame = _render_frame()
            frames.extend([end_frame] * max(1, int(round(after_delay * fps))))

        if show_video or download_video:
            import mediapy as media
            if show_video:
                media.show_video(frames, fps=fps)
            if download_video:
                media.write_video(video_path, frames, fps=fps)
                print(f"Video saved successfully to {video_path}")
                try:
                    from google.colab import files
                    files.download(video_path)
                except ImportError:
                    pass

    return {
        "reached": reached,
        "flipped": flipped,
        "collided_wall": collided_wall,
        "steps": steps_done,
        "duration_s": steps_done * dt,
        "final_dist": info["target_dist"],
        "final_xy": info["robot_xy"].copy(),
        "trajectory": np.asarray(trajectory)
    }