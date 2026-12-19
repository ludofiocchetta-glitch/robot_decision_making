import os
# Force MuJoCo to use the headless EGL rendering platform
# This MUST be set before importing mujoco
os.environ["MUJOCO_GL"] = "egl"
import mujoco
import numpy as np


def build_ant_xml(
    pos=(0, 0, 0),
    yaw=0.0,
    robot_body="ant",
    body_density=1500,
    rgba_str="1 0 0 1",
    torso_r=0.05,
    leg_l=0.04,
    leg_r=0.02,
    hip_range=(-30, 30),
    ankle_range=(0, 60),
    motor_gear=1.0,
    ctrl_eff_range=(-1.0, 1.0),
    fix_floor=False
) -> str:
    extra_plane = (
        "" if fix_floor else '<geom type="plane" size="10 10 0.1" rgba=".9 .9 .9 1"/>'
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
        <geom name="floor" type="plane" size="10 10 0.1"
              material="grid_mat" condim="3"
              friction="1.0 0.001 0.001" />

        <body name="{robot_body}" pos="{pos[0]} {pos[1]} {pos[2] + leg_l * 2 + leg_r}" euler="0 0 {yaw}">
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


def load_ant(pos=(0, 0, 0), yaw=0.0, fix_floor=False):
    xml = build_ant_xml(pos=pos, yaw=yaw, fix_floor=fix_floor)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def encode_state(model, data, target):
    """From mujoco data to 28-dim robot state + info dict."""
    target_xy = np.asarray(target[:2], dtype=float)
    torso = data.body("ant")

    torso_pos = torso.xpos[:2].copy()
    torso_rot = torso.xmat.reshape(3, 3)
    torso_yaw = float(np.arctan2(torso_rot[1, 0], torso_rot[0, 0]))

    torso_vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, torso.id, torso_vel, 1)

    joint_pos = data.qpos[7:15].copy()
    joint_vel = data.qvel[6:14].copy()

    to_target = target_xy - torso_pos
    target_dist = np.linalg.norm(to_target)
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
        "target_xy": target_xy
    }
    return state, info