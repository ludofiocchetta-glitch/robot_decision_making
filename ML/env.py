import os
import sys
# Force MuJoCo to use the headless EGL rendering platform
# This MUST be set before importing mujoco
if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

print("mujoco version:", mujoco.__version__)

# Define a simple MJCF model for a differential drive robot
wheel_base = 0.34
wheel_radius = 0.1

# Define a simple MJCF model for a differential drive robot
mjcf_xml = f"""
<mujoco model="diff_drive">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>

    <asset>
      <texture name="grid" type="2d" builtin="checker" rgb1="0.3 0.3 0.4" rgb2="0.4 0.4 0.6"
        width="300" height="300" mark="edge" markrgb=".9 .9 .9"/>
      <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>

    <worldbody>
        <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
        <geom type="plane" size="10 10 0.1" rgba=".9 .9 .9 1"/>

        <geom name="floor" type="plane" size="10 10 0.1"
              material="grid_mat" condim="3"
              friction="1.0 0.001 0.001" />

        <body name="diffdrive" pos="0 0 0.1">
            <joint type="free" name="root"/>
            <geom type="box" pos="-0.1 0 0" size="0.2 {wheel_base/2-0.02-0.01} 0.05" rgba="0 0.9 0 1" density="1000"/>

            <!-- Left Wheel -->
            <body name="left_wheel" pos="0 {wheel_base/2} 0">
                <joint type="hinge" axis="0 1 0" name="left_wheel_joint"/>
                <geom type="cylinder" size="{wheel_radius} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>

            <!-- Right Wheel -->
            <body name="right_wheel" pos="0 {-wheel_base/2} 0">
                <joint type="hinge" axis="0 1 0" name="right_wheel_joint"/>
                <geom type="cylinder" size="{wheel_radius} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>

            <!-- Caster Wheel for balance -->
            <body name="caster" pos="-0.15 0 -0.05">
                <joint type="ball" name="caster_joint"/>
                <geom type="sphere" size="0.05" rgba="0.5 0.5 0.5 1" density="200"/>
            </body>
        </body>

        <!-- A box to push, one cell from the robot along +Y, off the +X path of the drive example -->
        <body name="box1" pos="0 1.0 0.15">
            <freejoint name="box1_freejoint"/>
            <geom name="box1" type="box" size="0.15 0.15 0.15" mass="1.0" priority="1"
                  friction="0.2 0.001 0.001" rgba="0.75 0.5 0.25 1"/>
        </body>
    </worldbody>

    <contact>
        <!-- The wheels graze the box edge and give bad contacts, the robot pushes with its body -->
        <exclude body1="left_wheel" body2="box1"/>
        <exclude body1="right_wheel" body2="box1"/>
    </contact>

    <actuator>
        <!-- Motor Control (Effort) -->
        <!-- <motor joint="left_wheel_joint" ctrlrange="-1 1" name="left_motor" gear="1" /> -->
        <!-- <motor joint="right_wheel_joint" ctrlrange="-1 1" name="right_motor" gear="1" /> -->

        <!-- Velocity Control (Target angular velocity in rad/s) -->
        <velocity joint="left_wheel_joint" ctrlrange="-5 5" kv="1.0" name="left_velocity_actuator"/>
        <velocity joint="right_wheel_joint" ctrlrange="-5 5" kv="1.0" name="right_velocity_actuator"/>
    </actuator>
</mujoco>
"""

def make_env():
    """ Load the model, create data and return (model, data)"""
    model = mujoco.MjModel.from_xml_string(mjcf_xml)
    data = mujoco.MjData(model)
    return model, data

def yaw_from_rotation(xmat):
  """Heading angle (rad) of a body from its rotation matrix"""
  rot = xmat.reshape(3, 3)
  return np.arctan2(rot[1, 0], rot[0, 0])


def wrap_angle(angle):
    """Normalize angle to [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def encode_state(model, data, target_xy, box_name=None):
  """From mujoco data to robot state, plus the box and the target when the scene has them
      target_xy in global map frame
  """

  # We request a box but the scene doesn't have one
  if box_name and not mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, box_name) != -1:
    raise LookupError(f"{box_name} not in the scene")

  info = {}
  info["robot"] = {
    "robot_xy": data.body("diffdrive").xpos[:2].copy(),
    "robot_yaw": yaw_from_rotation(data.body("diffdrive").xmat),
    "wheel_vel": data.qvel[[model.joint("left_wheel_joint").dofadr[0],
                            model.joint("right_wheel_joint").dofadr[0]]].copy(),
    "target_xy": np.asarray(target_xy, dtype=float),
  }

  if box_name:
    info["box"] = {
      "box_xy": data.body(box_name).xpos[:2].copy(),
      "box_yaw": yaw_from_rotation(data.body(box_name).xmat),
      "box_mass": model.body(box_name).mass[0],
      "box_friction": model.geom(box_name).friction[0],
    }

  state = np.zeros(8)

  # features: [robot_box_dist, robot_box_heading, box_target_dist, box_target_heading, box_mass, box_friction, target_x, target_y]
  if box_name:

    robot_box = info["box"]["box_xy"] - info["robot"]["robot_xy"]
    box_target = target_xy - info["box"]["box_xy"]
    robot_box_dist = np.linalg.norm(robot_box)
    box_target_dist = np.linalg.norm(box_target)
    robot_box_heading = wrap_angle(np.arctan2(robot_box[1], robot_box[0]) - info["robot"]["robot_yaw"])
    box_target_heading = wrap_angle(np.arctan2(box_target[1], box_target[0]) - info["robot"]["robot_yaw"])

    state = np.array([
        robot_box_dist,
        robot_box_heading,
        box_target_dist,
        box_target_heading,
        info["box"]["box_mass"],
        info["box"]["box_friction"]
    ], dtype=float)

  return state, info
