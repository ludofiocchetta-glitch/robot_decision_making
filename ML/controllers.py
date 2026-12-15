import numpy as np
from env import wheel_base as DEFAULT_WHEEL_BASE
from env import wheel_radius as DEFAULT_WHEEL_RADIUS
from env import wrap_angle

class PushController:
  def __init__(self, wheel_base=DEFAULT_WHEEL_BASE, wheel_radius=DEFAULT_WHEEL_RADIUS, policy=None):
    self.wheel_base = wheel_base
    self.wheel_radius = wheel_radius
    self.policy=policy

  def step(self, state, info):
    if self.policy is not None:
        # TODO apply control from your policy
        return self.policy.forward(state)

    # fallback of test
    ctrl = (3.0, 3.0)
    return ctrl

# Differential drive control
class DriveController:
  def __init__(self, wheel_base=DEFAULT_WHEEL_BASE, wheel_radius=DEFAULT_WHEEL_RADIUS):
    self.wheel_base = wheel_base
    self.wheel_radius = wheel_radius

  def diffdrive(self, v_x, v_yaw):
    w_l = (v_x - v_yaw * self.wheel_base / 2) / self.wheel_radius   # left_wheel vel
    w_r = (v_x + v_yaw * self.wheel_base / 2) / self.wheel_radius   # right_wheel vel
    return w_l, w_r

  def step(self, state, info):
    # TODO control law goes here
    v_lin, v_ang = 0.8, 0
    ctrl = self.diffdrive(v_lin, v_ang)
    return ctrl

