import numpy as np
import torch
from env import wheel_base as DEFAULT_WHEEL_BASE
from env import wheel_radius as DEFAULT_WHEEL_RADIUS
from env import wrap_angle

# Push control
class PushController:
  def __init__(self, wheel_base=DEFAULT_WHEEL_BASE, wheel_radius=DEFAULT_WHEEL_RADIUS, policy=None, mean=None, std=None):
    self.wheel_base = wheel_base
    self.wheel_radius = wheel_radius
    self.policy=policy
    self.mean=mean
    self.std=std

  def step(self, state, info):
    if self.policy is not None:
      obs = np.asarray(state, dtype=np.float32)

      # Z-score normalization used in dataset.py
      if self.mean is not None and self.std is not None:
        obs = (obs - self.mean) / (self.std + 1e-8)

      obs_tensor = torch.from_numpy(obs).unsqueeze(0)
      with torch.no_grad():
        action = self.policy(obs_tensor).squeeze(0).cpu().numpy()

      ctrl = (float(np.clip(action[0], -5.0, 5.0)), float(np.clip(action[1], -5.0, 5.0)))
      return ctrl

    # fallback of test
    ctrl = (3.0, 3.0)
    return ctrl

# Differential drive control
class DriveController:
  def __init__(self, wheel_base=DEFAULT_WHEEL_BASE, wheel_radius=DEFAULT_WHEEL_RADIUS):
    self.wheel_base = wheel_base
    self.wheel_radius = wheel_radius
    self.target_yaw = None  # if you want rotate on place
    
  def diffdrive(self, v_x, v_yaw):
    w_l = (v_x - v_yaw * self.wheel_base / 2) / self.wheel_radius   # left_wheel vel
    w_r = (v_x + v_yaw * self.wheel_base / 2) / self.wheel_radius   # right_wheel vel
    return np.clip(w_l, -5.0, 5.0), np.clip(w_r, -5.0, 5.0)

  def step(self, state, info):
    robot_xy = info["robot"]["robot_xy"]
    robot_yaw = info["robot"]["robot_yaw"]
    target_xy = info["robot"]["target_xy"]

    # pure rotation on place
    if self.target_yaw is not None:
      yaw_err = wrap_angle(self.target_yaw - robot_yaw)
      if abs(yaw_err) < 0.02:
        v_lin, v_ang = 0.0, 0.0
      else:
        v_lin = 0.0
        v_ang = np.clip(3.0 * yaw_err, -2.5, 2.5)
      ctrl = self.diffdrive(v_lin, v_ang)
      return ctrl

    # navigation to target_xy: first rotate on place and then go straight ahead
    dx, dy = target_xy - robot_xy
    dist = np.hypot(dx, dy)

    if dist < 0.02:
      v_lin, v_ang = 0.0, 0.0
    else:
      desired_yaw = np.arctan2(dy, dx)
      yaw_err = wrap_angle(desired_yaw - robot_yaw)

      if abs(yaw_err) > 0.2:  # ~11 degrees: rotate on place until doesn't point on target
        v_lin = 0.0
        v_ang = np.clip(3.0 * yaw_err, -2.5, 2.5)
      else:
        v_lin = np.clip(1.5 * dist, 0.0, 0.4)
        v_ang = np.clip(3.0 * yaw_err, -2.5, 2.5)

    ctrl = self.diffdrive(v_lin, v_ang)
    return ctrl

