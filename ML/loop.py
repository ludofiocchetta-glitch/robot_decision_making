import mujoco
import mediapy as media
import numpy as np
from env import encode_state, wheel_base, wheel_radius, wrap_angle

def one_action_control_loop(model, data,
    controller, box_name=None, target_xy=[1,0],
    duration=10, renderer=None, fps=25,
    before_delay=0, after_delay=0,  # delays [sec] before and after action execution for visualization
    show_video=False, download_video=False,
    ):

  # parameters for the main loop
  sim_steps = duration // model.opt.timestep
  frame_interval = 1.0 / fps
  nframes = int(duration // frame_interval)
  frame_skip = int(sim_steps // nframes)

  frames = []

  # Before control
  if renderer is not None and before_delay > 0:
    data.ctrl[0] = 0   # Left wheel target velocity (rad/s)
    data.ctrl[1] = 0   # Right wheel target velocity (rad/s)
    mujoco.mj_step(model, data) # move 1 step for rendering
    # Record before control
    for _ in range(int(before_delay // frame_interval)):
      renderer.update_scene(data)
      pixels = renderer.render()
      frames.append(pixels)

  # Control loop
  while nframes > 0:
      nframes -= 1
      state, info = encode_state(model, data, target_xy, box_name=box_name)
      ctrl = controller.step(state, info)
      data.ctrl[0] = ctrl[0]
      data.ctrl[1] = ctrl[1]
      mujoco.mj_step(model, data, frame_skip)
      if renderer is not None:
        renderer.update_scene(data)
        pixels = renderer.render()
        frames.append(pixels)

  # After control
  if renderer is not None:

    if after_delay > 0:
      mujoco.mj_step(model, data) # move 1 step for rendering
      # Record after control
      for _ in range(int(after_delay // frame_interval)):
        renderer.update_scene(data)
        pixels = renderer.render()
        frames.append(pixels)

    # Show the video
    if show_video:
      media.show_video(frames, fps=fps)

    if download_video:
      # Save the media as an MP4 file
      video_path = '/content/diff_drive_simulation.mp4'
      media.write_video(video_path, frames, fps=fps)
      print(f"Video saved successfully to {video_path}")
      # Download via browser only with colab
      try:
        from google.colab import files
        files.download(video_path)
      except ImportError:
        pass

def snap_cardinal(yaw):
    """round the angle at the nearest cardinal direction (0, ±pi/2, pi)."""
    return np.round(yaw / (np.pi / 2)) * (np.pi / 2)

def run_until(model, data, controller, box_name, target_xy, done_fn,
              max_duration=8.0, settle_duration=0.0, fps=25, renderer=None, frames=None):
    frame_interval = 1.0 / fps
    frame_skip = max(1, int(round(frame_interval / model.opt.timestep)))
    max_steps = int(max_duration / frame_interval)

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
            renderer.update_scene(data)
            frames.append(renderer.render())

    # stop and wait stability
    data.ctrl[0], data.ctrl[1] = 0.0, 0.0
    settle_steps = int(settle_duration / frame_interval)
    for _ in range(settle_steps):
        mujoco.mj_step(model, data, frame_skip)
        if renderer is not None and frames is not None:
            renderer.update_scene(data)
            frames.append(renderer.render())

    return ok

def execute_plan(model, data, plan, drive_ctrl, push_ctrl, cell_size=1.0,
                 box_name="box1", renderer=None, fps=25):
    """
    execute an actions list:
      ("turn_left_90",), ("turn_right_90",), ("f",), ("push", box_name)
    """
    frames = []

    for step_idx, action in enumerate(plan):
        kind = action[0]
        _, info = encode_state(model, data, target_xy=np.zeros(2), box_name=None)
        robot_xy = info["robot"]["robot_xy"]
        robot_yaw = snap_cardinal(info["robot"]["robot_yaw"])

        if kind in ("turn_left_90", "turn_right_90"):
            delta = np.pi / 2 if kind == "turn_left_90" else -np.pi / 2
            drive_ctrl.target_yaw = wrap_angle(robot_yaw + delta)
            ok = run_until(
                model, data, drive_ctrl, box_name=None, target_xy=robot_xy,
                done_fn=lambda s, i: abs(wrap_angle(drive_ctrl.target_yaw - i["robot"]["robot_yaw"])) < 0.025,
                max_duration=4.0, settle_duration=0.2, fps=fps, renderer=renderer, frames=frames,
            )
            drive_ctrl.target_yaw = None

        elif kind == "f":
            drive_ctrl.target_yaw = None
            target_xy = robot_xy + cell_size * np.array([np.cos(robot_yaw), np.sin(robot_yaw)])
            ok = run_until(
                model, data, drive_ctrl, box_name=None, target_xy=target_xy,
                done_fn=lambda s, i: np.linalg.norm(target_xy - i["robot"]["robot_xy"]) < 0.03,
                max_duration=6.0, settle_duration=0.2, fps=fps, renderer=renderer, frames=frames,
            )

        elif kind == "push":
            bname = action[1] if len(action) > 1 else box_name
            _, binfo = encode_state(model, data, target_xy=np.zeros(2), box_name=bname)
            box_xy = binfo["box"]["box_xy"]
            target_xy = box_xy + cell_size * np.array([np.cos(robot_yaw), np.sin(robot_yaw)])
            ok = run_until(
                model, data, push_ctrl, box_name=bname, target_xy=target_xy,
                done_fn=lambda s, i: np.linalg.norm(target_xy - i["box"]["box_xy"]) < 0.03,
                max_duration=8.0, settle_duration=1.0, fps=fps, renderer=renderer, frames=frames,
            )

        else:
            raise ValueError(f"action not supported: {action}")

        print(f"[{step_idx}] {action} -> {'OK' if ok else 'TIMEOUT'}")

    return frames