import mujoco
import mediapy as media
from env import encode_state, wheel_base, wheel_radius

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
    