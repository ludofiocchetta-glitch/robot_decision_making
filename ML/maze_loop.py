import mujoco
import mediapy as media
import numpy as np
from maze_env import encode_state


def one_action(
    model,
    data,
    controller,
    target,
    duration=10.0,
    renderer=None,
    fps=25,
    before_delay=0.0,
    after_delay=0.0,
    show_video=False,
    video_path=None,
    download_video=False
):
    sim_steps = int(round(duration / model.opt.timestep))
    nframes = int(round(duration * fps))
    frame_skip = max(1, sim_steps // nframes)

    controller.set_target(target)
    frames = []

    if renderer is not None and before_delay > 0:
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        for _ in range(int(round(before_delay * fps))):
            renderer.update_scene(data)
            frames.append(renderer.render())

    for _ in range(nframes):
        state, info = encode_state(model, data, target)
        data.ctrl[:] = controller.step(state, info)
        mujoco.mj_step(model, data, frame_skip)
        if renderer is not None:
            renderer.update_scene(data)
            frames.append(renderer.render())

    if renderer is not None and after_delay > 0:
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        for _ in range(int(round(after_delay * fps))):
            renderer.update_scene(data)
            frames.append(renderer.render())

    if renderer is not None and (show_video or video_path or download_video):
        if show_video:
            media.show_video(frames, fps=fps)

        if video_path or download_video:
            out_path = video_path or "ant_simulation.mp4"
            media.write_video(out_path, frames, fps=fps)
            print(f"Video saved to {out_path}")
            if download_video:
                from google.colab import files
                files.download(out_path)

    _, final_info = encode_state(model, data, target)
    final_dist = float(np.linalg.norm(final_info["target_xy"] - final_info["robot_xy"]))
    return {"frames": frames, "final_xy": final_info["robot_xy"], "final_dist": final_dist}