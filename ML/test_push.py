import os
import sys

# Force headless EGL rendering on Linux BEFORE importing mujoco
if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import argparse
import csv
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (SCRIPT_DIR, SCRIPT_DIR / "ML", SCRIPT_DIR.parent, SCRIPT_DIR.parent / "ML"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

try:
    import mediapy as media
except ImportError:
    media = None

from controllers import PushController
from env import encode_state, wheel_base, wheel_radius, wrap_angle
from train import load_push_policy

TUNED_COLOR = "#4900bf"
BASELINE_COLOR = "#65b1e8"
TARGET_COLOR = "#187318"

# Robot & box dimensions matching env.py
BOX_HALF = 0.15
CHASSIS_HALF_WIDTH = wheel_base / 2.0 - 0.03
ROBOT_Z = 0.10

# Matplotlib boxplot kwarg changed in 3.9 (`labels` -> `tick_labels`)
_MPL_VER = tuple(int(p) for p in matplotlib.__version__.split(".")[:2] if p.isdigit())
_BOXPLOT_LABEL_KW = "tick_labels" if _MPL_VER >= (3, 9) else "labels"


def find_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p is not None and p.is_file():
            return p
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Side-by-side MuJoCo evaluation of baseline vs tuned PushMLP policies."
    )
    parser.add_argument("--baseline-ckpt", type=Path, default=None,
                        help="Path to baseline checkpoint (default: auto-search best_push_policy.pt).")
    parser.add_argument("--tuned-ckpt", type=Path, default=None,
                        help="Path to tuned checkpoint (default: auto-search best_push_policy_tuned.pt).")
    parser.add_argument("--npz", type=Path, default=None,
                        help="Path to push_dataset.npz / ML2026_diffdrive_push_dataset.npz.")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "results" / "mujoco_push_eval",
                        help="Directory for JSON, CSV, PNG summary, and videos.")
    parser.add_argument("--control-dt", type=float, default=0.04,
                        help="Control period in seconds (0.04 s = 25 Hz, matching dataset & loop.py).")
    parser.add_argument("--max-duration", type=float, default=10.0,
                        help="Max pushing duration per episode in seconds (dataset max = 250*0.04 = 10 s).")
    parser.add_argument("--settle-duration", type=float, default=1.0,
                        help="Zero-command settling time after stop to measure rest pose [s].")
    parser.add_argument("--stop-tol", type=float, default=0.03,
                        help="Stop pushing when box_target_dist <= stop_tol [m] (dataset expert threshold = 0.03 m).")
    parser.add_argument("--success-tol", type=float, default=0.05,
                        help="Primary success threshold on settled box_target_dist [m] (also logs @3cm and @10cm).")
    parser.add_argument("--n-random", type=int, default=8,
                        help="Number of randomized ID push scenarios.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for randomized ID scenarios.")
    parser.add_argument("--fps", type=int, default=25, help="Output video FPS.")
    parser.add_argument("--width", type=int, default=640, help="Single-pane render width [px] (<=1280).")
    parser.add_argument("--height", type=int, default=480, help="Single-pane render height [px] (<=720).")
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 rendering.")
    parser.add_argument("--video-all", action="store_true", help="Render every scenario.")
    parser.add_argument("--dpi", type=int, default=300, help="Summary PNG DPI.")
    return parser.parse_args()


# ----------------------------- DATASET INSPECTION -----------------------------

def inspect_dataset(npz_path: Path | None) -> dict | None:
    """Summarize observation ranges and episode start/end stats from the push dataset."""
    if npz_path is None or not npz_path.is_file():
        print("[WARN] Push dataset (.npz) not found — using empirical defaults from course dataset.")
        return None

    data = dict(np.load(npz_path))
    obs = np.asarray(data["observations"], dtype=np.float64)
    episodes = np.asarray(data["episode"])
    ep_success = np.asarray(data["episode_success"], dtype=bool)

    feat_names = [
        "robot_box_dist", "robot_box_heading",
        "box_target_dist", "box_target_heading",
        "box_mass", "box_friction"
    ]

    order = np.argsort(episodes, kind="stable")
    ep_sorted = episodes[order]
    obs_sorted = obs[order]
    change = np.r_[True, ep_sorted[1:] != ep_sorted[:-1]]
    starts = obs_sorted[change]
    ends = obs_sorted[np.r_[ep_sorted[1:] != ep_sorted[:-1], True]]
    ep_ids = ep_sorted[change]
    ep_ok = ep_success[ep_ids]
    _, counts = np.unique(ep_sorted, return_counts=True)

    summary = {
        "npz_path": str(npz_path),
        "n_samples": int(obs.shape[0]),
        "n_episodes": int(len(ep_ids)),
        "success_rate_dataset": float(np.mean(ep_ok)),
        "steps_per_ep_min": int(np.min(counts)),
        "steps_per_ep_median": float(np.median(counts)),
        "steps_per_ep_max": int(np.max(counts)),
        "features": {},
        "starts": {},
        "final_box_target_dist_ok": {}
    }

    print(f"\n=== Dataset Check: {npz_path.name} ({obs.shape[0]} steps, {len(ep_ids)} eps, "
          f"success={summary['success_rate_dataset']*100:.1f}%) ===")
    print(f"Episode lengths (steps): min={summary['steps_per_ep_min']}, "
          f"median={summary['steps_per_ep_median']:.0f}, max={summary['steps_per_ep_max']}")
    for idx, name in enumerate(feat_names):
        col, scol = obs[:, idx], starts[:, idx]
        summary["features"][name] = {
            "min": float(np.min(col)), "p10": float(np.percentile(col, 10)),
            "p50": float(np.percentile(col, 50)), "p90": float(np.percentile(col, 90)),
            "max": float(np.max(col)), "mean": float(np.mean(col)), "std": float(np.std(col)),
        }
        summary["starts"][name] = {
            "min": float(np.min(scol)), "p10": float(np.percentile(scol, 10)),
            "p50": float(np.percentile(scol, 50)), "p90": float(np.percentile(scol, 90)),
            "max": float(np.max(scol))
        }
        print(f"  {name:20s} | all=[{col.min():+.3f}, {col.max():+.3f}] "
              f"| start p10/p50/p90=({np.percentile(scol, 10):+.3f}, "
              f"{np.percentile(scol, 50):+.3f}, {np.percentile(scol, 90):+.3f})")

    if np.any(ep_ok):
        fdist_ok = ends[ep_ok, 2]
        summary["final_box_target_dist_ok"] = {
            "min": float(np.min(fdist_ok)), "p50": float(np.percentile(fdist_ok, 50)),
            "p90": float(np.percentile(fdist_ok, 90)), "max": float(np.max(fdist_ok)),
        }
        print(f"  Dataset final box_target_dist (successful eps): "
              f"p50={np.percentile(fdist_ok, 50):.3f} m, p90={np.percentile(fdist_ok, 90):.3f} m, "
              f"max={np.max(fdist_ok):.3f} m")
    return summary


# ----------------------------- SCENARIO GENERATION -----------------------------

def build_scenarios(ds_stats: dict | None, n_random: int = 8, seed: int = 42) -> list[dict]:
    """Build deterministic ID + OOD single-push scenarios matching the dataset geometry."""
    if ds_stats is not None:
        f_mass = ds_stats["features"]["box_mass"]
        f_fric = ds_stats["features"]["box_friction"]
        s_rb = ds_stats["starts"]["robot_box_dist"]
        s_bt = ds_stats["starts"]["box_target_dist"]
        s_rbh = ds_stats["starts"]["robot_box_heading"]
        s_bth = ds_stats["starts"]["box_target_heading"]

        m_low, m_mid, m_high = f_mass["p10"], f_mass["p50"], f_mass["p90"]
        m_min, m_max = f_mass["min"], f_mass["max"]
        mu_low, mu_mid, mu_high = f_fric["p10"], f_fric["p50"], f_fric["p90"]
        mu_min, mu_max = f_fric["min"], f_fric["max"]

        rb_low, rb_med, rb_high = max(0.32, s_rb["p10"]), max(0.32, s_rb["p50"]), max(0.36, s_rb["p90"])
        bt_low, bt_med, bt_high = max(0.40, s_bt["p10"]), max(0.50, s_bt["p50"]), max(0.60, s_bt["p90"])

        h_rb_small = float(np.clip(max(abs(s_rbh["p10"]), abs(s_rbh["p90"])) * 0.6, 0.04, 0.12))
        h_rb_med = float(np.clip(max(abs(s_rbh["p10"]), abs(s_rbh["p90"])) * 1.1, 0.08, 0.18))
        h_bt_small = float(np.clip(max(abs(s_bth["p10"]), abs(s_bth["p90"])) * 0.7, 0.04, 0.12))
        h_ood = float(np.clip(max(abs(s_rbh["min"]), abs(s_rbh["max"])) * 1.5, 0.22, 0.40))
    else:
        # Exact quantiles of ML2026_diffdrive_push_dataset.npz
        m_low, m_mid, m_high, m_min, m_max = 0.65, 1.21, 1.84, 0.50, 2.00
        mu_low, mu_mid, mu_high, mu_min, mu_max = 0.12, 0.20, 0.28, 0.10, 0.30
        rb_low, rb_med, rb_high = 0.95, 1.00, 1.04
        bt_low, bt_med, bt_high = 0.98, 1.00, 1.02
        h_rb_small, h_rb_med, h_bt_small, h_ood = 0.06, 0.11, 0.06, 0.28

    def make_sc(
        sid: str, split: str, category: str,
        rb_dist: float, rb_heading: float,
        bt_dist: float, bt_heading: float,
        mass: float, friction: float,
        box_offset_y: float = 0.0, box_yaw: float = 0.0
    ) -> dict:
        # Box at (0, box_offset_y), target at (bt_dist, box_offset_y) along +X.
        # Setting robot_yaw = -bt_heading and bearing = robot_yaw + rb_heading yields
        # the exact requested initial (robot_box_heading, box_target_heading).
        box_xy = np.array([0.0, box_offset_y], dtype=float)
        target_xy = np.array([bt_dist, box_offset_y], dtype=float)
        robot_yaw = float(wrap_angle(-bt_heading))
        bearing = float(wrap_angle(robot_yaw + rb_heading))
        robot_xy = box_xy - rb_dist * np.array([np.cos(bearing), np.sin(bearing)], dtype=float)
        return {
            "id": sid, "split": split, "category": category,
            "box_xy": box_xy.tolist(), "box_yaw": float(box_yaw),
            "target_xy": target_xy.tolist(),
            "robot_xy": robot_xy.tolist(), "robot_yaw": robot_yaw,
            "box_mass": float(max(0.05, mass)), "box_friction": float(max(0.01, friction)),
            "init_rb_dist": float(rb_dist), "init_rb_heading": float(rb_heading),
            "init_bt_dist": float(bt_dist), "init_bt_heading": float(bt_heading),
        }

    scenarios: list[dict] = [
        # ID straight grid: 3 masses x 2 frictions
        make_sc("id_straight_light_lowmu", "id", "straight", rb_med, 0.0, bt_med, 0.0, m_low, mu_low),
        make_sc("id_straight_light_highmu", "id", "straight", rb_med, 0.0, bt_med, 0.0, m_low, mu_high),
        make_sc("id_straight_med_lowmu", "id", "straight", rb_med, 0.0, bt_med, 0.0, m_mid, mu_low),
        make_sc("id_straight_med_highmu", "id", "straight", rb_med, 0.0, bt_med, 0.0, m_mid, mu_high),
        make_sc("id_straight_heavy_lowmu", "id", "straight", rb_med, 0.0, bt_med, 0.0, m_high, mu_low),
        make_sc("id_straight_heavy_highmu", "id", "straight", rb_med, 0.0, bt_med, 0.0, m_high, mu_high),
        # ID misaligned & varied start poses (within dataset start support)
        make_sc("id_misalign_yaw_pos", "id", "misaligned", rb_med, +h_rb_small, bt_med, +h_bt_small, m_mid, mu_mid),
        make_sc("id_misalign_yaw_neg", "id", "misaligned", rb_med, -h_rb_small, bt_med, -h_bt_small, m_mid, mu_mid),
        make_sc("id_misalign_lat_pos", "id", "misaligned", rb_med, +h_rb_med, bt_med, 0.0, m_mid, mu_mid),
        make_sc("id_misalign_lat_neg", "id", "misaligned", rb_med, -h_rb_med, bt_med, 0.0, m_high, mu_low),
        make_sc("id_start_close", "id", "misaligned", rb_low, 0.0, bt_low, 0.0, m_mid, mu_high),
        make_sc("id_start_far", "id", "misaligned", rb_high, +h_rb_small * 0.5, bt_high, -h_bt_small * 0.5, m_mid, mu_low),
    ]

    # Randomized ID scenarios inside empirical [p10, p90] start range
    rng = np.random.default_rng(seed)
    for k in range(n_random):
        scenarios.append(make_sc(
            f"id_rand_{k+1:02d}", "id", "random",
            float(rng.uniform(rb_low, rb_high)),
            float(rng.uniform(-h_rb_med, h_rb_med)),
            float(rng.uniform(bt_low, bt_high)),
            float(rng.uniform(-h_bt_small, h_bt_small)),
            float(rng.uniform(m_low, m_high)),
            float(rng.uniform(mu_low, mu_high)),
        ))

    # OOD stress tests (reported separately from ID success rate)
    scenarios.extend([
        make_sc("ood_very_heavy", "ood", "stress", rb_med, 0.0, bt_med, 0.0, m_max * 1.4, mu_mid),
        make_sc("ood_very_light", "ood", "stress", rb_med, 0.0, bt_med, 0.0, max(0.1, m_min * 0.5), mu_mid),
        make_sc("ood_high_friction", "ood", "stress", rb_med, 0.0, bt_med, 0.0, m_mid, mu_max * 1.5),
        # Mirrors Colab "Naive pushes won't work" cases (low mu=0.05; offset+yaw=0.34)
        make_sc("ood_low_friction_005", "ood", "stress", rb_med, 0.0, bt_med, 0.0, 1.0, 0.05),
        make_sc("ood_box_offset_yaw", "ood", "stress", rb_med, 0.0, bt_med, 0.0, 1.36, 0.23,
                box_offset_y=0.05, box_yaw=0.34),
        make_sc("ood_large_misalign", "ood", "stress", rb_high, +h_ood, bt_med, +h_ood * 0.5, m_mid, mu_mid),
    ])
    return scenarios


# ----------------------------- MUJOCO SCENE & ROLLOUT -----------------------------

def build_push_xml(sc: dict) -> str:
    """Single-box MJCF matching env.py physics, with single floor & target markers."""
    rx, ry = sc["robot_xy"]
    bx, by = sc["box_xy"]
    tx, ty = sc["target_xy"]
    ryaw_deg = float(np.degrees(sc["robot_yaw"]))
    byaw_deg = float(np.degrees(sc["box_yaw"]))
    mass = sc["box_mass"]
    fric = sc["box_friction"]

    return f"""
<mujoco model="diff_drive_push_eval">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>

    <visual>
        <global offwidth="1280" offheight="720"/>
    </visual>

    <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.30 0.30 0.40" rgb2="0.40 0.40 0.58"
                 width="300" height="300" mark="edge" markrgb="0.9 0.9 0.9"/>
        <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>

    <worldbody>
        <light diffuse="0.7 0.7 0.7" pos="0.5 -1.5 3.5" dir="0 0.3 -1"/>
        <geom name="floor" type="plane" size="10 10 0.1"
              material="grid_mat" condim="3"
              friction="1.0 0.001 0.001"/>

        <!-- Target cell marker (visual only, zero mass, no collisions) -->
        <body name="box1_target_pad" pos="{tx:.4f} {ty:.4f} 0.004">
            <geom name="box1_target_pad_geom" type="box" size="0.18 0.18 0.004"
                  rgba="0.12 0.85 0.25 0.50" contype="0" conaffinity="0" mass="0"/>
        </body>
        <body name="box1_target" pos="{tx:.4f} {ty:.4f} {BOX_HALF:.4f}">
            <geom name="box1_target_geom" type="box" size="{BOX_HALF} {BOX_HALF} {BOX_HALF}"
                  rgba="0.30 0.85 0.30 0.25" contype="0" conaffinity="0" mass="0"/>
        </body>

        <!-- Differential drive robot (identical physics to env.py) -->
        <body name="diffdrive" pos="{rx:.4f} {ry:.4f} {ROBOT_Z:.4f}" euler="0 0 {ryaw_deg:.4f}">
            <joint type="free" name="root"/>
            <geom type="box" pos="-0.1 0 0" size="0.2 {CHASSIS_HALF_WIDTH:.4f} 0.05"
                  rgba="0 0.85 0.15 1" density="1000"/>
            <!-- Visual-only front stripe (zero mass, no collision) -->
            <geom type="box" pos="0.08 0 0.052" size="0.02 0.08 0.004"
                  rgba="0.98 0.82 0.10 1" contype="0" conaffinity="0" mass="0"/>

            <body name="left_wheel" pos="0 {wheel_base/2:.4f} 0">
                <joint type="hinge" axis="0 1 0" name="left_wheel_joint"/>
                <geom type="cylinder" size="{wheel_radius} 0.02"
                      rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>

            <body name="right_wheel" pos="0 {-wheel_base/2:.4f} 0">
                <joint type="hinge" axis="0 1 0" name="right_wheel_joint"/>
                <geom type="cylinder" size="{wheel_radius} 0.02"
                      rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>

            <body name="caster" pos="-0.15 0 -0.05">
                <joint type="ball" name="caster_joint"/>
                <geom type="sphere" size="0.05"
                      rgba="0.5 0.5 0.5 1" density="200"/>
            </body>
        </body>

        <!-- Push box -->
        <body name="box1" pos="{bx:.4f} {by:.4f} {BOX_HALF:.4f}" euler="0 0 {byaw_deg:.4f}">
            <freejoint name="box1_freejoint"/>
            <geom name="box1" type="box" size="{BOX_HALF} {BOX_HALF} {BOX_HALF}"
                  mass="{mass:.4f}" priority="1"
                  friction="{fric:.4f} 0.001 0.001" rgba="0.78 0.48 0.22 1"/>
        </body>
    </worldbody>

    <contact>
        <exclude body1="left_wheel" body2="box1"/>
        <exclude body1="right_wheel" body2="box1"/>
    </contact>

    <actuator>
        <velocity joint="left_wheel_joint" ctrlrange="-5 5" kv="1.0" name="left_velocity_actuator"/>
        <velocity joint="right_wheel_joint" ctrlrange="-5 5" kv="1.0" name="right_velocity_actuator"/>
    </actuator>
</mujoco>
"""


def _ensure_no_initial_overlap(model: mujoco.MjModel, data: mujoco.MjData, sc: dict) -> None:
    """Slide robot slightly backward if chassis initially overlaps box1."""
    box_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box1")
    robot_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "diffdrive")
    qadr = model.joint("root").qposadr[0]
    back_vec = np.array([-np.cos(sc["robot_yaw"]), -np.sin(sc["robot_yaw"])], dtype=float)

    for _ in range(15):
        mujoco.mj_forward(model, data)
        overlapping = False
        for ci in range(data.ncon):
            con = data.contact[ci]
            if {model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]} == {box_body_id, robot_body_id}:
                if con.dist < -1e-4:
                    overlapping = True
                    break
        if not overlapping:
            break
        data.qpos[qadr : qadr + 2] += 0.02 * back_vec
    mujoco.mj_forward(model, data)


def _body_up_z(data: mujoco.MjData, name: str) -> float:
    return float(data.body(name).xmat.reshape(3, 3)[2, 2])


def _make_camera(sc: dict) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    rx, ry = sc["robot_xy"]
    tx, ty = sc["target_xy"]
    cam.lookat[:] = [(rx + tx) * 0.5, (ry + ty) * 0.5, 0.12]
    cam.distance = max(2.6, float(np.hypot(tx - rx, ty - ry)) * 1.45)
    cam.elevation = -36.0
    cam.azimuth = 90.0  # +X goes cleanly left-to-right on screen
    return cam


def _load_font(size: int = 15):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def stamp_header(frame: np.ndarray, text: str, bar_color: tuple[int, int, int]) -> np.ndarray:
    """Add a crisp status bar above a rendered MuJoCo frame."""
    h, w, _ = frame.shape
    bar_h = 34
    canvas = Image.new("RGB", (w, h + bar_h), bar_color)
    canvas.paste(Image.fromarray(frame), (0, bar_h))
    ImageDraw.Draw(canvas).text((10, 8), text, fill=(255, 255, 255), font=_load_font(15))
    return np.asarray(canvas, dtype=np.uint8)


def run_push_episode(
    sc: dict,
    controller: PushController,
    model_label: str,
    control_dt: float = 0.04,
    max_duration: float = 10.0,
    settle_duration: float = 1.0,
    stop_tol: float = 0.03,
    success_tol: float = 0.05,
    render: bool = False,
    fps: int = 25,
    width: int = 640,
    height: int = 480
) -> dict:
    """Execute one closed-loop push episode and return metrics, trajectories, and optional frames."""
    mj_model = mujoco.MjModel.from_xml_string(build_push_xml(sc))
    data = mujoco.MjData(mj_model)
    target_xy = np.asarray(sc["target_xy"], dtype=float)
    _ensure_no_initial_overlap(mj_model, data, sc)

    n_substeps = max(1, round(control_dt / mj_model.opt.timestep))
    effective_dt = n_substeps * mj_model.opt.timestep
    max_ctrl_steps = max(1, round(max_duration / effective_dt))
    settle_steps = max(0, round(settle_duration / effective_dt))
    render_every = max(1, round((1.0 / fps) / effective_dt)) if render else 1

    renderer = None
    cam = None
    frames: list[np.ndarray] = []
    bar_rgb = (73, 0, 191) if "tuned" in model_label.lower() else (41, 108, 163)

    robot_traj: list[list[float]] = []
    box_traj: list[list[float]] = []
    ctrls: list[list[float]] = []
    dists: list[float] = []

    stopped_at_goal = False
    box_tipped = False
    robot_flipped = False
    dist_at_stop = None
    ctrl_steps_done = 0

    try:
        if render:
            renderer = mujoco.Renderer(mj_model, height=height, width=width)
            cam = _make_camera(sc)

        def capture(phase: str, cur_t: float, cur_dist: float):
            renderer.update_scene(data, camera=cam)
            txt = (f"{model_label} | {sc['id']} | m={sc['box_mass']:.2f}kg "
                   f"mu={sc['box_friction']:.2f} | t={cur_t:.2f}s | d={cur_dist*100:.1f}cm [{phase}]")
            frames.append(stamp_header(renderer.render(), txt, bar_rgb))

        state, info = encode_state(mj_model, data, target_xy, box_name="box1")
        init_dist = float(state[2])
        robot_traj.append(info["robot"]["robot_xy"].tolist())
        box_traj.append(info["box"]["box_xy"].tolist())
        dists.append(init_dist)

        if render:
            for _ in range(max(1, round(0.25 * fps))):
                capture("READY", 0.0, init_dist)

        for step_idx in range(1, max_ctrl_steps + 1):
            state, info = encode_state(mj_model, data, target_xy, box_name="box1")
            if float(state[2]) <= stop_tol:
                stopped_at_goal = True
                dist_at_stop = float(state[2])
                break

            ctrl = controller.step(state, info)
            data.ctrl[0], data.ctrl[1] = ctrl[0], ctrl[1]
            mujoco.mj_step(mj_model, data, n_substeps)
            ctrl_steps_done = step_idx

            state_a, info_a = encode_state(mj_model, data, target_xy, box_name="box1")
            after_dist = float(state_a[2])
            robot_traj.append(info_a["robot"]["robot_xy"].tolist())
            box_traj.append(info_a["box"]["box_xy"].tolist())
            ctrls.append([float(ctrl[0]), float(ctrl[1])])
            dists.append(after_dist)

            if _body_up_z(data, "box1") < 0.85 or abs(float(data.body("box1").xpos[2]) - BOX_HALF) > 0.06:
                box_tipped = True
            if _body_up_z(data, "diffdrive") < 0.80:
                robot_flipped = True

            if render and (step_idx % render_every == 0):
                capture("PUSH", step_idx * effective_dt, after_dist)

            if box_tipped or robot_flipped:
                dist_at_stop = after_dist
                break
            if after_dist <= stop_tol:
                stopped_at_goal = True
                dist_at_stop = after_dist
                break

        if dist_at_stop is None:
            dist_at_stop = dists[-1]

        # Zero-velocity settling phase (accounts for residual sliding)
        data.ctrl[0], data.ctrl[1] = 0.0, 0.0
        for s_idx in range(1, settle_steps + 1):
            mujoco.mj_step(mj_model, data, n_substeps)
            if render and (s_idx % render_every == 0):
                st_s, _ = encode_state(mj_model, data, target_xy, box_name="box1")
                capture("STOP", (ctrl_steps_done + s_idx) * effective_dt, float(st_s[2]))

        final_state, final_info = encode_state(mj_model, data, target_xy, box_name="box1")
        final_dist = float(final_state[2])
        min_dist = float(min(dists))
        overshoot = float(max(0.0, final_dist - min_dist))
        final_yaw_err_deg = float(abs(np.degrees(wrap_angle(final_info["box"]["box_yaw"]))))

        if render:
            tag = "OK" if (final_dist <= success_tol and not box_tipped and not robot_flipped) else "FAIL"
            for _ in range(max(1, round(0.4 * fps))):
                capture(tag, (ctrl_steps_done + settle_steps) * effective_dt, final_dist)
    finally:
        if renderer is not None:
            renderer.close()

    ctrl_arr = np.asarray(ctrls, dtype=float) if ctrls else np.zeros((1, 2), dtype=float)
    mean_abs_delta = float(np.mean(np.abs(np.diff(ctrl_arr, axis=0)))) if len(ctrl_arr) > 1 else 0.0
    sat_pct = float(np.mean(np.any(np.abs(ctrl_arr) >= 4.99, axis=1)) * 100.0)
    upright = not box_tipped and not robot_flipped

    return {
        "scenario_id": sc["id"],
        "split": sc["split"],
        "category": sc["category"],
        "model_label": model_label,
        "box_mass": sc["box_mass"],
        "box_friction": sc["box_friction"],
        "init_rb_dist": sc["init_rb_dist"],
        "init_bt_dist": sc["init_bt_dist"],
        "init_rb_heading": sc["init_rb_heading"],
        "success": bool(final_dist <= success_tol and upright),
        "success_003": bool(final_dist <= 0.03 and upright),
        "success_005": bool(final_dist <= 0.05 and upright),
        "success_010": bool(final_dist <= 0.10 and upright),
        "stopped_at_goal": bool(stopped_at_goal),
        "final_dist_m": final_dist,
        "dist_at_stop_m": float(dist_at_stop),
        "min_dist_m": min_dist,
        "overshoot_m": overshoot,
        "final_yaw_err_deg": final_yaw_err_deg,
        "duration_sec": float(ctrl_steps_done * effective_dt),
        "control_steps": int(ctrl_steps_done),
        "mean_abs_delta_ctrl": mean_abs_delta,
        "saturation_pct": sat_pct,
        "box_tipped": bool(box_tipped),
        "robot_flipped": bool(robot_flipped),
        "robot_traj": robot_traj,
        "box_traj": box_traj,
        "frames": frames
    }


def summarize_records(records: list[dict], split: str) -> dict:
    subset = [r for r in records if r["split"] == split]
    if not subset:
        return {}
    ok = [r for r in subset if r["success"]]
    return {
        "n": len(subset),
        "success_rate": float(np.mean([r["success"] for r in subset])),
        "success_rate_003": float(np.mean([r["success_003"] for r in subset])),
        "success_rate_005": float(np.mean([r["success_005"] for r in subset])),
        "success_rate_010": float(np.mean([r["success_010"] for r in subset])),
        "final_dist_mean_cm": float(np.mean([r["final_dist_m"] * 100.0 for r in subset])),
        "final_dist_median_cm": float(np.median([r["final_dist_m"] * 100.0 for r in subset])),
        "final_dist_max_cm": float(np.max([r["final_dist_m"] * 100.0 for r in subset])),
        "overshoot_mean_cm": float(np.mean([r["overshoot_m"] * 100.0 for r in subset])),
        "yaw_err_mean_deg": float(np.mean([r["final_yaw_err_deg"] for r in subset])),
        "duration_mean_sec_ok": float(np.mean([r["duration_sec"] for r in ok])) if ok else None,
        "smoothness_mean_delta": float(np.mean([r["mean_abs_delta_ctrl"] for r in subset])),
        "saturation_pct_mean": float(np.mean([r["saturation_pct"] for r in subset])),
        "tipped_count": int(sum(r["box_tipped"] for r in subset)),
        "flipped_count": int(sum(r["robot_flipped"] for r in subset))
    }


def load_policy_bundle(ckpt_path: Path, device: str = "cpu"):
    model, mean, std = load_push_policy(ckpt_path, device=device)
    meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    return model, mean, std, {
        "path": str(ckpt_path),
        "config_name": meta.get("config", {}).get("name", ckpt_path.stem),
        "hidden_dims": meta.get("config", {}).get("hidden_dims"),
        "activation": meta.get("config", {}).get("activation"),
        "best_epoch": meta.get("best_epoch"),
        "offline_test_rmse": meta.get("test_metrics", {}).get("rmse"),
        "offline_val_rmse": (meta.get("val_metrics") or {}).get("rmse")
    }


# ----------------------------- PLOTTING & VIDEO -----------------------------

def choose_video_scenarios(
    scenarios: list[dict],
    tuned_recs: dict[str, dict],
    baseline_recs: dict[str, dict] | None,
    video_all: bool
) -> list[str]:
    if video_all:
        return [s["id"] for s in scenarios]
    picked: list[str] = []
    for preferred in ("id_straight_med_lowmu", "id_straight_heavy_highmu",
                      "id_misalign_lat_pos", "ood_box_offset_yaw"):
        if preferred in tuned_recs and preferred not in picked:
            picked.append(preferred)
    if baseline_recs:
        diff_id = max(tuned_recs, key=lambda sid: abs(tuned_recs[sid]["final_dist_m"] - baseline_recs[sid]["final_dist_m"]))
        if diff_id not in picked:
            picked.append(diff_id)
    worst_id = max(tuned_recs, key=lambda sid: tuned_recs[sid]["final_dist_m"])
    if worst_id not in picked:
        picked.append(worst_id)
    return picked


def compose_side_by_side(frames_left: list[np.ndarray], frames_right: list[np.ndarray]) -> list[np.ndarray]:
    n = max(len(frames_left), len(frames_right))
    return [np.concatenate([frames_left[min(i, len(frames_left) - 1)],
                            frames_right[min(i, len(frames_right) - 1)]], axis=1)
            for i in range(n)]


def save_summary_plot(
    scenarios: list[dict],
    tuned_recs: dict[str, dict],
    baseline_recs: dict[str, dict] | None,
    tuned_agg: dict,
    baseline_agg: dict | None,
    success_tol: float,
    out_path: Path,
    dpi: int = 300
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    splits = [sp for sp in ("id", "ood") if sp in tuned_agg]

    # Panel 1: Success Rate (ID vs OOD)
    ax1 = axes[0, 0]
    x = np.arange(len(splits))
    w = 0.34 if baseline_agg else 0.45
    t_rates = [tuned_agg[sp]["success_rate"] * 100.0 for sp in splits]
    if baseline_agg:
        b_rates = [baseline_agg[sp]["success_rate"] * 100.0 for sp in splits]
        bar_sets = [
            ax1.bar(x - w / 2, b_rates, width=w, color=BASELINE_COLOR, label="Baseline (train.py)"),
            ax1.bar(x + w / 2, t_rates, width=w, color=TUNED_COLOR, label="Tuned (best_policy.py)"),
        ]
    else:
        bar_sets = [ax1.bar(x, t_rates, width=w, color=TUNED_COLOR, label="Tuned (best_policy.py)")]
    for bars in bar_sets:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%",
                     ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{sp.upper()} (n={tuned_agg[sp]['n']})" for sp in splits])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Success rate (%)")
    ax1.set_title(f"Closed-Loop Success Rate (tol = {success_tol*100:.0f} cm)")
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel 2: Final settled distance boxplot (ID vs OOD)
    ax2 = axes[0, 1]
    groups, labels, colors = [], [], []
    for sp in splits:
        if baseline_recs:
            groups.append([r["final_dist_m"] * 100.0 for r in baseline_recs.values() if r["split"] == sp])
            labels.append(f"Base\n{sp.upper()}")
            colors.append(BASELINE_COLOR)
        groups.append([r["final_dist_m"] * 100.0 for r in tuned_recs.values() if r["split"] == sp])
        labels.append(f"Tuned\n{sp.upper()}")
        colors.append(TUNED_COLOR)
    bp = ax2.boxplot(groups, patch_artist=True, showfliers=True, **{_BOXPLOT_LABEL_KW: labels})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.axhline(3.0, color="#666666", linestyle=":", linewidth=1.2, label="Expert dataset tol (3 cm)")
    ax2.axhline(success_tol * 100.0, color=TARGET_COLOR, linestyle="--", linewidth=1.4,
                label=f"Eval tol ({success_tol*100:.0f} cm)")

    # Zoom sulla fascia utile (0-6 cm) segnalando eventuali outlier fuori scala
    y_zoom_max = max(6.0, success_tol * 100.0 * 1.3)
    ax2.set_ylim(0, y_zoom_max)
    for i, vals in enumerate(groups, start=1):
        outliers_hi = [v for v in vals if v > y_zoom_max]
        if outliers_hi:
            ax2.annotate(f"↑ {max(outliers_hi):.0f} cm", xy=(i, y_zoom_max),
                         xytext=(i, y_zoom_max - 0.35), ha="center", va="top",
                         fontsize=8, color="#b00020", fontweight="bold")
    ax2.set_ylabel("Final settled box-to-target distance (cm)")
    ax2.set_title("Final Positioning Error Distribution")
    ax2.legend(fontsize=8.2)
    ax2.grid(True, axis="y", alpha=0.3)

    # Panel 3: Push duration vs final error scatter
    ax3 = axes[1, 0]
    for sp, marker in (("id", "o"), ("ood", "^")):
        if baseline_recs:
            ax3.scatter([r["duration_sec"] for r in baseline_recs.values() if r["split"] == sp],
                        [r["final_dist_m"] * 100.0 for r in baseline_recs.values() if r["split"] == sp],
                        color=BASELINE_COLOR, marker=marker, s=55, alpha=0.85,
                        label=f"Baseline ({sp.upper()})")
        ax3.scatter([r["duration_sec"] for r in tuned_recs.values() if r["split"] == sp],
                    [r["final_dist_m"] * 100.0 for r in tuned_recs.values() if r["split"] == sp],
                    color=TUNED_COLOR, marker=marker, s=55, alpha=0.85,
                    label=f"Tuned ({sp.upper()})")
    ax3.axhline(success_tol * 100.0, color=TARGET_COLOR, linestyle="--", linewidth=1.2)
    ax3.set_xlim(3.5, 4.3)
    ax3.set_ylim(0, 6.0)
    ax3.annotate("Outlier OOD (timeout):\n10.0 s, ~68 cm",
                 xy=(4.28, 5.7), ha="right", va="top",
                 fontsize=7.8, color="#b00020",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#b00020", alpha=0.85))
    ax3.set_xlabel("Push duration (s)")
    ax3.set_ylabel("Final settled distance (cm)")
    ax3.set_title("Push Duration vs Positioning Error")
    ax3.legend(fontsize=8, ncol=2)
    ax3.grid(True, alpha=0.3)

    # Panel 4: Top-down XY trajectories for representative misaligned push
    ax4 = axes[1, 1]
    rep_id = "id_misalign_lat_pos" if "id_misalign_lat_pos" in tuned_recs else scenarios[0]["id"]
    rep_sc = next(s for s in scenarios if s["id"] == rep_id)
    tx, ty = rep_sc["target_xy"]
    ax4.add_patch(patches.Circle((tx, ty), success_tol, facecolor=TARGET_COLOR, alpha=0.18,
                                 edgecolor=TARGET_COLOR, linewidth=1.4, label=f"Goal tol ({success_tol*100:.0f} cm)"))
    ax4.scatter([rep_sc["box_xy"][0]], [rep_sc["box_xy"][1]], c="saddlebrown", s=70, marker="s",
                zorder=5, label="Box start")
    ax4.scatter([tx], [ty], c=TARGET_COLOR, s=80, marker="*", zorder=6, label="Target")
    if baseline_recs:
        bt = np.asarray(baseline_recs[rep_id]["box_traj"])
        rt = np.asarray(baseline_recs[rep_id]["robot_traj"])
        ax4.plot(bt[:, 0], bt[:, 1], color=BASELINE_COLOR, linewidth=2.2, label="Box (Baseline)")
        ax4.plot(rt[:, 0], rt[:, 1], color=BASELINE_COLOR, linewidth=1.4, linestyle="--", alpha=0.8,
                 label="Robot (Baseline)")
    tt = np.asarray(tuned_recs[rep_id]["box_traj"])
    tr = np.asarray(tuned_recs[rep_id]["robot_traj"])
    ax4.plot(tt[:, 0], tt[:, 1], color=TUNED_COLOR, linewidth=2.2, label="Box (Tuned)")
    ax4.plot(tr[:, 0], tr[:, 1], color=TUNED_COLOR, linewidth=1.4, linestyle="--", alpha=0.8,
             label="Robot (Tuned)")
    ax4.set_aspect("equal", adjustable="box")
    ax4.set_xlim(-1.15, 1.15)
    ax4.set_ylim(-0.30, 0.30)
    ax4.set_xlabel("X (m)")
    ax4.set_ylabel("Y (m)")
    ax4.set_title(f"Top-Down Trajectory — {rep_id}")
    ax4.legend(fontsize=7.5, loc="best", ncol=2)
    ax4.grid(True, alpha=0.3)

    fig.suptitle("MuJoCo Closed-Loop Evaluation: Baseline vs Tuned Push Policy", fontsize=13.5, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)


def write_csv(
    scenarios: list[dict],
    tuned_recs: dict[str, dict],
    baseline_recs: dict[str, dict] | None,
    out_path: Path
) -> None:
    cols = [
        "scenario_id", "split", "category", "box_mass", "box_friction",
        "init_rb_dist", "init_rb_heading", "init_bt_dist",
        "tuned_success", "tuned_succ_3cm", "tuned_final_cm", "tuned_overshoot_cm",
        "tuned_yaw_deg", "tuned_duration_s", "tuned_sat_pct"
    ]
    if baseline_recs:
        cols += [
            "baseline_success", "baseline_succ_3cm", "baseline_final_cm", "baseline_overshoot_cm",
            "baseline_yaw_deg", "baseline_duration_s", "baseline_sat_pct",
            "delta_final_cm_tuned_minus_base"
        ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for sc in scenarios:
            sid = sc["id"]
            tr = tuned_recs[sid]
            row = {
                "scenario_id": sid, "split": sc["split"], "category": sc["category"],
                "box_mass": f"{sc['box_mass']:.3f}", "box_friction": f"{sc['box_friction']:.3f}",
                "init_rb_dist": f"{sc['init_rb_dist']:.3f}", "init_rb_heading": f"{sc['init_rb_heading']:.3f}",
                "init_bt_dist": f"{sc['init_bt_dist']:.3f}",
                "tuned_success": int(tr["success"]), "tuned_succ_3cm": int(tr["success_003"]),
                "tuned_final_cm": f"{tr['final_dist_m']*100:.2f}",
                "tuned_overshoot_cm": f"{tr['overshoot_m']*100:.2f}",
                "tuned_yaw_deg": f"{tr['final_yaw_err_deg']:.2f}",
                "tuned_duration_s": f"{tr['duration_sec']:.2f}",
                "tuned_sat_pct": f"{tr['saturation_pct']:.1f}"
            }
            if baseline_recs:
                br = baseline_recs[sid]
                row.update({
                    "baseline_success": int(br["success"]), "baseline_succ_3cm": int(br["success_003"]),
                    "baseline_final_cm": f"{br['final_dist_m']*100:.2f}",
                    "baseline_overshoot_cm": f"{br['overshoot_m']*100:.2f}",
                    "baseline_yaw_deg": f"{br['final_yaw_err_deg']:.2f}",
                    "baseline_duration_s": f"{br['duration_sec']:.2f}",
                    "baseline_sat_pct": f"{br['saturation_pct']:.1f}",
                    "delta_final_cm_tuned_minus_base": f"{(tr['final_dist_m'] - br['final_dist_m'])*100:+.2f}",
                })
            writer.writerow(row)


def print_aggregate_table(tuned_agg: dict, baseline_agg: dict | None) -> None:
    print("\n=== AGGREGATE CLOSED-LOOP RESULTS ===")
    for sp in ("id", "ood"):
        if sp not in tuned_agg:
            continue
        rows = [("Tuned", tuned_agg[sp])]
        if baseline_agg and sp in baseline_agg:
            rows.insert(0, ("Baseline", baseline_agg[sp]))
        print(f"\n[{sp.upper()}] (n={tuned_agg[sp]['n']})")
        for name, a in rows:
            dur = f"{a['duration_mean_sec_ok']:.2f}s" if a["duration_mean_sec_ok"] is not None else "n/a"
            print(f"  {name:8s} | @3cm={a['success_rate_003']*100:5.1f}% | @5cm={a['success_rate_005']*100:5.1f}% | "
                  f"@10cm={a['success_rate_010']*100:5.1f}% | d_mean={a['final_dist_mean_cm']:5.2f}cm | "
                  f"d_med={a['final_dist_median_cm']:5.2f}cm | d_max={a['final_dist_max_cm']:5.2f}cm | "
                  f"dur_ok={dur} | yaw={a['yaw_err_mean_deg']:4.1f}deg | tipped={a['tipped_count']}")


# ----------------------------- MAIN -----------------------------

def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    vid_dir = out_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    tuned_ckpt = args.tuned_ckpt or find_first_existing([
        SCRIPT_DIR / "ML" / "checkpoints" / "best_push_policy_tuned.pt",
        SCRIPT_DIR / "checkpoints" / "best_push_policy_tuned.pt",
        SCRIPT_DIR.parent / "ML" / "checkpoints" / "best_push_policy_tuned.pt",
    ])
    if tuned_ckpt is None or not tuned_ckpt.is_file():
        raise FileNotFoundError("Tuned checkpoint not found. Pass --tuned-ckpt /path/to/best_push_policy_tuned.pt")

    baseline_ckpt = args.baseline_ckpt or find_first_existing([
        SCRIPT_DIR / "ML" / "checkpoints" / "best_push_policy.pt",
        SCRIPT_DIR / "checkpoints" / "best_push_policy.pt",
        SCRIPT_DIR.parent / "ML" / "checkpoints" / "best_push_policy.pt",
    ])
    has_baseline = baseline_ckpt is not None and baseline_ckpt.is_file()
    if not has_baseline:
        print("[WARN] Baseline checkpoint not found — running tuned policy only.")

    npz_path = args.npz or find_first_existing([
        SCRIPT_DIR / "ML" / "push_dataset.npz",
        SCRIPT_DIR / "push_dataset.npz",
        SCRIPT_DIR / "ML" / "ML2026_diffdrive_push_dataset.npz",
        SCRIPT_DIR / "ML2026_diffdrive_push_dataset.npz",
        SCRIPT_DIR.parent / "ML" / "push_dataset.npz",
        SCRIPT_DIR.parent / "ML" / "ML2026_diffdrive_push_dataset.npz",
    ])

    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Output dir: {out_dir}")
    t_model, t_mean, t_std, t_meta = load_policy_bundle(tuned_ckpt, device="cpu")
    tuned_ctrl = PushController(wheel_base=wheel_base, wheel_radius=wheel_radius,
                                policy=t_model, mean=t_mean, std=t_std)
    print(f"Loaded Tuned:    {t_meta['config_name']} (offline Test RMSE={t_meta['offline_test_rmse']})")

    baseline_ctrl, b_meta = None, None
    if has_baseline:
        b_model, b_mean, b_std, b_meta = load_policy_bundle(baseline_ckpt, device="cpu")
        baseline_ctrl = PushController(wheel_base=wheel_base, wheel_radius=wheel_radius,
                                       policy=b_model, mean=b_mean, std=b_std)
        print(f"Loaded Baseline: {b_meta['config_name']} (offline Test RMSE={b_meta['offline_test_rmse']})")

    ds_stats = inspect_dataset(npz_path)
    scenarios = build_scenarios(ds_stats, n_random=args.n_random, seed=args.seed)
    print(f"\nRunning {len(scenarios)} scenarios "
          f"({sum(s['split']=='id' for s in scenarios)} ID, {sum(s['split']=='ood' for s in scenarios)} OOD)...")

    tuned_recs: dict[str, dict] = {}
    baseline_recs: dict[str, dict] | None = {} if has_baseline else None

    for sc in scenarios:
        sid = sc["id"]
        tr = run_push_episode(
            sc, tuned_ctrl, "Tuned",
            control_dt=args.control_dt, max_duration=args.max_duration,
            settle_duration=args.settle_duration, stop_tol=args.stop_tol,
            success_tol=args.success_tol, render=False
        )
        tuned_recs[sid] = tr
        if has_baseline:
            br = run_push_episode(
                sc, baseline_ctrl, "Baseline",
                control_dt=args.control_dt, max_duration=args.max_duration,
                settle_duration=args.settle_duration, stop_tol=args.stop_tol,
                success_tol=args.success_tol, render=False
            )
            baseline_recs[sid] = br
            print(f"  [{sc['split']:3s}] {sid:26s} | "
                  f"Base: {'OK' if br['success'] else 'FAIL':4s} {br['final_dist_m']*100:5.2f}cm ({br['duration_sec']:4.2f}s) | "
                  f"Tuned: {'OK' if tr['success'] else 'FAIL':4s} {tr['final_dist_m']*100:5.2f}cm ({tr['duration_sec']:4.2f}s)")
        else:
            print(f"  [{sc['split']:3s}] {sid:26s} | "
                  f"Tuned: {'OK' if tr['success'] else 'FAIL':4s} {tr['final_dist_m']*100:5.2f}cm ({tr['duration_sec']:4.2f}s)")

    tuned_agg = {sp: summarize_records(list(tuned_recs.values()), sp) for sp in ("id", "ood")}
    baseline_agg = (
        {sp: summarize_records(list(baseline_recs.values()), sp) for sp in ("id", "ood")}
        if baseline_recs else None
    )
    print_aggregate_table(tuned_agg, baseline_agg)

    json_path = out_dir / "comparison_results.json"
    csv_path = out_dir / "comparison_table.csv"
    plot_path = out_dir / "push_comparison_summary.png"

    payload = {
        "mujoco_version": mujoco.__version__,
        "eval_params": {
            "control_dt": args.control_dt, "max_duration": args.max_duration,
            "settle_duration": args.settle_duration, "stop_tol": args.stop_tol,
            "success_tol": args.success_tol, "n_random": args.n_random, "seed": args.seed,
        },
        "dataset_stats": ds_stats,
        "tuned_policy": t_meta, "baseline_policy": b_meta,
        "tuned_aggregate": tuned_agg, "baseline_aggregate": baseline_agg,
        "scenarios": scenarios,
        "tuned_results": {sid: {k: v for k, v in r.items() if k != "frames"} for sid, r in tuned_recs.items()},
        "baseline_results": (
            {sid: {k: v for k, v in r.items() if k != "frames"} for sid, r in baseline_recs.items()}
            if baseline_recs else None
        ),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    write_csv(scenarios, tuned_recs, baseline_recs, csv_path)
    save_summary_plot(scenarios, tuned_recs, baseline_recs, tuned_agg, baseline_agg,
                      args.success_tol, plot_path, dpi=args.dpi)

    saved_videos: list[str] = []
    if not args.no_video:
        if media is None:
            print("\n[WARN] mediapy not installed — skipping MP4 export (`pip install mediapy`).")
        else:
            vid_dir.mkdir(parents=True, exist_ok=True)
            vid_ids = choose_video_scenarios(scenarios, tuned_recs, baseline_recs, args.video_all)
            print(f"\nRendering {len(vid_ids)} video scenario(s) at {args.fps} fps...")
            for sid in vid_ids:
                sc = next(s for s in scenarios if s["id"] == sid)
                tr_v = run_push_episode(
                    sc, tuned_ctrl, "Tuned",
                    control_dt=args.control_dt, max_duration=args.max_duration,
                    settle_duration=args.settle_duration, stop_tol=args.stop_tol,
                    success_tol=args.success_tol, render=True,
                    fps=args.fps, width=args.width, height=args.height,
                )
                tuned_mp4 = vid_dir / f"tuned_{sid}.mp4"
                media.write_video(str(tuned_mp4), tr_v["frames"], fps=args.fps)
                saved_videos.append(str(tuned_mp4))
                print(f"  Saved {tuned_mp4}")

                if has_baseline:
                    br_v = run_push_episode(
                        sc, baseline_ctrl, "Baseline",
                        control_dt=args.control_dt, max_duration=args.max_duration,
                        settle_duration=args.settle_duration, stop_tol=args.stop_tol,
                        success_tol=args.success_tol, render=True,
                        fps=args.fps, width=args.width, height=args.height,
                    )
                    sbs_mp4 = vid_dir / f"sidebyside_{sid}.mp4"
                    media.write_video(str(sbs_mp4), compose_side_by_side(br_v["frames"], tr_v["frames"]), fps=args.fps)
                    saved_videos.append(str(sbs_mp4))
                    print(f"  Saved {sbs_mp4}")

    print("\nDone. Generated files:")
    print(f"- {json_path}")
    print(f"- {csv_path}")
    print(f"- {plot_path}")
    for vp in saved_videos:
        print(f"- {vp}")


if __name__ == "__main__":
    main()