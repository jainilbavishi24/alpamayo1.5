"""
Closed-loop slideshow video on the 204 reactive synthetic scenes (warmup_two_stage).

Renders one frame per synthetic scene (real simulator-rendered cameras + BEV
prediction + CoC text + PDMS) and stitches into one video per category at 1 fps
so the CoC is readable.

This is NOT a smooth temporal driving video - it can't be, because NAVSIM
only persists synthetic frames at decision points, not at intermediate ticks.
This is a slideshow of distinct closed-loop scoring states with the model's
reaction to each.

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    export OPENSCENE_DATA_ROOT=/fast_scratch/autodp/navsim_workspace/dataset
    export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/navsim_workspace/dataset/maps
    export NAVSIM_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/navsim_workspace
    export NAVSIM_EXP_ROOT=/fast_scratch/autodp/navsim_workspace/exp
    export HF_HOME=/scratch3/jainil.bavishi/hf_cache
    export CUDA_VISIBLE_DEVICES=0
    cd /home/AutoDP/jainil.bavishi/alpamayo1.5
    python -u video_closed_loop_slideshow.py
"""

import io
import lzma
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.environ.get("NAVSIM_DEVKIT_ROOT", "/home/AutoDP/jainil.bavishi/navsim_workspace"))

from navsim.common.dataclasses import Scene, SensorConfig

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.geometry.rotation import so3_to_yaw_torch

from navsim.agents.alpamayo.alpamayo_agent import (
    NAVSIM_CAM_TO_ALPAMAYO_IDX, DRIVING_CMD_TO_NAV, NAVSIM_SUBSAMPLE_INDICES,
)
from navsim.agents.alpamayo.ego_interpolator import interpolate_ego_history


# ── Configuration ─────────────────────────────────────────────────────────────
DATASET = Path("/fast_scratch/autodp/navsim_workspace/dataset")
WARMUP_DIR = DATASET / "warmup_two_stage"
SYNTHETIC_PKLS = WARMUP_DIR / "synthetic_scene_pickles"
SYNTHETIC_SENSOR = WARMUP_DIR / "sensor_blobs"

CSV_PATH = Path("/fast_scratch/autodp/navsim_workspace/exp/alpamayo_1_5_closed_loop/incremental_0.csv")
METRIC_CACHE_PATH = Path("/fast_scratch/autodp/navsim_workspace/exp/metric_cache_warmup_v2")

OUTPUT_DIR = Path("/scratch3/jainil.bavishi/outputs_closed_loop_videos")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_TRAJ_SAMPLES = 6
TOP_P = 0.98
TEMPERATURE = 0.6
VIDEO_FPS = 1  # one frame per second so CoC is readable

CAM_DISPLAY_ORDER = [
    ("cam_l0", "Front Left"),
    ("cam_f0", "Front"),
    ("cam_r0", "Front Right"),
    ("cam_l2", "Rear Left"),
    ("cam_b0", "Rear"),
    ("cam_r2", "Rear Right"),
]

CATEGORY_LABEL = {
    "sharp_turn_left":      "Sharp Left Turn",
    "sharp_turn_right":     "Sharp Right Turn",
    "gentle_turn_left":     "Gentle Left Turn",
    "gentle_turn_right":    "Gentle Right Turn",
    "lane_change":          "Lane Change",
    "stopped_or_slow":      "Stopped / Slow",
    "high_speed_straight":  "High-Speed Straight",
    "normal_straight":      "Normal Straight",
}


def categorize_prediction(pred_xy):
    total_dist = float(np.linalg.norm(pred_xy[-1] - pred_xy[0]))
    end_vec = pred_xy[-1]
    end_heading = np.degrees(np.arctan2(end_vec[1], end_vec[0])) if total_dist > 0.5 else 0.0
    lateral = float(abs(pred_xy[-1, 1]))
    if abs(end_heading) > 30:
        return "sharp_turn_left" if end_heading > 0 else "sharp_turn_right"
    if abs(end_heading) > 10:
        return "gentle_turn_left" if end_heading > 0 else "gentle_turn_right"
    if lateral > 2:
        return "lane_change"
    if total_dist < 5:
        return "stopped_or_slow"
    if total_dist > 30:
        return "high_speed_straight"
    return "normal_straight"


def load_metric_cache(log_name: str, initial_token: str):
    path = METRIC_CACHE_PATH / log_name / "unknown" / initial_token / "metric_cache.pkl"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            raw = f.read()
        return pickle.loads(lzma.decompress(raw))
    except Exception:
        return None


def expert_trajectory_in_ego_frame(metric_cache):
    if metric_cache is None:
        return None
    try:
        ego = metric_cache.ego_state.rear_axle
        ex, ey, eh = float(ego.x), float(ego.y), float(ego.heading)
        states = metric_cache.trajectory.get_sampled_trajectory()
        cos_h, sin_h = np.cos(-eh), np.sin(-eh)
        out = []
        for s in states:
            r = s.rear_axle
            dx = float(r.x) - ex
            dy = float(r.y) - ey
            x_fwd = cos_h * dx - sin_h * dy
            y_left = sin_h * dx + cos_h * dy
            out.append([x_fwd, y_left])
        return np.array(out)
    except Exception:
        return None


def centerline_in_ego_frame(metric_cache, length_m: float = 80.0, n: int = 100):
    if metric_cache is None:
        return None
    try:
        ego = metric_cache.ego_state.rear_axle
        ex, ey, eh = float(ego.x), float(ego.y), float(ego.heading)
        cl = metric_cache.centerline
        try:
            ego_progress = cl.project(np.array([[ex, ey]]))[0]
        except Exception:
            ego_progress = 0.0
        max_len = float(cl.length)
        end = min(ego_progress + length_m, max_len)
        start = max(ego_progress - 10.0, 0.0)
        distances = np.linspace(start, end, n)
        states = cl.interpolate(distances, as_array=True)
        cos_h, sin_h = np.cos(-eh), np.sin(-eh)
        out = []
        for s in states:
            dx = float(s[0]) - ex
            dy = float(s[1]) - ey
            x_fwd = cos_h * dx - sin_h * dy
            y_left = sin_h * dx + cos_h * dy
            out.append([x_fwd, y_left])
        return np.array(out)
    except Exception:
        return None


def _alpamayo_sensor_config():
    """6 cameras x 4 temporal frames, no LiDAR (synthetic scenes have no LiDAR)."""
    frames = [0, 1, 2, 3]
    return SensorConfig(
        cam_f0=frames,
        cam_l0=frames,
        cam_r0=frames,
        cam_b0=frames,
        cam_l1=False,
        cam_l2=frames,
        cam_r1=False,
        cam_r2=frames,
        lidar_pc=False,
    )


def load_synthetic_scene(pkl_path: Path) -> Scene:
    return Scene.load_from_disk(
        file_path=pkl_path,
        sensor_blobs_path=SYNTHETIC_SENSOR,
        sensor_config=_alpamayo_sensor_config(),
    )


def extract_inputs(agent_input):
    num_history = len(agent_input.cameras)
    frames_per_cam = {}
    indices_dict = {}
    for cam_name, alp_idx in NAVSIM_CAM_TO_ALPAMAYO_IDX.items():
        cam_frames = []
        for fi in range(num_history):
            cam = getattr(agent_input.cameras[fi], cam_name, None)
            if cam is not None and cam.image is not None:
                img = torch.from_numpy(cam.image.copy()).permute(2, 0, 1)
                cam_frames.append(img)
        if not cam_frames:
            continue
        while len(cam_frames) < 4:
            cam_frames.append(cam_frames[-1])
        cam_frames = cam_frames[-4:]
        frames_per_cam[cam_name] = torch.stack(cam_frames, dim=0)
        indices_dict[cam_name] = alp_idx
    if not frames_per_cam:
        return None
    cam_names_sorted = sorted(indices_dict.keys(), key=lambda k: indices_dict[k])
    image_frames = torch.stack([frames_per_cam[k] for k in cam_names_sorted], dim=0)
    camera_indices = torch.tensor([indices_dict[k] for k in cam_names_sorted], dtype=torch.int64)
    ego_xyz, ego_rot = interpolate_ego_history(agent_input.ego_statuses)

    raw_cmd = agent_input.ego_statuses[-1].driving_command
    if np.ndim(raw_cmd) == 0:
        cmd = int(raw_cmd)
    elif len(raw_cmd) > 1:
        cmd = int(np.argmax(raw_cmd))
    else:
        cmd = int(raw_cmd[0])
    nav_text = DRIVING_CMD_TO_NAV.get(cmd, None)
    return image_frames, camera_indices, ego_xyz, ego_rot, nav_text


def run_alpamayo(model, processor, image_frames, camera_indices, ego_xyz, ego_rot, nav_text):
    messages = helper.create_message(
        frames=image_frames.flatten(0, 1),
        camera_indices=camera_indices,
        num_frames_per_camera=4,
        nav_text=nav_text,
    )
    tokenized = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        continue_final_message=True, return_dict=True, return_tensors="pt",
    )
    model_inputs = helper.to_device({
        "tokenized_data": tokenized,
        "ego_history_xyz": ego_xyz,
        "ego_history_rot": ego_rot,
    }, "cuda")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs, top_p=TOP_P, temperature=TEMPERATURE,
            num_traj_samples=NUM_TRAJ_SAMPLES, max_generation_length=256,
            return_extra=True,
        )

    mean_traj = pred_xyz[0, 0].mean(dim=0)
    dists = (pred_xyz[0, 0] - mean_traj).norm(dim=-1).mean(dim=-1)
    best_idx = dists.argmin().item()

    best_xyz = pred_xyz[0, 0, best_idx]
    pred_xy_subsampled = best_xyz[NAVSIM_SUBSAMPLE_INDICES, :2].cpu().numpy()
    pred_xy_full = best_xyz[:, :2].cpu().numpy()
    all_pred_xy = pred_xyz[0, 0, :, :, :2].cpu().numpy()
    cot_arr = np.array(extra["cot"][0]).flatten()
    cot_text = str(cot_arr[best_idx]) if best_idx < len(cot_arr) else (str(cot_arr[0]) if len(cot_arr) > 0 else "")
    return pred_xy_subsampled, pred_xy_full, all_pred_xy, cot_text


def render_video_frame(token, image_frames, camera_indices, ego_history_np,
                       pred_xy_full, all_pred_xy, cot_text, metrics, category,
                       log_name, nav_text, scene_idx, total_scenes,
                       expert_xy=None, centerline_xy=None):
    fig = plt.figure(figsize=(20, 11))
    fig.patch.set_facecolor("#1a1a2e")

    cam_indices_list = camera_indices.tolist()
    front_idxs = [i for i, ci in enumerate(cam_indices_list) if ci < 3]
    rear_idxs = [i for i, ci in enumerate(cam_indices_list) if ci >= 3]

    for j, i in enumerate(front_idxs):
        x = 0.005 + j * (1.0 / 3 - 0.005)
        ax = fig.add_axes([x, 0.74, 1.0 / 3 - 0.01, 0.22])
        img = image_frames[i, -1].permute(1, 2, 0).numpy().astype("uint8")
        ax.imshow(img)
        cam_idx = cam_indices_list[i]
        cam_name = next((nm for nm, idx in NAVSIM_CAM_TO_ALPAMAYO_IDX.items() if idx == cam_idx), "")
        display = next((d for c, d in CAM_DISPLAY_ORDER if c == cam_name), cam_name)
        ax.set_title(display, color="white", fontsize=10, fontweight="bold", pad=3)
        ax.axis("off")

    for j, i in enumerate(rear_idxs):
        x = 0.005 + j * (1.0 / 3 - 0.005)
        ax = fig.add_axes([x, 0.50, 1.0 / 3 - 0.01, 0.22])
        img = image_frames[i, -1].permute(1, 2, 0).numpy().astype("uint8")
        ax.imshow(img)
        cam_idx = cam_indices_list[i]
        cam_name = next((nm for nm, idx in NAVSIM_CAM_TO_ALPAMAYO_IDX.items() if idx == cam_idx), "")
        display = next((d for c, d in CAM_DISPLAY_ORDER if c == cam_name), cam_name)
        ax.set_title(display, color="white", fontsize=10, fontweight="bold", pad=3)
        ax.axis("off")

    # BEV
    ax_bev = fig.add_axes([0.02, 0.04, 0.40, 0.42])
    ax_bev.set_facecolor("#0d1117")
    ax_bev.plot(ego_history_np[:, 1], ego_history_np[:, 0], "o--",
                color="#aaaaaa", linewidth=1.2, markersize=3, alpha=0.7, label="history")

    # Lane centerline (yellow dashed)
    if centerline_xy is not None and len(centerline_xy) > 0:
        ax_bev.plot(centerline_xy[:, 1], centerline_xy[:, 0], "--",
                    color="#ffd54a", linewidth=2, alpha=0.8, zorder=4, label="lane centerline")

    # PDM expert trajectory (white solid)
    if expert_xy is not None and len(expert_xy) > 0:
        ax_bev.plot(expert_xy[:, 1], expert_xy[:, 0], "-",
                    color="white", linewidth=3.5, alpha=0.9, zorder=7, label="PDM expert (ref)")

    colors = plt.cm.plasma(np.linspace(0.15, 0.9, all_pred_xy.shape[0]))
    for k, (traj, color) in enumerate(zip(all_pred_xy, colors)):
        ax_bev.plot(traj[:, 1], traj[:, 0], "-", linewidth=1.5, color=color,
                    alpha=0.55, zorder=6)

    ax_bev.plot(pred_xy_full[:, 1], pred_xy_full[:, 0], "-", linewidth=4,
                color="cyan", alpha=0.95, zorder=9, label="Alpamayo best")
    ax_bev.plot(0, 0, "w*", markersize=20, zorder=11, label="ego (t0)")
    ax_bev.set_xlim(60, -60)
    ax_bev.set_ylim(-15, 70)
    ax_bev.set_xlabel("Y lateral (m)", color="white", fontsize=10)
    ax_bev.set_ylabel("X forward (m)", color="white", fontsize=10)
    ax_bev.tick_params(colors="white", labelsize=9)
    for sp in ax_bev.spines.values():
        sp.set_edgecolor("#444")
    ax_bev.grid(True, alpha=0.2, color="white")
    ax_bev.legend(fontsize=8, loc="upper right",
                  facecolor="#1a1a2e", labelcolor="white", framealpha=0.8)
    ax_bev.set_aspect("equal")

    # Text panel
    ax_txt = fig.add_axes([0.44, 0.04, 0.55, 0.42])
    ax_txt.set_facecolor("#0d1117")
    ax_txt.axis("off")

    header = (
        f"Scene       : {scene_idx+1:3d} / {total_scenes}\n"
        f"Category    : {CATEGORY_LABEL.get(category, category)}\n"
        f"Log         : {log_name[:42]}\n"
        f"Token       : {token}\n"
        f"Nav prompt  : {nav_text or 'none'}\n"
        f"{'-' * 60}\n"
        f"PDMS={metrics['pdms']*100:5.1f}   NC={metrics['nc']*100:5.1f}   "
        f"DAC={metrics['dac']*100:5.1f}   DDC={metrics['ddc']*100:5.1f}\n"
        f"TLC={metrics['tlc']*100:5.1f}   EP={metrics['ep']*100:5.1f}   "
        f"TTC={metrics['ttc']*100:5.1f}   LK={metrics['lk']*100:5.1f}\n"
        f"{'-' * 60}\n"
        f"Chain-of-Causation:\n"
    )
    ax_txt.text(0.02, 0.98, header, transform=ax_txt.transAxes,
                fontsize=11, color="#aaddff", verticalalignment="top",
                fontfamily="monospace")

    cot_clean = (cot_text or "(no CoC)")
    words = cot_clean.split()
    wrapped, line = [], ""
    for w in words:
        if len(line) + len(w) + 1 > 72:
            wrapped.append(line); line = w
        else:
            line = (line + " " + w).strip()
    if line:
        wrapped.append(line)
    cot_block = "\n".join(wrapped[:14])

    ax_txt.text(0.02, 0.40, cot_block, transform=ax_txt.transAxes,
                fontsize=10, color="white", verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(facecolor="#111827", edgecolor="#334",
                          boxstyle="round,pad=0.4"))

    fig.text(0.5, 0.995,
             f"Alpamayo 1.5  |  NAVSIM CLOSED-LOOP  |  {CATEGORY_LABEL.get(category, category)}",
             ha="center", va="top", color="white", fontsize=14, fontweight="bold")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    frame_rgb = imageio.v3.imread(buf)[:, :, :3]
    h, w = frame_rgb.shape[:2]
    frame_rgb = frame_rgb[:h - h % 2, :w - w % 2]
    buf.close()
    plt.close(fig)
    return frame_rgb


def main():
    print(f"Loading PDMS scores from {CSV_PATH}")
    df = pd.read_csv(CSV_PATH).drop_duplicates(subset="token", keep="last")
    pdms_lookup = {}
    for _, row in df.iterrows():
        pdms_lookup[row["token"]] = {
            "pdms": float(row.get("pdm_score", 0) or 0),
            "nc": float(row.get("no_at_fault_collisions", 0) or 0),
            "dac": float(row.get("drivable_area_compliance", 0) or 0),
            "ddc": float(row.get("driving_direction_compliance", 0) or 0),
            "tlc": float(row.get("traffic_light_compliance", 0) or 0),
            "ep": float(row.get("ego_progress", 0) or 0),
            "ttc": float(row.get("time_to_collision_within_bound", 0) or 0),
            "lk": float(row.get("lane_keeping", 0) or 0),
            "comfort": float(row.get("history_comfort", 0) or 0),
        }

    pkl_files = sorted(SYNTHETIC_PKLS.glob("*.pkl"))
    print(f"Found {len(pkl_files)} synthetic scene pkls")

    print("Loading Alpamayo 1.5...")
    model = Alpamayo1_5.from_pretrained(
        "nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    print("Model loaded.")

    # Pass 1: run inference on all scenes, collect frames + categories
    frames_by_category = defaultdict(list)  # category -> list of (scene_idx, frame_rgb)

    total = len(pkl_files)
    rendered = 0

    for i, pkl_path in enumerate(pkl_files):
        try:
            scene = load_synthetic_scene(pkl_path)
        except Exception as e:
            print(f"[{i+1:3d}/{total}] load fail: {e}")
            continue

        token = scene.scene_metadata.scene_token
        log_name = scene.scene_metadata.log_name
        initial_token = scene.scene_metadata.initial_token

        metrics = pdms_lookup.get(initial_token) or pdms_lookup.get(token)
        if metrics is None:
            print(f"[{i+1:3d}/{total}] {token[:12]}: no PDMS")
            continue

        try:
            agent_input = scene.get_agent_input()
        except Exception as e:
            print(f"[{i+1:3d}/{total}] {token[:12]}: get_agent_input fail: {e}")
            continue

        extracted = extract_inputs(agent_input)
        if extracted is None:
            print(f"[{i+1:3d}/{total}] {token[:12]}: no cameras")
            continue
        image_frames, camera_indices, ego_xyz, ego_rot, nav_text = extracted

        try:
            pred_xy_sub, pred_xy_full, all_pred_xy, cot_text = run_alpamayo(
                model, processor, image_frames, camera_indices, ego_xyz, ego_rot, nav_text,
            )
        except Exception as e:
            print(f"[{i+1:3d}/{total}] {token[:12]}: inference fail: {e}")
            continue

        category = categorize_prediction(pred_xy_sub)
        ego_history_np = np.array([es.ego_pose for es in agent_input.ego_statuses])

        metric_cache = load_metric_cache(log_name, initial_token)
        expert_xy = expert_trajectory_in_ego_frame(metric_cache)
        centerline_xy = centerline_in_ego_frame(metric_cache)

        frame_rgb = render_video_frame(
            token, image_frames, camera_indices, ego_history_np,
            pred_xy_full, all_pred_xy, cot_text, metrics, category,
            log_name, nav_text, scene_idx=i, total_scenes=total,
            expert_xy=expert_xy, centerline_xy=centerline_xy,
        )
        frames_by_category[category].append((i, frame_rgb))
        rendered += 1
        print(f"[{i+1:3d}/{total}]  {category:22s}  PDMS={metrics['pdms']*100:5.1f}  -> rendered")

    # Pass 2: write one video per category
    print(f"\nRendered {rendered} frames total. Writing per-category videos...")
    for cat, frames in frames_by_category.items():
        if not frames:
            continue
        out_path = OUTPUT_DIR / f"closed_loop_{cat}.mp4"
        writer = imageio.get_writer(
            str(out_path), fps=VIDEO_FPS, codec="libx264",
            quality=8, macro_block_size=1,
        )
        for _, fr in frames:
            writer.append_data(fr)
        writer.close()
        print(f"  {cat:25s}: {len(frames)} frames -> {out_path}")

    # Also write one combined video with all scenes (in original token order)
    all_frames = []
    for frames in frames_by_category.values():
        all_frames.extend(frames)
    all_frames.sort(key=lambda x: x[0])
    if all_frames:
        out_path = OUTPUT_DIR / "closed_loop_all.mp4"
        writer = imageio.get_writer(
            str(out_path), fps=VIDEO_FPS, codec="libx264",
            quality=8, macro_block_size=1,
        )
        for _, fr in all_frames:
            writer.append_data(fr)
        writer.close()
        print(f"  ALL combined           : {len(all_frames)} frames -> {out_path}")

    print(f"\nVideos saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
