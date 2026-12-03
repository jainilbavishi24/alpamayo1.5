"""Categorized sequential video inference for Alpamayo 1.5 on NAVSIM.

Finds 1 representative token per scenario category (sharp turns, lane change, etc),
then renders a ~30s video by sliding t0 across the surrounding frames in the same log.

Each video is one category, named after it.

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    export OPENSCENE_DATA_ROOT=/fast_scratch/autodp/navsim_workspace/dataset
    export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/navsim_workspace/dataset/maps
    export NAVSIM_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/navsim_workspace
    export NAVSIM_EXP_ROOT=/fast_scratch/autodp/navsim_workspace/exp
    export HF_HOME=/scratch3/jainil.bavishi/hf_cache
    export CUDA_VISIBLE_DEVICES=0
    python -u video_navsim_categorized.py
"""

import io
import os
import sys
import pickle
from pathlib import Path
from collections import defaultdict

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from pyquaternion import Quaternion

sys.path.insert(0, os.environ.get("NAVSIM_DEVKIT_ROOT", "/home/AutoDP/jainil.bavishi/navsim_workspace"))

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

from navsim.agents.alpamayo.alpamayo_agent import (
    NAVSIM_CAM_TO_ALPAMAYO_IDX, DRIVING_CMD_TO_NAV,
)
from navsim.agents.alpamayo.ego_interpolator import interpolate_ego_history


# ── Configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR = "/scratch3/jainil.bavishi/outputs_navsim_videos"
DEVICE     = "cuda"
NUM_SAMPLES = 6
VIDEO_FPS   = 1            # 1 fps so each frame plays for 1s (readable CoC)
FRAMES_PER_VIDEO = 30      # ~30s video

DATASET = Path("/fast_scratch/autodp/navsim_workspace/dataset")

CATEGORY_INFO = {
    "sharp_turn_left":      "Sharp Left Turn (heading > 30deg left)",
    "sharp_turn_right":     "Sharp Right Turn (heading > 30deg right)",
    "gentle_turn_left":     "Gentle Left Turn (10-30deg)",
    "gentle_turn_right":    "Gentle Right Turn (10-30deg)",
    "lane_change":          "Lane Change (lateral > 2m)",
    "stopped_or_slow":      "Stopped / Slow (< 5m total)",
    "high_speed_straight":  "High-Speed Straight (> 30m)",
}

CAM_DISPLAY_ORDER = [
    ("cam_l0", "Front Left"),
    ("cam_f0", "Front"),
    ("cam_r0", "Front Right"),
    ("cam_l2", "Rear Left"),
    ("cam_b0", "Rear"),
    ("cam_r2", "Rear Right"),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Step 1: Find one representative scenario per category ────────────────────
def categorize_trajectory(local_poses):
    """Categorize a future trajectory."""
    total_dist = np.linalg.norm(local_poses[-1, :2] - local_poses[0, :2])
    heading_change = np.degrees(local_poses[-1, 2] - local_poses[0, 2])
    heading_change = ((heading_change + 180) % 360) - 180
    lateral = abs(local_poses[-1, 1])

    if abs(heading_change) > 30:
        return "sharp_turn_left" if heading_change > 0 else "sharp_turn_right"
    elif abs(heading_change) > 10:
        return "gentle_turn_left" if heading_change > 0 else "gentle_turn_right"
    elif lateral > 2:
        return "lane_change"
    elif total_dist < 5:
        return "stopped_or_slow"
    elif total_dist > 30:
        return "high_speed_straight"
    return "normal_straight"


def find_one_per_category():
    """Scan navsim_logs and find one representative log+frame for each category."""
    print("Scanning logs to find one scenario per category...")
    log_dir = DATASET / "navsim_logs" / "test"

    # We want: log_name → category → frame_idx (so we can render that log)
    found = {}  # category → (log_name, center_frame_idx)

    for pkl_path in sorted(log_dir.glob("*.pkl")):
        if len(found) == len(CATEGORY_INFO):
            break

        log_name = pkl_path.stem
        try:
            scenes = pickle.load(open(pkl_path, "rb"))
        except Exception:
            continue

        # Try every frame as center
        for i in range(4, len(scenes) - 9):
            try:
                # Build local future poses
                origin_t = scenes[i]["ego2global_translation"]
                origin_q = Quaternion(*scenes[i]["ego2global_rotation"])
                origin_yaw = origin_q.yaw_pitch_roll[0]

                future_local = []
                for j in range(i + 1, i + 9):
                    t = scenes[j]["ego2global_translation"]
                    q = Quaternion(*scenes[j]["ego2global_rotation"])
                    dx, dy = t[0] - origin_t[0], t[1] - origin_t[1]
                    cos_h, sin_h = np.cos(-origin_yaw), np.sin(-origin_yaw)
                    lx = cos_h * dx - sin_h * dy
                    ly = sin_h * dx + cos_h * dy
                    future_local.append([lx, ly, q.yaw_pitch_roll[0] - origin_yaw])
                future_local = np.array(future_local)

                cat = categorize_trajectory(future_local)
                if cat in CATEGORY_INFO and cat not in found:
                    found[cat] = (log_name, i, scenes[i]["token"])
                    print(f"  Found {cat:25s} → log={log_name[:30]} frame={i}")
                    break
            except Exception:
                continue

    return found


# ── Step 2: Inference + render helpers ───────────────────────────────────────
def extract_alpamayo_inputs(agent_input):
    """Same as the agent - convert NAVSIM AgentInput → Alpamayo input dict."""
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


def render_frame(image_frames, camera_indices, ego_history_np,
                 pred_xyz, extra, gt_poses, category, log_name,
                 step_idx, n_steps, nav_text):
    """Render one video frame."""
    cot_arr = np.array(extra["cot"][0]).flatten()
    cot_text = str(cot_arr[0]) if len(cot_arr) > 0 else "(no CoC)"

    mean_traj = pred_xyz[0, 0].mean(dim=0)
    dists = (pred_xyz[0, 0] - mean_traj).norm(dim=-1).mean(dim=-1)
    best_idx = dists.argmin().item()

    pred_np = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    n_cams = image_frames.shape[0]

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

    if gt_poses is not None and len(gt_poses) > 0:
        ax_bev.plot(gt_poses[:, 1], gt_poses[:, 0], color="white",
                    linewidth=5, zorder=5, label="GT future")

    colors = plt.cm.plasma(np.linspace(0.15, 0.9, pred_np.shape[0]))
    for k, (traj, color) in enumerate(zip(pred_np, colors)):
        ax_bev.plot(traj[1], traj[0], "-", linewidth=2, color=color,
                    alpha=0.85, zorder=8, label="pred" if k == 0 else None)

    best_xy = pred_np[best_idx]
    ax_bev.plot(best_xy[1], best_xy[0], "-", linewidth=3.5,
                color="cyan", alpha=0.95, zorder=9, label="best")

    ax_bev.plot(0, 0, "w*", markersize=14, zorder=10, label="ego (t0)")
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

    cot_display = cot_text[:600] + ("..." if len(cot_text) > 600 else "")
    header = (
        f"Category   : {CATEGORY_INFO.get(category, category)}\n"
        f"Log        : {log_name[:40]}...\n"
        f"Step       : {step_idx+1}/{n_steps}\n"
        f"Nav prompt : {nav_text or 'none'}\n"
        f"{'-' * 56}\n"
        f"Chain-of-Causation:\n"
    )
    ax_txt.text(0.02, 0.98, header, transform=ax_txt.transAxes,
                fontsize=12, color="#aaddff", verticalalignment="top",
                fontfamily="monospace")

    words = cot_display.split()
    wrapped, line = [], ""
    for w in words:
        if len(line) + len(w) + 1 > 70:
            wrapped.append(line); line = w
        else:
            line = (line + " " + w).strip()
    if line:
        wrapped.append(line)
    cot_wrapped = "\n".join(wrapped[:18])

    ax_txt.text(0.02, 0.55, cot_wrapped, transform=ax_txt.transAxes,
                fontsize=11, color="white", verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(facecolor="#111827", edgecolor="#334",
                          boxstyle="round,pad=0.4"))

    fig.text(0.5, 0.995,
             f"Alpamayo 1.5  |  NAVSIM  |  {category.upper().replace('_', ' ')}",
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
    return frame_rgb, cot_text


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    found = find_one_per_category()
    print(f"\nFound {len(found)} categories\n")

    if not found:
        print("No scenarios found!")
        return

    print("Loading Alpamayo 1.5...")
    model = Alpamayo1_5.from_pretrained(
        "nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16
    ).to(DEVICE)
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    print("Model loaded.\n")

    for cat_idx, (category, (log_name, center_frame, _)) in enumerate(found.items()):
        print(f"\n{'='*70}")
        print(f"[{cat_idx+1}/{len(found)}]  {category.upper()}")
        print(f"  Log: {log_name}, center frame: {center_frame}")
        print(f"{'='*70}")

        scene_filter = SceneFilter(
            num_history_frames=4,
            num_future_frames=10,
            frame_interval=1,
            has_route=True,
            log_names=[log_name],
        )

        try:
            scene_loader = SceneLoader(
                synthetic_sensor_path=None,
                original_sensor_path=DATASET / "sensor_blobs" / "test",
                data_path=DATASET / "navsim_logs" / "test",
                synthetic_scenes_path=None,
                scene_filter=scene_filter,
                sensor_config=SensorConfig.build_all_sensors(include=[0, 1, 2, 3]),
            )
        except Exception as e:
            print(f"  Failed: {e}")
            continue

        all_tokens = scene_loader.tokens_stage_one
        if not all_tokens:
            print("  No tokens")
            continue

        # Pick FRAMES_PER_VIDEO consecutive tokens centered around the interesting frame
        # Find tokens that exist near the center
        n = len(all_tokens)
        start = max(0, n // 2 - FRAMES_PER_VIDEO // 2)
        end = min(n, start + FRAMES_PER_VIDEO)
        tokens_to_render = all_tokens[start:end]
        n_steps = len(tokens_to_render)
        print(f"  Will render {n_steps} frames")

        out_path = os.path.join(
            OUTPUT_DIR, f"{cat_idx+1:02d}_{category}_{log_name[:20]}.mp4"
        )
        video_frames = []

        for step_idx, token in enumerate(tokens_to_render):
            print(f"  [{step_idx+1:2d}/{n_steps}]  token={token[:12]}", end="  ", flush=True)

            try:
                agent_input = scene_loader.get_agent_input_from_token(token)
                scene = scene_loader.get_scene_from_token(token)
            except Exception as e:
                print(f"SKIP ({e})")
                continue

            try:
                image_frames, camera_indices, ego_xyz, ego_rot, nav_text = extract_alpamayo_inputs(agent_input)
            except Exception as e:
                print(f"SKIP extract ({e})")
                continue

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
                "tokenized_data":  tokenized,
                "ego_history_xyz": ego_xyz,
                "ego_history_rot": ego_rot,
            }, DEVICE)

            with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
                pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=model_inputs, top_p=0.98, temperature=0.6,
                    num_traj_samples=NUM_SAMPLES, max_generation_length=256,
                    return_extra=True,
                )

            gt_poses = None
            try:
                gt_traj = scene.get_future_trajectory(num_trajectory_frames=8)
                gt_poses = gt_traj.poses
            except Exception:
                pass

            ego_history_np = np.array([es.ego_pose for es in agent_input.ego_statuses])

            frame_rgb, cot_text = render_frame(
                image_frames, camera_indices, ego_history_np,
                pred_xyz, extra, gt_poses, category, log_name,
                step_idx, n_steps, nav_text,
            )
            video_frames.append(frame_rgb)
            print(f"CoC: {cot_text[:50]}...")

        if video_frames:
            print(f"\n  Writing {len(video_frames)} frames -> {out_path}")
            writer = imageio.get_writer(
                out_path, fps=VIDEO_FPS, codec="libx264",
                quality=8, macro_block_size=1,
            )
            for vf in video_frames:
                writer.append_data(vf)
            writer.close()
            print(f"  Saved: {out_path}")
        else:
            print("  No frames")

    print(f"\n\nAll done. Videos saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
