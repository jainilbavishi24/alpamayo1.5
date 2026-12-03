"""Sequential video inference for Alpamayo 1.5 on NAVSIM (OpenScene).

For each selected scene, slides t0 across all valid keyframes (2Hz),
runs Alpamayo inference at every step, renders camera grid + BEV + CoC,
and writes one MP4 per scene.

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    export OPENSCENE_DATA_ROOT=/fast_scratch/autodp/navsim_workspace/dataset
    export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/navsim_workspace/dataset/maps
    export NAVSIM_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/navsim_workspace
    export NAVSIM_EXP_ROOT=/fast_scratch/autodp/navsim_workspace/exp
    export HF_HOME=/scratch3/jainil.bavishi/hf_cache
    export CUDA_VISIBLE_DEVICES=0
    python -u video_navsim.py
"""

import io
import os
import sys
import pickle
from pathlib import Path

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.environ.get("NAVSIM_DEVKIT_ROOT", "/home/AutoDP/jainil.bavishi/navsim_workspace"))

from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.geometry.rotation import so3_to_yaw_torch

from navsim.agents.alpamayo.alpamayo_agent import (
    NAVSIM_CAM_TO_ALPAMAYO_IDX, DRIVING_CMD_TO_NAV, NAVSIM_SUBSAMPLE_INDICES,
)
from navsim.agents.alpamayo.ego_interpolator import interpolate_ego_history


# ── Configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR  = "/scratch3/jainil.bavishi/outputs_navsim_videos"
DEVICE      = "cuda"
NUM_SAMPLES = 6
VIDEO_FPS   = 1                # 1 fps so each frame is 1s - readable CoC
DATASET     = Path("/fast_scratch/autodp/navsim_workspace/dataset")

# Scenes to render - these are NAVSIM log_names (each log = 1 driving session)
# We pick 6 logs covering diverse behaviors
SCENES_TO_RENDER = [
    "2021.06.03.12.02.06_veh-35_01100_01227",   # urban
    "2021.05.25.14.16.10_veh-35_01100_01664",   # mixed
    "2021.06.28.18.03.27_veh-14_00620_01581",   # long
    "2021.09.16.13.53.10_veh-42_00180_00342",   # short
    "2021.05.25.14.24.08_veh-25_04059_04203",   # urban
    "2021.10.06.08.16.17_veh-52_00922_01296",   # mixed
]

MAX_FRAMES_PER_SCENE = 25  # Cap at 25 keyframes (~12s of video at 1fps)

# Display labels for the 6 cameras (in alpamayo index order 0..5)
CAM_DISPLAY_ORDER = [
    ("cam_l0", "Front Left"),
    ("cam_f0", "Front"),
    ("cam_r0", "Front Right"),
    ("cam_l2", "Rear Left"),
    ("cam_b0", "Rear"),
    ("cam_r2", "Rear Right"),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_alpamayo_inputs(agent_input):
    """Convert NAVSIM AgentInput → Alpamayo model input dict."""
    # Cameras: 4 temporal frames per cam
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

    # Ego history: 2Hz → 10Hz interp
    ego_xyz, ego_rot = interpolate_ego_history(agent_input.ego_statuses)

    # Nav text
    raw_cmd = agent_input.ego_statuses[-1].driving_command
    if np.ndim(raw_cmd) == 0:
        cmd = int(raw_cmd)
    elif len(raw_cmd) > 1:
        cmd = int(np.argmax(raw_cmd))
    else:
        cmd = int(raw_cmd[0])
    nav_text = DRIVING_CMD_TO_NAV.get(cmd, None)

    return image_frames, camera_indices, ego_xyz, ego_rot, nav_text


def render_frame(agent_input, image_frames, camera_indices, ego_history_np,
                 pred_xyz, pred_rot, extra, gt_poses,
                 log_name, frame_idx, step_idx, n_steps, nav_text):
    """Render a single video frame."""
    # Pull the BEST CoC text
    cot_arr = np.array(extra["cot"][0]).flatten()
    cot_text = str(cot_arr[0]) if len(cot_arr) > 0 else "(no CoC)"

    # Best of K trajectories (closest to mean)
    mean_traj = pred_xyz[0, 0].mean(dim=0)
    dists = (pred_xyz[0, 0] - mean_traj).norm(dim=-1).mean(dim=-1)
    best_idx = dists.argmin().item()

    # All predictions in BEV (np)
    pred_np = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)  # (K, 2, 64)
    n_cams = image_frames.shape[0]

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 11))
    fig.patch.set_facecolor("#1a1a2e")

    # Top: 6 cameras in two rows of 3
    cam_indices_sorted = camera_indices.tolist()  # already sorted by idx
    # Order: indices 0,1,2 → top row; indices 3,4,5 → bottom row
    front_idxs = [i for i, ci in enumerate(cam_indices_sorted) if ci < 3]
    rear_idxs = [i for i, ci in enumerate(cam_indices_sorted) if ci >= 3]

    cam_height = 0.22
    for j, i in enumerate(front_idxs):
        x = 0.005 + j * (1.0 / 3 - 0.005)
        ax = fig.add_axes([x, 0.74, 1.0 / 3 - 0.01, cam_height])
        # Use the most recent (last) frame from this camera
        img = image_frames[i, -1].permute(1, 2, 0).numpy().astype("uint8")
        ax.imshow(img)
        cam_idx = cam_indices_sorted[i]
        cam_name = next((nm for nm, idx in NAVSIM_CAM_TO_ALPAMAYO_IDX.items() if idx == cam_idx), "")
        display = next((d for c, d in CAM_DISPLAY_ORDER if c == cam_name), cam_name)
        ax.set_title(display, color="white", fontsize=10, fontweight="bold", pad=3)
        ax.axis("off")

    for j, i in enumerate(rear_idxs):
        x = 0.005 + j * (1.0 / 3 - 0.005)
        ax = fig.add_axes([x, 0.50, 1.0 / 3 - 0.01, cam_height])
        img = image_frames[i, -1].permute(1, 2, 0).numpy().astype("uint8")
        ax.imshow(img)
        cam_idx = cam_indices_sorted[i]
        cam_name = next((nm for nm, idx in NAVSIM_CAM_TO_ALPAMAYO_IDX.items() if idx == cam_idx), "")
        display = next((d for c, d in CAM_DISPLAY_ORDER if c == cam_name), cam_name)
        ax.set_title(display, color="white", fontsize=10, fontweight="bold", pad=3)
        ax.axis("off")

    # ── Bottom-left: BEV ──────────────────────────────────────────────────────
    ax_bev = fig.add_axes([0.02, 0.04, 0.40, 0.42])
    ax_bev.set_facecolor("#0d1117")

    # History
    ax_bev.plot(ego_history_np[:, 1], ego_history_np[:, 0], "o--",
                color="#aaaaaa", linewidth=1.2, markersize=3, alpha=0.7, label="history")

    # GT future
    if gt_poses is not None and len(gt_poses) > 0:
        ax_bev.plot(gt_poses[:, 1], gt_poses[:, 0], color="white",
                    linewidth=5, zorder=5, label="GT future")

    # All 6 predicted trajectories
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, pred_np.shape[0]))
    for k, (traj, color) in enumerate(zip(pred_np, colors)):
        ax_bev.plot(traj[1], traj[0], "-", linewidth=2, color=color,
                    alpha=0.85, zorder=8, label="pred" if k == 0 else None)

    # Highlight best trajectory
    best_xy = pred_np[best_idx]
    ax_bev.plot(best_xy[1], best_xy[0], "-", linewidth=3.5,
                color="cyan", alpha=0.95, zorder=9, label="best pred")

    # Ego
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

    # ── Bottom-right: CoC + meta ──────────────────────────────────────────────
    ax_txt = fig.add_axes([0.44, 0.04, 0.55, 0.42])
    ax_txt.set_facecolor("#0d1117")
    ax_txt.axis("off")

    cot_display = cot_text[:600] + ("..." if len(cot_text) > 600 else "")
    header = (
        f"Dataset    : NAVSIM (navtest)\n"
        f"Log        : {log_name[:40]}...\n"
        f"Frame      : {frame_idx}   (step {step_idx+1}/{n_steps})\n"
        f"Nav prompt : {nav_text or 'none'}\n"
        f"{'-' * 56}\n"
        f"Chain-of-Causation:\n"
    )
    ax_txt.text(0.02, 0.98, header, transform=ax_txt.transAxes,
                fontsize=12, color="#aaddff", verticalalignment="top",
                fontfamily="monospace")

    # Wrap CoC text
    words = cot_display.split()
    wrapped_lines = []
    line = ""
    for w in words:
        if len(line) + len(w) + 1 > 70:
            wrapped_lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        wrapped_lines.append(line)
    cot_wrapped = "\n".join(wrapped_lines[:18])

    ax_txt.text(0.02, 0.55, cot_wrapped, transform=ax_txt.transAxes,
                fontsize=11, color="white", verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(facecolor="#111827", edgecolor="#334",
                          boxstyle="round,pad=0.4"))

    # Title
    fig.text(0.5, 0.995,
             f"Alpamayo 1.5  |  NAVSIM  |  {log_name[:30]}  |  step {step_idx+1}/{n_steps}",
             ha="center", va="top", color="white", fontsize=14, fontweight="bold")

    # Convert to RGB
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


# ── Load model ────────────────────────────────────────────────────────────────
print("Loading Alpamayo 1.5...")
model = Alpamayo1_5.from_pretrained(
    "nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16
).to(DEVICE)
model.eval()
processor = helper.get_processor(model.tokenizer)
print("Model loaded.\n")


# ── Main loop over scenes ────────────────────────────────────────────────────
for scene_num, log_name in enumerate(SCENES_TO_RENDER):
    print(f"\n{'='*70}")
    print(f"[{scene_num+1}/{len(SCENES_TO_RENDER)}]  Log: {log_name}")
    print(f"{'='*70}")

    # Build scene filter for this single log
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
        print(f"  Failed to load scene: {e}")
        continue

    tokens = scene_loader.tokens_stage_one[:MAX_FRAMES_PER_SCENE]
    n_steps = len(tokens)
    print(f"  Tokens to render: {n_steps}")

    if n_steps == 0:
        print("  No valid tokens - skipping")
        continue

    out_path = os.path.join(
        OUTPUT_DIR, f"{scene_num+1:02d}_{log_name[:30]}.mp4"
    )
    video_frames = []

    for step_idx, token in enumerate(tokens):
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

        # Build messages and run inference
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

        # Get GT trajectory
        gt_poses = None
        try:
            gt_traj = scene.get_future_trajectory(num_trajectory_frames=8)
            gt_poses = gt_traj.poses  # (8, 3)
        except Exception:
            pass

        # Ego history as numpy
        ego_history_np = np.array([es.ego_pose for es in agent_input.ego_statuses])

        # Render
        frame_rgb, cot_text = render_frame(
            agent_input, image_frames, camera_indices, ego_history_np,
            pred_xyz, pred_rot, extra, gt_poses,
            log_name, step_idx, step_idx, n_steps, nav_text,
        )
        video_frames.append(frame_rgb)
        print(f"CoC: {cot_text[:55]}...")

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
        print("  No frames - skipping.")

print(f"\n\nAll done. Videos saved to: {OUTPUT_DIR}")
