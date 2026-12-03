"""
Smart debug visualization - finds and visualizes interesting scenarios:
  - Sharp left/right turns
  - Lane changes
  - Stops / decelerations
  - High-speed straights
  - Failures (low PDMS)
  - Successes (high PDMS)

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    export OPENSCENE_DATA_ROOT=/fast_scratch/autodp/navsim_workspace/dataset
    export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/navsim_workspace/dataset/maps
    export NAVSIM_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/navsim_workspace
    export NAVSIM_EXP_ROOT=/fast_scratch/autodp/navsim_workspace/exp
    export HF_HOME=/scratch3/jainil.bavishi/hf_cache
    export CUDA_VISIBLE_DEVICES=0
    cd /home/AutoDP/jainil.bavishi/alpamayo1.5
    python debug_interesting.py
"""

import os
import sys
import lzma
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import glob

sys.path.insert(0, os.environ.get("NAVSIM_DEVKIT_ROOT", "/home/AutoDP/jainil.bavishi/navsim_workspace"))

from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, SceneFilter
from navsim.common.dataloader import SceneLoader, MetricCacheLoader

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.geometry.rotation import so3_to_yaw_torch

from navsim.agents.alpamayo.alpamayo_agent import (
    NAVSIM_CAM_TO_ALPAMAYO_IDX, DRIVING_CMD_TO_NAV, NAVSIM_SUBSAMPLE_INDICES
)
from navsim.agents.alpamayo.ego_interpolator import interpolate_ego_history


METRIC_CACHE_PATH = Path("/fast_scratch/autodp/navsim_workspace/exp/metric_cache_v2")
OUTPUT_DIR = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/debug_outputs_smart")
OUTPUT_DIR.mkdir(exist_ok=True)


def categorize_scenario(gt_poses):
    """Categorize a scenario based on GT trajectory shape."""
    # Total displacement
    total_dist = np.linalg.norm(gt_poses[-1, :2] - gt_poses[0, :2])
    # Heading change (degrees)
    heading_change = np.degrees(gt_poses[-1, 2] - gt_poses[0, 2])
    # Wrap to [-180, 180]
    heading_change = ((heading_change + 180) % 360) - 180
    # Lateral displacement (Y)
    lateral = abs(gt_poses[-1, 1])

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
    else:
        return "normal_straight"


def plot_scenario(token, pred_poses, gt_poses, ego_history, category, pdms, dac, nc, ddc, save_path):
    """Plot predicted vs GT trajectory."""
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), facecolor="#0d1117")

    # ── Plot 1: BEV ──
    ax = axes[0]
    ax.set_facecolor("#0d1117")

    # Ego history
    ax.plot(ego_history[:, 1], ego_history[:, 0], "o--", color="gray",
            linewidth=1.5, markersize=4, label="History", zorder=3)

    # GT future (white)
    ax.plot(gt_poses[:, 1], gt_poses[:, 0], "w-", linewidth=4, label="GT future", zorder=4)
    ax.plot(gt_poses[-1, 1], gt_poses[-1, 0], "ws", markersize=10, zorder=5)

    # Predicted (red)
    ax.plot(pred_poses[:, 1], pred_poses[:, 0], "r-", linewidth=4, label="Alpamayo pred", zorder=6)
    ax.plot(pred_poses[-1, 1], pred_poses[-1, 0], "r^", markersize=12, zorder=7)

    # Heading arrows
    for i in range(0, len(pred_poses), 2):
        dx = np.cos(pred_poses[i, 2]) * 1.5
        dy = np.sin(pred_poses[i, 2]) * 1.5
        ax.arrow(pred_poses[i, 1], pred_poses[i, 0], dy, dx,
                 head_width=0.5, color="red", alpha=0.7, zorder=8)
    for i in range(0, len(gt_poses), 2):
        dx = np.cos(gt_poses[i, 2]) * 1.5
        dy = np.sin(gt_poses[i, 2]) * 1.5
        ax.arrow(gt_poses[i, 1], gt_poses[i, 0], dy, dx,
                 head_width=0.5, color="white", alpha=0.7, zorder=8)

    # Ego
    ax.plot(0, 0, "c*", markersize=18, zorder=10, label="Ego (t0)")

    ax.set_xlim(40, -40)
    ax.set_ylim(-10, 60)
    ax.set_xlabel("Y lateral (m)", color="white", fontsize=11)
    ax.set_ylabel("X forward (m)", color="white", fontsize=11)
    ax.set_title(f"{category.upper().replace('_', ' ')}\nPDMS={pdms:.0f}  DAC={dac:.0f}  NC={nc:.0f}  DDC={ddc:.0f}",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.grid(True, color="#1f2937", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=9, facecolor="#1f2937", edgecolor="gray", labelcolor="white")
    ax.set_aspect("equal")

    # ── Plot 2: Zoomed ──
    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")
    ax2.plot(ego_history[:, 1], ego_history[:, 0], "o--", color="gray", linewidth=1.5, markersize=4)
    ax2.plot(gt_poses[:, 1], gt_poses[:, 0], "w-", linewidth=4)
    ax2.plot(pred_poses[:, 1], pred_poses[:, 0], "r-", linewidth=4)
    ax2.plot(0, 0, "c*", markersize=18, zorder=10)

    all_x = np.concatenate([pred_poses[:, 0], gt_poses[:, 0], [0]])
    all_y = np.concatenate([pred_poses[:, 1], gt_poses[:, 1], [0]])
    margin = 5
    ax2.set_xlim(all_y.max() + margin, all_y.min() - margin)
    ax2.set_ylim(all_x.min() - margin, all_x.max() + margin)
    ax2.set_xlabel("Y lateral (m)", color="white", fontsize=11)
    ax2.set_ylabel("X forward (m)", color="white", fontsize=11)
    ax2.set_title("Zoomed View", color="white", fontsize=12, fontweight="bold")
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333")
    ax2.grid(True, color="#1f2937", linewidth=0.5)
    ax2.set_aspect("equal")

    # ── Plot 3: Errors ──
    ax3 = axes[2]
    ax3.set_facecolor("#0d1117")
    n = min(len(pred_poses), len(gt_poses))
    times = np.arange(1, n + 1) * 0.5
    errors = np.sqrt((pred_poses[:n, 0] - gt_poses[:n, 0])**2 +
                     (pred_poses[:n, 1] - gt_poses[:n, 1])**2)
    heading_errors = np.abs(pred_poses[:n, 2] - gt_poses[:n, 2])
    heading_errors = np.minimum(heading_errors, 2*np.pi - heading_errors)

    ax3.plot(times, errors, "r-o", linewidth=2.5, markersize=7, label="Position error (m)")
    ax3_twin = ax3.twinx()
    ax3_twin.plot(times, np.degrees(heading_errors), "c-s", linewidth=2.5, markersize=6,
                  label="Heading error (deg)", alpha=0.8)
    ax3.set_xlabel("Time (s)", color="white", fontsize=11)
    ax3.set_ylabel("Position error (m)", color="red", fontsize=11)
    ax3_twin.set_ylabel("Heading error (deg)", color="cyan", fontsize=11)
    ax3.set_title(f"Errors | ADE={errors.mean():.2f}m | FDE={errors[-1]:.2f}m",
                  color="white", fontsize=12, fontweight="bold")
    ax3.tick_params(colors="white")
    ax3_twin.tick_params(colors="white")
    for spine in ax3.spines.values():
        spine.set_edgecolor("#333")
    ax3.grid(True, color="#1f2937", linewidth=0.5)

    fig.suptitle(f"Token: {token}", color="gray", fontsize=10, y=0.02)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(save_path, dpi=120, facecolor="#0d1117", bbox_inches="tight")
    plt.close()


def main():
    import pandas as pd

    # ── Step 1: Find interesting tokens by analyzing GT trajectories ──
    print("Loading test scenes to find interesting scenarios...")

    data_path = Path("/fast_scratch/autodp/navsim_workspace/dataset/navsim_logs/test")
    pkl_files = sorted(data_path.glob("*.pkl"))[:30]  # sample first 30 logs

    interesting_tokens = {
        "sharp_turn_left": [],
        "sharp_turn_right": [],
        "gentle_turn_left": [],
        "gentle_turn_right": [],
        "lane_change": [],
        "stopped_or_slow": [],
        "high_speed_straight": [],
    }

    for pkl in pkl_files:
        scenes_data = pickle.load(open(pkl, "rb"))
        for i in range(len(scenes_data) - 14):  # need future frames
            try:
                # Quick categorization using global ego2global poses
                history_idx = i + 3  # current frame (4 history)
                future_idxs = list(range(history_idx + 1, history_idx + 9))  # 8 future

                if max(future_idxs) >= len(scenes_data):
                    continue

                # Get global poses
                global_poses = []
                for idx in [history_idx] + future_idxs:
                    trans = scenes_data[idx]["ego2global_translation"]
                    from pyquaternion import Quaternion
                    quat = Quaternion(*scenes_data[idx]["ego2global_rotation"])
                    global_poses.append([trans[0], trans[1], quat.yaw_pitch_roll[0]])
                global_poses = np.array(global_poses)

                # Convert to local frame relative to current
                origin = global_poses[0]
                cos_h, sin_h = np.cos(-origin[2]), np.sin(-origin[2])
                rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
                local_poses = []
                for p in global_poses[1:]:
                    delta = p[:2] - origin[:2]
                    local_xy = rot @ delta
                    local_poses.append([local_xy[0], local_xy[1], p[2] - origin[2]])
                local_poses = np.array(local_poses)

                category = categorize_scenario(local_poses)
                token = scenes_data[history_idx]["token"]

                if category in interesting_tokens and len(interesting_tokens[category]) < 2:
                    interesting_tokens[category].append(token)
            except Exception:
                continue

        # Stop early if we have enough samples
        if all(len(v) >= 2 for v in interesting_tokens.values()):
            break

    print("\nFound interesting scenarios:")
    for cat, tokens in interesting_tokens.items():
        print(f"  {cat}: {len(tokens)}")

    all_tokens = [t for tokens in interesting_tokens.values() for t in tokens]
    if not all_tokens:
        print("No interesting scenarios found!")
        return

    # ── Step 2: Load model ──
    print("\nLoading Alpamayo 1.5...")
    model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    print("Model loaded.\n")

    # ── Step 3: Load scenes ──
    scene_filter = SceneFilter(
        num_history_frames=4,
        num_future_frames=10,
        frame_interval=1,
        has_route=True,
        tokens=all_tokens,
    )

    scene_loader = SceneLoader(
        synthetic_sensor_path=None,
        original_sensor_path=Path("/fast_scratch/autodp/navsim_workspace/dataset/sensor_blobs/test"),
        data_path=data_path,
        synthetic_scenes_path=None,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_all_sensors(include=[0, 1, 2, 3]),
    )

    metric_cache_loader = MetricCacheLoader(METRIC_CACHE_PATH)

    # Try to load PDMS scores from incremental CSVs
    pdms_lookup = {}
    for csv_path in glob.glob("/fast_scratch/autodp/navsim_workspace/exp/alpamayo_1_5_gpu*/incremental_*.csv"):
        try:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                pdms_lookup[row["token"]] = (
                    row.get("pdm_score", float("nan")),
                    row.get("drivable_area_compliance", float("nan")),
                    row.get("no_at_fault_collisions", float("nan")),
                    row.get("driving_direction_compliance", float("nan")),
                )
        except:
            pass

    # ── Step 4: Process each scenario ──
    for category, tokens in interesting_tokens.items():
        for token in tokens:
            print(f"\n--- {category}: {token} ---")
            try:
                agent_input = scene_loader.get_agent_input_from_token(token)
                scene = scene_loader.get_scene_from_token(token)
            except Exception as e:
                print(f"  Failed to load: {e}")
                continue

            # GT trajectory
            gt_traj = scene.get_future_trajectory(num_trajectory_frames=8)
            gt_poses = gt_traj.poses

            # Ego history
            ego_history = np.array([es.ego_pose for es in agent_input.ego_statuses])

            # Run Alpamayo
            cameras_obj = agent_input.cameras[-1]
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
                print("  No cameras")
                continue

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
            print(f"  Nav: {nav_text}")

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
                    data=model_inputs, top_p=0.98, temperature=0.6,
                    num_traj_samples=6, max_generation_length=256, return_extra=True,
                )

            mean_traj = pred_xyz[0, 0].mean(dim=0)
            dists = (pred_xyz[0, 0] - mean_traj).norm(dim=-1).mean(dim=-1)
            best_idx = dists.argmin().item()
            best_xyz = pred_xyz[0, 0, best_idx]
            best_rot = pred_rot[0, 0, best_idx]

            traj_xy = best_xyz[NAVSIM_SUBSAMPLE_INDICES, :2].cpu().numpy()
            headings = so3_to_yaw_torch(best_rot[NAVSIM_SUBSAMPLE_INDICES]).cpu().numpy()
            pred_poses = np.column_stack([traj_xy, headings])

            cot = np.array(extra["cot"][0]).flatten()
            print(f"  CoC: {str(cot[best_idx])[:120]}")

            # PDMS lookup
            pdms, dac, nc, ddc = pdms_lookup.get(token, (float("nan"),)*4)
            print(f"  PDMS={pdms*100 if not np.isnan(pdms) else 'N/A'}")

            save_path = OUTPUT_DIR / f"{category}_{token[:12]}.png"
            plot_scenario(
                token, pred_poses, gt_poses, ego_history, category,
                pdms*100 if not np.isnan(pdms) else 0,
                dac*100 if not np.isnan(dac) else 0,
                nc*100 if not np.isnan(nc) else 0,
                ddc*100 if not np.isnan(ddc) else 0,
                save_path
            )
            print(f"  Saved: {save_path.name}")

    print(f"\n\nDone! Plots in: {OUTPUT_DIR}/")
    print("Files are named: <category>_<token>.png")


if __name__ == "__main__":
    main()
