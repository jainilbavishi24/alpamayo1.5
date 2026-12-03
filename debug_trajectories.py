"""
Debug Alpamayo NAVSIM trajectories - visualize predicted vs GT on road map.

Picks scenarios with low PDMS scores and plots:
  - Road boundaries (drivable area from metric cache)
  - Ground truth future trajectory
  - Alpamayo predicted trajectory
  - Ego history

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    export OPENSCENE_DATA_ROOT=/fast_scratch/autodp/navsim_workspace/dataset
    export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/navsim_workspace/dataset/maps
    export NAVSIM_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/navsim_workspace
    export NAVSIM_EXP_ROOT=/fast_scratch/autodp/navsim_workspace/exp
    export HF_HOME=/scratch3/jainil.bavishi/hf_cache
    export CUDA_VISIBLE_DEVICES=0
    cd /home/AutoDP/jainil.bavishi/alpamayo1.5
    python debug_trajectories.py
"""

import os
import sys
import lzma
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

sys.path.insert(0, os.environ.get("NAVSIM_DEVKIT_ROOT", "/home/AutoDP/jainil.bavishi/navsim_workspace"))

from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.metric_caching.metric_cache import MetricCache

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.geometry.rotation import so3_to_yaw_torch

from navsim.agents.alpamayo.alpamayo_agent import AlpamayoNavsimAgent, NAVSIM_SUBSAMPLE_INDICES
from navsim.agents.alpamayo.ego_interpolator import interpolate_ego_history


# ── Config ──
NUM_SCENARIOS = 6         # How many to visualize
METRIC_CACHE_PATH = Path("/fast_scratch/autodp/navsim_workspace/exp/metric_cache_v2")
OUTPUT_DIR = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/debug_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_metric_cache(token: str) -> MetricCache:
    """Load a metric cache file by searching for the token."""
    for log_dir in METRIC_CACHE_PATH.iterdir():
        for scene_type_dir in log_dir.iterdir():
            cache_file = scene_type_dir / token / "metric_cache.pkl"
            if cache_file.exists():
                with lzma.open(cache_file, "rb") as f:
                    return pickle.load(f)
    return None


def plot_scenario(
    token: str,
    agent_input: AgentInput,
    pred_poses: np.ndarray,      # (8, 3) [x, y, heading]
    gt_trajectory: np.ndarray,   # (N, 3) [x, y, heading]
    ego_history: np.ndarray,     # (4, 3) [x, y, heading]
    metric_cache,
    pdm_score: float,
    dac_score: float,
    nc_score: float,
    save_path: Path,
):
    """Plot predicted trajectory vs GT on BEV with road info."""
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), facecolor="#0d1117")

    # ── Plot 1: BEV Trajectory comparison ──
    ax = axes[0]
    ax.set_facecolor("#0d1117")

    # Drivable area from metric cache
    if metric_cache is not None and hasattr(metric_cache, "drivable_area_map"):
        drivable = metric_cache.drivable_area_map
        if drivable is not None:
            # drivable_area_map is typically a binary mask
            try:
                if hasattr(drivable, "exterior"):
                    # It's a shapely polygon
                    x_da, y_da = drivable.exterior.xy
                    ax.fill(y_da, x_da, alpha=0.15, color="green", label="Drivable area")
                    ax.plot(y_da, x_da, color="green", alpha=0.4, linewidth=0.5)
                elif isinstance(drivable, np.ndarray):
                    ax.imshow(drivable, extent=[-50, 50, -20, 80], alpha=0.3, cmap="Greens", aspect="auto")
            except Exception as e:
                pass  # Skip if format is unexpected

    # Ego history
    ax.plot(ego_history[:, 1], ego_history[:, 0], "o--", color="gray",
            linewidth=1.5, markersize=4, label="History", zorder=3)

    # GT future
    ax.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], "w-", linewidth=3,
            label="GT future", zorder=4)
    ax.plot(gt_trajectory[-1, 1], gt_trajectory[-1, 0], "ws", markersize=8, zorder=5)

    # Predicted trajectory
    ax.plot(pred_poses[:, 1], pred_poses[:, 0], "r-", linewidth=3,
            label="Alpamayo pred", zorder=6)
    ax.plot(pred_poses[-1, 1], pred_poses[-1, 0], "r^", markersize=10, zorder=7)

    # Ego position
    ax.plot(0, 0, "c*", markersize=15, zorder=10, label="Ego (t0)")

    # Heading arrows
    for i in range(0, len(pred_poses), 2):
        dx = np.cos(pred_poses[i, 2]) * 2
        dy = np.sin(pred_poses[i, 2]) * 2
        ax.arrow(pred_poses[i, 1], pred_poses[i, 0], dy, dx,
                 head_width=0.5, color="red", alpha=0.6, zorder=8)
    for i in range(0, len(gt_trajectory), 2):
        dx = np.cos(gt_trajectory[i, 2]) * 2
        dy = np.sin(gt_trajectory[i, 2]) * 2
        ax.arrow(gt_trajectory[i, 1], gt_trajectory[i, 0], dy, dx,
                 head_width=0.5, color="white", alpha=0.6, zorder=8)

    ax.set_xlim(40, -40)
    ax.set_ylim(-10, 60)
    ax.set_xlabel("Y lateral (m)", color="white", fontsize=10)
    ax.set_ylabel("X forward (m)", color="white", fontsize=10)
    ax.set_title(f"BEV: PDMS={pdm_score:.1f}  DAC={dac_score:.1f}  NC={nc_score:.1f}",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.grid(True, color="#1f2937", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=8, facecolor="#1f2937", edgecolor="gray", labelcolor="white")
    ax.set_aspect("equal")

    # ── Plot 2: Zoomed view ──
    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")

    ax2.plot(ego_history[:, 1], ego_history[:, 0], "o--", color="gray",
             linewidth=1.5, markersize=4)
    ax2.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], "w-", linewidth=3)
    ax2.plot(pred_poses[:, 1], pred_poses[:, 0], "r-", linewidth=3)
    ax2.plot(0, 0, "c*", markersize=15, zorder=10)

    # Auto-zoom to trajectory extent
    all_x = np.concatenate([pred_poses[:, 0], gt_trajectory[:, 0], [0]])
    all_y = np.concatenate([pred_poses[:, 1], gt_trajectory[:, 1], [0]])
    margin = 10
    ax2.set_xlim(all_y.max() + margin, all_y.min() - margin)
    ax2.set_ylim(all_x.min() - margin, all_x.max() + margin)
    ax2.set_xlabel("Y lateral (m)", color="white", fontsize=10)
    ax2.set_ylabel("X forward (m)", color="white", fontsize=10)
    ax2.set_title("Zoomed View", color="white", fontsize=12, fontweight="bold")
    ax2.tick_params(colors="white")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333")
    ax2.grid(True, color="#1f2937", linewidth=0.5)
    ax2.set_aspect("equal")

    # ── Plot 3: Displacement error over time ──
    ax3 = axes[2]
    ax3.set_facecolor("#0d1117")

    # Compute per-waypoint displacement error
    n_compare = min(len(pred_poses), len(gt_trajectory))
    times = np.arange(1, n_compare + 1) * 0.5
    errors = np.sqrt((pred_poses[:n_compare, 0] - gt_trajectory[:n_compare, 0])**2 +
                      (pred_poses[:n_compare, 1] - gt_trajectory[:n_compare, 1])**2)
    heading_errors = np.abs(pred_poses[:n_compare, 2] - gt_trajectory[:n_compare, 2])
    heading_errors = np.minimum(heading_errors, 2*np.pi - heading_errors)  # wrap

    ax3.plot(times, errors, "r-o", linewidth=2, markersize=6, label="Position error (m)")
    ax3_twin = ax3.twinx()
    ax3_twin.plot(times, np.degrees(heading_errors), "c-s", linewidth=2, markersize=5,
                  label="Heading error (deg)", alpha=0.7)

    ax3.set_xlabel("Time (s)", color="white", fontsize=10)
    ax3.set_ylabel("Position error (m)", color="red", fontsize=10)
    ax3_twin.set_ylabel("Heading error (deg)", color="cyan", fontsize=10)
    ax3.set_title(f"Error over time | ADE={errors.mean():.2f}m | FDE={errors[-1]:.2f}m",
                  color="white", fontsize=12, fontweight="bold")
    ax3.tick_params(colors="white")
    ax3_twin.tick_params(colors="white")
    for spine in ax3.spines.values():
        spine.set_edgecolor("#333")
    ax3.grid(True, color="#1f2937", linewidth=0.5)
    ax3.legend(loc="upper left", fontsize=8, facecolor="#1f2937", edgecolor="gray", labelcolor="white")
    ax3_twin.legend(loc="upper right", fontsize=8, facecolor="#1f2937", edgecolor="gray", labelcolor="white")

    # ── Info text ──
    fig.suptitle(f"Token: {token}", color="white", fontsize=11, y=0.02)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=120, facecolor="#0d1117", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    import pandas as pd
    from hydra.utils import instantiate
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    # ── Load incremental results to find bad scenarios ──
    csv_files = sorted(Path("/fast_scratch/autodp/navsim_workspace/exp").rglob("incremental_*.csv"))
    if not csv_files:
        print("No incremental results found!")
        return

    all_dfs = [pd.read_csv(f) for f in csv_files]
    results_df = pd.concat(all_dfs, ignore_index=True).drop_duplicates(subset="token", keep="last")
    valid = results_df[results_df["valid"] == True].copy()

    # Pick scenarios: 3 worst (PDMS~0) + 3 best (PDMS~100)
    worst = valid.nsmallest(3, "pdm_score")
    best = valid.nlargest(3, "pdm_score")
    selected = pd.concat([worst, best])

    print(f"Selected {len(selected)} scenarios to debug:")
    print(f"  Worst 3: PDMS = {worst['pdm_score'].values * 100}")
    print(f"  Best 3:  PDMS = {best['pdm_score'].values * 100}")

    # ── Load model ──
    print("\nLoading Alpamayo 1.5...")
    model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    print("Model loaded.")

    # ── Load scene loader ──
    from navsim.common.dataloader import SceneLoader, MetricCacheLoader
    scene_filter = SceneFilter(
        num_history_frames=4,
        num_future_frames=10,
        frame_interval=1,
        has_route=True,
        tokens=selected["token"].tolist(),
    )

    data_path = Path(os.environ["OPENSCENE_DATA_ROOT"])
    scene_loader = SceneLoader(
        synthetic_sensor_path=None,
        original_sensor_path=data_path / "sensor_blobs" / "test",
        data_path=data_path / "navsim_logs" / "test",
        synthetic_scenes_path=None,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_all_sensors(include=[3]),
    )

    metric_cache_loader = MetricCacheLoader(METRIC_CACHE_PATH)

    # ── Process each scenario ──
    from navsim.agents.alpamayo.alpamayo_agent import (
        NAVSIM_CAM_TO_ALPAMAYO_IDX, DRIVING_CMD_TO_NAV, NAVSIM_SUBSAMPLE_INDICES
    )

    for _, row in selected.iterrows():
        token = row["token"]
        pdms = row["pdm_score"] * 100
        dac = row["drivable_area_compliance"] * 100
        nc = row["no_at_fault_collisions"] * 100

        print(f"\n--- Token: {token} | PDMS={pdms:.1f} DAC={dac:.1f} NC={nc:.1f} ---")

        try:
            agent_input = scene_loader.get_agent_input_from_token(token)
            scene = scene_loader.get_scene_from_token(token)
        except Exception as e:
            print(f"  Failed to load scenario: {e}")
            continue

        # Get GT trajectory
        gt_traj = scene.get_future_trajectory(num_trajectory_frames=8)
        gt_poses = gt_traj.poses  # (8, 3)

        # Get ego history
        ego_history = np.array([es.ego_pose for es in agent_input.ego_statuses])  # (4, 3)

        # ── Run Alpamayo inference ──
        # Extract cameras
        cameras_obj = agent_input.cameras[-1]
        frames_list, indices_list = [], []
        for cam_name, alp_idx in NAVSIM_CAM_TO_ALPAMAYO_IDX.items():
            cam = getattr(cameras_obj, cam_name, None)
            if cam is None or cam.image is None:
                continue
            img = torch.from_numpy(cam.image.copy()).permute(2, 0, 1).unsqueeze(0)
            frames_list.append(img)
            indices_list.append(alp_idx)

        if not frames_list:
            print("  No camera images available, skipping")
            continue

        image_frames = torch.stack(frames_list, dim=0)
        camera_indices = torch.tensor(indices_list, dtype=torch.int64)
        sort_order = torch.argsort(camera_indices)
        image_frames = image_frames[sort_order]
        camera_indices = camera_indices[sort_order]

        # Ego interpolation
        ego_xyz, ego_rot = interpolate_ego_history(agent_input.ego_statuses)

        # Nav text
        raw_cmd = agent_input.ego_statuses[-1].driving_command
        cmd = int(raw_cmd) if np.ndim(raw_cmd) == 0 else int(raw_cmd[0])
        nav_text = DRIVING_CMD_TO_NAV.get(cmd, None)

        # Tokenize
        messages = helper.create_message(
            frames=image_frames.flatten(0, 1),
            camera_indices=camera_indices,
            num_frames_per_camera=1,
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

        # Select best trajectory (closest to mean)
        mean_traj = pred_xyz[0, 0].mean(dim=0)
        dists = (pred_xyz[0, 0] - mean_traj).norm(dim=-1).mean(dim=-1)
        best_idx = dists.argmin().item()
        best_xyz = pred_xyz[0, 0, best_idx]
        best_rot = pred_rot[0, 0, best_idx]

        # Subsample to NAVSIM format
        traj_xy = best_xyz[NAVSIM_SUBSAMPLE_INDICES, :2].cpu().numpy()
        headings = so3_to_yaw_torch(best_rot[NAVSIM_SUBSAMPLE_INDICES]).cpu().numpy()
        pred_poses = np.column_stack([traj_xy, headings])

        # Print CoC
        cot = np.array(extra["cot"][0]).flatten()
        print(f"  CoC: {str(cot[best_idx])[:150]}")
        print(f"  Pred endpoint: x={pred_poses[-1,0]:.1f} y={pred_poses[-1,1]:.1f} h={np.degrees(pred_poses[-1,2]):.1f}°")
        print(f"  GT   endpoint: x={gt_poses[-1,0]:.1f} y={gt_poses[-1,1]:.1f} h={np.degrees(gt_poses[-1,2]):.1f}°")

        # Load metric cache for road info
        mc = None
        try:
            mc = metric_cache_loader.get_from_token(token)
        except:
            pass

        # Plot
        label = "bad" if pdms < 50 else "good"
        save_path = OUTPUT_DIR / f"{label}_{token[:12]}_pdms{pdms:.0f}.png"
        plot_scenario(
            token=token,
            agent_input=agent_input,
            pred_poses=pred_poses,
            gt_trajectory=gt_poses,
            ego_history=ego_history,
            metric_cache=mc,
            pdm_score=pdms,
            dac_score=dac,
            nc_score=nc,
            save_path=save_path,
        )

    print(f"\nDone! Debug plots saved to: {OUTPUT_DIR}/")
    print("Compare red (predicted) vs white (GT) trajectories.")
    print("If red is rotated/flipped relative to white → coordinate frame issue.")
    print("If red is offset but same direction → heading or subsample issue.")


if __name__ == "__main__":
    main()
