"""
Closed-loop visualization on the 204 reactive synthetic scenes (warmup_two_stage).

Loads each synthetic scene pkl directly (bypassing SceneLoader), runs Alpamayo,
and renders a per-scene PNG with:
  - 6 simulator-rendered camera views (real synthetic-renderer output)
  - BEV ego history + Alpamayo's predicted trajectory
  - PDMS / sub-metrics from the closed-loop scoring CSV

NOTE: synthetic scenes have num_future_frames=0 - there is NO GT future to plot.
The closed-loop "ground truth" is what NAVSIM's reactive simulator computes
internally during scoring. We only show what the model proposed.

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    export OPENSCENE_DATA_ROOT=/fast_scratch/autodp/navsim_workspace/dataset
    export NUPLAN_MAPS_ROOT=/fast_scratch/autodp/navsim_workspace/dataset/maps
    export NAVSIM_DEVKIT_ROOT=/home/AutoDP/jainil.bavishi/navsim_workspace
    export NAVSIM_EXP_ROOT=/fast_scratch/autodp/navsim_workspace/exp
    export HF_HOME=/scratch3/jainil.bavishi/hf_cache
    export CUDA_VISIBLE_DEVICES=1
    cd /home/AutoDP/jainil.bavishi/alpamayo1.5
    python -u debug_closed_loop.py
"""

import json
import lzma
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

OUTPUT_DIR = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/closed_loop_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

NUM_TRAJ_SAMPLES = 6
TOP_P = 0.98
TEMPERATURE = 0.6


# ── Categorization ────────────────────────────────────────────────────────────
def categorize_prediction(pred_xy):
    """Categorize the model's predicted trajectory shape.

    pred_xy: (8, 2) - subsampled prediction in ego frame, x=forward, y=left
    """
    # Total forward distance
    total_dist = float(np.linalg.norm(pred_xy[-1] - pred_xy[0]))
    # Approx heading change from start to end vector
    end_vec = pred_xy[-1]
    end_heading = np.degrees(np.arctan2(end_vec[1], end_vec[0])) if total_dist > 0.5 else 0.0
    # Lateral displacement of final point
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


CAM_DISPLAY_ORDER = [
    ("cam_l0", "Front Left"),
    ("cam_f0", "Front"),
    ("cam_r0", "Front Right"),
    ("cam_l2", "Rear Left"),
    ("cam_b0", "Rear"),
    ("cam_r2", "Rear Right"),
]


# ── Inference helpers ─────────────────────────────────────────────────────────
def load_metric_cache(log_name: str, initial_token: str):
    """Load the lzma-compressed metric cache for a synthetic scene.

    Returns the MetricCache object or None if not found.
    """
    path = METRIC_CACHE_PATH / log_name / "unknown" / initial_token / "metric_cache.pkl"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            raw = f.read()
        return pickle.loads(lzma.decompress(raw))
    except Exception as e:
        print(f"  metric cache load failed for {initial_token}: {e}")
        return None


def expert_trajectory_in_ego_frame(metric_cache):
    """Extract the PDM expert trajectory and convert from global to ego frame.

    The metric cache stores the expert trajectory and current ego state in global
    UTM coordinates. We subtract the current ego position and rotate by -heading
    so the trajectory is in the ego frame at t0 (origin = current rear axle).

    Returns: (N, 2) array of [x_forward, y_left] in ego frame, or None.
    """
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
            # Rotate by -ego_heading to bring into ego frame.
            x_fwd = cos_h * dx - sin_h * dy
            y_left = sin_h * dx + cos_h * dy
            out.append([x_fwd, y_left])
        return np.array(out)
    except Exception as e:
        print(f"  expert traj extract failed: {e}")
        return None


def centerline_in_ego_frame(metric_cache, length_m: float = 80.0, n: int = 100):
    """Sample the lane centerline ahead of the ego in ego frame.

    Returns: (n, 2) array of [x_forward, y_left] or None.
    """
    if metric_cache is None:
        return None
    try:
        ego = metric_cache.ego_state.rear_axle
        ex, ey, eh = float(ego.x), float(ego.y), float(ego.heading)
        cl = metric_cache.centerline
        # Get current progress on centerline, then sample ahead
        try:
            ego_progress = cl.project(np.array([[ex, ey]]))[0]
        except Exception:
            ego_progress = 0.0
        max_len = float(cl.length)
        end = min(ego_progress + length_m, max_len)
        start = max(ego_progress - 10.0, 0.0)
        distances = np.linspace(start, end, n)
        states = cl.interpolate(distances, as_array=True)  # (n, 3) [x, y, heading]
        cos_h, sin_h = np.cos(-eh), np.sin(-eh)
        out = []
        for s in states:
            dx = float(s[0]) - ex
            dy = float(s[1]) - ey
            x_fwd = cos_h * dx - sin_h * dy
            y_left = sin_h * dx + cos_h * dy
            out.append([x_fwd, y_left])
        return np.array(out)
    except Exception as e:
        print(f"  centerline extract failed: {e}")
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

    # Closest-to-mean selection
    mean_traj = pred_xyz[0, 0].mean(dim=0)
    dists = (pred_xyz[0, 0] - mean_traj).norm(dim=-1).mean(dim=-1)
    best_idx = dists.argmin().item()

    best_xyz = pred_xyz[0, 0, best_idx]
    best_rot = pred_rot[0, 0, best_idx]
    pred_xy_subsampled = best_xyz[NAVSIM_SUBSAMPLE_INDICES, :2].cpu().numpy()
    pred_xy_full = best_xyz[:, :2].cpu().numpy()  # all 64 waypoints
    headings = so3_to_yaw_torch(best_rot[NAVSIM_SUBSAMPLE_INDICES]).cpu().numpy()

    cot_arr = np.array(extra["cot"][0]).flatten()
    cot_text = str(cot_arr[best_idx]) if best_idx < len(cot_arr) else (str(cot_arr[0]) if len(cot_arr) > 0 else "")

    # Also keep all sample trajectories for visualization
    all_pred_xy = pred_xyz[0, 0, :, :, :2].cpu().numpy()  # (K, 64, 2)

    return pred_xy_subsampled, pred_xy_full, headings, all_pred_xy, best_idx, cot_text


# ── Rendering ─────────────────────────────────────────────────────────────────
def render_combined(token, image_frames, camera_indices, ego_history_np,
                    pred_xy_full, all_pred_xy, best_idx, cot_text,
                    metrics, category, log_name, save_path,
                    expert_xy=None, centerline_xy=None):
    """One PNG per scene: 6 cams on top, BEV + metrics panel on bottom."""

    fig = plt.figure(figsize=(20, 13), facecolor="#0d1117")

    # ── Title ──
    title = (
        f"{category.replace('_', ' ').upper()}     |     "
        f"PDMS={metrics['pdms']*100:.1f}     |     log: {log_name[:40]}"
    )
    fig.suptitle(title, fontsize=17, fontweight="bold", color="white", y=0.985)

    # ── Camera row (top 38%) ──
    cam_indices_list = camera_indices.tolist()
    n_cams = image_frames.shape[0]
    front_idxs = [i for i, ci in enumerate(cam_indices_list) if ci < 3]
    rear_idxs = [i for i, ci in enumerate(cam_indices_list) if ci >= 3]

    def show_row(idxs, y_top, label):
        n = max(len(idxs), 1)
        for j, i in enumerate(idxs):
            x = 0.005 + j * (1.0 / 3 - 0.005)
            ax = fig.add_axes([x, y_top, 1.0 / 3 - 0.01, 0.18])
            img = image_frames[i, -1].permute(1, 2, 0).numpy().astype("uint8")
            ax.imshow(img)
            cam_idx = cam_indices_list[i]
            cam_name = next((nm for nm, idx in NAVSIM_CAM_TO_ALPAMAYO_IDX.items() if idx == cam_idx), "")
            display = next((d for c, d in CAM_DISPLAY_ORDER if c == cam_name), cam_name)
            ax.set_title(display, color="white", fontsize=11, fontweight="bold", pad=3)
            ax.axis("off")

    show_row(front_idxs, 0.74, "front")
    show_row(rear_idxs, 0.54, "rear")

    # ── BEV (bottom-left 50%) ──
    ax_bev = fig.add_axes([0.03, 0.05, 0.46, 0.44])
    ax_bev.set_facecolor("#0d1117")

    # Ego history (last few poses)
    ax_bev.plot(ego_history_np[:, 1], ego_history_np[:, 0], "o--",
                color="#aaaaaa", linewidth=1.4, markersize=4, alpha=0.8, label="history (4 frames)")

    # # Lane centerline (yellow dashed) - what the model is supposed to follow
    # if centerline_xy is not None and len(centerline_xy) > 0:
    #     ax_bev.plot(centerline_xy[:, 1], centerline_xy[:, 0], "--",
    #                 color="#ffd54a", linewidth=2, alpha=0.8, zorder=4,
    #                 label="lane centerline")

    # PDM expert trajectory (white solid) - NAVSIM's expert planner reference
    if expert_xy is not None and len(expert_xy) > 0:
        ax_bev.plot(expert_xy[:, 1], expert_xy[:, 0], "-",
                    color="white", linewidth=3.5, alpha=0.9, zorder=7,
                    label="PDM expert (reference)")

    # All sample trajectories (faded)
    colors = plt.cm.plasma(np.linspace(0.15, 0.9, all_pred_xy.shape[0]))
    for k, (traj, color) in enumerate(zip(all_pred_xy, colors)):
        ax_bev.plot(traj[:, 1], traj[:, 0], "-", linewidth=1.5, color=color,
                    alpha=0.55, zorder=6, label="all samples" if k == 0 else None)

    # Best trajectory (cyan thick) - no end-marker arrow
    ax_bev.plot(pred_xy_full[:, 1], pred_xy_full[:, 0], "-", linewidth=4,
                color="cyan", alpha=0.95, zorder=9, label="Alpamayo best")

    # Ego marker
    ax_bev.plot(0, 0, "w*", markersize=20, zorder=11, label="ego (t0)")

    ax_bev.set_xlim(50, -50)
    ax_bev.set_ylim(-15, 70)
    ax_bev.set_xlabel("Y lateral (m)", color="white", fontsize=11)
    ax_bev.set_ylabel("X forward (m)", color="white", fontsize=11)
    ax_bev.set_title("BEV - closed-loop synthetic state",
                     color="white", fontsize=12, fontweight="bold")
    ax_bev.tick_params(colors="white")
    for sp in ax_bev.spines.values():
        sp.set_edgecolor("#444")
    ax_bev.grid(True, alpha=0.2, color="white")
    ax_bev.legend(fontsize=9, loc="upper right",
                  facecolor="#1a1a2e", edgecolor="gray",
                  labelcolor="white", framealpha=0.85)
    ax_bev.set_aspect("equal")

    # ── Metrics + CoC panel (bottom-right 50%) ──
    ax_txt = fig.add_axes([0.51, 0.05, 0.46, 0.44])
    ax_txt.set_facecolor("#0d1117")
    ax_txt.axis("off")

    metric_lines = [
        f"Token        : {token}",
        f"Log          : {log_name}",
        f"Category     : {category.replace('_', ' ')}",
        "",
        f"PDMS overall : {metrics['pdms']*100:6.1f}",
        f"NC           : {metrics['nc']*100:6.1f}     (no at-fault collisions)",
        f"DAC          : {metrics['dac']*100:6.1f}     (drivable area)",
        f"DDC          : {metrics['ddc']*100:6.1f}     (driving direction)",
        f"TLC          : {metrics['tlc']*100:6.1f}     (traffic lights)",
        f"EP           : {metrics['ep']*100:6.1f}     (ego progress)",
        f"TTC          : {metrics['ttc']*100:6.1f}     (time-to-collision)",
        f"LK           : {metrics['lk']*100:6.1f}     (lane keeping)",
        f"Comfort      : {metrics['comfort']*100:6.1f}",
        "",
        "─" * 55,
        "Chain-of-Causation (best sample):",
    ]
    ax_txt.text(0.02, 0.98, "\n".join(metric_lines),
                transform=ax_txt.transAxes, fontsize=11, color="#aaddff",
                verticalalignment="top", fontfamily="monospace")

    # CoC text wrapped
    words = (cot_text or "(no CoC)").split()
    wrapped, line = [], ""
    for w in words:
        if len(line) + len(w) + 1 > 65:
            wrapped.append(line); line = w
        else:
            line = (line + " " + w).strip()
    if line:
        wrapped.append(line)
    cot_block = "\n".join(wrapped[:14])

    ax_txt.text(0.02, 0.30, cot_block, transform=ax_txt.transAxes,
                fontsize=10, color="white", verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(facecolor="#111827", edgecolor="#334",
                          boxstyle="round,pad=0.5"))

    plt.savefig(str(save_path), dpi=120, facecolor="#0d1117", bbox_inches="tight")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # ── Load PDMS lookup from CSV ──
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
            "frame_type": int(row.get("frame_type", 0) or 0),
        }
    print(f"  Loaded {len(pdms_lookup)} scored tokens")

    # ── Find synthetic scene pkls ──
    pkl_files = sorted(SYNTHETIC_PKLS.glob("*.pkl"))
    print(f"Found {len(pkl_files)} synthetic scene pkls")

    # ── Load model ──
    print("Loading Alpamayo 1.5...")
    model = Alpamayo1_5.from_pretrained(
        "nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    print("Model loaded.")

    # ── Run inference on every scene + categorize ──
    results = []  # list of dicts: {token, category, pdms, png_path, log_name, ...}

    for i, pkl_path in enumerate(pkl_files):
        try:
            scene = load_synthetic_scene(pkl_path)
        except Exception as e:
            print(f"[{i+1:3d}/{len(pkl_files)}] {pkl_path.stem}: load failed: {e}")
            continue

        token = scene.scene_metadata.scene_token
        log_name = scene.scene_metadata.log_name
        # The CSV uses "initial_token" as the key (the original scene token)
        initial_token = scene.scene_metadata.initial_token

        metrics = pdms_lookup.get(initial_token, None)
        if metrics is None:
            # try the synthetic scene token itself
            metrics = pdms_lookup.get(token, None)
        if metrics is None:
            print(f"[{i+1:3d}/{len(pkl_files)}] {token[:12]}: no PDMS in CSV - skipping")
            continue

        try:
            agent_input = scene.get_agent_input()
        except Exception as e:
            print(f"[{i+1:3d}/{len(pkl_files)}] {token[:12]}: get_agent_input failed: {e}")
            continue

        extracted = extract_inputs(agent_input)
        if extracted is None:
            print(f"[{i+1:3d}/{len(pkl_files)}] {token[:12]}: no cameras")
            continue

        image_frames, camera_indices, ego_xyz, ego_rot, nav_text = extracted

        try:
            pred_xy_sub, pred_xy_full, headings, all_pred_xy, best_idx, cot_text = run_alpamayo(
                model, processor, image_frames, camera_indices, ego_xyz, ego_rot, nav_text,
            )
        except Exception as e:
            print(f"[{i+1:3d}/{len(pkl_files)}] {token[:12]}: inference failed: {e}")
            continue

        category = categorize_prediction(pred_xy_sub)
        ego_history_np = np.array([es.ego_pose for es in agent_input.ego_statuses])

        # Load PDM expert trajectory + centerline from metric cache
        mc = load_metric_cache(log_name, initial_token)
        expert_xy = expert_trajectory_in_ego_frame(mc)
        centerline_xy = centerline_in_ego_frame(mc)

        save_path = OUTPUT_DIR / f"{category}__{metrics['pdms']*100:05.1f}__{token[:12]}.png"
        try:
            render_combined(
                token, image_frames, camera_indices, ego_history_np,
                pred_xy_full, all_pred_xy, best_idx, cot_text,
                metrics, category, log_name, save_path,
                expert_xy=expert_xy, centerline_xy=centerline_xy,
            )
        except Exception as e:
            print(f"[{i+1:3d}/{len(pkl_files)}] {token[:12]}: render failed: {e}")
            continue

        results.append({
            "token": token,
            "initial_token": initial_token,
            "log_name": log_name,
            "category": category,
            "metrics": metrics,
            "png_path": str(save_path),
            "cot": cot_text[:600],
            "nav_text": nav_text,
        })

        print(f"[{i+1:3d}/{len(pkl_files)}] {category:22s}  PDMS={metrics['pdms']*100:5.1f}  {token[:12]}  -> {save_path.name}")

    # ── Save metadata json for the PPT compiler ──
    meta_path = OUTPUT_DIR / "results.json"
    with open(meta_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone. {len(results)} scenes rendered.")
    print(f"  PNGs: {OUTPUT_DIR}/")
    print(f"  Metadata: {meta_path}")

    # Summary by category
    from collections import Counter
    cnt = Counter(r["category"] for r in results)
    print("\nCategory breakdown:")
    for cat, n in sorted(cnt.items(), key=lambda x: -x[1]):
        print(f"  {cat:25s}: {n}")


if __name__ == "__main__":
    main()
