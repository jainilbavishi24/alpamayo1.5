"""Batch nuScenes inference → PPTX slides with Alpamayo-1.5.

Runs inference on all 10 available nuScenes scenes (2 val + 8 train),
picks the best t0 frame (most dynamic), and generates one slide per scene.

Output: outputs_nuscenes/nuscenes_slides.pptx

Run:
    cd /home/AutoDP/jainil.bavishi/alpamayo1.5
    CUDA_VISIBLE_DEVICES=1 HF_HOME=/scratch3/jainil.bavishi/hf_cache \
        python -u nuscenes_batch_ppt.py
"""

import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

sys.path.insert(0, "src")
from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.load_nuscenes import (
    load_nuscenes_scenes, load_nuscenes, PKL_VAL, PKL_TRAIN
)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID   = "nvidia/Alpamayo-1.5-10B"
OUTPUT_DIR = "/scratch3/jainil.bavishi/outputs_nuscenes_ppt"
NUM_TRAJ   = 6
BG         = "#0d1117"
FG         = "white"
GRID_COL   = "#1f2937"

CAM_DISPLAY = ["Front"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Scenes to process ─────────────────────────────────────────────────────────
# (scene_token, label, pkl_path, t0_frame_idx, nav_text)
# Frames picked from per-frame scan - highest heading change / most dynamic
SCENES = [
    # Right turn ~88 deg - fastest turning scene in val
    ("325cef682f064c55a255f2625c533b75", "right_turn",   str(PKL_VAL),   10, "Turn right "),
    # Right turn different frame - more displacement
    ("325cef682f064c55a255f2625c533b75", "right_turn_2", str(PKL_VAL),   14, "Turn right"),
    # Left turn ~72 deg
    ("de7d80a1f5fb4c3e82ce8a4f213b450a", "left_turn",    str(PKL_TRAIN),  8, "Turn left"),
    # Left turn - more displacement
    ("de7d80a1f5fb4c3e82ce8a4f213b450a", "left_turn_2",  str(PKL_TRAIN), 11, "Stop"),
    # Curve left ~52 deg at higher speed
    ("cc8c0bf57f984915a77078b10eb33198", "curve_left",   str(PKL_TRAIN), 13, "Follow the road curving left ahead"),
    # Curve left earlier frame
    ("cc8c0bf57f984915a77078b10eb33198", "curve_left_2", str(PKL_TRAIN), 10, "Stay in lane and follow the left curve"),
    # Straight val scene
    ("fcbccedd61424f1b85dcbf8f897f9754", "straight",     str(PKL_VAL),   20, "Continue straight ahead"),
    # Straight train
    ("bebf5f5b2a674631ab5c88fd1aa9e87a", "straight_2",   str(PKL_TRAIN), 20, "Maintain speed and continue straight"),
    # Stop/slow
    ("6f83169d067343658251f72e1dd17dbc", "stop",         str(PKL_TRAIN), 20, "Slow down and stop for the traffic ahead"),
    # Stop/slow 2
    ("e233467e827140efa4b42d2b4c435855", "stop_2",       str(PKL_TRAIN), 20, "Come to a stop "),
]



def render_slide_image(data, pred_xy, gt_xy, cot_list, colors, label, scene_token, min_ade):
    """Render a composite matplotlib figure and return as PNG bytes."""
    n_cams = data["image_frames"].shape[0]
    plasma = plt.get_cmap("plasma")

    fig = plt.figure(figsize=(24, 11), facecolor=BG)
    fig.suptitle(f"Alpamayo-1.5  |  nuScenes  |  {label.replace('_',' ').title()}",
                 color=FG, fontsize=15, fontweight="bold", y=0.98)

    # camera row
    for ci in range(n_cams):
        ax_c  = fig.add_axes([ci / n_cams, 0.57, 1 / n_cams, 0.38])
        frame = data["image_frames"][ci, -1].permute(1, 2, 0).numpy().astype("uint8")
        ax_c.imshow(frame)
        ax_c.set_title(CAM_DISPLAY[ci], color=FG, fontsize=10, fontweight="bold", pad=4)
        ax_c.axis("off")

    # BEV
    ax_bev = fig.add_axes([0.03, 0.04, 0.44, 0.50], facecolor=BG)
    hist_xy = data["ego_history_xyz"].cpu()[0, 0, :, :2].numpy()
    ax_bev.plot(hist_xy[:, 1], hist_xy[:, 0], "o--",
                color="gray", linewidth=1.5, markersize=4, label="history")
    ax_bev.plot(0, 0, "w*", markersize=14, zorder=5, label="ego (t0)")
    ax_bev.plot(gt_xy[1], gt_xy[0], "w-", linewidth=5, zorder=5, label="GT future")
    for i, traj in enumerate(pred_xy):
        ax_bev.plot(traj[1], traj[0], "-", linewidth=2.5,
                    color=colors[i], alpha=0.9, zorder=8)
    ax_bev.set_xlim(100, -100)
    ax_bev.set_ylim(-20, 100)
    ax_bev.set_xlabel("Y lateral (m)", color=FG, fontsize=10)
    ax_bev.set_ylabel("X forward (m)", color=FG, fontsize=10)
    ax_bev.tick_params(colors=FG, labelsize=9)
    for spine in ax_bev.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax_bev.grid(True, color=GRID_COL, linewidth=0.6)
    ax_bev.legend(loc="upper right", fontsize=9,
                  facecolor="#1f2937", edgecolor="gray", labelcolor=FG)
    ax_bev.set_aspect("equal")

    # CoC panel
    ax_coc = fig.add_axes([0.50, 0.04, 0.48, 0.50], facecolor=BG)
    ax_coc.axis("off")
    meta = (
        f"{'Dataset':<10}: nuScenes\n"
        f"{'Scene':<10}: {scene_token[:24]}...\n"
        f"{'minADE':<10}: {min_ade:.3f} m"
    )
    ax_coc.text(0.0, 1.00, meta, transform=ax_coc.transAxes,
                color=FG, fontsize=11, fontfamily="monospace", verticalalignment="top")
    ax_coc.plot([0, 1], [0.86, 0.86], color="gray", linewidth=0.6,
                transform=ax_coc.transAxes, clip_on=False)
    ax_coc.text(0.0, 0.84, "Chain-of-Causation:", transform=ax_coc.transAxes,
                color=FG, fontsize=11, fontweight="bold", verticalalignment="top")
    y_cursor = 0.78
    for i, cot in enumerate(cot_list):
        col = colors[i]
        ax_coc.text(0.0, y_cursor, f"Traj {i+1}: ", transform=ax_coc.transAxes,
                    color=col, fontsize=10, fontweight="bold", verticalalignment="top")
        words, line, lines = cot.split(), "", []
        for w in words:
            if len(line) + len(w) + 1 > 60:
                lines.append(line); line = w
            else:
                line = (line + " " + w).strip()
        if line:
            lines.append(line)
        ax_coc.text(0.14, y_cursor, "\n".join(lines[:4]), transform=ax_coc.transAxes,
                    color=FG, fontsize=10, fontfamily="monospace", verticalalignment="top")
        y_cursor -= 0.06 + 0.045 * (min(len(lines), 4) - 1)
        if y_cursor < 0.02:
            break

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return buf


# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
model     = Alpamayo1_5.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")
processor = helper.get_processor(model.tokenizer)
print("Model loaded.\n")

# ── PPTX setup ────────────────────────────────────────────────────────────────
prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]  # blank

plasma = plt.get_cmap("plasma")
colors = [plasma(i / max(NUM_TRAJ - 1, 1)) for i in range(NUM_TRAJ)]

# ── Process each scene ────────────────────────────────────────────────────────
scenes_cache = {}  # pkl_path → scenes dict

for scene_idx, (scene_token, label, pkl_path, t0_frame_idx, nav_text) in enumerate(SCENES):
    print(f"[{scene_idx+1}/{len(SCENES)}] Scene: {scene_token[:20]}  label={label}  nav='{nav_text}'")

    # load scenes dict (cache per pkl)
    if pkl_path not in scenes_cache:
        scenes_cache[pkl_path] = load_nuscenes_scenes(pkl_path)
    scenes = scenes_cache[pkl_path]

    if scene_token not in scenes:
        # try prefix match
        match = [k for k in scenes if k.startswith(scene_token[:20])]
        if not match:
            print(f"  SKIP: scene token not found in {pkl_path}")
            continue
        scene_token = match[0]

    frames = scenes[scene_token]

    try:
        data = load_nuscenes(scene_token, t0_frame_idx, scenes, pkl_path)
    except Exception as e:
        print(f"  SKIP: load_nuscenes failed: {e}")
        continue

    # build message
    messages = helper.create_message(
        data["image_frames"].flatten(0, 1),
        camera_indices=data["camera_indices"],
        num_frames_per_camera=4,
        nav_text=nav_text,
    )
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        continue_final_message=True, return_dict=True, return_tensors="pt",
    )
    model_inputs = {
        "tokenized_data":  inputs,
        "ego_history_xyz": data["ego_history_xyz"],
        "ego_history_rot": data["ego_history_rot"],
    }
    model_inputs = helper.to_device(model_inputs, "cuda")

    print(f"  Running inference (frame={t0_frame_idx})...")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs, top_p=0.98, temperature=0.6,
            num_traj_samples=NUM_TRAJ, max_generation_length=256, return_extra=True,
        )

    cot_list = [str(c) for c in np.array(extra["cot"][0]).flatten()]
    gt_xy    = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()
    pred_xy  = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    min_ade  = np.linalg.norm(pred_xy - gt_xy[None], axis=1).mean(-1).min()
    print(f"  CoC: {cot_list[0][:60]}...")
    print(f"  minADE: {min_ade:.3f} m")

    # render and add slide
    buf = render_slide_image(data, pred_xy, gt_xy, cot_list, colors, label, scene_token, min_ade)

    slide = prs.slides.add_slide(blank_layout)
    slide.shapes.add_picture(buf, Inches(0), Inches(0),
                             width=prs.slide_width, height=prs.slide_height)
    print(f"  Slide {scene_idx+1} added.")

# ── Save PPTX ─────────────────────────────────────────────────────────────────
out_path = os.path.join(OUTPUT_DIR, "nuscenes1lang_slides.pptx")
prs.save(out_path)
print(f"\nDone! PPTX saved to: {out_path}")
print(f"Total slides: {len(prs.slides)}")
