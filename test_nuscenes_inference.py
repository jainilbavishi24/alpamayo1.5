"""Single-frame nuScenes inference with Alpamayo-1.5.

Loads a nuScenes val scene, runs inference at a mid-scene frame,
and saves a visualization to outputs/nuscenes_inference.png.

Run:
    CUDA_VISIBLE_DEVICES=1 HF_HOME=/scratch3/jainil.bavishi/hf_cache \
        python -u test_nuscenes_inference.py
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.load_nuscenes import load_nuscenes_scenes, load_nuscenes, valid_t0_indices

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID   = "nvidia/Alpamayo-1.5-10B"
SCENE_IDX  = 1   # which val scene to use (try 0, 1, 2 ...)
FRAME_PICK = "mid"  # "mid" or integer frame index

BG       = "#0d1117"
FG       = "white"
GRID_COL = "#1f2937"

CAM_DISPLAY = [
    "Front Left", "Front", "Front Right",
    "Rear Left",  "Rear",  "Rear Right",
]

# ── Load nuScenes ─────────────────────────────────────────────────────────────
print("Loading nuScenes val scenes...")
scenes     = load_nuscenes_scenes()
scene_tokens = list(scenes.keys())
print(f"  {len(scene_tokens)} scenes found")

scene_token = scene_tokens[SCENE_IDX]
frames      = scenes[scene_token]
valid_idx   = valid_t0_indices(frames)
print(f"  Scene {SCENE_IDX}: {scene_token[:16]}...  {len(frames)} frames, {len(valid_idx)} valid t0 indices")

t0_frame_idx = valid_idx[len(valid_idx) // 2] if FRAME_PICK == "mid" else int(FRAME_PICK)
print(f"  Using t0_frame_idx={t0_frame_idx}")

data = load_nuscenes(scene_token, t0_frame_idx, scenes)
print(f"  image_frames shape: {data['image_frames'].shape}")
print(f"  camera_indices:     {data['camera_indices'].tolist()}")

# ── Load model ────────────────────────────────────────────────────────────────
print("\nLoading model...")
model     = Alpamayo1_5.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")
processor = helper.get_processor(model.tokenizer)
print("Model loaded.")

# ── Build message with camera_indices (6 cameras) ────────────────────────────
messages = helper.create_message(
    data["image_frames"].flatten(0, 1),        # (24, 3, H, W)
    camera_indices=data["camera_indices"],      # (6,)
    num_frames_per_camera=4,
)

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=False,
    continue_final_message=True,
    return_dict=True,
    return_tensors="pt",
)

model_inputs = {
    "tokenized_data":  inputs,
    "ego_history_xyz": data["ego_history_xyz"],
    "ego_history_rot": data["ego_history_rot"],
}
model_inputs = helper.to_device(model_inputs, "cuda")

# ── Inference ─────────────────────────────────────────────────────────────────
print("Running inference...")
with torch.autocast("cuda", dtype=torch.bfloat16):
    pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
        data=model_inputs,
        top_p=0.98,
        temperature=0.6,
        num_traj_samples=6,
        max_generation_length=256,
        return_extra=True,
    )

cot_raw  = extra["cot"][0]
cot_arr  = np.array(cot_raw).flatten()
cot_list = [str(c) for c in cot_arr]
print("Chain-of-Causation:", cot_list[0])

gt_xy   = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()   # (2, 64)
pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)  # (6, 2, 64)
diff    = np.linalg.norm(pred_xy - gt_xy[None], axis=1).mean(-1)
min_ade = diff.min()
print(f"minADE: {min_ade:.3f} m")

# ── Visualization ─────────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)
plasma  = plt.get_cmap("plasma")
n_cams  = data["image_frames"].shape[0]   # 6
colors  = [plasma(i / max(len(pred_xy) - 1, 1)) for i in range(len(pred_xy))]

# layout: 6 cameras top, BEV bottom-left, CoC bottom-right
fig = plt.figure(figsize=(24, 11), facecolor=BG)
fig.suptitle("Alpamayo-1.5  |  nuScenes Inference",
             color=FG, fontsize=15, fontweight="bold", y=0.98)

# camera row: 6 cameras across full width, top 40%
for ci in range(n_cams):
    ax_c  = fig.add_axes([ci / n_cams, 0.57, 1 / n_cams, 0.38])
    frame = data["image_frames"][ci, -1].permute(1, 2, 0).numpy().astype("uint8")
    ax_c.imshow(frame)
    ax_c.set_title(CAM_DISPLAY[ci], color=FG, fontsize=10, fontweight="bold", pad=4)
    ax_c.axis("off")

# BEV: left 45% of bottom half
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

# CoC panel: right 50% of bottom half
ax_coc = fig.add_axes([0.50, 0.04, 0.48, 0.50], facecolor=BG)
ax_coc.axis("off")

meta = (
    f"{'Dataset':<10}: nuScenes (val)\n"
    f"{'Scene':<10}: {scene_token[:20]}...\n"
    f"{'Frame':<10}: {t0_frame_idx}  (t0={data['t0_us']})\n"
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
    col   = colors[i]
    label = f"Traj {i+1}: "
    ax_coc.text(0.0, y_cursor, label, transform=ax_coc.transAxes,
                color=col, fontsize=10, fontweight="bold", verticalalignment="top")
    words, line, lines = cot.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > 60:
            lines.append(line); line = w
        else:
            line = (line + " " + w).strip()
    if line:
        lines.append(line)
    cot_wrapped = "\n".join(lines[:4])
    ax_coc.text(0.14, y_cursor, cot_wrapped, transform=ax_coc.transAxes,
                color=FG, fontsize=10, fontfamily="monospace", verticalalignment="top")
    n_lines   = min(len(lines), 4)
    y_cursor -= 0.06 + 0.045 * (n_lines - 1)
    if y_cursor < 0.02:
        break

out_path = "outputs/nuscenes_inference.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"\nSaved to: {out_path}")
