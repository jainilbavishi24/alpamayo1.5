# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end example script for the inference pipeline.

Loads a dataset, runs inference, and computes the minADE.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from alpamayo1_5 import helper
from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5


def main() -> None:
    """Run inference on an example clip and report minADE."""
    clip_id = "d2d67af6-f3a0-413d-b6ee-f597ccb0c519"
    print(f"Loading dataset for clip_id: {clip_id}...")
    data = load_physical_aiavdataset(clip_id, t0_us=5_100_000)
    print("Dataset loaded.")
    messages = helper.create_message(data["image_frames"].flatten(0, 1))

    model = Alpamayo1_5.from_pretrained("nvidia/Alpamayo-1.5-10B", dtype=torch.bfloat16).to("cuda")
    processor = helper.get_processor(model.tokenizer)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )
    model_inputs = {
        "tokenized_data": inputs,
        "ego_history_xyz": data["ego_history_xyz"],
        "ego_history_rot": data["ego_history_rot"],
    }

    model_inputs = helper.to_device(model_inputs, "cuda")

    torch.cuda.manual_seed_all(42)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs,
            top_p=0.98,
            temperature=0.6,
            num_traj_samples=6,
            max_generation_length=256,
            return_extra=True,
        )

    print("Chain-of-Causation (per trajectory):\n", extra["cot"][0])

    gt_xy = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()
    pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
    min_ade = diff.min()
    print("minADE:", min_ade, "meters")
    if min_ade >= 1.0:
        print(f"WARNING: minADE ({min_ade:.2f}m) is above 1.0m. Model sampling can be stochastic.")

    # ── Visualization ─────────────────────────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)
    BG       = "#0d1117"
    FG       = "white"
    GRID_COL = "#1f2937"
    plasma   = plt.get_cmap("plasma")
    cam_names = ["cross_left", "front_wide", "cross_right", "front_tele"]
    n_cams    = data["image_frames"].shape[0]

    # collect all CoC strings (one per trajectory sample)
    # extra["cot"] shape: [batch, num_traj_sets, num_traj_samples]
    cot_raw = extra["cot"][0]           # batch 0 → (num_sets, num_samples) or nested
    cot_arr = np.array(cot_raw).flatten()
    cot_list = [str(c) for c in cot_arr]

    # ── Single composite figure (cameras top, BEV bottom-left, CoC bottom-right)
    fig = plt.figure(figsize=(20, 11), facecolor=BG)
    fig.suptitle("Alpamayo-1.5  |  PhysicalAI-AV Inference",
                 color=FG, fontsize=15, fontweight="bold", y=0.98)

    # camera row: 4 equal columns across full width, top 40 % of figure
    cam_axes = []
    for ci in range(n_cams):
        ax_c = fig.add_axes([ci / n_cams, 0.57, 1 / n_cams, 0.38])
        frame = data["image_frames"][ci, -1].permute(1, 2, 0).numpy().astype("uint8")
        name  = cam_names[ci] if ci < len(cam_names) else f"cam{ci}"
        ax_c.imshow(frame)
        ax_c.set_title(name, color=FG, fontsize=11, fontweight="bold", pad=4)
        ax_c.axis("off")
        cam_axes.append(ax_c)

    # BEV plot: left 45 % of bottom half
    ax_bev = fig.add_axes([0.03, 0.04, 0.44, 0.50], facecolor=BG)
    gt_history_xy = data["ego_history_xyz"].cpu()[0, 0, :, :2].numpy()
    ax_bev.plot(gt_history_xy[:, 1], gt_history_xy[:, 0], "o--",
                color="gray", linewidth=1.5, markersize=4, label="history")
    ax_bev.plot(0, 0, "w*", markersize=14, zorder=5, label="ego (t0)")
    ax_bev.plot(gt_xy[1], gt_xy[0], "w-", linewidth=5, zorder=5, label="GT future")
    colors = [plasma(i / max(len(pred_xy) - 1, 1)) for i in range(len(pred_xy))]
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
    legend = ax_bev.legend(loc="upper right", fontsize=9,
                           facecolor="#1f2937", edgecolor="gray", labelcolor=FG)
    ax_bev.set_aspect("equal")

    # CoC text panel: right 50 % of bottom half
    ax_coc = fig.add_axes([0.50, 0.04, 0.48, 0.50], facecolor=BG)
    ax_coc.axis("off")

    # metadata block
    meta = (
        f"{'Dataset':<10}: PhysicalAI-AV\n"
        f"{'Clip':<10}: {clip_id[:50]}\n"
        f"{'minADE':<10}: {min_ade:.3f} m"
    )
    ax_coc.text(0.0, 1.00, meta, transform=ax_coc.transAxes,
                color=FG, fontsize=11, fontfamily="monospace",
                verticalalignment="top")
    ax_coc.plot([0, 1], [0.88, 0.88], color="gray", linewidth=0.6,
                transform=ax_coc.transAxes, clip_on=False)

    # one CoC block per trajectory
    ax_coc.text(0.0, 0.86, "Chain-of-Causation:", transform=ax_coc.transAxes,
                color=FG, fontsize=11, fontweight="bold", verticalalignment="top")

    y_cursor = 0.80
    for i, cot in enumerate(cot_list):
        col   = colors[i]
        label = f"Traj {i+1}: "
        ax_coc.text(0.0, y_cursor, label, transform=ax_coc.transAxes,
                    color=col, fontsize=10, fontweight="bold",
                    verticalalignment="top")
        # wrap long CoC text
        words, line, lines = cot.split(), "", []
        for w in words:
            if len(line) + len(w) + 1 > 60:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            lines.append(line)
        cot_wrapped = "\n".join(lines[:4])  # max 4 lines per traj
        ax_coc.text(0.14, y_cursor, cot_wrapped, transform=ax_coc.transAxes,
                    color=FG, fontsize=10, fontfamily="monospace",
                    verticalalignment="top")
        n_lines = min(len(lines), 4)
        y_cursor -= 0.06 + 0.045 * (n_lines - 1)
        if y_cursor < 0.02:
            break

    out_path = "outputs/inference_full.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"\nVisualization saved to: {out_path}")


if __name__ == "__main__":
    main()
