"""
Compile debug visualizations into PPT with camera images on top.

Loads scene data for each token, fetches camera images directly from disk,
and creates a nicely presentable slide with cameras + BEV trajectory plots.

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    python compile_debug_ppt_with_cams.py
"""

import os
import sys
from pathlib import Path
import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt

sys.path.insert(0, "/home/AutoDP/jainil.bavishi/navsim_workspace")


DEBUG_DIR = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/debug_outputs_smart")
COMBINED_DIR = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/debug_combined")
COMBINED_DIR.mkdir(exist_ok=True)
OUTPUT_PPTX = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/alpamayo_navsim_debug_full.pptx")
DATASET_PATH = Path("/fast_scratch/autodp/navsim_workspace/dataset")

CATEGORY_INFO = {
    "sharp_turn_left":      ("Sharp Left Turn",      "Heading change > 30deg to the left"),
    "sharp_turn_right":     ("Sharp Right Turn",     "Heading change > 30deg to the right"),
    "gentle_turn_left":     ("Gentle Left Turn",     "Heading change 10-30deg to the left"),
    "gentle_turn_right":    ("Gentle Right Turn",    "Heading change 10-30deg to the right"),
    "lane_change":          ("Lane Change",          "Lateral displacement > 2m"),
    "stopped_or_slow":      ("Stopped / Slow",       "Total displacement < 5m"),
    "high_speed_straight":  ("High-Speed Straight",  "Total displacement > 30m"),
}

# NAVSIM camera names → display label, in order: front-left, front, front-right, rear-left, rear, rear-right
CAM_DISPLAY = [
    ("cam_l0", "Front Left"),
    ("cam_f0", "Front"),
    ("cam_r0", "Front Right"),
    ("cam_l2", "Rear Left"),
    ("cam_b0", "Rear"),
    ("cam_r2", "Rear Right"),
]


def find_token_in_dataset(token: str):
    """Find which scene file contains this token and return the camera dict."""
    log_dir = DATASET_PATH / "navsim_logs" / "test"
    for pkl_path in log_dir.glob("*.pkl"):
        try:
            scenes = pickle.load(open(pkl_path, "rb"))
            for scene in scenes:
                if scene.get("token") == token:
                    return scene
        except Exception:
            continue
    return None


def load_camera_images(scene: dict):
    """Load camera images from scene's cams dict."""
    sensor_blobs = DATASET_PATH / "sensor_blobs" / "test"
    images = {}
    cams = scene.get("cams", {})
    for cam_key in cams:
        cam_lower = cam_key.lower()
        if cam_lower in [c[0] for c in CAM_DISPLAY]:
            img_path = sensor_blobs / cams[cam_key]["data_path"]
            if img_path.exists():
                try:
                    images[cam_lower] = np.array(Image.open(img_path))
                except Exception:
                    pass
    return images


def make_combined_image(token: str, category: str, debug_img_path: Path, save_path: Path):
    """Create a combined figure: cameras on top, original debug plot on bottom."""
    # Find scene and load cameras
    scene = find_token_in_dataset(token)
    cam_images = load_camera_images(scene) if scene else {}

    # Load the original debug plot
    debug_img = np.array(Image.open(debug_img_path))

    # ── Create figure ──
    fig = plt.figure(figsize=(20, 14), facecolor="#0d1117")

    # Title
    title_text = CATEGORY_INFO.get(category, (category.replace('_', ' ').title(), ""))[0]
    fig.suptitle(
        f"{title_text}     |     Token: {token}",
        fontsize=18, fontweight="bold", color="white", y=0.98
    )

    # Camera row (top 35%)
    n_cams = len(CAM_DISPLAY)
    for i, (cam_key, cam_label) in enumerate(CAM_DISPLAY):
        ax = fig.add_axes([i / n_cams + 0.005, 0.62, 1 / n_cams - 0.01, 0.30])
        if cam_key in cam_images:
            img = cam_images[cam_key]
            ax.imshow(img)
            ax.set_title(cam_label, color="white", fontsize=11, fontweight="bold", pad=3)
        else:
            ax.text(0.5, 0.5, f"{cam_label}\n(no image)",
                    ha="center", va="center", color="gray", fontsize=10,
                    transform=ax.transAxes)
            ax.set_facecolor("#1a1f2e")
        ax.axis("off")

    # Debug plot (bottom 55%)
    ax_debug = fig.add_axes([0.02, 0.02, 0.96, 0.55])
    ax_debug.imshow(debug_img)
    ax_debug.axis("off")

    plt.savefig(str(save_path), dpi=110, facecolor="#0d1117", bbox_inches="tight")
    plt.close()
    return cam_images is not None and len(cam_images) > 0


def get_category_from_filename(filename: str) -> str:
    name = filename.replace(".png", "")
    for cat in CATEGORY_INFO.keys():
        if name.startswith(cat):
            return cat
    return "unknown"


def main():
    images = sorted(DEBUG_DIR.glob("*.png"))
    if not images:
        print(f"No PNG files in {DEBUG_DIR}")
        return

    print(f"Processing {len(images)} debug plots...")

    # Generate combined images
    combined_paths = {}
    for img_path in images:
        cat = get_category_from_filename(img_path.name)
        token_part = img_path.stem.replace(cat + "_", "")

        # The token in filename is truncated to 12 chars; we need full token
        # Find it by searching
        scenes_dir = DATASET_PATH / "navsim_logs" / "test"
        full_token = None
        for pkl_path in scenes_dir.glob("*.pkl"):
            try:
                scenes = pickle.load(open(pkl_path, "rb"))
                for scene in scenes:
                    if scene.get("token", "").startswith(token_part):
                        full_token = scene["token"]
                        break
                if full_token:
                    break
            except Exception:
                continue

        if full_token is None:
            print(f"  WARNING: Token not found for {img_path.name}")
            full_token = token_part

        out_path = COMBINED_DIR / f"combined_{img_path.name}"
        has_cams = make_combined_image(full_token, cat, img_path, out_path)
        combined_paths.setdefault(cat, []).append((out_path, full_token))
        print(f"  {img_path.name}: cameras={'OK' if has_cams else 'MISSING'}")

    # ── Build PowerPoint ──
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[5]

    # Title slide
    title_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_layout)
    slide.shapes.title.text = "Alpamayo 1.5 on NAVSIM"
    slide.placeholders[1].text = (
        "Trajectory Predictions vs Ground Truth\n"
        "with Camera Views\n\n"
        "White = GT  |  Red = Alpamayo Prediction"
    )

    # Overview slide
    slide = prs.slides.add_slide(blank)
    slide.shapes.title.text = "Overview"
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.3), Inches(12), Inches(5.5))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Diverse driving scenarios sampled from NAVSIM navtest split:"
    p.font.size = Pt(18)
    p.font.bold = True
    for cat, (name, desc) in CATEGORY_INFO.items():
        if cat not in combined_paths:
            continue
        p = tf.add_paragraph()
        p.text = f"  - {name}: {desc}  ({len(combined_paths[cat])} examples)"
        p.font.size = Pt(14)

    p = tf.add_paragraph()
    p.text = ""
    p = tf.add_paragraph()
    p.text = "Each slide: 6 camera views (top)  +  BEV trajectory + zoomed view + error plots (bottom)"
    p.font.size = Pt(13)
    p.font.italic = True

    # Per-category slides
    category_order = [
        "sharp_turn_left", "sharp_turn_right",
        "gentle_turn_left", "gentle_turn_right",
        "lane_change", "stopped_or_slow", "high_speed_straight",
    ]

    for cat in category_order:
        if cat not in combined_paths:
            continue

        # Section divider
        slide = prs.slides.add_slide(blank)
        slide.shapes.title.text = CATEGORY_INFO[cat][0].upper()
        sub = slide.shapes.add_textbox(Inches(0.5), Inches(2), Inches(12), Inches(2))
        tf = sub.text_frame
        p = tf.paragraphs[0]
        p.text = CATEGORY_INFO[cat][1]
        p.font.size = Pt(20)
        p2 = tf.add_paragraph()
        p2.text = f"{len(combined_paths[cat])} examples"
        p2.font.size = Pt(16)
        p2.font.italic = True

        # Image slides
        for combined_path, token in combined_paths[cat]:
            slide = prs.slides.add_slide(blank)
            slide.shapes.title.text = CATEGORY_INFO[cat][0]

            sub = slide.shapes.add_textbox(Inches(0.5), Inches(0.85), Inches(12), Inches(0.4))
            tf = sub.text_frame
            p = tf.paragraphs[0]
            p.text = f"Token: {token}"
            p.font.size = Pt(10)
            p.font.italic = True

            # Picture (full width)
            slide.shapes.add_picture(
                str(combined_path),
                left=Inches(0.15),
                top=Inches(1.3),
                width=Inches(13.0),
            )

    # Summary slide
    slide = prs.slides.add_slide(blank)
    slide.shapes.title.text = "Findings"
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.3), Inches(12), Inches(6))
    tf = txBox.text_frame
    tf.word_wrap = True

    findings = [
        ("What works well", [
            "Stopped / slow scenarios: near-perfect predictions (ADE < 0.1m)",
            "Gentle straights: trajectories closely match GT",
            "CoC reasoning is correct and grounded in visual evidence",
            "No coordinate frame issues (no rotation/flip)",
        ]),
        ("Where it struggles", [
            "Sharp turns: model often under-turns or fails to detect curve",
            "Speed estimation: sometimes overshoots or undershoots GT distance",
            "Heading drift: small errors compound over 4s -> off-road",
        ]),
        ("Root cause", [
            "Domain gap: Alpamayo trained on NVIDIA Physical AI AV dataset",
            "Different camera angles, lane markings vs OpenScene/nuPlan",
            "Zero-shot transfer to unseen dataset",
        ]),
        ("Path forward", [
            "Fine-tune Alpamayo on NAVSIM data",
            "Use stronger nav prompts",
            "Deep-RL with PDMS as reward signal",
        ]),
    ]

    for section, points in findings:
        p = tf.add_paragraph()
        p.text = section
        p.font.size = Pt(16)
        p.font.bold = True
        for pt in points:
            p2 = tf.add_paragraph()
            p2.text = f"   - {pt}"
            p2.font.size = Pt(12)
        p3 = tf.add_paragraph()
        p3.text = ""

    prs.save(str(OUTPUT_PPTX))
    print(f"\nPowerPoint saved: {OUTPUT_PPTX}")
    print(f"Total slides: {len(prs.slides)}")
    print(f"Combined images at: {COMBINED_DIR}")


if __name__ == "__main__":
    main()
