"""
Compile debug trajectory visualizations into a PowerPoint for sharing.

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    python compile_debug_ppt.py
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
import re


DEBUG_DIR = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/debug_outputs_smart")
OUTPUT_PPTX = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/alpamayo_navsim_debug.pptx")


# Category descriptions
CATEGORY_INFO = {
    "sharp_turn_left":      ("Sharp Left Turn",      "Heading change > 30deg to the left"),
    "sharp_turn_right":     ("Sharp Right Turn",     "Heading change > 30deg to the right"),
    "gentle_turn_left":     ("Gentle Left Turn",     "Heading change 10-30deg to the left"),
    "gentle_turn_right":    ("Gentle Right Turn",    "Heading change 10-30deg to the right"),
    "lane_change":          ("Lane Change",          "Lateral displacement > 2m, low heading change"),
    "stopped_or_slow":      ("Stopped / Slow",       "Total displacement < 5m"),
    "high_speed_straight":  ("High-Speed Straight",  "Total displacement > 30m, straight"),
    "normal_straight":      ("Normal Straight",      "Default straight driving"),
}


def get_category_from_filename(filename: str) -> str:
    """Extract category from filename like 'sharp_turn_left_abc123.png'."""
    name = filename.replace(".png", "")
    # Try matching each category
    for cat in CATEGORY_INFO.keys():
        if name.startswith(cat):
            return cat
    return "unknown"


def main():
    images = sorted(DEBUG_DIR.glob("*.png"))
    if not images:
        print(f"No PNG files found in {DEBUG_DIR}")
        return

    # Group by category
    by_category = {}
    for img in images:
        cat = get_category_from_filename(img.name)
        by_category.setdefault(cat, []).append(img)

    print(f"Found {len(images)} debug images across {len(by_category)} categories")
    for cat, imgs in by_category.items():
        print(f"  {cat}: {len(imgs)} images")

    # ── Create PowerPoint ──
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)

    # ── Title slide ──
    title_slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "Alpamayo 1.5 on NAVSIM"
    subtitle.text = (
        "Debug Visualization of Trajectory Predictions\n"
        "vs Ground Truth across Driving Scenarios\n\n"
        "White = Ground Truth  |  Red = Alpamayo Prediction"
    )

    # ── Overview slide ──
    blank_layout = prs.slide_layouts[5]
    slide = prs.slides.add_slide(blank_layout)
    title_shape = slide.shapes.title
    title_shape.text = "Scenario Categories"

    txBox = slide.shapes.add_textbox(
        Inches(0.5), Inches(1.5), Inches(12), Inches(5.5)
    )
    tf = txBox.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "We sampled diverse driving scenarios from NAVSIM's navtest split:"
    p.font.size = Pt(18)
    p.font.bold = True

    for cat, (name, desc) in CATEGORY_INFO.items():
        if cat not in by_category:
            continue
        p = tf.add_paragraph()
        p.text = f"  - {name}: {desc}  ({len(by_category[cat])} examples)"
        p.font.size = Pt(14)

    p = tf.add_paragraph()
    p.text = ""
    p = tf.add_paragraph()
    p.text = "Each slide shows: BEV trajectory (left)  -  Zoomed view (center)  -  Position/heading errors over time (right)"
    p.font.size = Pt(13)
    p.font.italic = True

    # ── Add one slide per image, grouped by category ──
    category_order = [
        "sharp_turn_left", "sharp_turn_right",
        "gentle_turn_left", "gentle_turn_right",
        "lane_change",
        "stopped_or_slow",
        "high_speed_straight",
        "normal_straight",
    ]

    for cat in category_order:
        if cat not in by_category:
            continue

        # Section divider
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.title.text = CATEGORY_INFO[cat][0].upper()
        sub = slide.shapes.add_textbox(Inches(0.5), Inches(2), Inches(12), Inches(2))
        tf = sub.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = CATEGORY_INFO[cat][1]
        p.font.size = Pt(20)
        p2 = tf.add_paragraph()
        p2.text = f"{len(by_category[cat])} example{'s' if len(by_category[cat]) > 1 else ''}"
        p2.font.size = Pt(16)
        p2.font.italic = True

        # One slide per image in this category
        for img_path in by_category[cat]:
            slide = prs.slides.add_slide(blank_layout)
            title_shape = slide.shapes.title
            title_shape.text = CATEGORY_INFO[cat][0]

            # Token from filename
            token_part = img_path.stem.replace(cat + "_", "")
            sub = slide.shapes.add_textbox(Inches(0.5), Inches(0.9), Inches(12), Inches(0.4))
            tf = sub.text_frame
            p = tf.paragraphs[0]
            p.text = f"Token: {token_part}"
            p.font.size = Pt(11)
            p.font.italic = True

            # Add image (full width, leave space for title)
            slide.shapes.add_picture(
                str(img_path),
                left=Inches(0.2),
                top=Inches(1.4),
                width=Inches(13.0),
            )

    # ── Summary slide ──
    slide = prs.slides.add_slide(blank_layout)
    slide.shapes.title.text = "Summary of Findings"
    txBox = slide.shapes.add_textbox(
        Inches(0.5), Inches(1.3), Inches(12), Inches(6)
    )
    tf = txBox.text_frame
    tf.word_wrap = True

    findings = [
        ("What works well", [
            "Stopped / slow scenarios: near-perfect predictions (ADE < 0.1m)",
            "Gentle straights: trajectories closely match GT",
            "CoC reasoning is correct and grounded in visual evidence",
            "Output coordinate frame matches NAVSIM (no rotation/flip)",
        ]),
        ("Where it struggles", [
            "Sharp turns: model often under-turns or fails to detect curve",
            "Speed estimation: sometimes overshoots or undershoots GT distance",
            "Heading drift: small errors compound over 4s horizon -> off-road",
        ]),
        ("Root cause", [
            "Domain gap: Alpamayo trained on NVIDIA's Physical AI AV dataset",
            "Different camera angles, road styles, lane markings vs OpenScene/nuPlan",
            "Zero-shot transfer to unseen dataset",
        ]),
        ("Path forward", [
            "Fine-tune Alpamayo on NAVSIM/OpenScene data",
            "Use stronger nav prompts (turn-by-turn vs follow-lane)",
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


if __name__ == "__main__":
    main()
