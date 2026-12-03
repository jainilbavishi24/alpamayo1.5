"""
Compile closed-loop debug PNGs into a PowerPoint deck.

Reads results.json + PNGs from closed_loop_outputs/, groups by category,
and builds a PPTX with title, overview, per-category sections, and findings.

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    python compile_closed_loop_ppt.py
"""

import json
from collections import defaultdict
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt


OUTPUT_DIR = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/closed_loop_outputs")
PPTX_PATH = Path("/home/AutoDP/jainil.bavishi/alpamayo1.5/alpamayo_navsim_closed_loop.pptx")

CATEGORY_INFO = {
    "sharp_turn_left":      ("Sharp Left Turn",      "Model predicted a sharp left turn (>30deg heading change)"),
    "sharp_turn_right":     ("Sharp Right Turn",     "Model predicted a sharp right turn (>30deg heading change)"),
    "gentle_turn_left":     ("Gentle Left Turn",     "Model predicted a gentle left turn (10-30deg)"),
    "gentle_turn_right":    ("Gentle Right Turn",    "Model predicted a gentle right turn (10-30deg)"),
    "lane_change":          ("Lane Change",          "Lateral displacement > 2m at end of prediction"),
    "stopped_or_slow":      ("Stopped / Slow",       "Total predicted displacement < 5m (stopped/creeping)"),
    "high_speed_straight":  ("High-Speed Straight",  "Total predicted displacement > 30m (highway speed)"),
    "normal_straight":      ("Normal Straight",      "Standard forward driving 5-30m"),
}

CATEGORY_ORDER = [
    "sharp_turn_left", "sharp_turn_right",
    "gentle_turn_left", "gentle_turn_right",
    "lane_change",
    "stopped_or_slow",
    "high_speed_straight",
    "normal_straight",
]

# how many examples per category to put in the deck
MAX_PER_CATEGORY = 6


def pick_diverse_examples(scenes_in_cat):
    """Pick a mix of high/low/middle PDMS scenes so the deck shows the full range."""
    if len(scenes_in_cat) <= MAX_PER_CATEGORY:
        return sorted(scenes_in_cat, key=lambda s: -s["metrics"]["pdms"])

    sorted_by_pdms = sorted(scenes_in_cat, key=lambda s: s["metrics"]["pdms"])
    # Pick: bottom 2, middle 2, top 2
    n = len(sorted_by_pdms)
    picks = []
    picks.extend(sorted_by_pdms[:2])  # 2 worst
    middle_start = n // 2 - 1
    picks.extend(sorted_by_pdms[middle_start:middle_start + 2])  # 2 middle
    picks.extend(sorted_by_pdms[-2:])  # 2 best
    # dedup while preserving order
    seen = set()
    out = []
    for s in picks:
        if s["token"] not in seen:
            seen.add(s["token"])
            out.append(s)
    return out[:MAX_PER_CATEGORY]


def main():
    meta_path = OUTPUT_DIR / "results.json"
    if not meta_path.exists():
        print(f"ERROR: {meta_path} not found. Run debug_closed_loop.py first.")
        return

    with open(meta_path) as f:
        all_scenes = json.load(f)
    print(f"Loaded {len(all_scenes)} scenes from results.json")

    # Group by category
    by_category = defaultdict(list)
    for s in all_scenes:
        by_category[s["category"]].append(s)

    # Pick examples per category
    picked = {}
    for cat, scenes in by_category.items():
        picked[cat] = pick_diverse_examples(scenes)

    # ── Build PPTX ──
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    title_layout = prs.slide_layouts[0]
    blank_layout = prs.slide_layouts[5]

    # Title slide
    slide = prs.slides.add_slide(title_layout)
    slide.shapes.title.text = "Alpamayo 1.5 - NAVSIM Closed-Loop"
    slide.placeholders[1].text = (
        "Reactive synthetic scoring on warmup_two_stage\n"
        "204 stage-2 reactive scenes (real simulator output)\n\n"
        "Cyan = Alpamayo prediction"
    )

    # Overview slide
    slide = prs.slides.add_slide(blank_layout)
    slide.shapes.title.text = "Overview"
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.3), Inches(12), Inches(5.7))
    tf = txBox.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "What is closed-loop scoring?"
    p.font.size = Pt(18)
    p.font.bold = True

    intro_lines = [
        "  - Model is queried twice per trial, with a reactive simulator rollout in between.",
        "  - Stage 0: model predicts from a real recorded scene; simulator executes that prediction.",
        "  - Stage 1: simulator places ego at a NEW (displaced) state and renders new synthetic cameras.",
        "  - Model is asked to predict AGAIN from this synthetic state. PDM score is computed on the outcome.",
        "  - This deck shows the 204 stage-1 reactive scenes - i.e. closed-loop sim states.",
        "",
        "Final closed-loop metrics (alpamayo_1_5_closed_loop):",
        f"  PDMS=43.4    NC=72.5    DAC=75.5    DDC=83.2    TLC=96.4    EP=68.6    TTC=72.3    LK=59.5    Comfort=98.2",
        f"  (vs open-loop navtest: PDMS=54.7  NC=83.5  DAC=83.6  EP=85.1)",
    ]
    for line in intro_lines:
        p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(12)

    p = tf.add_paragraph()
    p.text = ""
    p = tf.add_paragraph()
    p.text = "Scenes are categorized by the model's predicted trajectory shape:"
    p.font.size = Pt(14)
    p.font.bold = True

    for cat in CATEGORY_ORDER:
        if cat not in picked:
            continue
        name, desc = CATEGORY_INFO[cat]
        n_total = len(by_category[cat])
        n_shown = len(picked[cat])
        p = tf.add_paragraph()
        p.text = f"   - {name}: {desc}  ({n_shown} shown / {n_total} total)"
        p.font.size = Pt(11)

    # Per-category sections
    for cat in CATEGORY_ORDER:
        if cat not in picked or not picked[cat]:
            continue

        name, desc = CATEGORY_INFO[cat]

        # Section divider
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.title.text = name.upper()
        sub = slide.shapes.add_textbox(Inches(0.5), Inches(2.0), Inches(12), Inches(2))
        tf = sub.text_frame
        p = tf.paragraphs[0]
        p.text = desc
        p.font.size = Pt(20)
        p2 = tf.add_paragraph()
        p2.text = f"{len(picked[cat])} examples shown    |    {len(by_category[cat])} total in 204 closed-loop scenes"
        p2.font.size = Pt(14)
        p2.font.italic = True

        # Image slides
        for s in picked[cat]:
            slide = prs.slides.add_slide(blank_layout)
            slide.shapes.title.text = name

            sub = slide.shapes.add_textbox(Inches(0.5), Inches(0.85), Inches(12), Inches(0.4))
            tf = sub.text_frame
            p = tf.paragraphs[0]
            p.text = (
                f"Token: {s['token'][:16]}    "
                f"PDMS={s['metrics']['pdms']*100:.1f}    "
                f"NC={s['metrics']['nc']*100:.0f}    "
                f"DAC={s['metrics']['dac']*100:.0f}    "
                f"DDC={s['metrics']['ddc']*100:.0f}    "
                f"EP={s['metrics']['ep']*100:.0f}"
            )
            p.font.size = Pt(11)
            p.font.italic = True

            png_path = s.get("png_path")
            if png_path and Path(png_path).exists():
                slide.shapes.add_picture(
                    png_path,
                    left=Inches(0.15),
                    top=Inches(1.25),
                    width=Inches(13.0),
                )

    # Findings slide
    slide = prs.slides.add_slide(blank_layout)
    slide.shapes.title.text = "Findings - Closed-Loop"
    txBox = slide.shapes.add_textbox(Inches(0.5), Inches(1.3), Inches(12), Inches(6))
    tf = txBox.text_frame
    tf.word_wrap = True

    findings = [
        ("Open-loop -> closed-loop drop", [
            "Open-loop navtest: PDMS 54.7   ->   closed-loop warmup_two_stage: PDMS 43.4",
            "DAC drops 83.6 -> 75.5: model goes off-road more when displaced from the original recording",
            "EP drops 85.1 -> 68.6: model makes less progress in unfamiliar simulator states",
            "TLC stays high (96.4): traffic light reasoning generalizes well across both modes",
        ]),
        ("Why closed-loop is harder", [
            "The simulator displaces the ego from where it was in the recording",
            "Synthetic cameras show a viewpoint Alpamayo never saw in training",
            "Errors compound: a slightly wrong stage-0 prediction puts the model in a worse position for stage-1",
        ]),
        ("Per-category observations", [
            "Sharp turns and lane changes: lowest PDMS - model under-predicts curvature on unfamiliar geometry",
            "Stopped/slow: highest PDMS - easy cases generalize cleanly",
            "High-speed straights: comfortable for the model when the path is clear",
        ]),
        ("Implication for the project", [
            "Zero-shot transfer demonstrates the foundation model intent transfers (CoC, TLC, NC)",
            "But geometry doesn't transfer cleanly without fine-tuning",
            "Closed-loop is the right benchmark for measuring whether RL post-training fixes the geometry",
        ]),
    ]

    for section, points in findings:
        p = tf.add_paragraph()
        p.text = section
        p.font.size = Pt(15)
        p.font.bold = True
        for pt in points:
            p2 = tf.add_paragraph()
            p2.text = f"   - {pt}"
            p2.font.size = Pt(11)
        p3 = tf.add_paragraph()
        p3.text = ""

    prs.save(str(PPTX_PATH))
    print(f"\nPowerPoint saved: {PPTX_PATH}")
    print(f"Total slides: {len(prs.slides)}")


if __name__ == "__main__":
    main()
