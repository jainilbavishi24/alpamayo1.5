"""Check closed-loop (warmup_two_stage) evaluation results."""

import pandas as pd
import numpy as np
from pathlib import Path
import glob

EXP_ROOT = Path("/fast_scratch/autodp/navsim_workspace/exp/alpamayo_1_5_closed_loop")

csvs = sorted(
    glob.glob(str(EXP_ROOT / "incremental_*.csv")) +
    glob.glob(str(EXP_ROOT / "*" / "incremental_*.csv"))
)

print("=" * 70)
print("  ALPAMAYO 1.5 - CLOSED-LOOP (warmup_two_stage)")
print("=" * 70)

if not csvs:
    print("\n  No results yet - checkpoint saves every 100 scenarios.")
    print("  Stage 1 has 16 scenarios + Stage 2 has 204 = 220 total.")
    exit()

# Load most recent CSV
csv_path = csvs[-1]
print(f"\n  Loaded: {csv_path}")

df = pd.read_csv(csv_path).drop_duplicates(subset="token", keep="last")
total = len(df)
valid = df[df["valid"] == True]
print(f"  Total: {total}, Valid: {len(valid)}, Failed: {total - len(valid)}")

# Stage breakdown
if "frame_type" in df.columns:
    print(f"\n  Stage breakdown:")
    for ft, group in df.groupby("frame_type"):
        v = group[group["valid"] == True]
        print(f"    {ft}: {len(group)} total, {len(v)} valid")

print(f"\n{'=' * 70}")
print(f"  {'Metric':<35} {'Alpamayo':>10}")
print(f"{'=' * 70}")

metrics = {
    "PDMS (overall)":              "pdm_score",
    "No At-fault Collisions (NC)": "no_at_fault_collisions",
    "Drivable Area Compliance (DAC)": "drivable_area_compliance",
    "Driving Direction (DDC)":     "driving_direction_compliance",
    "Traffic Light (TLC)":         "traffic_light_compliance",
    "Ego Progress (EP)":           "ego_progress",
    "Time to Collision (TTC)":     "time_to_collision_within_bound",
    "Lane Keeping (LK)":           "lane_keeping",
    "Comfort (C)":                 "history_comfort",
}

for metric_name, col in metrics.items():
    if col in valid.columns:
        val = valid[col].mean() * 100
        print(f"  {metric_name:<35} {val:>9.1f}%")

print(f"{'=' * 70}")

# Stage-by-stage breakdown
if "frame_type" in df.columns and df["frame_type"].nunique() > 1:
    print(f"\nPer-stage PDMS:")
    for ft, group in df.groupby("frame_type"):
        v = group[group["valid"] == True]
        if len(v) > 0:
            print(f"  {ft}: PDMS={v['pdm_score'].mean()*100:.1f} ({len(v)} scenarios)")

# Distribution
if "pdm_score" in valid.columns:
    scores = valid["pdm_score"]
    print(f"\nPDMS Distribution:")
    print(f"  Mean:   {scores.mean()*100:.1f}")
    print(f"  Median: {scores.median()*100:.1f}")
    print(f"  Min:    {scores.min()*100:.1f}")
    print(f"  Max:    {scores.max()*100:.1f}")
