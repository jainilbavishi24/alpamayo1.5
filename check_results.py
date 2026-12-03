"""
Check Alpamayo 1.5 NAVSIM evaluation results (live or final).

Usage:
    source /scratch3/jainil.bavishi/ar1_5_venv/bin/activate
    python check_results.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import glob

# ── Find all incremental CSVs ──
EXP_ROOT = Path("/fast_scratch/autodp/navsim_workspace/exp")
# Check both stable path (parent dir) and timestamped subdirs
gpu0_csvs = sorted(
    glob.glob(str(EXP_ROOT / "alpamayo_1_5_gpu0" / "incremental_*.csv")) +
    glob.glob(str(EXP_ROOT / "alpamayo_1_5_gpu0" / "*" / "incremental_*.csv"))
)
gpu1_csvs = sorted(
    glob.glob(str(EXP_ROOT / "alpamayo_1_5_gpu1" / "incremental_*.csv")) +
    glob.glob(str(EXP_ROOT / "alpamayo_1_5_gpu1" / "*" / "incremental_*.csv"))
)
closed_loop_csvs = sorted(
    glob.glob(str(EXP_ROOT / "alpamayo_1_5_closed_loop" / "incremental_*.csv")) +
    glob.glob(str(EXP_ROOT / "alpamayo_1_5_closed_loop" / "*" / "incremental_*.csv"))
)
final_csvs = sorted(glob.glob(str(EXP_ROOT / "alpamayo_1_5_gpu*" / "*" / "*.csv")))

print("=" * 70)
print("  ALPAMAYO 1.5 - NAVSIM EVALUATION RESULTS")
print("=" * 70)

# ── Load all available CSVs ──
dfs = []
for csv_list, label in [(gpu0_csvs, "GPU 0"), (gpu1_csvs, "GPU 1")]:
    for csv_path in csv_list:
        try:
            df = pd.read_csv(csv_path)
            dfs.append(df)
            print(f"  Loaded {label}: {csv_path}")
            print(f"    Rows: {len(df)}, Valid: {len(df[df['valid']==True])}")
        except Exception as e:
            print(f"  Failed to load {csv_path}: {e}")

if not dfs:
    # Try final CSVs
    for csv_path in final_csvs:
        if "incremental" not in csv_path:
            try:
                df = pd.read_csv(csv_path)
                dfs.append(df)
                print(f"  Loaded final: {csv_path}")
            except:
                pass

if not dfs:
    print("\n  No result files found yet. Evaluation still running?")
    exit()

# ── Merge all results (deduplicate by token) ──
merged = pd.concat(dfs, ignore_index=True)
if "token" in merged.columns:
    merged = merged.drop_duplicates(subset="token", keep="last")

total = len(merged)
valid = merged[merged["valid"] == True]
failed = total - len(valid)

print(f"\n{'─' * 70}")
print(f"  Total scenarios:  {total}")
print(f"  Valid:            {len(valid)}  ({100*len(valid)/total:.1f}%)")
print(f"  Failed:           {failed}  ({100*failed/total:.1f}%)")
print(f"{'─' * 70}")

# ── Compute scores ──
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

# Reference scores
reference = {
    "GoalFlow":   {"PDMS (overall)": 90.3, "No At-fault Collisions (NC)": 98.4, "Drivable Area Compliance (DAC)": 98.3, "Ego Progress (EP)": 85.0, "Time to Collision (TTC)": 94.6, "Comfort (C)": 100.0},
    "TransFuser": {"PDMS (overall)": 84.0, "No At-fault Collisions (NC)": 97.7, "Drivable Area Compliance (DAC)": 92.8, "Ego Progress (EP)": 79.2, "Time to Collision (TTC)": 92.8, "Comfort (C)": 100.0},
    "Human":      {"PDMS (overall)": 94.8, "No At-fault Collisions (NC)": 100.0, "Drivable Area Compliance (DAC)": 100.0, "Ego Progress (EP)": 87.5, "Time to Collision (TTC)": 100.0, "Comfort (C)": 99.9},
}

print(f"\n{'=' * 70}")
print(f"  {'Metric':<35} {'Alpamayo':>10} {'GoalFlow':>10} {'TransFuser':>10} {'Human':>10}")
print(f"{'=' * 70}")

for metric_name, col in metrics.items():
    if col in valid.columns:
        val = valid[col].mean() * 100
    else:
        val = float("nan")

    gf = reference.get("GoalFlow", {}).get(metric_name, "")
    tf = reference.get("TransFuser", {}).get(metric_name, "")
    hm = reference.get("Human", {}).get(metric_name, "")

    gf_str = f"{gf:.1f}" if gf != "" else " - "
    tf_str = f"{tf:.1f}" if tf != "" else " - "
    hm_str = f"{hm:.1f}" if hm != "" else " - "

    print(f"  {metric_name:<35} {val:>9.1f}% {gf_str:>10} {tf_str:>10} {hm_str:>10}")

print(f"{'=' * 70}")
print(f"  Based on {len(valid)} valid scenarios out of {total} total")
print(f"  (full navtest has ~12,146 scenarios)")
print(f"{'=' * 70}")

# ── Score distribution ──
if "pdm_score" in valid.columns:
    scores = valid["pdm_score"]
    print(f"\n  PDMS Distribution:")
    print(f"    Mean:   {scores.mean()*100:.1f}")
    print(f"    Median: {scores.median()*100:.1f}")
    print(f"    Std:    {scores.std()*100:.1f}")
    print(f"    Min:    {scores.min()*100:.1f}")
    print(f"    Max:    {scores.max()*100:.1f}")

    # Bucket distribution
    print(f"\n  Score buckets:")
    for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]:
        count = ((scores*100 >= lo) & (scores*100 < hi)).sum()
        pct = 100 * count / len(scores)
        bar = "█" * int(pct / 2)
        print(f"    {lo:>3}-{hi:<3}: {count:>5} ({pct:>5.1f}%) {bar}")
    count_100 = (scores*100 >= 100).sum()
    print(f"    100   : {count_100:>5} ({100*count_100/len(scores):>5.1f}%)")
