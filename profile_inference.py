"""
Profile GPU memory and latency for one Alpamayo-1.5 inference call.

Run:
    cd /home/AutoDP/jainil.bavishi/alpamayo1.5
    CUDA_VISIBLE_DEVICES=1 HF_HOME=/scratch3/jainil.bavishi/hf_cache \
        python -u profile_inference.py
"""

import sys, time
sys.path.insert(0, "src")

import torch
import numpy as np
from alpamayo1_5 import helper
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo1_5.load_nuscenes import load_nuscenes_scenes, load_nuscenes, PKL_VAL

MODEL_ID = "nvidia/Alpamayo-1.5-10B"
NUM_TRAJ  = 6
WARMUP    = 2
REPEATS   = 5

# ── helpers ──────────────────────────────────────────────────────────────────
def mem_mb():
    return torch.cuda.memory_allocated() / 1e6

def peak_mb():
    return torch.cuda.max_memory_allocated() / 1e6

def reset_peak():
    torch.cuda.reset_peak_memory_stats()

# ── load model ────────────────────────────────────────────────────────────────
print("Loading model…")
model     = Alpamayo1_5.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")
processor = helper.get_processor(model.tokenizer)
print(f"Model loaded.  GPU after load: {mem_mb():.0f} MB  ({mem_mb()/1024:.2f} GB)\n")

# ── load one nuScenes frame ───────────────────────────────────────────────────
scenes = load_nuscenes_scenes(PKL_VAL)
SCENE  = "325cef682f064c55a255f2625c533b75"
data   = load_nuscenes(SCENE, 10, scenes, PKL_VAL)

messages = helper.create_message(
    data["image_frames"].flatten(0, 1),
    camera_indices=data["camera_indices"],
    num_frames_per_camera=4,
    nav_text="Turn right",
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

print(f"Input token count: {inputs['input_ids'].shape[1]}")
print(f"GPU before inference: {mem_mb():.0f} MB  ({mem_mb()/1024:.2f} GB)\n")

# ── run inference ─────────────────────────────────────────────────────────────
def run_once():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs, top_p=0.98, temperature=0.6,
            num_traj_samples=NUM_TRAJ, max_generation_length=256, return_extra=True,
        )
    return pred_xyz

# warmup
print(f"Warming up ({WARMUP} runs)…")
for _ in range(WARMUP):
    run_once()
    torch.cuda.synchronize()

# timed runs
print(f"Profiling ({REPEATS} runs)…")
times = []
reset_peak()
for i in range(REPEATS):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_once()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    times.append(elapsed)
    print(f"  run {i+1}: {elapsed*1000:.1f} ms   peak so far: {peak_mb():.0f} MB")

# ── report ────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  ALPAMAYO-1.5  INFERENCE PROFILE")
print("="*55)
print(f"  Model weights (bfloat16):   {mem_mb()/1024:.2f} GB")
print(f"  Peak GPU during inference:  {peak_mb()/1024:.2f} GB")
print(f"  Overhead (activation etc):  {(peak_mb()-mem_mb())/1024:.2f} GB")
print(f"  Latency  mean:              {np.mean(times)*1000:.1f} ms")
print(f"  Latency  min:               {np.min(times)*1000:.1f} ms")
print(f"  Latency  max:               {np.max(times)*1000:.1f} ms")
print(f"  Effective FPS:              {1/np.mean(times):.2f}")
print("="*55)
print(f"\n  nuScenes is 2 Hz  → need < 500 ms per frame for real-time")
print(f"  NavSim   is 2 Hz  → need < 500 ms per frame for real-time")
hz_ok = np.mean(times) < 0.5
print(f"  Real-time feasible: {'YES' if hz_ok else 'NO (but ok for offline closed-loop)'}")
print("="*55)
