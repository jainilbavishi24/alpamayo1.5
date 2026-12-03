# Alpamayo 1.5 + NAVSIM Integration Plan

## Status: VERIFIED against actual GoalFlow + Alpamayo 1.5 source code (April 2026)

---

## 0. Corrections to the PDF Reference Document

The PDF has several errors that would cause bugs:

| PDF Claim | Actual Code | Impact |
|-----------|-------------|--------|
| Calls `model.sample_trajectories_from_data_with_vlm_rollout(camera_frames=..., egomotion_history=..., navigation_command=...)` | Actual API takes a single `data` dict with keys `tokenized_data`, `ego_history_xyz`, `ego_history_rot` | **Won't run at all** |
| "NAVSIM expects 40 waypoints at 10Hz" | NAVSIM expects **8 waypoints at 2Hz** (0.5s interval). `Trajectory(poses=(8,3), trajectory_sampling=TrajectorySampling(time_horizon=4.0, interval_length=0.5))` | Wrong output shape |
| Uses `Alpamayo15Model` class | Actual class is `Alpamayo1_5` from `alpamayo1_5.models.alpamayo1_5` | Import error |
| "Inference time ~100ms" | Measured at **~2000ms** (2s per frame) | Underestimates by 20x |
| Feature builder directly passes images to model | Must go through `helper.create_message()` → `processor.apply_chat_template()` tokenization pipeline | Missing entire tokenization step |

---

## 1. Architecture Overview

```
NAVSIM AgentInput                    Alpamayo 1.5
===================                  ============
8 cameras (PIL/np)                   (N_cam, 4_frames, 3, H, W) tensor
  + cam_f0, cam_l0, cam_r0...         + camera_indices mapping
                                       + tokenized via Qwen3-VL processor
                                    
4 ego_statuses (2Hz)                 ego_history_xyz (1, 1, 16, 3) @ 10Hz
  [x, y, heading, vx, vy, ax, ay]   ego_history_rot (1, 1, 16, 3, 3)
                                    
driving_command (0/1/2)              nav_text string (optional)
                                    
───────────────────────────────────────────────────────────
                                    
Output needed by NAVSIM:             Alpamayo output:
  Trajectory.poses = (8, 3)            pred_xyz = (1, 1, 6, 64, 3)
  [x, y, heading] @ 2Hz, 4s           pred_rot = (1, 1, 6, 64, 3, 3)
                                       CoC text (6 strings)
                                       64 waypoints @ 10Hz, 6.4s
```

---

## 2. Data Conversion Details

### 2A. Camera Mapping

NAVSIM's SensorConfig has these camera fields (verified from `navsim/common/dataclasses.py`):
`cam_f0, cam_l0, cam_l1, cam_l2, cam_r0, cam_r1, cam_r2, cam_b0`

**NOTE:** The PDF incorrectly uses `cam_bl0, cam_br0, cam_fl0, cam_fr0` - these DO NOT EXIST in NAVSIM.

```
NAVSIM Camera    →  Alpamayo camera_index  →  Display Name
─────────────────────────────────────────────────────────
cam_l0  (left front)     0                    "Front left camera"
cam_f0  (front center)   1                    "Front camera"
cam_r0  (right front)    2                    "Front right camera"
cam_l2  (left rear)      3                    "Rear left camera"
cam_b0  (rear center)    4                    "Rear camera"
cam_r2  (right rear)     5                    "Rear right camera"
cam_l1  (left side)      - skip (no Alpamayo equivalent)
cam_r1  (right side)     - skip (no Alpamayo equivalent)
```

**Decision:** Use 6 cameras: cam_l0→0, cam_f0→1, cam_r0→2, cam_l2→3, cam_b0→4, cam_r2→5.
Skip cam_l1 and cam_r1 (side cameras, no Alpamayo equivalent).

**Camera image access pattern** (verified from GoalFlow code):
```python
# CORRECT way to access camera images:
cameras = agent_input.cameras[-1]           # Cameras object for current frame
front_img = cameras.cam_f0.image            # numpy array (H, W, 3)
# NOTE: Type hint says float32, but images are actually loaded as UINT8 from PIL
# You must convert: torch.from_numpy(img).float() / 255.0 or use transforms.ToTensor()
# NOT agent_input.cameras[-1]["cam_f0"] - it's attribute access, not dict
```

**Temporal frames:** NAVSIM is 2Hz. Alpamayo wants 4 temporal frames per camera.
- SensorConfig uses iteration indices `[0, 1, 2, 3]` where 3 = current frame
  (GoalFlow uses `SensorConfig.build_all_sensors(include=[3])` for current-only)
- To get 4 frames: set `cam_f0=[0, 1, 2, 3]` which gives 4 frames at 0.5s intervals
- Alpamayo was trained with 4 frames at 10Hz (0.3s span), so timing differs
- **Recommended approach:** Use current frame only `[3]` and duplicate 4 times.
  This avoids temporal mismatch and is simpler. Can experiment with real history later.

### 2B. Ego History: 2Hz → 10Hz Interpolation

NAVSIM provides 4 ego_statuses at 2Hz: `[t-1.5s, t-1.0s, t-0.5s, t0]`
Alpamayo needs 16 steps at 10Hz: `[t-1.5s, t-1.4s, ..., t-0.1s, t0]`

```python
# NAVSIM ego_statuses are in LOCAL frame (relative to current ego)
# ego_status.ego_pose is a PLAIN NUMPY ARRAY [x, y, heading] (np.float32)
# ego_status.ego_velocity is a numpy array [vx, vy] (np.float32)
# ego_status.ego_acceleration is a numpy array [ax, ay] (np.float32)
# ego_status.driving_command is a numpy array [cmd] (np.int)
# Access: ego_status.ego_pose[0] for x, [1] for y, [2] for heading
# NOT ego_status.ego_pose.x - it's a plain ndarray, not a named object!

# Step 1: Extract 4 poses at 2Hz
poses_2hz = np.array([es.ego_pose for es in agent_input.ego_statuses])
# Shape: (4, 3) - each row is [x, y, heading]
# Times: [-1.5, -1.0, -0.5, 0.0] (4 frames at 2Hz)

# Step 2: Cubic spline interpolation → 16 points at 10Hz
from scipy.interpolate import CubicSpline
t_2hz = np.array([-1.5, -1.0, -0.5, 0.0])
t_10hz = np.linspace(-1.5, 0.0, 16)  # 16 points covering 1.5s
cs_x = CubicSpline(t_2hz, poses_2hz[:, 0])
cs_y = CubicSpline(t_2hz, poses_2hz[:, 1])
xyz_10hz = np.stack([cs_x(t_10hz), cs_y(t_10hz), np.zeros(16)], axis=-1)
# Shape: (16, 3) - z is 0 (2D driving)

# Step 3: Build rotation matrices from heading
from scipy.spatial.transform import Rotation, Slerp
headings_2hz = poses_2hz[:, 2]

# Edge case: if all headings are identical (e.g., going perfectly straight),
# Slerp can fail or produce NaN. Guard against this:
if np.allclose(headings_2hz, headings_2hz[0], atol=1e-6):
    # All same heading - just tile the rotation matrix
    rot_single = Rotation.from_euler('z', headings_2hz[0]).as_matrix()
    rots_10hz = np.tile(rot_single, (16, 1, 1))  # (16, 3, 3)
else:
    rots_2hz = Rotation.from_euler('z', headings_2hz)
    slerp = Slerp(t_2hz, rots_2hz)
    rots_10hz = slerp(t_10hz).as_matrix()
# Shape: (16, 3, 3)

# Step 4: Convert to Alpamayo format
ego_history_xyz = torch.from_numpy(xyz_10hz).float().unsqueeze(0).unsqueeze(0)  # (1,1,16,3)
ego_history_rot = torch.from_numpy(rots_10hz).float().unsqueeze(0).unsqueeze(0) # (1,1,16,3,3)
```

**Important:** NAVSIM's local frame has ego at origin with heading=0 at the CURRENT frame.
Alpamayo's local frame has ego at origin with heading=0 at t0 (same thing). Compatible!

### 2C. Navigation Command → Nav Text

```python
# driving_command is a numpy array, access the scalar value:
cmd = int(agent_input.ego_statuses[-1].driving_command)

DRIVING_CMD_TO_NAV = {
    0: "Turn left",
    1: "Continue straight ahead", 
    2: "Turn right",
    3: None,  # unknown/unset
}
nav_text = DRIVING_CMD_TO_NAV.get(cmd, None)
```

### 2D. Output: Alpamayo (64wp@10Hz) → NAVSIM (8wp@2Hz)

```python
# Alpamayo output: pred_xyz shape (1, 1, 6, 64, 3) - 6 samples, 64 waypoints at 10Hz

# Step 1: Select best trajectory from 6 samples
# Option A: Pick the one closest to mean (most representative)
mean_traj = pred_xyz[0, 0].mean(dim=0)  # (64, 3)
dists = (pred_xyz[0, 0] - mean_traj).norm(dim=-1).mean(dim=-1)  # (6,)
best_idx = dists.argmin()
best_traj = pred_xyz[0, 0, best_idx]  # (64, 3)

# Step 2: Subsample to 2Hz (every 5th point, starting at 0.5s)
# Alpamayo waypoints: t=0.1, 0.2, ..., 6.4s (indices 0..63)
# NAVSIM wants: t=0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0s
# That's indices: 4, 9, 14, 19, 24, 29, 34, 39
navsim_indices = [4, 9, 14, 19, 24, 29, 34, 39]
traj_2hz = best_traj[navsim_indices]  # (8, 3)

# Step 3: Extract heading from rotation or compute from positions
# If using pred_rot:
best_rot = pred_rot[0, 0, best_idx, navsim_indices]  # (8, 3, 3)
headings = torch.atan2(best_rot[:, 1, 0], best_rot[:, 0, 0])  # yaw from SO(3)

# Step 4: Build NAVSIM poses
poses = np.column_stack([
    traj_2hz[:, 0].cpu().numpy(),  # x
    traj_2hz[:, 1].cpu().numpy(),  # y
    headings.cpu().numpy(),         # heading
])  # (8, 3)

return Trajectory(poses=poses)  # Uses default TrajectorySampling(4.0, 0.5)
```

---

## 3. File Structure to Create

```
navsim/agents/alpamayo/
├── __init__.py
├── alpamayo_agent.py          # AbstractAgent subclass (main entry point)
├── alpamayo_features.py       # Feature builder (NAVSIM → Alpamayo conversion)
├── alpamayo_config.py         # Configuration dataclass

navsim/planning/script/config/common/agent/
└── alpamayo_agent.yaml        # Hydra config registration

scripts/evaluation/
└── run_alpamayo_eval.sh       # Evaluation shell script
```

---

## 4. Implementation: File by File

### 4A. `alpamayo_config.py`

```python
from dataclasses import dataclass, field

@dataclass
class AlpamayoNavsimConfig:
    # Model
    model_name: str = "nvidia/Alpamayo-1.5-10B"
    model_dtype: str = "bfloat16"
    
    # Inference
    num_traj_samples: int = 6
    top_p: float = 0.98
    temperature: float = 0.6
    max_generation_length: int = 256
    use_navigation: bool = True
    
    # Trajectory selection
    selection_strategy: str = "closest_to_mean"  # or "first", "random"
    
    # Camera settings
    use_rear_cameras: bool = True   # Use all 6 cameras vs front 3 only
    num_temporal_frames: int = 1    # How many NAVSIM history frames per camera
```

### 4B. `alpamayo_features.py`

This is the **critical** conversion layer. Must handle:
1. Camera images: NAVSIM format → Alpamayo tensor + tokenization
2. Ego history: 2Hz poses → 10Hz xyz + rotation matrices
3. Navigation: driving_command integer → nav_text string

```python
class AlpamayoFeatureBuilder(AbstractFeatureBuilder):
    def get_unique_name(self) -> str:
        return "alpamayo_features"
    
    def compute_features(self, agent_input, scene=None) -> dict:
        # 1. Build camera tensor: (N_cams, num_frames, 3, H, W)
        # 2. Build camera_indices: (N_cams,)
        # 3. Interpolate ego history: 2Hz→10Hz → (1,1,16,3) xyz + (1,1,16,3,3) rot
        # 4. Map driving_command → nav_text string
        # 5. Run helper.create_message() → processor.apply_chat_template()
        # 6. Return dict with tokenized_data, ego_history_xyz, ego_history_rot, nav_text
        ...
```

### 4C. `alpamayo_agent.py`

```python
class AlpamayoNavsimAgent(AbstractAgent):
    def __init__(self, config, checkpoint_path=None):
        super().__init__()
        self.config = config
        self.checkpoint_path = checkpoint_path
        self._model = None
        self._processor = None
    
    def name(self) -> str:
        return "alpamayo_1_5"
    
    def initialize(self):
        # Load Alpamayo 1.5 from HuggingFace
        self._model = Alpamayo1_5.from_pretrained(
            self.config.model_name, dtype=torch.bfloat16
        ).to("cuda").eval()
        self._processor = helper.get_processor(self._model.tokenizer)
    
    def get_sensor_config(self) -> SensorConfig:
        # Request cameras at current frame only (iteration index 3 = last frame)
        # NAVSIM SensorConfig fields: cam_f0, cam_l0, cam_l1, cam_l2, cam_r0, cam_r1, cam_r2, cam_b0, lidar_pc
        # NOTE: cam_bl0, cam_br0, cam_fl0, cam_fr0 DO NOT EXIST (PDF error)
        cur = [3]  # iteration 3 = current/latest frame
        return SensorConfig(
            cam_f0=cur,      # front center → Alpamayo idx 1
            cam_l0=cur,      # left front   → Alpamayo idx 0
            cam_r0=cur,      # right front  → Alpamayo idx 2
            cam_b0=cur,      # rear center  → Alpamayo idx 4
            cam_l1=False,    # left side    → skip (no Alpamayo equivalent)
            cam_l2=cur,      # left rear    → Alpamayo idx 3
            cam_r1=False,    # right side   → skip
            cam_r2=cur,      # right rear   → Alpamayo idx 5
            lidar_pc=False,  # Alpamayo is camera-only
        )
    
    def compute_trajectory(self, agent_input, scene=None, token=None) -> Trajectory:
        # We MUST override compute_trajectory() directly instead of using forward().
        # Reason: the base class does `{k: v.unsqueeze(0) for k, v in features.items()}`
        # which would break on our non-tensor values (tokenized_data is a nested dict,
        # messages is a list of dicts). Also, Alpamayo's tokenization needs the model's
        # tokenizer which is only available after initialize(), creating a circular
        # dependency with the feature_builder pattern.
        
        # 1. Convert NAVSIM data → Alpamayo format
        features = self._build_alpamayo_inputs(agent_input)
        
        # 2. Run Alpamayo inference
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred_xyz, pred_rot = self._model.sample_trajectories_from_data_with_vlm_rollout(
                data=features,
                num_traj_samples=self.config.num_traj_samples,
                top_p=self.config.top_p,
                temperature=self.config.temperature,
                max_generation_length=self.config.max_generation_length,
            )
        
        # 3. Select best trajectory & convert to NAVSIM format
        poses = self._to_navsim_trajectory(pred_xyz, pred_rot)
        return Trajectory(poses=poses)
    
    def _build_alpamayo_inputs(self, agent_input) -> dict:
        # Camera extraction + ego interpolation + tokenization
        ...
    
    def _to_navsim_trajectory(self, pred_xyz, pred_rot) -> np.ndarray:
        # Select best of 6 samples, subsample 10Hz→2Hz, truncate to 4s
        # Returns (8, 3) numpy array [x, y, heading]
        ...
```

### 4D. Hydra Config YAML

```yaml
# navsim/planning/script/config/common/agent/alpamayo_agent.yaml
_target_: navsim.agents.alpamayo.alpamayo_agent.AlpamayoNavsimAgent
_convert_: 'all'

config:
  _target_: navsim.agents.alpamayo.alpamayo_config.AlpamayoNavsimConfig
  model_name: "nvidia/Alpamayo-1.5-10B"
  model_dtype: "bfloat16"
  num_traj_samples: 6
  use_navigation: true
  use_rear_cameras: true
  num_temporal_frames: 1

checkpoint_path: null
```

---

## 5. Step-by-Step Implementation Order

### Phase 1: Environment Setup
1. Clone GoalFlow repo (it includes full NAVSIM framework): `git clone https://github.com/YvanYin/GoalFlow`
2. Install NAVSIM dependencies per `docs/install.md`
3. Download OpenScene dataset (mini split first - much smaller)
4. Install Alpamayo 1.5 in the same env: `pip install -e /path/to/alpamayo1.5`
5. Verify GoalFlow's own evaluation runs (confirms NAVSIM setup is correct)

### Phase 2: Minimal Agent (no cameras, ego-only)
1. Create the 4 files in `navsim/agents/alpamayo/`
2. Start with a **dummy agent** that returns a constant-velocity trajectory (straight line)
3. Run NAVSIM evaluation with the dummy agent to confirm the plumbing works
4. Verify you get a PDMS score (even if bad)

### Phase 3: Full Alpamayo Integration
1. Implement camera extraction and mapping
2. Implement ego history 2Hz→10Hz interpolation
3. Implement the full tokenization pipeline (create_message → apply_chat_template)
4. Implement trajectory selection + format conversion
5. Run on mini split - expect ~2s/frame, 12k frames ≈ 7 hours for full eval

### Phase 4: Optimization & Tuning
1. Test with/without navigation text conditioning
2. Test with CFG variant (`sample_trajectories_from_data_with_vlm_rollout_cfg_nav`)
3. Try different trajectory selection strategies (closest-to-mean vs first sample)
4. Profile GPU memory and speed
5. Run on full navtest split

---

## 6. Verified NAVSIM Data Types (from actual GoalFlow source)

These are the EXACT types and access patterns - verified against running code:

```python
# ── EgoStatus (navsim/common/dataclasses.py) ──
# All fields are PLAIN numpy arrays, NOT named objects
ego = agent_input.ego_statuses[-1]      # Latest frame (current)
ego.ego_pose                            # np.float32 array [x, y, heading]
ego.ego_velocity                        # np.float32 array [vx, vy]
ego.ego_acceleration                    # np.float32 array [ax, ay]
ego.driving_command                     # np.int array [cmd]  (0=L, 1=S, 2=R)
ego.in_global_frame                     # bool - False for AgentInput (LOCAL frame)

# ── Camera images (navsim/common/dataclasses.py) ──
# Cameras is a dataclass with named attributes, NOT a dict
cameras = agent_input.cameras[-1]       # Cameras object for latest frame
cameras.cam_f0.image                    # np.float32 array (H, W, 3) - front
cameras.cam_l0.image                    # left front
cameras.cam_r0.image                    # right front
cameras.cam_b0.image                    # rear
cameras.cam_l2.image                    # left rear
cameras.cam_r2.image                    # right rear
# Each Camera also has: sensor2lidar_rotation, sensor2lidar_translation, intrinsics, distortion

# ── Trajectory output (navsim/common/dataclasses.py) ──
# poses must be np.float32 (or float64) array of shape (8, 3) = [x, y, heading]
Trajectory(poses=np.array(..., dtype=np.float32))
# Default TrajectorySampling: time_horizon=4.0, interval_length=0.5 → 8 poses

# ── SensorConfig ──
# Fields: cam_f0, cam_l0, cam_l1, cam_l2, cam_r0, cam_r1, cam_r2, cam_b0, lidar_pc
# Values: List[int] (iteration indices to load) or False (skip)
# GoalFlow uses: SensorConfig.build_all_sensors(include=[3])  → current frame only
```

---

## 7. Critical Gotchas

### 7A. Frame Convention
- NAVSIM ego poses in `AgentInput` are **LOCAL** (relative to current ego). Heading=0 means facing forward.
- Alpamayo expects ego_history in ego frame at t0. Position (0,0,0) at t0, heading 0 at t0.
- These ARE compatible, but verify: NAVSIM's ego_statuses[0] is oldest, ego_statuses[-1] is current (t0).

### 7B. NAVSIM's AbstractAgent.compute_trajectory() signature
```python
def compute_trajectory(self, agent_input: AgentInput, scene: Scene, token=None) -> Trajectory
```
The `scene` parameter is available during evaluation. During test-time submission, only `agent_input` is available. Our agent should work with `agent_input` only.

### 7C. Model Loading in initialize()
The model is 10B params, ~22GB in bfloat16. NAVSIM calls `initialize()` once before running all scenarios. The model stays on GPU for the entire evaluation.

### 7D. Tokenizer Caching
The `processor.apply_chat_template()` call is CPU-bound and takes ~50ms. For 12k scenarios this adds ~10 minutes. Not a bottleneck compared to the 2s/frame GPU inference.

### 7E. GoalFlow Uses Trajectory of Length 11 (5.5s)
GoalFlow's config sets `time_horizon=5.5, interval_length=0.5` giving 11 poses. But NAVSIM's default Trajectory expects 8 poses (4s). The extra poses are used during training for auxiliary loss but the output Trajectory is still 8 poses. Alpamayo can just output the standard 8 poses.

### 7F. Batch Size
NAVSIM calls `compute_trajectory()` one scenario at a time. No batching. This is fine for Alpamayo (B=1 inference).

---

### 7G. Delta Tokenizer Bounds
Alpamayo's DeltaTrajectoryTokenizer encodes ego history as consecutive position deltas
(each step minus the previous). Deltas are clipped to `[-4, 4]` m for x/y and `[-10, 10]` for z.
At 10Hz with typical driving speeds (0-120km/h), max delta per step = 3.33m - well within bounds.
If interpolation produces wild values (e.g., due to bad spline extrapolation), tokens will clip silently.

### 7H. Alpamayo pred_xyz is Relative to t0
Verified: `action_to_traj()` starts integration at `(0, 0, z_t0)` with `initial_yaw=0`.
So `pred_xyz[..., 0, :]` is approximately `(0, 0, 0)` (first future step, small displacement).
This matches NAVSIM's local frame where ego at t0 is the origin. No frame transform needed.

### 7I. so3_to_yaw Supports Batched Input
`so3_to_yaw_torch(rot_mat)` handles arbitrary batch dims: input `[..., 3, 3]` → output `[...]`.
Safe to pass `(8, 3, 3)` and get `(8,)` headings.

---

## 8. GPU Requirements

| Component | VRAM |
|-----------|------|
| Alpamayo 1.5 weights (bfloat16) | 21.7 GB |
| Peak during inference | 23.2 GB |
| NAVSIM overhead | <1 GB |
| **Total needed** | **~24 GB** |

Minimum: 1x A100 40GB (comfortable) or RTX 4090 24GB (tight)

---

## 9. Expected Timeline

| Phase | Time | Notes |
|-------|------|-------|
| Environment setup | 1 day | Download OpenScene is the bottleneck |
| Dummy agent (plumbing test) | 0.5 day | Copy GoalFlow pattern |
| Full integration | 2-3 days | Camera mapping + ego interp + tokenization |
| Mini-split evaluation | ~1 hour | ~500 scenarios × 2s each |
| Full navtest evaluation | ~7 hours | 12k scenarios × 2s each |
| Tuning & debugging | 1-2 days | Nav conditioning, trajectory selection |

---

## 10. What Success Looks Like

- PDMS score on navtest split (GoalFlow gets 90.3, human gets 94.8)
- Alpamayo should score competitively given its 10B parameter size and reasoning
- Key sub-metrics to watch: **SDAC** (drivable area) and **SNC** (no collisions) - these are safety gates
- If SDAC is low: trajectory going off-road → check coordinate frame conversion
- If SNC is low: collisions → check trajectory selection strategy
- If SEP is low: not enough forward progress → check trajectory is not all zeros

---

## 11. After Integration: Deep-RL Fine-tuning Path

Once NAVSIM evaluation works:
1. Use NAVSIM's PDMS as reward signal
2. GRPO (Group Relative Policy Optimization) - same as Alpamayo's own training
3. Generate K trajectories per scenario → score each → reinforce the better ones
4. Focus on freezing VLM + training diffusion head (LoRA on VLM optional)
5. This requires training code that doesn't exist in Alpamayo's released repo - must build
