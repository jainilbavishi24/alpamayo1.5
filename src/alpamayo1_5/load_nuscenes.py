"""Load nuScenes data for Alpamayo-1.5 inference.

Mirrors the interface of load_physical_aiavdataset.py but reads from the
nuScenes temporal pkl (nuscenes_infos_temporal_val.pkl).

Key differences vs. physical_ai_av:
  - nuScenes is 2 Hz; we interpolate to 10 Hz (CubicSpline + Slerp)
  - ego poses are in GLOBAL frame → converted to ego-centric at t0
  - 6 cameras mapped to Alpamayo-1.5 slots:
      slot 0 (index 0) Front left camera  ← CAM_FRONT_LEFT
      slot 1 (index 1) Front camera       ← CAM_FRONT
      slot 2 (index 2) Front right camera ← CAM_FRONT_RIGHT
      slot 3 (index 3) Rear left camera   ← CAM_BACK_LEFT
      slot 4 (index 4) Rear camera        ← CAM_BACK
      slot 5 (index 5) Rear right camera  ← CAM_BACK_RIGHT
      (no tele camera in nuScenes - slot 6 skipped)
  - Quaternion format in pkl: [w, x, y, z]; scipy needs [x, y, z, w]
"""

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

# ── Constants ─────────────────────────────────────────────────────────────────
NUSCENES_ROOT = Path("/scratch2/autodp/nuscenes")
PKL_VAL       = NUSCENES_ROOT / "nuscenes_infos_temporal_val.pkl"
PKL_TRAIN     = NUSCENES_ROOT / "nuscenes_infos_temporal_train.pkl"

# nuScenes camera → Alpamayo-1.5 camera index (matches CAMERA_DISPLAY_NAMES in helper.py)
CAM_SLOT_MAP = [
    # ("CAM_FRONT_LEFT",  0),   # Front left camera
    ("CAM_FRONT",       1),   # Front camera
    # ("CAM_FRONT_RIGHT", 2),   # Front right camera
    # ("CAM_BACK_LEFT",   3),   # Rear left camera  - disabled, front 3 only
    # ("CAM_BACK",        4),   # Rear camera        - disabled, front 3 only
    # ("CAM_BACK_RIGHT",  5),   # Rear right camera  - disabled, front 3 only
    # slot 6 (Front telephoto) not available in nuScenes
]

NUM_HISTORY    = 16    # 1.6 s at 10 Hz
NUM_FUTURE     = 64    # 6.4 s at 10 Hz
DT             = 0.1   # seconds per step
NUM_CAM_FRAMES = 4     # temporal frames per camera


def _fix_path(raw: str) -> Path:
    """Replace ./data/nuscenes prefix with the actual local root."""
    return Path(raw.replace("./data/nuscenes", str(NUSCENES_ROOT)))


def load_nuscenes_scenes(pkl_path: str | Path = PKL_VAL) -> dict[str, list]:
    """Load pkl and return {scene_token: [frame_info, ...]} sorted by frame_idx."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    scenes: dict[str, list] = defaultdict(list)
    for info in data["infos"]:
        scenes[info["scene_token"]].append(info)
    for token in scenes:
        scenes[token].sort(key=lambda x: x["frame_idx"])
    return dict(scenes)


def valid_t0_indices(frames: list) -> list[int]:
    """Return frame indices that have enough history AND future keyframes.

    Requires:
      - At least 5 keyframes of history  (covers -2.5 s at 0.5 s gaps)
      - At least 14 keyframes of future  (covers +6.4 s at 0.5 s gaps + margin)
    """
    n = len(frames)
    return [i for i in range(5, n - 14)]


def load_nuscenes(
    scene_token: str,
    t0_frame_idx: int,
    scenes: dict[str, list] | None = None,
    pkl_path: str | Path = PKL_VAL,
) -> dict[str, Any]:
    """Load one nuScenes sample and return an Alpamayo-1.5-compatible data dict.

    Args:
        scene_token:   nuScenes scene token (key in the scenes dict).
        t0_frame_idx:  Frame index within the scene to use as t0.
        scenes:        Pre-loaded scenes dict (from load_nuscenes_scenes).
                       If None, loads from pkl_path.
        pkl_path:      Path to the temporal pkl file (used only if scenes=None).

    Returns:
        Dict with same keys as load_physical_aiavdataset:
          image_frames        (6, 4, 3, H, W)
          camera_indices      (6,)              - values [0,1,2,3,4,5]
          ego_history_xyz     (1, 1, 16, 3)
          ego_history_rot     (1, 1, 16, 3, 3)
          ego_future_xyz      (1, 1, 64, 3)
          ego_future_rot      (1, 1, 64, 3, 3)
          relative_timestamps (6, 4)
          absolute_timestamps (6, 4)
          t0_us               int
          scene_token         str
          frame_idx           int
    """
    if scenes is None:
        scenes = load_nuscenes_scenes(pkl_path)

    frames = scenes[scene_token]
    n = len(frames)

    if t0_frame_idx < 5 or t0_frame_idx > n - 15:
        raise ValueError(
            f"t0_frame_idx={t0_frame_idx} out of valid range [5, {n-15}] "
            f"for scene {scene_token[:8]} ({n} frames)"
        )

    t0_frame = frames[t0_frame_idx]
    t0_us    = int(t0_frame["timestamp"])

    # ── 1. Collect keyframes covering [-2.5s, +7s] around t0 ─────────────────
    lo     = max(0, t0_frame_idx - 5)
    hi     = min(n, t0_frame_idx + 15)
    window = frames[lo:hi]

    ts_abs  = np.array([f["timestamp"] for f in window], dtype=np.float64)
    ts_rel  = (ts_abs - t0_us) / 1e6   # seconds relative to t0

    trans_g = np.array([f["ego2global_translation"] for f in window])  # (N, 3)
    quats_g = np.array([f["ego2global_rotation"]    for f in window])  # (N, 4) [w,x,y,z]

    # scipy Rotation expects [x, y, z, w]
    rots_g = Rotation.from_quat(quats_g[:, [1, 2, 3, 0]])

    # ── 2. Build 10 Hz sample points ─────────────────────────────────────────
    history_ts = np.round(np.arange(-(NUM_HISTORY - 1) * DT, DT / 2, DT), 9)  # (16,)
    future_ts  = np.round(np.arange(DT, (NUM_FUTURE + 0.5) * DT, DT), 9)      # (64,)
    all_ts     = np.concatenate([history_ts, future_ts])                        # (80,)

    assert ts_rel[0]  <= history_ts[0],  f"Not enough history: ts_rel[0]={ts_rel[0]:.3f}"
    assert ts_rel[-1] >= future_ts[-1],  f"Not enough future: ts_rel[-1]={ts_rel[-1]:.3f}"

    # ── 3. Interpolate ────────────────────────────────────────────────────────
    cs           = CubicSpline(ts_rel, trans_g)
    slerp        = Slerp(ts_rel, rots_g)
    trans_interp = cs(all_ts)      # (80, 3)
    rots_interp  = slerp(all_ts)  # (80,) Rotation

    # ── 4. Convert global → ego-centric at t0 ────────────────────────────────
    t0_pos     = trans_interp[NUM_HISTORY - 1]
    t0_rot     = rots_interp[NUM_HISTORY - 1]
    t0_rot_inv = t0_rot.inv()

    xyz_local  = t0_rot_inv.apply(trans_interp - t0_pos)  # (80, 3)
    rots_local = t0_rot_inv * rots_interp                  # (80,) Rotation

    ego_history_xyz_local = xyz_local[:NUM_HISTORY]                    # (16, 3)
    ego_future_xyz_local  = xyz_local[NUM_HISTORY:]                    # (64, 3)
    ego_history_rot_local = rots_local[:NUM_HISTORY].as_matrix()       # (16, 3, 3)
    ego_future_rot_local  = rots_local[NUM_HISTORY:].as_matrix()       # (64, 3, 3)

    # ── 5. Build tensors ──────────────────────────────────────────────────────
    ego_history_xyz = torch.from_numpy(ego_history_xyz_local).float().unsqueeze(0).unsqueeze(0)
    ego_history_rot = torch.from_numpy(ego_history_rot_local).float().unsqueeze(0).unsqueeze(0)
    ego_future_xyz  = torch.from_numpy(ego_future_xyz_local ).float().unsqueeze(0).unsqueeze(0)
    ego_future_rot  = torch.from_numpy(ego_future_rot_local ).float().unsqueeze(0).unsqueeze(0)

    # ── 6. Load camera images ─────────────────────────────────────────────────
    # 4 temporal frames: t0-1.5s, t0-1.0s, t0-0.5s, t0
    temporal_indices = [
        max(0, t0_frame_idx - 3),
        max(0, t0_frame_idx - 2),
        max(0, t0_frame_idx - 1),
        t0_frame_idx,
    ]

    image_frames_list   = []
    camera_indices_list = []
    abs_timestamps_list = []

    for cam_name, cam_idx in CAM_SLOT_MAP:
        slot_frames = []
        slot_ts     = []
        for fi in temporal_indices:
            f      = frames[fi]
            path   = _fix_path(f["cams"][cam_name]["data_path"])
            img    = Image.open(path).convert("RGB")
            arr    = np.array(img, dtype=np.uint8)
            tensor = torch.from_numpy(arr).permute(2, 0, 1)   # (3, H, W)
            slot_frames.append(tensor)
            slot_ts.append(f["cams"][cam_name]["timestamp"])

        image_frames_list.append(torch.stack(slot_frames, dim=0))   # (4, 3, H, W)
        camera_indices_list.append(cam_idx)
        abs_timestamps_list.append(torch.tensor(slot_ts, dtype=torch.int64))

    image_frames   = torch.stack(image_frames_list, dim=0)      # (6, 4, 3, H, W)
    camera_indices = torch.tensor(camera_indices_list, dtype=torch.int64)  # (6,)
    all_abs_ts     = torch.stack(abs_timestamps_list, dim=0)    # (6, 4)

    cam_tmin      = all_abs_ts.min()
    relative_ts   = (all_abs_ts - cam_tmin).float() * 1e-6      # (6, 4)

    return {
        "image_frames":        image_frames,        # (6, 4, 3, H, W)
        "camera_indices":      camera_indices,      # (6,) = [0,1,2,3,4,5]
        "ego_history_xyz":     ego_history_xyz,     # (1, 1, 16, 3)
        "ego_history_rot":     ego_history_rot,     # (1, 1, 16, 3, 3)
        "ego_future_xyz":      ego_future_xyz,      # (1, 1, 64, 3)
        "ego_future_rot":      ego_future_rot,      # (1, 1, 64, 3, 3)
        "relative_timestamps": relative_ts,         # (6, 4)
        "absolute_timestamps": all_abs_ts,          # (6, 4)
        "t0_us":               t0_us,
        "scene_token":         scene_token,
        "frame_idx":           t0_frame_idx,
    }
