"""SMPL-H 22-joint (default) and 52-joint skeleton topology, PyTorch3D row-major rot6d math,
AMASS <-> canonical coordinate bridge, analytical FK, and pelvis foot-grounding for UniPose.

No gated `SMPLH_NEUTRAL.npz` body model file is required: neutral T-pose rest joint offsets
in canonical `+Y` up, `+Z` forward, right-handed meters are defined analytically below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

SkeletonMode = Literal["smplh_22", "smplh_52"]
HandPoseMode = Literal["identity", "neutral_mean"]

FPS: float = 30.0
ROOT_IDX: int = 0

COORDINATE_SYSTEM: dict[str, object] = {
    "up_axis": "pos_y",
    "forward_axis": "pos_z",
    "handedness": "right",
    "units_to_metres": 1.0,
}

# Exact 52-joint SMPL-H hierarchy (first 22 joints are SMPL-H body joints used by UniPose).
SMPLH_52_JOINT_NAMES: tuple[str, ...] = (
    "Pelvis",
    "L_Hip",
    "R_Hip",
    "Spine1",
    "L_Knee",
    "R_Knee",
    "Spine2",
    "L_Ankle",
    "R_Ankle",
    "Spine3",
    "L_Foot",
    "R_Foot",
    "Neck",
    "L_Collar",
    "R_Collar",
    "Head",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
    "L_Index1",
    "L_Index2",
    "L_Index3",
    "L_Middle1",
    "L_Middle2",
    "L_Middle3",
    "L_Pinky1",
    "L_Pinky2",
    "L_Pinky3",
    "L_Ring1",
    "L_Ring2",
    "L_Ring3",
    "L_Thumb1",
    "L_Thumb2",
    "L_Thumb3",
    "R_Index1",
    "R_Index2",
    "R_Index3",
    "R_Middle1",
    "R_Middle2",
    "R_Middle3",
    "R_Pinky1",
    "R_Pinky2",
    "R_Pinky3",
    "R_Ring1",
    "R_Ring2",
    "R_Ring3",
    "R_Thumb1",
    "R_Thumb2",
    "R_Thumb3",
)

SMPLH_52_JOINT_PARENTS: tuple[int, ...] = (
    -1,  # 0: Pelvis
    0,   # 1: L_Hip
    0,   # 2: R_Hip
    0,   # 3: Spine1
    1,   # 4: L_Knee
    2,   # 5: R_Knee
    3,   # 6: Spine2
    4,   # 7: L_Ankle
    5,   # 8: R_Ankle
    6,   # 9: Spine3
    7,   # 10: L_Foot
    8,   # 11: R_Foot
    9,   # 12: Neck
    9,   # 13: L_Collar
    9,   # 14: R_Collar
    12,  # 15: Head
    13,  # 16: L_Shoulder
    14,  # 17: R_Shoulder
    16,  # 18: L_Elbow
    17,  # 19: R_Elbow
    18,  # 20: L_Wrist
    19,  # 21: R_Wrist
    20,  # 22: L_Index1
    22,  # 23: L_Index2
    23,  # 24: L_Index3
    20,  # 25: L_Middle1
    25,  # 26: L_Middle2
    26,  # 27: L_Middle3
    20,  # 28: L_Pinky1
    28,  # 29: L_Pinky2
    29,  # 30: L_Pinky3
    20,  # 31: L_Ring1
    31,  # 32: L_Ring2
    32,  # 33: L_Ring3
    20,  # 34: L_Thumb1
    34,  # 35: L_Thumb2
    35,  # 36: L_Thumb3
    21,  # 37: R_Index1
    37,  # 38: R_Index2
    38,  # 39: R_Index3
    21,  # 40: R_Middle1
    40,  # 41: R_Middle2
    41,  # 42: R_Middle3
    21,  # 43: R_Pinky1
    43,  # 44: R_Pinky2
    44,  # 45: R_Pinky3
    21,  # 46: R_Ring1
    46,  # 47: R_Ring2
    47,  # 48: R_Ring3
    21,  # 49: R_Thumb1
    49,  # 50: R_Thumb2
    50,  # 51: R_Thumb3
)

SMPLH_22_JOINT_NAMES: tuple[str, ...] = SMPLH_52_JOINT_NAMES[:22]
SMPLH_22_JOINT_PARENTS: tuple[int, ...] = SMPLH_52_JOINT_PARENTS[:22]

# Foot and ankle indices used for pelvis floor grounding (`min foot y = 0`).
FOOT_JOINT_INDICES: tuple[int, ...] = (7, 8, 10, 11)  # L_Ankle, R_Ankle, L_Foot, R_Foot

# Neutral SMPL-H T-pose rest joint positions in canonical meters:
#   +Y up, +Z forward, +X character left (right-handed).
# Symmetric across X = 0, ~1.72 m neutral human proportions, feet resting near y = 0.
SMPLH_52_REST_POSITIONS: np.ndarray = np.array(
    [
        [0.000, 0.920, 0.000],   # 0: Pelvis
        [0.088, 0.855, -0.005],  # 1: L_Hip
        [-0.088, 0.855, -0.005], # 2: R_Hip
        [0.000, 1.030, -0.020],  # 3: Spine1
        [0.098, 0.480, -0.005],  # 4: L_Knee
        [-0.098, 0.480, -0.005], # 5: R_Knee
        [0.000, 1.165, -0.015],  # 6: Spine2
        [0.094, 0.090, -0.045],  # 7: L_Ankle
        [-0.094, 0.090, -0.045], # 8: R_Ankle
        [0.000, 1.295, -0.025],  # 9: Spine3
        [0.108, 0.025, 0.080],   # 10: L_Foot
        [-0.108, 0.025, 0.080],  # 11: R_Foot
        [0.000, 1.445, -0.025],  # 12: Neck
        [0.072, 1.385, -0.025],  # 13: L_Collar
        [-0.072, 1.385, -0.025], # 14: R_Collar
        [0.000, 1.540, 0.005],   # 15: Head
        [0.178, 1.405, -0.030],  # 16: L_Shoulder
        [-0.178, 1.405, -0.030], # 17: R_Shoulder
        [0.438, 1.395, -0.040],  # 18: L_Elbow
        [-0.438, 1.395, -0.040], # 19: R_Elbow
        [0.688, 1.395, -0.035],  # 20: L_Wrist
        [-0.688, 1.395, -0.035], # 21: R_Wrist
        # Left hand fingers (22..36)
        [0.778, 1.395, 0.005],   # 22: L_Index1
        [0.812, 1.395, 0.005],   # 23: L_Index2
        [0.836, 1.395, 0.005],   # 24: L_Index3
        [0.782, 1.395, -0.018],  # 25: L_Middle1
        [0.820, 1.395, -0.018],  # 26: L_Middle2
        [0.848, 1.395, -0.018],  # 27: L_Middle3
        [0.766, 1.395, -0.062],  # 28: L_Pinky1
        [0.794, 1.395, -0.062],  # 29: L_Pinky2
        [0.814, 1.395, -0.062],  # 30: L_Pinky3
        [0.776, 1.395, -0.040],  # 31: L_Ring1
        [0.810, 1.395, -0.040],  # 32: L_Ring2
        [0.835, 1.395, -0.040],  # 33: L_Ring3
        [0.728, 1.385, 0.010],   # 34: L_Thumb1
        [0.758, 1.380, 0.035],   # 35: L_Thumb2
        [0.782, 1.376, 0.056],   # 36: L_Thumb3
        # Right hand fingers (37..51)
        [-0.778, 1.395, 0.005],  # 37: R_Index1
        [-0.812, 1.395, 0.005],  # 38: R_Index2
        [-0.836, 1.395, 0.005],  # 39: R_Index3
        [-0.782, 1.395, -0.018], # 40: R_Middle1
        [-0.820, 1.395, -0.018], # 41: R_Middle2
        [-0.848, 1.395, -0.018], # 42: R_Middle3
        [-0.766, 1.395, -0.062], # 43: R_Pinky1
        [-0.794, 1.395, -0.062], # 44: R_Pinky2
        [-0.814, 1.395, -0.062], # 45: R_Pinky3
        [-0.776, 1.395, -0.040], # 46: R_Ring1
        [-0.810, 1.395, -0.040], # 47: R_Ring2
        [-0.835, 1.395, -0.040], # 48: R_Ring3
        [-0.728, 1.385, 0.010],  # 49: R_Thumb1
        [-0.758, 1.380, 0.035],  # 50: R_Thumb2
        [-0.782, 1.376, 0.056],  # 51: R_Thumb3
    ],
    dtype=np.float32,
)
SMPLH_22_REST_POSITIONS: np.ndarray = SMPLH_52_REST_POSITIONS[:22].copy()

# AMASS / PoseScript <-> canonical (+Y up, +Z forward) coordinate bridge matrices:
#   UniPose / AMASS bakes Rx(+90 deg) into root_orient (+Z up, -Y forward).
#   - Output bridge: left-multiply root_orient by Rx(-90 deg) -> +Y up, +Z forward.
#   - Input bridge (pose_edit): left-multiply root_orient by Rx(+90 deg) -> AMASS (+Z up, -Y forward).
RX_MINUS_90: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float32,
)
RX_PLUS_90: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)

# Relaxed neutral hand pose axis-angle offsets (15 left + 15 right finger joints, radians)
# used optionally when skeleton_mode="smplh_52" and hand_pose_mode="neutral_mean".
_NEUTRAL_LEFT_HAND_AA = np.array(
    [
        [0.0, 0.0, -0.25], [0.0, 0.0, -0.35], [0.0, 0.0, -0.20],
        [0.0, 0.0, -0.30], [0.0, 0.0, -0.40], [0.0, 0.0, -0.22],
        [0.0, 0.0, -0.38], [0.0, 0.0, -0.42], [0.0, 0.0, -0.24],
        [0.0, 0.0, -0.34], [0.0, 0.0, -0.40], [0.0, 0.0, -0.22],
        [0.35, 0.15, -0.10], [0.10, 0.05, -0.15], [0.05, 0.0, -0.15],
    ],
    dtype=np.float64,
)
_NEUTRAL_RIGHT_HAND_AA = np.array(
    [
        [0.0, 0.0, 0.25], [0.0, 0.0, 0.35], [0.0, 0.0, 0.20],
        [0.0, 0.0, 0.30], [0.0, 0.0, 0.40], [0.0, 0.0, 0.22],
        [0.0, 0.0, 0.38], [0.0, 0.0, 0.42], [0.0, 0.0, 0.24],
        [0.0, 0.0, 0.34], [0.0, 0.0, 0.40], [0.0, 0.0, 0.22],
        [0.35, -0.15, 0.10], [0.10, -0.05, 0.15], [0.05, 0.0, 0.15],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SkeletonSpec:
    skeleton_name: SkeletonMode
    fps: float
    num_joints: int
    root_idx: int
    joint_names: tuple[str, ...]
    joint_parents: tuple[int, ...]

    def to_api_dict(self) -> dict[str, object]:
        return {
            "skeleton_name": self.skeleton_name,
            "fps": self.fps,
            "num_joints": self.num_joints,
            "root_idx": self.root_idx,
            "joint_names": list(self.joint_names),
            "joint_parents": list(self.joint_parents),
            "coordinate_system": dict(COORDINATE_SYSTEM),
            "constraint_types": [],
            "end_effector_presets": {},
        }


def get_skeleton_spec(mode: SkeletonMode = "smplh_22") -> SkeletonSpec:
    if mode == "smplh_22":
        return SkeletonSpec(
            skeleton_name="smplh_22",
            fps=FPS,
            num_joints=22,
            root_idx=ROOT_IDX,
            joint_names=SMPLH_22_JOINT_NAMES,
            joint_parents=SMPLH_22_JOINT_PARENTS,
        )
    if mode == "smplh_52":
        return SkeletonSpec(
            skeleton_name="smplh_52",
            fps=FPS,
            num_joints=52,
            root_idx=ROOT_IDX,
            joint_names=SMPLH_52_JOINT_NAMES,
            joint_parents=SMPLH_52_JOINT_PARENTS,
        )
    raise ValueError(f"Unsupported skeleton mode: {mode!r} (expected 'smplh_22' or 'smplh_52').")


def get_rest_positions(mode: SkeletonMode = "smplh_22") -> np.ndarray:
    if mode == "smplh_22":
        return SMPLH_22_REST_POSITIONS.copy()
    if mode == "smplh_52":
        return SMPLH_52_REST_POSITIONS.copy()
    raise ValueError(f"Unsupported skeleton mode: {mode!r} (expected 'smplh_22' or 'smplh_52').")


def _safe_normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


def rotation_6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Convert PyTorch3D row-major 6D rotations `(..., 6)` to `(..., 3, 3)` SO(3) matrices.

    Matches `VIPL-VISMOD/UniPose` (`posegpt/utils/rotation_conversions.py:rotation_6d_to_matrix`):
    `a1 = d6[..., :3]` (row 0), `a2 = d6[..., 3:]` (row 1), Gram-Schmidt orthonormalization,
    and `stack((b1, b2, b3), axis=-2)` (rows). Always computed in float32+ precision.
    """
    arr = np.asarray(rot6d, dtype=np.float32)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected rot6d with last dim 6, got shape {arr.shape}.")

    # Perform Gram-Schmidt in float64 for accuracy, then emit float32.
    a1 = arr[..., :3].astype(np.float64)
    a2 = arr[..., 3:].astype(np.float64)

    a1_norm = np.linalg.norm(a1, axis=-1, keepdims=True)
    fallback_a1 = np.zeros_like(a1)
    fallback_a1[..., 0] = 1.0
    a1 = np.where(a1_norm > 1e-8, a1, fallback_a1)
    b1 = _safe_normalize(a1)

    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    u2 = a2 - proj
    u2_norm = np.linalg.norm(u2, axis=-1, keepdims=True)
    alt = np.zeros_like(b1)
    alt[..., 1] = 1.0
    alt_alt = np.zeros_like(b1)
    alt_alt[..., 2] = 1.0
    alt = np.where(np.abs(b1[..., 1:2]) < 0.9, alt, alt_alt)
    alt_ortho = alt - np.sum(b1 * alt, axis=-1, keepdims=True) * b1
    u2 = np.where(u2_norm > 1e-8, u2, alt_ortho)
    b2 = _safe_normalize(u2)

    b3 = np.cross(b1, b2, axis=-1)
    rot_mat = np.stack((b1, b2, b3), axis=-2)
    return np.ascontiguousarray(rot_mat, dtype=np.float32)


def matrix_to_rotation_6d(rot_mat: np.ndarray) -> np.ndarray:
    """Inverse of PyTorch3D row-major `rotation_6d_to_matrix`: drop the last row -> `(..., 6)`."""
    arr = np.asarray(rot_mat, dtype=np.float32)
    if arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrix with shape (..., 3, 3), got {arr.shape}.")
    rows = arr[..., :2, :]  # (..., 2, 3)
    return np.ascontiguousarray(rows.reshape(*arr.shape[:-2], 6), dtype=np.float32)


def axis_angle_to_rotation_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors `(..., 3)` (radians) to `(..., 3, 3)` SO(3) matrices via Rodrigues."""
    arr = np.asarray(rotvec, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected axis-angle array with last dim 3, got {arr.shape}.")

    batch_shape = arr.shape[:-1]
    flat = arr.reshape(-1, 3)
    angle = np.linalg.norm(flat, axis=-1, keepdims=True)
    small = angle < 1e-8
    safe_angle = np.where(small, 1.0, angle)
    axis = flat / safe_angle

    rx, ry, rz = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = np.zeros_like(rx)
    K = np.stack(
        [
            np.stack([zeros, -rz, ry], axis=-1),
            np.stack([rz, zeros, -rx], axis=-1),
            np.stack([-ry, rx, zeros], axis=-1),
        ],
        axis=-2,
    )

    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (flat.shape[0], 3, 3))
    sin_a = np.sin(angle)[..., None]
    cos_a = np.cos(angle)[..., None]
    R = eye + sin_a * K + (1.0 - cos_a) * (K @ K)

    wx, wy, wz = flat[:, 0], flat[:, 1], flat[:, 2]
    K_raw = np.stack(
        [
            np.stack([zeros, -wz, wy], axis=-1),
            np.stack([wz, zeros, -wx], axis=-1),
            np.stack([-wy, wx, zeros], axis=-1),
        ],
        axis=-2,
    )
    R_small = eye + K_raw
    R = np.where(small[..., None], R_small, R)
    return np.ascontiguousarray(R.reshape(*batch_shape, 3, 3), dtype=np.float32)


def rotation_matrix_to_quat_xyzw(rot_mat: np.ndarray) -> np.ndarray:
    """Convert `(..., 3, 3)` SO(3) matrices to unit quaternions `(..., 4)` in `[x, y, z, w]` order."""
    arr = np.asarray(rot_mat, dtype=np.float64)
    if arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrix with shape (..., 3, 3), got {arr.shape}.")

    batch_shape = arr.shape[:-2]
    m = arr.reshape(-1, 3, 3)
    n = m.shape[0]
    q = np.zeros((n, 4), dtype=np.float64)

    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]

    cond0 = trace > 0.0
    cond1 = (~cond0) & (m[:, 0, 0] >= m[:, 1, 1]) & (m[:, 0, 0] >= m[:, 2, 2])
    cond2 = (~cond0) & (~cond1) & (m[:, 1, 1] >= m[:, 2, 2])
    cond3 = (~cond0) & (~cond1) & (~cond2)

    if np.any(cond0):
        s = np.sqrt(np.maximum(trace[cond0] + 1.0, 1e-12)) * 2.0
        q[cond0, 3] = 0.25 * s
        q[cond0, 0] = (m[cond0, 2, 1] - m[cond0, 1, 2]) / s
        q[cond0, 1] = (m[cond0, 0, 2] - m[cond0, 2, 0]) / s
        q[cond0, 2] = (m[cond0, 1, 0] - m[cond0, 0, 1]) / s

    if np.any(cond1):
        s = np.sqrt(np.maximum(1.0 + m[cond1, 0, 0] - m[cond1, 1, 1] - m[cond1, 2, 2], 1e-12)) * 2.0
        q[cond1, 3] = (m[cond1, 2, 1] - m[cond1, 1, 2]) / s
        q[cond1, 0] = 0.25 * s
        q[cond1, 1] = (m[cond1, 0, 1] + m[cond1, 1, 0]) / s
        q[cond1, 2] = (m[cond1, 0, 2] + m[cond1, 2, 0]) / s

    if np.any(cond2):
        s = np.sqrt(np.maximum(1.0 + m[cond2, 1, 1] - m[cond2, 0, 0] - m[cond2, 2, 2], 1e-12)) * 2.0
        q[cond2, 3] = (m[cond2, 0, 2] - m[cond2, 2, 0]) / s
        q[cond2, 0] = (m[cond2, 0, 1] + m[cond2, 1, 0]) / s
        q[cond2, 1] = 0.25 * s
        q[cond2, 2] = (m[cond2, 1, 2] + m[cond2, 2, 1]) / s

    if np.any(cond3):
        s = np.sqrt(np.maximum(1.0 + m[cond3, 2, 2] - m[cond3, 0, 0] - m[cond3, 1, 1], 1e-12)) * 2.0
        q[cond3, 3] = (m[cond3, 1, 0] - m[cond3, 0, 1]) / s
        q[cond3, 0] = (m[cond3, 0, 2] + m[cond3, 2, 0]) / s
        q[cond3, 1] = (m[cond3, 1, 2] + m[cond3, 2, 1]) / s
        q[cond3, 2] = 0.25 * s

    q = _safe_normalize(q)
    neg_w = q[:, 3:4] < 0.0
    q = np.where(neg_w, -q, q)
    return np.ascontiguousarray(q.reshape(*batch_shape, 4), dtype=np.float32)


def amass_to_canonical_rot_mats(local_rot_mats: np.ndarray) -> np.ndarray:
    """Convert AMASS (+Z up, -Y forward) local rotation matrices to canonical (+Y up, +Z forward).

    Left-multiplies joint 0 (`Pelvis` root_orient) by `Rx(-90 deg)`. Child joint local
    rotations (`1..J-1`) are expressed in their parent frame and remain unchanged.
    """
    arr = np.array(local_rot_mats, dtype=np.float32, copy=True)
    if arr.ndim not in (3, 4) or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected local_rot_mats shape (J, 3, 3) or (T, J, 3, 3), got {arr.shape}.")
    arr[..., 0, :, :] = np.einsum("ij,...jk->...ik", RX_MINUS_90, arr[..., 0, :, :])
    return np.ascontiguousarray(arr, dtype=np.float32)


def canonical_to_amass_rot_mats(local_rot_mats: np.ndarray) -> np.ndarray:
    """Convert canonical (+Y up, +Z forward) local rotation matrices to AMASS (+Z up, -Y forward).

    Left-multiplies joint 0 (`Pelvis` root_orient) by `Rx(+90 deg)` for `PoseVQVAE.encode()`.
    """
    arr = np.array(local_rot_mats, dtype=np.float32, copy=True)
    if arr.ndim not in (3, 4) or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected local_rot_mats shape (J, 3, 3) or (T, J, 3, 3), got {arr.shape}.")
    arr[..., 0, :, :] = np.einsum("ij,...jk->...ik", RX_PLUS_90, arr[..., 0, :, :])
    return np.ascontiguousarray(arr, dtype=np.float32)


def get_fixed_hand_rot_mats(hand_pose_mode: HandPoseMode = "identity") -> np.ndarray:
    """Return fixed `(30, 3, 3)` float32 local rotation matrices for joints 22..51."""
    if hand_pose_mode == "identity":
        return np.repeat(np.eye(3, dtype=np.float32)[None, :, :], 30, axis=0)
    if hand_pose_mode == "neutral_mean":
        aa = np.concatenate([_NEUTRAL_LEFT_HAND_AA, _NEUTRAL_RIGHT_HAND_AA], axis=0)
        return axis_angle_to_rotation_matrix(aa)
    raise ValueError(f"Unsupported hand_pose_mode: {hand_pose_mode!r}")


def pad_or_slice_local_rot_mats(
    local_rot_mats: np.ndarray,
    skeleton_mode: SkeletonMode = "smplh_22",
    hand_pose_mode: HandPoseMode = "identity",
) -> np.ndarray:
    """Convert `(T, 22, 3, 3)` or `(T, 52, 3, 3)` local rotations to the target skeleton size."""
    arr = np.asarray(local_rot_mats, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected local_rot_mats shape (T, J, 3, 3), got {arr.shape}.")

    num_frames, num_in = arr.shape[0], arr.shape[1]
    target_joints = 52 if skeleton_mode == "smplh_52" else 22

    if num_in == target_joints:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if num_in == 22 and target_joints == 52:
        hands = get_fixed_hand_rot_mats(hand_pose_mode)
        hands_seq = np.broadcast_to(hands[None, :, :, :], (num_frames, 30, 3, 3)).copy()
        return np.ascontiguousarray(np.concatenate([arr, hands_seq], axis=1), dtype=np.float32)
    if num_in == 52 and target_joints == 22:
        return np.ascontiguousarray(arr[:, :22, :, :], dtype=np.float32)
    raise ValueError(f"Cannot convert {num_in} joints to {skeleton_mode} ({target_joints} joints).")


def compute_global_rot_mats(
    local_rot_mats: np.ndarray,
    joint_parents: tuple[int, ...] | list[int] = SMPLH_22_JOINT_PARENTS,
) -> np.ndarray:
    """Forward kinematics for rotations: `R_global[j] = R_global[parent[j]] @ R_local[j]`."""
    local = np.asarray(local_rot_mats, dtype=np.float64)
    if local.ndim != 4 or local.shape[-2:] != (3, 3):
        raise ValueError(f"Expected local_rot_mats shape (T, J, 3, 3), got {local.shape}.")

    num_frames, num_joints = local.shape[0], local.shape[1]
    if len(joint_parents) != num_joints:
        raise ValueError(f"joint_parents length {len(joint_parents)} != num_joints {num_joints}.")

    global_rots = np.empty((num_frames, num_joints, 3, 3), dtype=np.float64)
    for j in range(num_joints):
        p = joint_parents[j]
        if p < 0:
            global_rots[:, j] = local[:, j]
        else:
            global_rots[:, j] = global_rots[:, p] @ local[:, j]

    return np.ascontiguousarray(global_rots, dtype=np.float32)


def compute_posed_joints(
    local_rot_mats: np.ndarray,
    root_positions: np.ndarray,
    rest_positions: Optional[np.ndarray] = None,
    joint_parents: tuple[int, ...] | list[int] = SMPLH_22_JOINT_PARENTS,
    global_rot_mats: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute world-space joint positions `(T, J, 3)` via analytical forward kinematics.

    `p[0] = root_positions`
    `p[j] = p[parent[j]] + R_global[parent[j]] @ (rest[j] - rest[parent[j]])`
    """
    local = np.asarray(local_rot_mats, dtype=np.float64)
    roots = np.asarray(root_positions, dtype=np.float64)
    num_frames, num_joints = local.shape[0], local.shape[1]

    if rest_positions is None:
        rest = SMPLH_52_REST_POSITIONS[:num_joints].astype(np.float64)
    else:
        rest = np.asarray(rest_positions, dtype=np.float64)

    if roots.shape != (num_frames, 3):
        raise ValueError(f"Expected root_positions shape ({num_frames}, 3), got {roots.shape}.")
    if rest.shape != (num_joints, 3):
        raise ValueError(f"Expected rest_positions shape ({num_joints}, 3), got {rest.shape}.")

    if global_rot_mats is None:
        g_rots = compute_global_rot_mats(local, joint_parents).astype(np.float64)
    else:
        g_rots = np.asarray(global_rot_mats, dtype=np.float64)

    posed = np.empty((num_frames, num_joints, 3), dtype=np.float64)
    for j in range(num_joints):
        p = joint_parents[j]
        if p < 0:
            posed[:, j] = roots
        else:
            offset = rest[j] - rest[p]
            posed[:, j] = posed[:, p] + np.einsum("tij,j->ti", g_rots[:, p], offset)

    return np.ascontiguousarray(posed, dtype=np.float32)


def ground_pose_feet(
    posed_joints: np.ndarray,
    root_positions: np.ndarray,
    foot_indices: tuple[int, ...] = FOOT_JOINT_INDICES,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate each frame vertically along Y so the lowest foot/ankle joint sits at `y = 0.0`."""
    posed = np.array(posed_joints, dtype=np.float32, copy=True)
    roots = np.array(root_positions, dtype=np.float32, copy=True)
    if posed.ndim != 3 or posed.shape[-1] != 3:
        raise ValueError(f"Expected posed_joints shape (T, J, 3), got {posed.shape}.")
    if roots.shape != (posed.shape[0], 3):
        raise ValueError(f"Expected root_positions shape ({posed.shape[0]}, 3), got {roots.shape}.")

    valid_foot_idx = [i for i in foot_indices if i < posed.shape[1]]
    if not valid_foot_idx:
        return posed, roots

    min_foot_y = np.min(posed[:, valid_foot_idx, 1], axis=1)  # (T,)
    posed[:, :, 1] -= min_foot_y[:, None]
    roots[:, 1] -= min_foot_y
    return np.ascontiguousarray(posed, dtype=np.float32), np.ascontiguousarray(roots, dtype=np.float32)


def canonicalize_unipose_sample(
    amass_local_rot_mats: np.ndarray,
    skeleton_mode: SkeletonMode = "smplh_22",
    hand_pose_mode: HandPoseMode = "identity",
    ground_feet: bool = True,
    rest_positions: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Convert UniPose AMASS-space local rotation matrices into a canonical 1-frame `motion-api/v1` dict.

    Steps:
      1. Normalize input shape `(22, 3, 3)` or `(T, 22|52, 3, 3)` -> `(T, J_in, 3, 3)`.
      2. Bridge root_orient from AMASS (+Z up, -Y forward) to canonical (+Y up, +Z forward) via `Rx(-90 deg)`.
      3. Pad/slice to `smplh_22` (default) or `smplh_52`.
      4. Compute `global_rot_mats` and `posed_joints` via analytical FK using neutral SMPL-H rest offsets.
      5. Optionally ground pelvis so `min foot y = 0.0`.
    """
    arr = np.asarray(amass_local_rot_mats, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected amass_local_rot_mats shape (J, 3, 3) or (T, J, 3, 3), got {arr.shape}.")

    spec = get_skeleton_spec(skeleton_mode)
    rest = get_rest_positions(skeleton_mode) if rest_positions is None else np.asarray(rest_positions, dtype=np.float32)[:spec.num_joints]

    canonical_local = amass_to_canonical_rot_mats(arr)
    local_rot_mats = pad_or_slice_local_rot_mats(
        canonical_local,
        skeleton_mode=skeleton_mode,
        hand_pose_mode=hand_pose_mode,
    )
    global_rot_mats = compute_global_rot_mats(local_rot_mats, spec.joint_parents)

    num_frames = local_rot_mats.shape[0]
    root_positions = np.broadcast_to(rest[0][None, :], (num_frames, 3)).copy().astype(np.float32)
    posed_joints = compute_posed_joints(
        local_rot_mats=local_rot_mats,
        root_positions=root_positions,
        rest_positions=rest,
        joint_parents=spec.joint_parents,
        global_rot_mats=global_rot_mats,
    )

    if ground_feet:
        posed_joints, root_positions = ground_pose_feet(posed_joints, root_positions)

    return {
        "posed_joints": np.ascontiguousarray(posed_joints, dtype=np.float32),
        "root_positions": np.ascontiguousarray(root_positions, dtype=np.float32),
        "local_rot_mats": np.ascontiguousarray(local_rot_mats, dtype=np.float32),
        "global_rot_mats": np.ascontiguousarray(global_rot_mats, dtype=np.float32),
    }
