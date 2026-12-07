"""Spatial normalization for 258-dimensional Holistic landmark vectors."""

from __future__ import annotations

import numpy as np

from ml_pipeline.extractor import (
    FEATURE_DIM,
    HAND_DIMS,
    HAND_FEATURE_LEN,
    HAND_LANDMARKS,
    POSE_DIMS,
    POSE_FEATURE_LEN,
    POSE_LANDMARKS,
)

# MediaPipe Pose indices for left and right shoulders
LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12

# MediaPipe Hand indices for wrist (0) and middle finger MCP (9)
WRIST_IDX = 0
MIDDLE_MCP_IDX = 9

EPSILON = 1e-6


def _normalize_hand(hand_flat: np.ndarray) -> np.ndarray:
    """Apply wrist-relative centering and wrist-to-middle-MCP scale normalization.

    Args:
        hand_flat: 1D array of shape (63,) representing 21 landmarks * (x, y, z).

    Returns:
        Normalized 1D array of shape (63,), dtype float32. Zero-filled if hand missing.
    """
    if np.allclose(hand_flat, 0.0):
        return np.zeros(HAND_FEATURE_LEN, dtype=np.float32)

    pts = hand_flat.reshape(HAND_LANDMARKS, HAND_DIMS).astype(np.float32, copy=True)
    wrist = pts[WRIST_IDX].copy()  # landmark[0]
    centered = pts - wrist

    # Scale factor: Euclidean distance from wrist (0) to middle finger MCP (9)
    scale = float(np.linalg.norm(pts[MIDDLE_MCP_IDX] - wrist))
    if scale > EPSILON:
        centered = centered / scale

    return centered.reshape(HAND_FEATURE_LEN)


def _normalize_pose(pose_flat: np.ndarray) -> np.ndarray:
    """Center pose around mid-shoulder and scale by shoulder span while preserving visibility."""
    if np.allclose(pose_flat, 0.0):
        return np.zeros(POSE_FEATURE_LEN, dtype=np.float32)

    pts = pose_flat.reshape(POSE_LANDMARKS, POSE_DIMS).astype(np.float32, copy=True)
    xyz = pts[:, :3]
    visibility = pts[:, 3:4]

    left_sh = xyz[LEFT_SHOULDER_IDX]
    right_sh = xyz[RIGHT_SHOULDER_IDX]

    if not (np.allclose(left_sh, 0.0) and np.allclose(right_sh, 0.0)):
        mid_shoulder = 0.5 * (left_sh + right_sh)
        xyz = xyz - mid_shoulder
        shoulder_dist = float(np.linalg.norm(left_sh - right_sh))
        if shoulder_dist > EPSILON:
            xyz = xyz / shoulder_dist

    return np.concatenate([xyz, visibility], axis=1).reshape(POSE_FEATURE_LEN)


def normalize_frame(frame_vec: np.ndarray) -> np.ndarray:
    """Normalize a single 258-dimensional Holistic landmark frame.

    - Pose (132): mid-shoulder centered & shoulder-span scaled (visibility intact)
    - Left Hand (63): wrist-relative centered (landmark[0]) & wrist-to-MCP(9) scaled
    - Right Hand (63): wrist-relative centered (landmark[0]) & wrist-to-MCP(9) scaled
    """
    vec = np.asarray(frame_vec, dtype=np.float32)
    if vec.shape != (FEATURE_DIM,):
        raise ValueError(f"Expected frame vector of shape ({FEATURE_DIM},), got {vec.shape}")

    pose = _normalize_pose(vec[:POSE_FEATURE_LEN])
    lh_start = POSE_FEATURE_LEN
    rh_start = POSE_FEATURE_LEN + HAND_FEATURE_LEN
    lh = _normalize_hand(vec[lh_start:rh_start])
    rh = _normalize_hand(vec[rh_start:FEATURE_DIM])

    return np.concatenate([pose, lh, rh]).astype(np.float32, copy=False)


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    """Normalize a sequence of frames of shape (T, 258) or (B, T, 258)."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] != FEATURE_DIM:
            raise ValueError(f"Expected feature dim {FEATURE_DIM}, got {arr.shape[1]}")
        return np.stack([normalize_frame(frame) for frame in arr], axis=0)
    if arr.ndim == 3:
        if arr.shape[2] != FEATURE_DIM:
            raise ValueError(f"Expected feature dim {FEATURE_DIM}, got {arr.shape[2]}")
        return np.stack([normalize_sequence(seq) for seq in arr], axis=0)
    raise ValueError(f"Expected 2D (T, {FEATURE_DIM}) or 3D (B, T, {FEATURE_DIM}) array, got shape {arr.shape}")
