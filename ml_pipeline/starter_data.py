"""Anatomically grounded 258-dim MediaPipe Holistic gesture synthesizer for starter BiLSTM pretraining."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ml_pipeline.extractor import FEATURE_DIM, HAND_FEATURE_LEN, POSE_FEATURE_LEN
from ml_pipeline.normalizer import normalize_sequence
from ml_pipeline.vocabulary import STARTER_VOCABULARY

SEQ_LEN = 30


def _build_hand(
    fingers_open: Tuple[bool, bool, bool, bool, bool],
    spread: float = 0.08,
    tilt_x: float = 0.0,
    tilt_y: float = 0.0,
    z_curl: float = 0.0,
    is_left: bool = False,
) -> np.ndarray:
    """Construct a realistic 21x3 hand landmark skeleton in raw normalized coordinates."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.0, 0.0, 0.0]  # Wrist

    side = -1.0 if is_left else 1.0

    # Thumb (1..4)
    thumb_open = fingers_open[0]
    pts[1] = [0.05 * side, -0.04, -0.01]
    pts[2] = [0.10 * side, -0.09, -0.02]
    if thumb_open:
        pts[3] = [0.15 * side, -0.13, -0.02]
        pts[4] = [0.20 * side, -0.17, -0.02]
    else:
        pts[3] = [0.07 * side, -0.12, -0.04]
        pts[4] = [0.01 * side, -0.11, -0.05]

    # Index, Middle, Ring, Pinky bases (MCP: 5, 9, 13, 17)
    base_xs = [0.06, 0.01, -0.04, -0.09]
    lengths = [0.18, 0.20, 0.18, 0.14]
    for f_idx in range(4):
        is_open = fingers_open[f_idx + 1]
        mcp_idx = 5 + f_idx * 4
        bx = (base_xs[f_idx] + (1.5 - f_idx) * spread * 0.35) * side
        by = -0.18 + abs(f_idx - 1) * 0.015
        pts[mcp_idx] = [bx, by, 0.0]

        seg = lengths[f_idx] / 3.0
        if is_open:
            for j in range(1, 4):
                pts[mcp_idx + j] = [
                    bx + tilt_x * j * 0.03 + (1.5 - f_idx) * spread * j * 0.25 * side,
                    by - seg * j + tilt_y * j * 0.02,
                    -0.01 * j + z_curl * j * 0.01,
                ]
        else:
            # Curled into palm
            pts[mcp_idx + 1] = [bx, by - seg * 0.45, -0.03]
            pts[mcp_idx + 2] = [bx * 0.9, by + seg * 0.15, -0.045]
            pts[mcp_idx + 3] = [bx * 0.8, by + seg * 0.55, -0.03]

    return pts.reshape(HAND_FEATURE_LEN)


def _build_pose(
    rw_pos: np.ndarray,
    lw_pos: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Construct a 33x4 MediaPipe upper-body pose array with realistic shoulder/head geometry."""
    pts = np.zeros((33, 4), dtype=np.float32)
    pts[:, 3] = 0.95  # visibility

    # Head / Nose / Mouth
    pts[0] = [0.50, 0.24, -0.08, 0.99]  # Nose
    pts[9] = [0.48, 0.28, -0.06, 0.98]  # Mouth L
    pts[10] = [0.52, 0.28, -0.06, 0.98]  # Mouth R

    # Shoulders
    pts[11] = [0.62, 0.42, 0.0, 0.99]  # Left shoulder
    pts[12] = [0.38, 0.42, 0.0, 0.99]  # Right shoulder

    # Hips
    pts[23] = [0.58, 0.76, 0.02, 0.90]
    pts[24] = [0.42, 0.76, 0.02, 0.90]

    # Right arm (elbow 14, wrist 16)
    pts[16, :3] = rw_pos
    pts[14, :3] = np.array(
        [0.34, max(rw_pos[1], 0.45) + 0.10, rw_pos[2] * 0.5], dtype=np.float32
    )

    # Left arm (elbow 13, wrist 15)
    if lw_pos is None:
        lw_pos = np.array([0.66, 0.78, 0.0], dtype=np.float32)
    pts[15, :3] = lw_pos
    pts[13, :3] = np.array(
        [0.66, max(lw_pos[1], 0.45) + 0.10, lw_pos[2] * 0.5], dtype=np.float32
    )

    return pts.reshape(POSE_FEATURE_LEN)


# Gesture specifications: (handshape_tuple, active_hands, region, motion_type)
# handshape_tuple: (thumb, index, middle, ring, pinky)
_GESTURE_SPECS: Dict[str, Tuple[Tuple[bool, bool, bool, bool, bool], str, str, str]] = {
    "Hello": ((True, True, True, True, True), "one", "forehead", "wave"),
    "Thank You": ((True, True, True, True, True), "one", "chin", "forward"),
    "Help": ((True, False, False, False, False), "two", "chest", "lift"),
    "Doctor": ((False, True, True, False, False), "two", "neutral", "tap_wrist"),
    "Water": ((False, True, True, True, False), "one", "chin", "tap"),
    "Yes": ((False, False, False, False, False), "one", "neutral", "nod"),
    "No": ((True, True, True, False, False), "one", "neutral", "snap"),
    "Please": ((True, True, True, True, True), "one", "chest", "circle"),
    "Emergency": ((False, False, False, False, False), "one", "high_neutral", "shake_fast"),
    "How are you": ((True, True, True, True, True), "two", "chest", "rotate_out"),
    "Sorry": ((False, False, False, False, False), "one", "chest", "circle"),
    "Good Morning": ((True, True, True, True, True), "two", "chin_to_rise", "rise"),
    "Pain": ((False, True, False, False, False), "two", "neutral", "twist"),
    "Medicine": ((False, False, True, False, False), "two", "neutral", "circle_palm"),
    "Wait": ((True, True, True, True, True), "two", "neutral", "wiggle"),
    "Understand": ((False, True, False, False, False), "one", "forehead", "flick_up"),
    "Bathroom": ((True, False, False, False, False), "one", "neutral", "shake_side"),
    "Family": ((False, False, True, True, True), "two", "neutral", "arc_out"),
    "Fine": ((True, True, True, True, True), "one", "chest", "tap"),
    "Goodbye": ((True, True, True, True, True), "one", "high_neutral", "fold_wave"),
}


def _region_center(region: str, mirror_side: bool = False) -> np.ndarray:
    sx = -1.0 if mirror_side else 1.0
    if region == "forehead":
        return np.array([0.50 - 0.16 * sx, 0.20, -0.09], dtype=np.float32)
    if region == "chin":
        return np.array([0.50 - 0.03 * sx, 0.30, -0.11], dtype=np.float32)
    if region == "chin_to_rise":
        return np.array([0.50 - 0.06 * sx, 0.34, -0.10], dtype=np.float32)
    if region == "chest":
        return np.array([0.50 - 0.02 * sx, 0.50, -0.09], dtype=np.float32)
    if region == "high_neutral":
        return np.array([0.50 - 0.18 * sx, 0.28, -0.13], dtype=np.float32)
    return np.array([0.50 - 0.14 * sx, 0.44, -0.14], dtype=np.float32)


def generate_anatomical_starter_dataset(
    labels: Optional[List[str]] = None,
    samples_per_class: int = 16,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate normalized (N, 30, 258) sequences matching real MediaPipe geometry.

    Includes both right-hand and left-hand mirrored samples for one-handed signs so
    both unmirrored webcams and front-facing phone selfie cameras classify accurately.
    """
    vocab = list(labels or STARTER_VOCABULARY)
    rng = np.random.default_rng(seed)
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    t_vals = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)

    for cls_idx, gloss in enumerate(vocab):
        hand_shape, hands_mode, region, motion = _GESTURE_SPECS.get(
            gloss,
            ((True, True, True, True, True), "one", "neutral", "wave"),
        )

        for sample_i in range(samples_per_class):
            use_left_dom = (hands_mode == "one") and (sample_i % 2 == 1)
            seq_raw = np.zeros((SEQ_LEN, FEATURE_DIM), dtype=np.float32)

            base_pos = _region_center(region, mirror_side=use_left_dom)
            jitter_pos = rng.normal(0.0, 0.015, size=3).astype(np.float32)
            freq_scale = rng.uniform(0.9, 1.1)
            phase_shift = rng.uniform(-0.2, 0.2)

            for f_i, tau in enumerate(t_vals):
                theta = (tau * 2.0 * np.pi * freq_scale) + phase_shift
                dx, dy, dz = 0.0, 0.0, 0.0
                tilt_x, tilt_y, z_curl, spread = 0.0, 0.0, 0.0, 0.08
                cur_shape = hand_shape

                if motion == "wave":
                    dx = 0.08 * np.sin(theta * 2.0)
                    tilt_x = 0.55 * np.sin(theta * 2.0)
                    spread = 0.14
                elif motion == "fold_wave":
                    dy = 0.03 * np.sin(theta * 2.0)
                    tilt_y = 0.85 * np.abs(np.sin(theta * 1.5))
                    z_curl = -1.2 * np.abs(np.sin(theta * 1.5))
                    spread = 0.02
                elif motion == "forward":
                    dz = -0.14 * tau
                    dy = 0.08 * tau
                    tilt_y = 0.7 * tau
                    z_curl = -0.9 * tau
                    spread = 0.03
                elif motion == "lift":
                    dy = -0.14 * tau
                elif motion == "tap_wrist":
                    dy = 0.035 * np.abs(np.sin(theta * 2.0))
                elif motion == "tap":
                    dz = -0.04 * np.abs(np.sin(theta * 2.0))
                    tilt_x = -0.45 if gloss == "Fine" else 0.0
                    z_curl = -0.6 if gloss == "Fine" else 0.0
                elif motion == "nod":
                    dy = 0.06 * np.sin(theta * 2.0)
                    tilt_y = 0.65 * np.sin(theta * 2.0)
                elif motion == "snap":
                    if np.sin(theta * 2.0) > 0:
                        cur_shape = (True, True, True, False, False)
                    else:
                        cur_shape = (False, False, False, False, False)
                elif motion == "circle":
                    dx = 0.055 * np.cos(theta * 1.5)
                    dy = 0.055 * np.sin(theta * 1.5)
                    tilt_x = 0.3 * np.cos(theta * 1.5)
                    z_curl = 0.5 if gloss == "Please" else -0.3
                elif motion == "shake_fast":
                    dx = 0.08 * np.sin(theta * 3.5)
                    tilt_x = 0.4 * np.sin(theta * 3.5)
                elif motion == "shake_side":
                    dx = 0.05 * np.sin(theta * 2.5)
                    tilt_x = 0.35 * np.sin(theta * 2.5)
                elif motion == "rotate_out":
                    dz = -0.08 * tau
                    dx = 0.05 * tau
                    z_curl = 0.9 * (1.0 - tau)
                elif motion == "rise":
                    dy = -0.16 * tau
                    dx = 0.05 * tau
                    tilt_y = -0.5 * tau
                elif motion == "twist":
                    tilt_x = 0.6 * np.sin(theta * 2.0)
                elif motion == "circle_palm":
                    dx = 0.03 * np.cos(theta * 2.0)
                    dy = 0.03 * np.sin(theta * 2.0)
                elif motion == "wiggle":
                    dy = 0.025 * np.sin(theta * 3.0)
                    tilt_y = 0.4 * np.sin(theta * 3.0)
                    z_curl = -0.8
                elif motion == "flick_up":
                    cur_shape = (False, True, False, False, False)
                    dy = -0.08 * tau
                    tilt_y = -0.55 * tau
                elif motion == "arc_out":
                    dx = 0.10 * tau
                    z_curl = 0.4

                active_wrist = base_pos + jitter_pos + np.array([dx, dy, dz], dtype=np.float32)

                if hands_mode == "two":
                    rw = np.array([0.42 + dx, active_wrist[1], active_wrist[2]], dtype=np.float32)
                    lw = np.array([0.58 - dx, active_wrist[1] + 0.02, active_wrist[2]], dtype=np.float32)
                    pose_vec = _build_pose(rw, lw)
                    rh_vec = _build_hand(
                        cur_shape, spread=spread, tilt_x=tilt_x, tilt_y=tilt_y, z_curl=z_curl, is_left=False
                    )
                    lh_shape = (True, True, True, True, True) if gloss in {"Help", "Medicine"} else cur_shape
                    lh_vec = _build_hand(
                        lh_shape, spread=spread, tilt_x=-tilt_x, tilt_y=tilt_y, z_curl=z_curl, is_left=True
                    )
                else:
                    if use_left_dom:
                        pose_vec = _build_pose(
                            rw_pos=np.array([0.34, 0.80, 0.0], dtype=np.float32),
                            lw_pos=active_wrist,
                        )
                        lh_vec = _build_hand(
                            cur_shape, spread=spread, tilt_x=tilt_x, tilt_y=tilt_y, z_curl=z_curl, is_left=True
                        )
                        rh_vec = np.zeros(HAND_FEATURE_LEN, dtype=np.float32)
                    else:
                        pose_vec = _build_pose(rw_pos=active_wrist, lw_pos=None)
                        lh_vec = np.zeros(HAND_FEATURE_LEN, dtype=np.float32)
                        rh_vec = _build_hand(
                            cur_shape, spread=spread, tilt_x=tilt_x, tilt_y=tilt_y, z_curl=z_curl, is_left=False
                        )

                seq_raw[f_i] = np.concatenate([pose_vec, lh_vec, rh_vec])

            norm_seq = normalize_sequence(seq_raw)
            noise = rng.normal(0.0, 0.015, size=norm_seq.shape).astype(np.float32)
            mask = (norm_seq != 0.0).astype(np.float32)
            X_list.append((norm_seq + noise) * mask)
            y_list.append(cls_idx)

    return np.stack(X_list, axis=0), np.array(y_list, dtype=np.int64), vocab
