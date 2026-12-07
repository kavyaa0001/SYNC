"""MediaPipe Holistic 258-dimensional landmark extractor for SYNC."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import mediapipe as mp
import numpy as np

POSE_LANDMARKS = 33
POSE_DIMS = 4  # x, y, z, visibility
HAND_LANDMARKS = 21
HAND_DIMS = 3  # x, y, z

POSE_FEATURE_LEN = POSE_LANDMARKS * POSE_DIMS  # 132
HAND_FEATURE_LEN = HAND_LANDMARKS * HAND_DIMS  # 63
FEATURE_DIM = POSE_FEATURE_LEN + HAND_FEATURE_LEN * 2  # 258


@dataclass
class ExtractionResult:
    """Output of a single frame's landmark extraction."""

    keypoints: np.ndarray  # shape: (258,), dtype float32
    landmarks_2d: Dict[str, List[List[float]]]
    has_pose: bool
    has_left_hand: bool
    has_right_hand: bool


def extract_keypoints(results: Any) -> np.ndarray:
    """Flatten MediaPipe Holistic results into a 258-dim float32 vector.

    Layout:
      [0:132]   -> Pose: 33 landmarks * (x, y, z, visibility)
      [132:195] -> Left Hand: 21 landmarks * (x, y, z)
      [195:258] -> Right Hand: 21 landmarks * (x, y, z)

    Missing landmark groups are cleanly zero-filled.
    """
    pose_landmarks = getattr(results, "pose_landmarks", None)
    if pose_landmarks is not None and getattr(pose_landmarks, "landmark", None):
        pose = np.array(
            [
                [lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)]
                for lm in pose_landmarks.landmark[:POSE_LANDMARKS]
            ],
            dtype=np.float32,
        ).flatten()
        if pose.shape[0] < POSE_FEATURE_LEN:
            pose = np.pad(pose, (0, POSE_FEATURE_LEN - pose.shape[0]))
    else:
        pose = np.zeros(POSE_FEATURE_LEN, dtype=np.float32)

    left_landmarks = getattr(results, "left_hand_landmarks", None)
    if left_landmarks is not None and getattr(left_landmarks, "landmark", None):
        lh = np.array(
            [[lm.x, lm.y, lm.z] for lm in left_landmarks.landmark[:HAND_LANDMARKS]],
            dtype=np.float32,
        ).flatten()
        if lh.shape[0] < HAND_FEATURE_LEN:
            lh = np.pad(lh, (0, HAND_FEATURE_LEN - lh.shape[0]))
    else:
        lh = np.zeros(HAND_FEATURE_LEN, dtype=np.float32)

    right_landmarks = getattr(results, "right_hand_landmarks", None)
    if right_landmarks is not None and getattr(right_landmarks, "landmark", None):
        rh = np.array(
            [[lm.x, lm.y, lm.z] for lm in right_landmarks.landmark[:HAND_LANDMARKS]],
            dtype=np.float32,
        ).flatten()
        if rh.shape[0] < HAND_FEATURE_LEN:
            rh = np.pad(rh, (0, HAND_FEATURE_LEN - rh.shape[0]))
    else:
        rh = np.zeros(HAND_FEATURE_LEN, dtype=np.float32)

    vector = np.concatenate([pose, lh, rh]).astype(np.float32, copy=False)
    return vector


def serialize_landmarks_2d(results: Any) -> Dict[str, List[List[float]]]:
    """Serialize normalized 2D coordinates for lightweight frontend canvas rendering."""
    pose_list: List[List[float]] = []
    lh_list: List[List[float]] = []
    rh_list: List[List[float]] = []

    pose_landmarks = getattr(results, "pose_landmarks", None)
    if pose_landmarks is not None and getattr(pose_landmarks, "landmark", None):
        pose_list = [
            [
                round(float(lm.x), 4),
                round(float(lm.y), 4),
                round(float(getattr(lm, "visibility", 1.0)), 3),
            ]
            for lm in pose_landmarks.landmark[:POSE_LANDMARKS]
        ]

    left_landmarks = getattr(results, "left_hand_landmarks", None)
    if left_landmarks is not None and getattr(left_landmarks, "landmark", None):
        lh_list = [
            [round(float(lm.x), 4), round(float(lm.y), 4)]
            for lm in left_landmarks.landmark[:HAND_LANDMARKS]
        ]

    right_landmarks = getattr(results, "right_hand_landmarks", None)
    if right_landmarks is not None and getattr(right_landmarks, "landmark", None):
        rh_list = [
            [round(float(lm.x), 4), round(float(lm.y), 4)]
            for lm in right_landmarks.landmark[:HAND_LANDMARKS]
        ]

    return {
        "pose": pose_list,
        "left_hand": lh_list,
        "right_hand": rh_list,
    }


def decode_frame_from_bytes(frame_bytes: bytes) -> Optional[np.ndarray]:
    """Decode raw JPEG/PNG bytes into a BGR OpenCV image in RAM."""
    if not frame_bytes:
        return None
    buf = np.frombuffer(frame_bytes, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return image


def decode_frame_from_base64(data_url_or_b64: str) -> Optional[np.ndarray]:
    """Decode a base64 image string (with or without data URL header) into BGR image."""
    if not data_url_or_b64:
        return None
    payload = data_url_or_b64.split(",", 1)[-1]
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception:
        return None
    return decode_frame_from_bytes(raw)


class HolisticExtractor:
    """Real-time MediaPipe Holistic landmark extractor operating strictly in RAM."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 0,
    ) -> None:
        self._mp_holistic = mp.solutions.holistic
        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_bgr(self, frame_bgr: np.ndarray) -> ExtractionResult:
        """Process a BGR frame (from OpenCV or WebSocket) and return 258-dim features."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self.process_rgb(frame_rgb)

    def process_rgb(self, frame_rgb: np.ndarray) -> ExtractionResult:
        """Process an RGB frame in RAM without writing anything to disk."""
        frame_rgb.flags.writeable = False
        results = self._holistic.process(frame_rgb)
        frame_rgb.flags.writeable = True

        keypoints = extract_keypoints(results)
        landmarks_2d = serialize_landmarks_2d(results)

        return ExtractionResult(
            keypoints=keypoints,
            landmarks_2d=landmarks_2d,
            has_pose=bool(landmarks_2d["pose"]),
            has_left_hand=bool(landmarks_2d["left_hand"]),
            has_right_hand=bool(landmarks_2d["right_hand"]),
        )

    def close(self) -> None:
        self._holistic.close()

    def __enter__(self) -> "HolisticExtractor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def open_webcam(camera_index: int = 0, width: int = 640, height: int = 480, fps: int = 30) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture configured for 30 FPS capture."""
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap
