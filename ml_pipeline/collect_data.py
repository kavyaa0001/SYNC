"""Dataset collection utilities and standalone OpenCV webcam recorder for SYNC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from ml_pipeline.extractor import FEATURE_DIM, HolisticExtractor, open_webcam
from ml_pipeline.normalizer import normalize_frame, normalize_sequence
from ml_pipeline.vocabulary import STARTER_VOCABULARY

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "dataset"
SEQUENCE_LENGTH = 30


def sanitize_label(label: str) -> str:
    """Convert a sign gloss label into a filesystem-safe directory slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip()).strip("_")
    return cleaned or "sign"


def _load_manifest(dataset_dir: Path) -> Dict[str, str]:
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_manifest(dataset_dir: Path, manifest: Dict[str, str]) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def save_sequence(
    label: str,
    sequence: np.ndarray,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    already_normalized: bool = True,
) -> Path:
    """Save a (30, 258) landmark sequence to disk for training."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
        raise ValueError(f"Expected sequence shape ({SEQUENCE_LENGTH}, {FEATURE_DIM}), got {arr.shape}")

    if not already_normalized:
        arr = normalize_sequence(arr)

    root = Path(dataset_dir)
    root.mkdir(parents=True, exist_ok=True)
    slug = sanitize_label(label)
    manifest = _load_manifest(root)
    if slug not in manifest:
        manifest[slug] = label.strip()
        _save_manifest(root, manifest)

    class_dir = root / slug
    class_dir.mkdir(parents=True, exist_ok=True)
    timestamp_ms = int(time.time() * 1000)
    out_path = class_dir / f"seq_{timestamp_ms}.npy"
    np.save(out_path, arr.astype(np.float32, copy=False))
    return out_path


def get_dataset_stats(dataset_dir: Path | str = DEFAULT_DATASET_DIR) -> Dict[str, int]:
    """Return recorded sequence counts for all starter + custom sign labels."""
    root = Path(dataset_dir)
    counts: Dict[str, int] = {label: 0 for label in STARTER_VOCABULARY}
    if not root.exists():
        return counts

    manifest = _load_manifest(root)
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        display_label = manifest.get(class_dir.name, class_dir.name.replace("_", " "))
        num_files = len(list(class_dir.glob("*.npy")))
        counts[display_label] = counts.get(display_label, 0) + num_files

    return counts


def load_recorded_dataset(
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    min_samples_per_class: int = 1,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load all recorded .npy sequences and return (X, y, label_names)."""
    root = Path(dataset_dir)
    if not root.exists():
        return np.empty((0, SEQUENCE_LENGTH, FEATURE_DIM), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    manifest = _load_manifest(root)
    class_samples: Dict[str, List[np.ndarray]] = {}

    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        display_label = manifest.get(class_dir.name, class_dir.name.replace("_", " "))
        seqs: List[np.ndarray] = []
        for npy_file in sorted(class_dir.glob("*.npy")):
            try:
                arr = np.load(npy_file).astype(np.float32)
                if arr.shape == (SEQUENCE_LENGTH, FEATURE_DIM):
                    seqs.append(arr)
            except Exception:
                continue
        if len(seqs) >= min_samples_per_class:
            class_samples[display_label] = seqs

    if not class_samples:
        return np.empty((0, SEQUENCE_LENGTH, FEATURE_DIM), dtype=np.float32), np.empty((0,), dtype=np.int64), []

    labels = sorted(class_samples.keys())
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    for idx, label in enumerate(labels):
        for seq in class_samples[label]:
            X_list.append(seq)
            y_list.append(idx)

    return np.stack(X_list, axis=0), np.array(y_list, dtype=np.int64), labels


def collect_via_webcam(
    label: str,
    num_sequences: int = 10,
    camera_index: int = 0,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
) -> None:
    """Interactive OpenCV webcam collector for 30-frame sign gesture sequences."""
    cap = open_webcam(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam index {camera_index}")

    print(f"[SYNC Collector] Collecting {num_sequences} sequences for '{label}'. Press 'q' to quit early.")

    try:
        with HolisticExtractor() as extractor:
            for seq_idx in range(num_sequences):
                # Short preparation countdown before each sequence
                prep_frames = 45  # ~1.5s at 30 FPS
                for step in range(prep_frames, 0, -1):
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    frame = cv2.flip(frame, 1)
                    secs_left = (step // 15) + 1
                    cv2.putText(
                        frame,
                        f"GET READY: '{label}' Seq {seq_idx + 1}/{num_sequences} ({secs_left})",
                        (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imshow("SYNC Dataset Collector", frame)
                    if cv2.waitKey(33) & 0xFF == ord("q"):
                        return

                collected: List[np.ndarray] = []
                while len(collected) < SEQUENCE_LENGTH:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    frame = cv2.flip(frame, 1)
                    res = extractor.process_bgr(frame)
                    norm_vec = normalize_frame(res.keypoints)
                    collected.append(norm_vec)

                    cv2.putText(
                        frame,
                        f"RECORDING '{label}': Frame {len(collected)}/{SEQUENCE_LENGTH}",
                        (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (0, 255, 128),
                        2,
                    )
                    cv2.imshow("SYNC Dataset Collector", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return

                saved = save_sequence(label, np.stack(collected, axis=0), dataset_dir=dataset_dir, already_normalized=True)
                print(f"  Saved {saved}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="SYNC Webcam Dataset Collector")
    parser.add_argument("--label", type=str, required=True, help="Sign gloss label to record (e.g. 'Hello')")
    parser.add_argument("--sequences", type=int, default=10, help="Number of 30-frame sequences to record")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--dataset-dir", type=str, default=str(DEFAULT_DATASET_DIR), help="Dataset output directory")
    args = parser.parse_args()

    collect_via_webcam(
        label=args.label,
        num_sequences=args.sequences,
        camera_index=args.camera,
        dataset_dir=args.dataset_dir,
    )


if __name__ == "__main__":
    main()
