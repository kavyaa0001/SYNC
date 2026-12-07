"""Unit tests for SYNC ML pipeline: 258-dim extraction, normalization, buffering, BiLSTM, gating, and training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from ml_pipeline.buffer import SlidingWindowBuffer
from ml_pipeline.collect_data import save_sequence
from ml_pipeline.extractor import FEATURE_DIM, extract_keypoints
from ml_pipeline.inference import SignInferenceEngine
from ml_pipeline.model import SignBiLSTM, initialize_starter_weights, load_model
from ml_pipeline.normalizer import normalize_frame, normalize_sequence
from ml_pipeline.train import train_model
from ml_pipeline.vocabulary import STARTER_VOCABULARY, match_contextual_prompts


@dataclass
class _MockLandmark:
    x: float
    y: float
    z: float
    visibility: float = 0.95


@dataclass
class _MockLandmarkList:
    landmark: List[_MockLandmark]


@dataclass
class _MockHolisticResults:
    pose_landmarks: Optional[_MockLandmarkList] = None
    left_hand_landmarks: Optional[_MockLandmarkList] = None
    right_hand_landmarks: Optional[_MockLandmarkList] = None


def test_258_dim_feature_extraction_and_zero_fill():
    """Verify 33*4 + 21*3 + 21*3 = 258 feature vector and clean zero-fill for missing hands."""
    pose = _MockLandmarkList([_MockLandmark(0.1 * i, 0.2, 0.3, 0.9) for i in range(33)])
    right_hand = _MockLandmarkList([_MockLandmark(0.5 + 0.01 * i, 0.4, -0.1) for i in range(21)])

    # Missing left hand -> must zero-fill [132:195]
    results = _MockHolisticResults(pose_landmarks=pose, left_hand_landmarks=None, right_hand_landmarks=right_hand)
    vec = extract_keypoints(results)

    assert vec.shape == (258,)
    assert vec.dtype == np.float32
    assert np.allclose(vec[132:195], 0.0)
    assert not np.allclose(vec[:132], 0.0)
    assert not np.allclose(vec[195:258], 0.0)

    # Completely empty results -> 258 zeros
    empty_vec = extract_keypoints(_MockHolisticResults())
    assert empty_vec.shape == (258,)
    assert np.allclose(empty_vec, 0.0)


def test_spatial_normalization_translation_and_scale_invariance():
    """Verify wrist-relative centering and wrist-to-middle-MCP scale invariance on hand landmarks."""
    base_vec = np.zeros(FEATURE_DIM, dtype=np.float32)

    # Populate right hand [195:258] with wrist at (0.3, 0.4, 0.0) and middle MCP (idx 9) at (0.3, 0.2, 0.0)
    rh = np.zeros((21, 3), dtype=np.float32)
    for i in range(21):
        rh[i] = np.array([0.3 + 0.01 * i, 0.4 - 0.02 * i, 0.005 * i], dtype=np.float32)
    rh[0] = np.array([0.3, 0.4, 0.0], dtype=np.float32)
    rh[9] = np.array([0.3, 0.2, 0.0], dtype=np.float32)
    base_vec[195:258] = rh.reshape(-1)

    # Translated and 2.5x scaled version (simulating closer & shifted user)
    shifted_scaled_vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    rh_moved = (rh - rh[0]) * 2.5 + np.array([0.75, 0.65, -0.2], dtype=np.float32)
    shifted_scaled_vec[195:258] = rh_moved.reshape(-1)

    norm1 = normalize_frame(base_vec)
    norm2 = normalize_frame(shifted_scaled_vec)

    assert norm1.shape == (258,)
    # Wrist coordinate after normalization must be (0, 0, 0)
    assert np.allclose(norm1[195:198], 0.0, atol=1e-6)
    # Missing left hand must stay zero
    assert np.allclose(norm1[132:195], 0.0)
    # Normalized right hands must match despite translation & scaling
    assert np.allclose(norm1[195:258], norm2[195:258], atol=1e-5)

    # Sequence helper check
    seq = np.stack([base_vec] * 30, axis=0)
    norm_seq = normalize_sequence(seq)
    assert norm_seq.shape == (30, 258)


def test_sliding_window_buffer_shape():
    """Verify 30-frame sliding window buffer emits (1, 30, 258) only when full."""
    buf = SlidingWindowBuffer(sequence_length=30, feature_dim=FEATURE_DIM)
    assert not buf.is_ready
    assert buf.get_sequence() is None

    for i in range(29):
        count = buf.push(np.full(FEATURE_DIM, float(i), dtype=np.float32))
        assert count == i + 1
        assert buf.get_sequence() is None

    buf.push(np.full(FEATURE_DIM, 29.0, dtype=np.float32))
    assert buf.is_ready
    seq = buf.get_sequence()
    assert seq is not None
    assert seq.shape == (1, 30, 258)
    assert float(seq[0, 0, 0]) == 0.0
    assert float(seq[0, 29, 0]) == 29.0

    # Pushing one more slides window forward
    buf.push(np.full(FEATURE_DIM, 30.0, dtype=np.float32))
    seq2 = buf.get_sequence()
    assert seq2 is not None
    assert float(seq2[0, 0, 0]) == 1.0
    assert float(seq2[0, 29, 0]) == 30.0


def test_bilstm_forward_pass_and_starter_weights(tmp_path: Path):
    """Verify (1, 30, 258) BiLSTM forward pass, Softmax probabilities, and starter checkpoint."""
    assert len(STARTER_VOCABULARY) == 20

    model = SignBiLSTM(
        input_size=258,
        hidden_size=128,
        num_layers=2,
        num_classes=len(STARTER_VOCABULARY),
        dropout=0.3,
    )
    model.eval()

    x = torch.randn(1, 30, 258)
    logits = model(x)
    probs = model.predict_proba(x)

    assert logits.shape == (1, 20)
    assert probs.shape == (1, 20)
    assert torch.isclose(probs.sum(dim=-1), torch.tensor([1.0]), atol=1e-5).all()

    ckpt_path = tmp_path / "starter_bilstm.pt"
    initialize_starter_weights(ckpt_path, STARTER_VOCABULARY, pretrain=False)
    assert ckpt_path.exists()

    loaded_model, labels, meta = load_model(ckpt_path, device="cpu")
    assert labels == STARTER_VOCABULARY
    assert meta["is_starter_weights"] is True
    loaded_probs = loaded_model.predict_proba(x)
    assert loaded_probs.shape == (1, 20)


def test_confidence_gating_and_majority_voting():
    """Verify >=85% Softmax threshold and majority voting block low-confidence or single-frame spikes."""

    class _StubModel(SignBiLSTM):
        def __init__(self, probs: np.ndarray) -> None:
            super().__init__(num_classes=len(probs))
            self._fixed_probs = torch.tensor(probs, dtype=torch.float32).unsqueeze(0)

        def predict_proba(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            return self._fixed_probs

    labels = ["Hello", "Help", "Water"]

    # Case 1: 70% confidence (<85%) must NEVER pass threshold
    low_conf_engine = SignInferenceEngine(
        model=_StubModel(np.array([0.70, 0.20, 0.10])),
        labels=labels,
        confidence_threshold=0.85,
        voting_window=5,
        min_votes=3,
    )
    seq = np.zeros((1, 30, 258), dtype=np.float32)
    for _ in range(6):
        pred = low_conf_engine.predict_sequence(seq, has_active_hands=True)
        assert pred.threshold_passed is False
        assert pred.confirmed_gloss is None
        assert pred.emitted_gloss is None

    # Case 2: >=90% confidence needs min_votes=3 consecutive/majority frames before confirming
    high_conf_engine = SignInferenceEngine(
        model=_StubModel(np.array([0.92, 0.05, 0.03])),
        labels=labels,
        confidence_threshold=0.85,
        voting_window=5,
        min_votes=3,
        emit_cooldown_sec=5.0,
    )
    p1 = high_conf_engine.predict_sequence(seq, has_active_hands=True, now=1.0)
    p2 = high_conf_engine.predict_sequence(seq, has_active_hands=True, now=1.1)
    assert p1.threshold_passed is True
    assert p1.confirmed_gloss is None  # Only 1 vote
    assert p2.confirmed_gloss is None  # Only 2 votes

    p3 = high_conf_engine.predict_sequence(seq, has_active_hands=True, now=1.2)
    assert p3.confirmed_gloss == "Hello"
    assert p3.emitted_gloss == "Hello"

    # Subsequent frame within cooldown keeps confirmed_gloss but suppresses duplicate emission
    p4 = high_conf_engine.predict_sequence(seq, has_active_hands=True, now=1.3)
    assert p4.confirmed_gloss == "Hello"
    assert p4.emitted_gloss is None


def test_training_pipeline_and_latency(tmp_path: Path):
    """Verify end-to-end dataset saving, training metrics (P/R/F1/CM), and <100ms CPU latency."""
    dataset_dir = tmp_path / "dataset"
    model_path = tmp_path / "trained.pt"
    metrics_path = tmp_path / "metrics.json"

    rng = np.random.default_rng(7)
    for idx in range(4):
        seq_hello = np.zeros((30, 258), dtype=np.float32)
        seq_hello[:, 195:258] = 0.4 + rng.normal(0, 0.02, size=(30, 63)).astype(np.float32)
        save_sequence("Hello", seq_hello, dataset_dir=dataset_dir, already_normalized=True)

        seq_water = np.zeros((30, 258), dtype=np.float32)
        seq_water[:, 195:258] = -0.4 + rng.normal(0, 0.02, size=(30, 63)).astype(np.float32)
        save_sequence("Water", seq_water, dataset_dir=dataset_dir, already_normalized=True)

    report = train_model(
        dataset_dir=dataset_dir,
        model_path=model_path,
        metrics_path=metrics_path,
        epochs=10,
        batch_size=8,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert set(report["labels"]) == {"Hello", "Water"}
    assert "precision" in report and "recall" in report and "f1_score" in report
    assert len(report["confusion_matrix"]) == 2

    engine = SignInferenceEngine(model_path=model_path, device="cpu")
    test_seq = np.zeros((1, 30, 258), dtype=np.float32)
    test_seq[0, :, 195:258] = 0.4
    pred = engine.predict_sequence(test_seq, has_active_hands=True)
    assert pred.latency_ms < 100.0


def test_contextual_speech_prompt_matching():
    """Verify Speech-to-Visual contextual sign prompt matching."""
    prompts = match_contextual_prompts("Please bring some water, I need a doctor")
    glosses = [p["gloss"] for p in prompts]
    assert "Please" in glosses
    assert "Water" in glosses
    assert "Doctor" in glosses
