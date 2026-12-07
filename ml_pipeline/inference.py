"""Confidence gating (>=85%), temporal majority voting, and low-latency BiLSTM inference."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Deque, Dict, List, Optional

import numpy as np
import torch

from ml_pipeline.model import DEFAULT_MODEL_PATH, SignBiLSTM, load_model

DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_VOTING_WINDOW = 5
DEFAULT_MIN_VOTES = 3
DEFAULT_EMIT_COOLDOWN_SEC = 1.6


@dataclass
class InferencePrediction:
    """Result of evaluating a 30-frame sequence with confidence gating and smoothing."""

    confirmed_gloss: Optional[str]
    emitted_gloss: Optional[str]  # Non-null only on fresh trigger after cooldown
    raw_top_gloss: str
    confidence: float
    threshold_passed: bool
    vote_count: int
    voting_window: int
    latency_ms: float
    top_k: List[Dict[str, object]]


class SignInferenceEngine:
    """Thread-safe BiLSTM inference engine with >=85% Softmax gating and majority voting."""

    def __init__(
        self,
        model: Optional[SignBiLSTM] = None,
        labels: Optional[List[str]] = None,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        voting_window: int = DEFAULT_VOTING_WINDOW,
        min_votes: int = DEFAULT_MIN_VOTES,
        emit_cooldown_sec: float = DEFAULT_EMIT_COOLDOWN_SEC,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.voting_window = int(voting_window)
        self.min_votes = int(min_votes)
        self.emit_cooldown_sec = float(emit_cooldown_sec)

        self._lock = threading.RLock()
        if model is not None and labels is not None:
            self.model = model.to(self.device).eval()
            self.labels = list(labels)
            self.metadata: Dict[str, object] = {"is_starter_weights": False}
        else:
            self.model, self.labels, self.metadata = load_model(self.model_path, device=device)

        self._vote_buffer: Deque[Optional[str]] = deque(maxlen=self.voting_window)
        self._last_emitted_gloss: Optional[str] = None
        self._last_emit_time: float = 0.0

    def reload(self, model_path: Optional[Path | str] = None) -> Dict[str, object]:
        """Hot-reload model checkpoint from disk after retraining."""
        with self._lock:
            target_path = Path(model_path) if model_path else self.model_path
            model, labels, metadata = load_model(target_path, device=str(self.device))
            self.model = model
            self.labels = labels
            self.metadata = metadata
            self.model_path = target_path
            self.reset_state()
            return metadata

    def reset_state(self) -> None:
        """Clear temporal voting history and debounce timers."""
        with self._lock:
            self._vote_buffer.clear()
            self._last_emitted_gloss = None
            self._last_emit_time = 0.0

    @torch.inference_mode()
    def predict_sequence(
        self,
        sequence: np.ndarray,
        has_active_hands: bool = True,
        now: Optional[float] = None,
    ) -> InferencePrediction:
        """Run BiLSTM inference on a (1, 30, 258) or (30, 258) array.

        Applies strict Softmax confidence gating (>=85%) and multi-frame majority voting.
        """
        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)
        if arr.ndim != 3:
            raise ValueError(f"Expected shape (1, T, 258) or (T, 258), got {arr.shape}")

        t0 = time.perf_counter()
        with self._lock:
            tensor = torch.from_numpy(arr).to(self.device)
            probs_tensor = self.model.predict_proba(tensor)[0]
            probs = probs_tensor.detach().cpu().numpy()

            top_idx = int(np.argmax(probs))
            confidence = float(probs[top_idx])
            raw_top_gloss = self.labels[top_idx] if top_idx < len(self.labels) else "Unknown"

            # Top-3 breakdown for UI diagnostics
            top_indices = np.argsort(probs)[::-1][:3]
            top_k = [
                {
                    "gloss": self.labels[int(i)] if int(i) < len(self.labels) else "Unknown",
                    "confidence": round(float(probs[int(i)]), 4),
                }
                for i in top_indices
            ]

            threshold_passed = has_active_hands and (confidence >= self.confidence_threshold)
            self._vote_buffer.append(raw_top_gloss if threshold_passed else None)

            # Temporal majority vote over recent threshold-passing predictions
            valid_votes = [v for v in self._vote_buffer if v is not None]
            confirmed_gloss: Optional[str] = None
            vote_count = 0
            if valid_votes:
                candidate, count = Counter(valid_votes).most_common(1)[0]
                vote_count = count
                if count >= self.min_votes:
                    confirmed_gloss = candidate

            current_time = now if now is not None else time.monotonic()
            emitted_gloss: Optional[str] = None
            if confirmed_gloss is not None:
                if (
                    confirmed_gloss != self._last_emitted_gloss
                    or (current_time - self._last_emit_time) >= self.emit_cooldown_sec
                ):
                    emitted_gloss = confirmed_gloss
                    self._last_emitted_gloss = confirmed_gloss
                    self._last_emit_time = current_time
            else:
                # Reset last gloss once buffer drops to idle so repeating the same sign later works cleanly
                if not valid_votes:
                    self._last_emitted_gloss = None

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return InferencePrediction(
            confirmed_gloss=confirmed_gloss,
            emitted_gloss=emitted_gloss,
            raw_top_gloss=raw_top_gloss,
            confidence=confidence,
            threshold_passed=threshold_passed,
            vote_count=vote_count,
            voting_window=self.voting_window,
            latency_ms=latency_ms,
            top_k=top_k,
        )
