"""Asynchronous and thread-safe 30-frame sliding window buffer (shape: 1 x 30 x 258)."""

from __future__ import annotations

import asyncio
from collections import deque
import threading
from typing import Deque, Optional

import numpy as np

from ml_pipeline.extractor import FEATURE_DIM

DEFAULT_SEQUENCE_LENGTH = 30


class SlidingWindowBuffer:
    """Maintains a rolling window of the most recent N normalized landmark frames."""

    def __init__(self, sequence_length: int = DEFAULT_SEQUENCE_LENGTH, feature_dim: int = FEATURE_DIM) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self._buffer: Deque[np.ndarray] = deque(maxlen=sequence_length)
        self._thread_lock = threading.Lock()
        self._async_lock: Optional[asyncio.Lock] = None

    def _get_async_lock(self) -> asyncio.Lock:
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        return self._async_lock

    def push(self, frame_vec: np.ndarray) -> int:
        """Synchronously append a (258,) frame vector and return current buffer fill count."""
        vec = np.asarray(frame_vec, dtype=np.float32)
        if vec.shape != (self.feature_dim,):
            raise ValueError(f"Expected shape ({self.feature_dim},), got {vec.shape}")
        with self._thread_lock:
            self._buffer.append(vec)
            return len(self._buffer)

    async def push_async(self, frame_vec: np.ndarray) -> int:
        """Asynchronously append a (258,) frame vector and return current buffer fill count."""
        async with self._get_async_lock():
            return self.push(frame_vec)

    @property
    def count(self) -> int:
        with self._thread_lock:
            return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        with self._thread_lock:
            return len(self._buffer) == self.sequence_length

    def get_sequence(self) -> Optional[np.ndarray]:
        """Return buffered sequence of shape (1, 30, 258) if full, else None."""
        with self._thread_lock:
            if len(self._buffer) < self.sequence_length:
                return None
            seq = np.stack(list(self._buffer), axis=0).astype(np.float32, copy=False)
            return np.expand_dims(seq, axis=0)  # (1, sequence_length, feature_dim)

    def get_raw_window(self) -> Optional[np.ndarray]:
        """Return buffered sequence of shape (30, 258) if full, else None."""
        with self._thread_lock:
            if len(self._buffer) < self.sequence_length:
                return None
            return np.stack(list(self._buffer), axis=0).astype(np.float32, copy=False)

    def clear(self) -> None:
        with self._thread_lock:
            self._buffer.clear()
