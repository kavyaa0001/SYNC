"""Offline, low-latency Text-to-Speech worker powered by pyttsx3."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Optional

logger = logging.getLogger(__name__)


class OfflineTTSEngine:
    """Runs pyttsx3 in a dedicated daemon worker thread so FastAPI remains non-blocking."""

    def __init__(self, rate: int = 175, volume: float = 1.0) -> None:
        self._rate = rate
        self._volume = volume
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=8)
        self._stop_event = threading.Event()
        self._ready = False
        self._thread = threading.Thread(target=self._worker_loop, name="sync-tts-worker", daemon=True)
        self._thread.start()

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _worker_loop(self) -> None:
        com_initialized = False
        try:
            try:
                import pythoncom  # type: ignore

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            self._ready = True
        except Exception as exc:
            logger.warning("pyttsx3 unavailable in this environment: %s", exc)
            engine = None
            self._ready = False

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if text is None:
                break
            if engine is not None and text.strip():
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as exc:
                    logger.debug("TTS playback skipped: %s", exc)

        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        if com_initialized:
            try:
                import pythoncom  # type: ignore

                pythoncom.CoUninitialize()
            except Exception:
                pass

    def speak(self, text: str) -> bool:
        """Enqueue text for asynchronous offline speech playback."""
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(cleaned)
            return True
        except queue.Full:
            return False

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
