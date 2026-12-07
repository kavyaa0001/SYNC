"""FastAPI + WebSocket server for SYNC real-time bidirectional sign interpretation."""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Deque, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from backend.tts_engine import OfflineTTSEngine
from ml_pipeline.buffer import DEFAULT_SEQUENCE_LENGTH, SlidingWindowBuffer
from ml_pipeline.collect_data import (
    DEFAULT_DATASET_DIR,
    get_dataset_stats,
    sanitize_label,
    save_sequence,
)
from ml_pipeline.extractor import (
    FEATURE_DIM,
    HolisticExtractor,
    decode_frame_from_base64,
    decode_frame_from_bytes,
)
from ml_pipeline.inference import DEFAULT_CONFIDENCE_THRESHOLD, SignInferenceEngine
from ml_pipeline.model import DEFAULT_MODEL_PATH, initialize_starter_weights
from ml_pipeline.normalizer import normalize_frame
from ml_pipeline.train import DEFAULT_METRICS_PATH, train_model
from ml_pipeline.vocabulary import SIGN_VISUAL_CUES, STARTER_VOCABULARY, match_contextual_prompts


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class SpeechPromptRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class RecordSequenceRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    sequence: List[List[float]]
    already_normalized: bool = True


class TrainRequest(BaseModel):
    epochs: int = Field(default=35, ge=5, le=200)
    batch_size: int = Field(default=16, ge=2, le=128)
    learning_rate: float = Field(default=1e-3, gt=1e-5, lt=0.1)
    include_synthetic_starter: bool = False


class AppState:
    """Shared application state initialized during lifespan."""

    def __init__(self) -> None:
        self.extractor: Optional[HolisticExtractor] = None
        self.inference: Optional[SignInferenceEngine] = None
        self.tts: Optional[OfflineTTSEngine] = None
        self.cv_executor: Optional[ThreadPoolExecutor] = None
        self.train_lock = threading.Lock()
        self.training_status: Dict[str, Any] = {
            "state": "idle",  # idle | running | completed | error
            "epoch": 0,
            "total_epochs": 0,
            "loss": None,
            "val_accuracy": None,
            "metrics": None,
            "error": None,
        }


state = AppState()


def _load_saved_metrics() -> Optional[Dict[str, Any]]:
    if DEFAULT_METRICS_PATH.exists():
        try:
            return json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_starter_weights(DEFAULT_MODEL_PATH, STARTER_VOCABULARY)
    state.cv_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sync-cv")
    state.extractor = HolisticExtractor(model_complexity=0)
    state.inference = SignInferenceEngine(
        model_path=DEFAULT_MODEL_PATH,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        device="cpu",
    )
    state.tts = OfflineTTSEngine()
    saved_metrics = _load_saved_metrics()
    if saved_metrics:
        state.training_status["metrics"] = saved_metrics

    try:
        yield
    finally:
        if state.extractor is not None:
            state.extractor.close()
        if state.tts is not None:
            state.tts.shutdown()
        if state.cv_executor is not None:
            state.cv_executor.shutdown(wait=False)
            state.cv_executor = None


app = FastAPI(
    title="SYNC: Real-Time Two-Way Sign Language Interpretation Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Return engine status, active vocabulary, and local CPU readiness."""
    labels = state.inference.labels if state.inference else STARTER_VOCABULARY
    meta = state.inference.metadata if state.inference else {}
    return {
        "status": "ok",
        "device": "cpu",
        "privacy_mode": "in_ram_local_only",
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "sequence_length": DEFAULT_SEQUENCE_LENGTH,
        "feature_dim": FEATURE_DIM,
        "labels_count": len(labels),
        "labels": labels,
        "is_starter_weights": bool(meta.get("is_starter_weights", True)),
        "tts_server_ready": bool(state.tts and state.tts.is_ready),
    }


@app.get("/api/vocabulary")
def get_vocabulary() -> Dict[str, Any]:
    """Return active model vocabulary and visual cue cards for Speech-to-Visual prompts."""
    active_labels = state.inference.labels if state.inference else STARTER_VOCABULARY
    all_labels = list(dict.fromkeys([*STARTER_VOCABULARY, *active_labels]))
    items = []
    for gloss in all_labels:
        cue_info = SIGN_VISUAL_CUES.get(gloss, {})
        items.append(
            {
                "gloss": gloss,
                "category": cue_info.get("category", "Custom"),
                "cue": cue_info.get("cue", f"Custom trained gesture for '{gloss}'."),
                "active_in_model": gloss in active_labels,
            }
        )
    return {"vocabulary": items, "active_labels": active_labels}


@app.post("/api/speech-prompts")
def generate_speech_prompts(payload: SpeechPromptRequest) -> Dict[str, Any]:
    """Match spoken words into high-contrast contextual sign prompt cards."""
    active_labels = state.inference.labels if state.inference else STARTER_VOCABULARY
    merged = list(dict.fromkeys([*active_labels, *STARTER_VOCABULARY]))
    prompts = match_contextual_prompts(payload.text, vocabulary=merged)
    return {"text": payload.text, "prompts": prompts}


@app.post("/api/tts")
def speak_text(payload: TTSRequest) -> Dict[str, Any]:
    """Trigger offline pyttsx3 speech playback on the local backend."""
    if state.tts is None:
        raise HTTPException(status_code=503, detail="TTS engine not initialized")
    queued = state.tts.speak(payload.text)
    return {
        "queued": queued,
        "server_tts_ready": state.tts.is_ready,
        "text": payload.text,
    }


@app.get("/api/dataset/stats")
def dataset_stats() -> Dict[str, Any]:
    """Return recorded 30-frame sequence counts per sign label."""
    counts = get_dataset_stats(DEFAULT_DATASET_DIR)
    total = sum(counts.values())
    recorded_classes = sum(1 for c in counts.values() if c > 0)
    return {
        "counts": counts,
        "total_sequences": total,
        "recorded_classes": recorded_classes,
    }


@app.post("/api/dataset/record")
def record_sequence(payload: RecordSequenceRequest) -> Dict[str, Any]:
    """Save a (30, 258) landmark sequence from JSON payload."""
    arr = np.asarray(payload.sequence, dtype=np.float32)
    if arr.shape != (DEFAULT_SEQUENCE_LENGTH, FEATURE_DIM):
        raise HTTPException(
            status_code=422,
            detail=f"Sequence must have shape ({DEFAULT_SEQUENCE_LENGTH}, {FEATURE_DIM}), got {arr.shape}",
        )
    saved_path = save_sequence(
        label=payload.label,
        sequence=arr,
        dataset_dir=DEFAULT_DATASET_DIR,
        already_normalized=payload.already_normalized,
    )
    return {
        "saved": True,
        "label": payload.label.strip(),
        "path": str(saved_path.name),
        "stats": dataset_stats(),
    }


@app.delete("/api/dataset/{label}")
def clear_label_sequences(label: str) -> Dict[str, Any]:
    """Delete recorded .npy sequences for a given sign label."""
    slug = sanitize_label(label)
    class_dir = Path(DEFAULT_DATASET_DIR) / slug
    if class_dir.exists() and class_dir.is_dir():
        shutil.rmtree(class_dir)
    return {"cleared": label, "stats": dataset_stats()}


def _run_training_job(req: TrainRequest) -> None:
    def _on_progress(epoch: int, total: int, loss: float, val_acc: float) -> None:
        state.training_status.update(
            {
                "state": "running",
                "epoch": epoch,
                "total_epochs": total,
                "loss": round(loss, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )

    try:
        metrics = train_model(
            dataset_dir=DEFAULT_DATASET_DIR,
            model_path=DEFAULT_MODEL_PATH,
            metrics_path=DEFAULT_METRICS_PATH,
            epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            include_synthetic_starter=req.include_synthetic_starter,
            progress_callback=_on_progress,
        )
        if state.inference is not None:
            state.inference.reload(DEFAULT_MODEL_PATH)

        state.training_status.update(
            {
                "state": "completed",
                "epoch": req.epochs,
                "total_epochs": req.epochs,
                "metrics": metrics,
                "error": None,
            }
        )
    except Exception as exc:
        state.training_status.update(
            {
                "state": "error",
                "error": str(exc),
            }
        )


@app.post("/api/train")
def start_training(req: TrainRequest) -> Dict[str, Any]:
    """Trigger BiLSTM model training in background and hot-reload weights on completion."""
    with state.train_lock:
        if state.training_status.get("state") == "running":
            raise HTTPException(status_code=409, detail="Training job is already running")

        state.training_status.update(
            {
                "state": "running",
                "epoch": 0,
                "total_epochs": req.epochs,
                "loss": None,
                "val_accuracy": None,
                "error": None,
            }
        )
        worker = threading.Thread(target=_run_training_job, args=(req,), daemon=True)
        worker.start()

    return {"started": True, "status": state.training_status}


@app.get("/api/train/status")
def get_training_status() -> Dict[str, Any]:
    """Return current training progress and latest validation metrics."""
    if state.training_status.get("metrics") is None:
        saved = _load_saved_metrics()
        if saved:
            state.training_status["metrics"] = saved
    return state.training_status


def _process_frame_sync(
    frame_bgr: np.ndarray,
    buffer: SlidingWindowBuffer,
) -> Dict[str, Any]:
    """Extract 258-dim landmarks, normalize, buffer, and run BiLSTM inference in RAM."""
    if state.extractor is None or state.inference is None:
        raise RuntimeError("ML pipeline not initialized")

    extraction = state.extractor.process_bgr(frame_bgr)
    normalized = normalize_frame(extraction.keypoints)
    buf_count = buffer.push(normalized)
    has_hands = extraction.has_left_hand or extraction.has_right_hand

    seq = buffer.get_sequence()
    if seq is None:
        return {
            "normalized": normalized,
            "landmarks": extraction.landmarks_2d,
            "has_pose": extraction.has_pose,
            "has_left_hand": extraction.has_left_hand,
            "has_right_hand": extraction.has_right_hand,
            "buffer_count": buf_count,
            "buffer_size": buffer.sequence_length,
            "confirmed_gloss": None,
            "emitted_gloss": None,
            "raw_top_gloss": None,
            "confidence": 0.0,
            "threshold_passed": False,
            "vote_count": 0,
            "voting_window": state.inference.voting_window,
            "latency_ms": 0.0,
            "top_k": [],
        }

    pred = state.inference.predict_sequence(seq, has_active_hands=has_hands)
    return {
        "normalized": normalized,
        "landmarks": extraction.landmarks_2d,
        "has_pose": extraction.has_pose,
        "has_left_hand": extraction.has_left_hand,
        "has_right_hand": extraction.has_right_hand,
        "buffer_count": buf_count,
        "buffer_size": buffer.sequence_length,
        "confirmed_gloss": pred.confirmed_gloss,
        "emitted_gloss": pred.emitted_gloss,
        "raw_top_gloss": pred.raw_top_gloss,
        "confidence": round(pred.confidence, 4),
        "threshold_passed": pred.threshold_passed,
        "vote_count": pred.vote_count,
        "voting_window": pred.voting_window,
        "latency_ms": round(pred.latency_ms, 2),
        "top_k": pred.top_k,
    }


@app.websocket("/ws/sign")
async def sign_stream_websocket(websocket: WebSocket) -> None:
    """Low-latency bidirectional WebSocket for 25-30 FPS sign detection & dataset recording."""
    await websocket.accept()
    buffer = SlidingWindowBuffer(sequence_length=DEFAULT_SEQUENCE_LENGTH, feature_dim=FEATURE_DIM)
    frame_times: Deque[float] = deque(maxlen=30)

    record_active = False
    record_label = ""
    record_frames: List[np.ndarray] = []
    tts_mode = "browser"
    tts_muted = False

    loop = asyncio.get_running_loop()

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            frame_bgr: Optional[np.ndarray] = None

            if message.get("bytes") is not None:
                frame_bgr = decode_frame_from_bytes(message["bytes"])
            elif message.get("text") is not None:
                raw_text = message["text"]
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    frame_bgr = decode_frame_from_base64(raw_text)
                    data = {}

                msg_type = data.get("type", "frame")
                if msg_type == "config":
                    tts_mode = data.get("tts_mode", tts_mode)
                    tts_muted = bool(data.get("tts_muted", tts_muted))
                    await websocket.send_json({"type": "config_ack", "tts_mode": tts_mode, "tts_muted": tts_muted})
                    continue
                elif msg_type == "reset_buffer":
                    buffer.clear()
                    if state.inference:
                        state.inference.reset_state()
                    await websocket.send_json({"type": "buffer_reset", "buffer_count": 0, "buffer_size": 30})
                    continue
                elif msg_type == "start_record":
                    label = str(data.get("label", "")).strip()
                    if not label:
                        await websocket.send_json({"type": "record_error", "error": "Label cannot be empty"})
                        continue
                    record_active = True
                    record_label = label
                    record_frames = []
                    await websocket.send_json(
                        {"type": "record_started", "label": record_label, "total": DEFAULT_SEQUENCE_LENGTH}
                    )
                    continue
                elif msg_type == "cancel_record":
                    record_active = False
                    record_frames = []
                    await websocket.send_json({"type": "record_cancelled"})
                    continue

                if "tts_mode" in data:
                    tts_mode = data["tts_mode"]
                if "tts_muted" in data:
                    tts_muted = bool(data["tts_muted"])
                if "image" in data:
                    frame_bgr = decode_frame_from_base64(data["image"])

            if frame_bgr is None:
                await websocket.send_json({"type": "error", "error": "Invalid or empty image frame"})
                continue

            result = await loop.run_in_executor(state.cv_executor, _process_frame_sync, frame_bgr, buffer)

            now = time.perf_counter()
            frame_times.append(now)
            fps = 0.0
            if len(frame_times) >= 2:
                span = frame_times[-1] - frame_times[0]
                if span > 0:
                    fps = (len(frame_times) - 1) / span

            normalized_vec = result.pop("normalized")

            # Handle live dataset recording directly from the browser stream
            record_status = None
            if record_active:
                record_frames.append(normalized_vec)
                captured = len(record_frames)
                if captured >= DEFAULT_SEQUENCE_LENGTH:
                    seq_arr = np.stack(record_frames[:DEFAULT_SEQUENCE_LENGTH], axis=0)
                    saved_path = save_sequence(
                        label=record_label,
                        sequence=seq_arr,
                        dataset_dir=DEFAULT_DATASET_DIR,
                        already_normalized=True,
                    )
                    record_active = False
                    record_frames = []
                    record_status = {
                        "state": "completed",
                        "label": record_label,
                        "captured": DEFAULT_SEQUENCE_LENGTH,
                        "total": DEFAULT_SEQUENCE_LENGTH,
                        "saved_file": saved_path.name,
                    }
                else:
                    record_status = {
                        "state": "recording",
                        "label": record_label,
                        "captured": captured,
                        "total": DEFAULT_SEQUENCE_LENGTH,
                    }

            emitted = result.get("emitted_gloss")
            if emitted and not tts_muted and tts_mode == "pyttsx3" and state.tts is not None:
                state.tts.speak(emitted)

            payload = {
                "type": "prediction",
                "fps": round(fps, 1),
                "record": record_status,
                **result,
            }
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass


_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
