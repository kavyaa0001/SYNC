"""Integration tests for SYNC FastAPI endpoints and WebSocket stream."""

from __future__ import annotations

import base64

import cv2
from fastapi.testclient import TestClient
import numpy as np

from backend.main import app


def test_health_and_vocabulary_endpoints():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["feature_dim"] == 258
        assert body["sequence_length"] == 30
        assert body["confidence_threshold"] == 0.85
        assert body["labels_count"] >= 20

        vocab_res = client.get("/api/vocabulary")
        assert vocab_res.status_code == 200
        vocab_data = vocab_res.json()
        assert len(vocab_data["vocabulary"]) >= 20

        prompt_res = client.post("/api/speech-prompts", json={"text": "Hello, do you need water?"})
        assert prompt_res.status_code == 200
        glosses = [p["gloss"] for p in prompt_res.json()["prompts"]]
        assert "Hello" in glosses
        assert "Water" in glosses


def test_websocket_sign_stream_frame_processing():
    """Send a synthetic blank RGB JPEG over WebSocket and verify 30-frame buffer & JSON telemetry."""
    dummy_img = np.zeros((120, 160, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", dummy_img)
    assert ok
    b64_frame = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

    with TestClient(app) as client:
        with client.websocket_connect("/ws/sign") as ws:
            ws.send_json({"type": "frame", "image": b64_frame})
            msg = ws.receive_json()
            assert msg["type"] == "prediction"
            assert msg["buffer_count"] == 1
            assert msg["buffer_size"] == 30
            assert "landmarks" in msg
            assert "latency_ms" in msg
