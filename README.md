# SYNC: Real-Time Two-Way Sign Language Interpretation & Assistive Communication Platform

**SYNC** is a local-first, privacy-preserving, real-time bidirectional assistive communication web application built with **FastAPI**, **PyTorch (BiLSTM)**, **Google MediaPipe Holistic**, **OpenCV**, **pyttsx3**, and **React (Vite + Tailwind CSS)**.

All video frames are processed strictly in RAM on standard consumer CPUs (no GPU required, no video stored to disk), targeting **25–30 FPS** optical landmark processing and **<100 ms** sequence inference latency.

---

## Architecture & Directory Structure

```text
SYNC/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI server, /ws/sign WebSocket, training & TTS endpoints
│   └── tts_engine.py        # Non-blocking offline pyttsx3 worker thread
├── ml_pipeline/
│   ├── __init__.py
│   ├── vocabulary.py        # 20 essential ISL/ASL phrases & Speech-to-Visual cue cards
│   ├── extractor.py         # MediaPipe Holistic 258-dim extractor (33*4 + 21*3 + 21*3)
│   ├── normalizer.py        # Wrist-relative centering & wrist-to-MCP scale invariance
│   ├── buffer.py            # Async/thread-safe 30-frame sliding window (1 x 30 x 258)
│   ├── model.py             # PyTorch BiLSTM (258 -> 128x2, 2 layers, dropout=0.3) + starter init
│   ├── inference.py         # Softmax >=85% confidence gating + multi-frame majority voting
│   ├── collect_data.py      # Standalone OpenCV webcam collector & .npy dataset manager
│   └── train.py             # Adam + CrossEntropyLoss + Precision/Recall/F1/Confusion Matrix
├── frontend/                # React + Vite + Tailwind CSS dashboard
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       ├── components/
│       │   ├── TelemetryBar.jsx
│       │   ├── SignCameraPanel.jsx
│       │   ├── ConversationPanel.jsx
│       │   └── DatasetTrainingPanel.jsx
│       ├── constants/landmarks.js
│       └── utils/speech.js
├── tests/
│   ├── test_pipeline.py     # Unit tests for 258-dim extraction & (1, 30, 258) BiLSTM
│   └── test_api.py          # FastAPI REST & WebSocket integration tests
├── scripts/
│   └── start_dev.ps1        # Launch backend + frontend concurrently on Windows
└── requirements.txt
```

---

## 1. Prerequisites

- **Python 3.10+** (tested with Python 3.11)
- **Node.js 18+** and **npm**
- A webcam & microphone (optional for testing REST/training endpoints or manual text input)

---

## 2. Backend Setup (Python)

Create and activate a virtual environment, then install dependencies:

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> **Note:** On first startup, `ml_pipeline/model.py` automatically initializes deterministic starter BiLSTM weights at `models/sync_bilstm.pt` for the 20 pre-configured ISL/ASL phrases so the application runs immediately out-of-the-box.

---

## 3. Frontend Setup (React + Vite)

```bash
cd frontend
npm install
cd ..
```

---

## 4. Running the Application Locally

### Option A: Two-Terminal Launch
**Terminal 1 — FastAPI ML Backend (`http://127.0.0.1:8000`):**
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — React Vite Frontend (`http://localhost:5173`):**
```bash
cd frontend
npm run dev
```

Open **http://localhost:5173** in Chrome or Microsoft Edge (recommended for Web Speech API STT support).

### Option B: Windows One-Step Launcher
```powershell
.\scripts\start_dev.ps1
```

---

## 5. Collecting Custom Sign Data & Training

You can record custom 30-frame sign sequences directly inside the **Dataset & Training Mode** tab in the browser UI and click **Train Model** to retrain and hot-reload the BiLSTM weights with live Precision, Recall, F1-score, and Confusion Matrix metrics.

Alternatively, you can collect sequences and train from the CLI:

```bash
# Record 10 sequences of 30 frames each via OpenCV webcam
python -m ml_pipeline.collect_data --label "Hello" --sequences 10
python -m ml_pipeline.collect_data --label "Water" --sequences 10

# Train BiLSTM classifier (Adam + CrossEntropyLoss)
python -m ml_pipeline.train --epochs 35 --batch-size 16
```

To test the training pipeline immediately before recording real webcam sequences:
```bash
python -m ml_pipeline.train --epochs 20 --synthetic-starter
```

---

## 6. Running Automated Tests

```bash
pytest -v
```

This verifies:
- `258`-dimensional MediaPipe Holistic vector extraction (`33*4 + 21*3 + 21*3`) & missing-hand zero-filling
- Wrist-relative spatial centering & scale-invariance normalization
- `30`-frame sliding window buffering `(1, 30, 258)`
- `(1, 30, 258)` PyTorch BiLSTM forward pass, Softmax probabilities, and starter weight initialization
- Strict `>= 85%` Softmax confidence gating & temporal majority voting
- End-to-end training metrics & FastAPI WebSocket streaming
