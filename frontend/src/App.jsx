import React, { useCallback, useEffect, useRef, useState } from "react";
import { Database, HandMetal, Layers, Server, Shield } from "lucide-react";
import ConversationPanel from "./components/ConversationPanel";
import DatasetTrainingPanel from "./components/DatasetTrainingPanel";
import SignCameraPanel from "./components/SignCameraPanel";
import TelemetryBar from "./components/TelemetryBar";
import { STARTER_VOCAB_ITEMS } from "./constants/vocabulary";
import { apiUrl, getBackendBaseUrl, setBackendBaseUrl, wsUrl } from "./utils/api";
import { speakText } from "./utils/speech";

function formatNow() {
  return new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export default function App() {
  const [activeTab, setActiveTab] = useState("interpreter"); // 'interpreter' | 'training'
  const [backendUrl, setBackendUrl] = useState(() => getBackendBaseUrl());
  const [backendDraft, setBackendDraft] = useState(() => getBackendBaseUrl());
  const [showBackendPanel, setShowBackendPanel] = useState(false);

  const [health, setHealth] = useState({
    is_starter_weights: true,
    labels: [],
    labels_count: 20,
  });
  const [vocabulary, setVocabulary] = useState(STARTER_VOCAB_ITEMS);

  // Webcam & WebSocket state
  const [mediaStream, setMediaStream] = useState(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [wsConnected, setWsConnected] = useState(false);
  const [showSkeleton, setShowSkeleton] = useState(true);

  // Live inference & telemetry state
  const [prediction, setPrediction] = useState({
    fps: 0,
    latency_ms: 0,
    buffer_count: 0,
    buffer_size: 30,
    confidence: 0,
    threshold_passed: false,
    confirmed_gloss: null,
    emitted_gloss: null,
    raw_top_gloss: null,
    vote_count: 0,
    voting_window: 5,
    landmarks: null,
    top_k: [],
  });
  const [recordProgress, setRecordProgress] = useState(null);

  // Bidirectional communication state
  const [sentenceWords, setSentenceWords] = useState([]);
  const [messages, setMessages] = useState([]);
  const [ttsMuted, setTtsMuted] = useState(false);
  const [ttsEngine, setTtsEngine] = useState("browser");
  const [autoAppend, setAutoAppend] = useState(true);
  const [lastSpoken, setLastSpoken] = useState("");

  // Refs for streaming loop
  const wsRef = useRef(null);
  const captureVideoRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const inFlightRef = useRef(false);
  const lastFrameSentAtRef = useRef(0);
  const ttsMutedRef = useRef(ttsMuted);
  const ttsEngineRef = useRef(ttsEngine);
  const autoAppendRef = useRef(autoAppend);

  useEffect(() => {
    ttsMutedRef.current = ttsMuted;
  }, [ttsMuted]);

  useEffect(() => {
    ttsEngineRef.current = ttsEngine;
  }, [ttsEngine]);

  useEffect(() => {
    autoAppendRef.current = autoAppend;
  }, [autoAppend]);

  const loadMetadata = useCallback(async () => {
    try {
      const [hRes, vRes] = await Promise.all([
        fetch(apiUrl("/api/health")),
        fetch(apiUrl("/api/vocabulary")),
      ]);
      if (hRes.ok) {
        const hType = hRes.headers.get("content-type") || "";
        if (hType.includes("application/json")) {
          setHealth(await hRes.json());
        }
      }
      if (vRes.ok) {
        const vType = vRes.headers.get("content-type") || "";
        if (vType.includes("application/json")) {
          const vData = await vRes.json();
          if (Array.isArray(vData.vocabulary) && vData.vocabulary.length > 0) {
            setVocabulary(vData.vocabulary);
          }
        }
      }
    } catch {
      // Fallback to built-in STARTER_VOCAB_ITEMS when running standalone
    }
  }, [backendUrl]);

  useEffect(() => {
    loadMetadata();
  }, [loadMetadata]);

  // WebSocket lifecycle
  useEffect(() => {
    const targetWsUrl = wsUrl("/ws/sign");
    let reconnectTimer = null;
    let closedByEffect = false;

    const connect = () => {
      const ws = new WebSocket(targetWsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        inFlightRef.current = false;
        ws.send(
          JSON.stringify({
            type: "config",
            tts_mode: ttsEngineRef.current,
            tts_muted: ttsMutedRef.current,
          })
        );
      };

      ws.onmessage = (event) => {
        inFlightRef.current = false;
        try {
          const data = JSON.parse(event.data);
          if (data.type === "record_started") {
            setRecordProgress({
              state: "recording",
              label: data.label,
              captured: 0,
              total: data.total || 30,
            });
            return;
          }
          if (data.type === "buffer_reset") {
            setPrediction((prev) => ({
              ...prev,
              buffer_count: 0,
              confirmed_gloss: null,
              confidence: 0,
              threshold_passed: false,
            }));
            return;
          }
          if (data.type === "prediction") {
            setPrediction(data);
            if (data.record) {
              setRecordProgress(data.record);
            }
            if (data.emitted_gloss) {
              const gloss = data.emitted_gloss;
              setLastSpoken(gloss);

              if (autoAppendRef.current) {
                setSentenceWords((prev) => [...prev, gloss]);
              }
              setMessages((prev) => [
                ...prev,
                {
                  id: `${Date.now()}-${Math.random()}`,
                  sender: "sign",
                  text: gloss,
                  confidence: data.confidence,
                  timestamp: formatNow(),
                },
              ]);

              if (!ttsMutedRef.current && ttsEngineRef.current === "browser") {
                speakText({ text: gloss, engine: "browser", muted: false });
              }
            }
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        setWsConnected(false);
        inFlightRef.current = false;
        if (!closedByEffect) {
          reconnectTimer = setTimeout(connect, 2500);
        }
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connect();
    return () => {
      closedByEffect = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (wsRef.current) wsRef.current.close();
    };
  }, [backendUrl]);

  // Sync TTS configuration changes to backend WebSocket
  useEffect(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          type: "config",
          tts_mode: ttsEngine,
          tts_muted: ttsMuted,
        })
      );
    }
  }, [ttsEngine, ttsMuted]);

  // Attach MediaStream to hidden offscreen capture video
  useEffect(() => {
    const vid = captureVideoRef.current;
    if (!vid) return;
    if (mediaStream) {
      vid.srcObject = mediaStream;
      vid.play().catch(() => {});
    } else {
      vid.srcObject = null;
    }
  }, [mediaStream]);

  // 30 FPS frame streaming loop
  useEffect(() => {
    if (!cameraActive || !mediaStream) return;

    let rafId = null;
    const TARGET_INTERVAL_MS = 33; // ~30 FPS

    const tick = (now) => {
      rafId = requestAnimationFrame(tick);
      const ws = wsRef.current;
      const vid = captureVideoRef.current;
      const canvas = captureCanvasRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN || !vid || !canvas) return;
      if (vid.readyState < 2) return;

      // Flow control: prevent queue backlog while preserving 25-30 FPS
      if (inFlightRef.current && now - lastFrameSentAtRef.current < 250) {
        return;
      }
      if (now - lastFrameSentAtRef.current < TARGET_INTERVAL_MS) {
        return;
      }

      const vw = vid.videoWidth || 480;
      const vh = vid.videoHeight || 270;
      const maxDim = 320;
      const scale = Math.min(1, maxDim / Math.max(vw, vh));
      const targetW = Math.max(160, Math.round(vw * scale));
      const targetH = Math.max(120, Math.round(vh * scale));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(vid, 0, 0, targetW, targetH);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.62);

      inFlightRef.current = true;
      lastFrameSentAtRef.current = now;
      ws.send(
        JSON.stringify({
          type: "frame",
          image: dataUrl,
          tts_mode: ttsEngineRef.current,
          tts_muted: ttsMutedRef.current,
        })
      );
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [cameraActive, mediaStream]);

  const handleToggleCamera = async () => {
    setCameraError("");
    if (cameraActive && mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      setMediaStream(null);
      setCameraActive(false);
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Webcam API (getUserMedia) is not supported in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 360 },
          frameRate: { ideal: 30, max: 30 },
          facingMode: "user",
        },
        audio: false,
      });
      setMediaStream(stream);
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err?.message || "Camera permission denied or no webcam device found."
      );
    }
  };

  const handleResetBuffer = () => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "reset_buffer" }));
    }
  };

  const handleStartRecord = (label) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "start_record", label }));
    }
  };

  const handleSpeakSentence = () => {
    const text = sentenceWords.join(" ").trim();
    if (!text) return;
    setLastSpoken(text);
    speakText({ text, engine: ttsEngine, muted: ttsMuted });
  };

  const handleReplayLast = () => {
    const text = lastSpoken || sentenceWords.join(" ").trim();
    if (!text) return;
    speakText({ text, engine: ttsEngine, muted: false });
  };

  const handleSendSentenceToChat = () => {
    const text = sentenceWords.join(" ").trim();
    if (!text) return;
    setMessages((prev) => [
      ...prev,
      {
        id: `${Date.now()}-${Math.random()}`,
        sender: "sign",
        text,
        confidence: prediction?.confidence || null,
        timestamp: formatNow(),
      },
    ]);
    setLastSpoken(text);
    if (!ttsMuted) {
      speakText({ text, engine: ttsEngine, muted: false });
    }
    setSentenceWords([]);
  };

  const handleAddVoiceMessage = (text) => {
    setMessages((prev) => [
      ...prev,
      {
        id: `${Date.now()}-${Math.random()}`,
        sender: "voice",
        text,
        timestamp: formatNow(),
      },
    ]);
  };

  const handleQuickSignReply = (gloss) => {
    setSentenceWords((prev) => [...prev, gloss]);
    setMessages((prev) => [
      ...prev,
      {
        id: `${Date.now()}-${Math.random()}`,
        sender: "sign",
        text: gloss,
        confidence: 1.0,
        timestamp: formatNow(),
      },
    ]);
    setLastSpoken(gloss);
    if (!ttsMuted) {
      speakText({ text: gloss, engine: ttsEngine, muted: false });
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-50">
      {/* Offscreen video + canvas used to sample 30 FPS JPEG frames cleanly */}
      <video ref={captureVideoRef} muted playsInline className="hidden" />
      <canvas ref={captureCanvasRef} width={480} height={270} className="hidden" />

      <div className="mx-auto flex max-w-[1520px] flex-col gap-4 px-4 py-4 sm:px-6">
        {/* Top Brand & Navigation Header */}
        <header className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/90 px-5 py-3.5 shadow-lg">
          <div className="flex items-center gap-3.5">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-indigo-500 text-slate-950 shadow-md">
              <HandMetal className="h-6 w-6" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-xl font-black tracking-tight text-white">SYNC</h1>
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-300">
                  <Shield className="h-3 w-3" />
                  100% Local RAM Privacy
                </span>
                <span className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-[11px] font-semibold text-slate-300">
                  {health.labels_count || 20} Signs Active
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Real-Time Two-Way Sign Language Interpretation &amp; Assistive Communication
                Platform
              </p>
            </div>
          </div>

          {/* Mode Tabs & Backend URL Config */}
          <div className="flex flex-wrap items-center gap-2">
            <nav
              aria-label="Workspace Modes"
              className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-950 p-1"
            >
              <button
                type="button"
                onClick={() => setActiveTab("interpreter")}
                className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-bold transition ${
                  activeTab === "interpreter"
                    ? "bg-cyan-500 text-slate-950 shadow"
                    : "text-slate-300 hover:bg-slate-900 hover:text-white"
                }`}
              >
                <Layers className="h-4 w-4" />
                <span>Live Interpreter</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("training")}
                className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-bold transition ${
                  activeTab === "training"
                    ? "bg-indigo-500 text-white shadow"
                    : "text-slate-300 hover:bg-slate-900 hover:text-white"
                }`}
              >
                <Database className="h-4 w-4" />
                <span>Dataset &amp; Training Mode</span>
              </button>
            </nav>

            <button
              type="button"
              onClick={() => setShowBackendPanel((v) => !v)}
              title="Configure Python ML Backend Server URL"
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                wsConnected
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-200 hover:bg-amber-500/20"
              }`}
            >
              <Server className="h-4 w-4" />
              <span>{wsConnected ? "ML Engine Online" : "Connect ML Backend"}</span>
            </button>
          </div>
        </header>

        {/* Optional Remote ML Backend URL Panel (useful when frontend is deployed on Vercel) */}
        {showBackendPanel && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setBackendBaseUrl(backendDraft);
              setBackendUrl(getBackendBaseUrl());
              setShowBackendPanel(false);
            }}
            className="flex flex-wrap items-center gap-2 rounded-2xl border border-slate-800 bg-slate-900/90 px-4 py-3 text-xs"
          >
            <label htmlFor="backend-url-input" className="font-semibold text-slate-300">
              Python ML Backend URL:
            </label>
            <input
              id="backend-url-input"
              type="url"
              value={backendDraft}
              onChange={(e) => setBackendDraft(e.target.value)}
              placeholder="Leave empty for local, or paste e.g. https://your-backend.trycloudflare.com"
              className="min-w-[260px] flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500"
            />
            <button
              type="submit"
              className="rounded-xl bg-cyan-500 px-3.5 py-2 font-bold text-slate-950 hover:bg-cyan-400"
            >
              Save &amp; Connect
            </button>
            <button
              type="button"
              onClick={() => {
                setBackendDraft("");
                setBackendBaseUrl("");
                setBackendUrl("");
                setShowBackendPanel(false);
              }}
              className="rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 font-semibold text-slate-200 hover:bg-slate-700"
            >
              Reset Local
            </button>
          </form>
        )}

        {/* Live Performance Telemetry Bar */}
        <TelemetryBar
          wsConnected={wsConnected}
          fps={prediction.fps}
          latencyMs={prediction.latency_ms}
          bufferCount={prediction.buffer_count}
          bufferSize={prediction.buffer_size || 30}
          confidence={prediction.confidence}
          thresholdPassed={prediction.threshold_passed}
          isStarterWeights={health.is_starter_weights}
        />

        {/* Active Mode Content */}
        {activeTab === "interpreter" ? (
          <main className="grid gap-5 lg:grid-cols-12">
            <div className="lg:col-span-6">
              <SignCameraPanel
                mediaStream={mediaStream}
                cameraActive={cameraActive}
                cameraError={cameraError}
                onToggleCamera={handleToggleCamera}
                showSkeleton={showSkeleton}
                onToggleSkeleton={() => setShowSkeleton((s) => !s)}
                prediction={prediction}
                sentenceWords={sentenceWords}
                onClearSentence={() => setSentenceWords([])}
                onBackspaceSentence={() =>
                  setSentenceWords((prev) => prev.slice(0, -1))
                }
                onSpeakSentence={handleSpeakSentence}
                onReplayLast={handleReplayLast}
                onSendSentenceToChat={handleSendSentenceToChat}
                ttsMuted={ttsMuted}
                onToggleMute={() => setTtsMuted((m) => !m)}
                ttsEngine={ttsEngine}
                onChangeTtsEngine={setTtsEngine}
                autoAppend={autoAppend}
                onToggleAutoAppend={() => setAutoAppend((a) => !a)}
                onResetBuffer={handleResetBuffer}
                onConfirmCandidate={handleQuickSignReply}
              />
            </div>

            <div className="lg:col-span-6">
              <ConversationPanel
                messages={messages}
                onAddVoiceMessage={handleAddVoiceMessage}
                onQuickSignReply={handleQuickSignReply}
                onReplayMessage={(text) =>
                  speakText({ text, engine: ttsEngine, muted: false })
                }
                onClearTranscript={() => setMessages([])}
                vocabulary={vocabulary}
              />
            </div>
          </main>
        ) : (
          <main>
            <DatasetTrainingPanel
              mediaStream={mediaStream}
              cameraActive={cameraActive}
              onToggleCamera={handleToggleCamera}
              prediction={prediction}
              recordProgress={recordProgress}
              onStartRecord={handleStartRecord}
              vocabulary={vocabulary}
              onModelRetrained={loadMetadata}
            />
          </main>
        )}
      </div>
    </div>
  );
}
