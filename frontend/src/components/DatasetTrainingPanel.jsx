import React, { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Camera,
  CheckCircle2,
  Database,
  Play,
  Plus,
  RefreshCw,
  Trash2,
  Video,
} from "lucide-react";
import { drawHolisticSkeleton } from "../constants/landmarks";
import { apiUrl } from "../utils/api";

export default function DatasetTrainingPanel({
  mediaStream,
  cameraActive,
  onToggleCamera,
  prediction,
  recordProgress,
  onStartRecord,
  vocabulary,
  onModelRetrained,
}) {
  const [selectedLabel, setSelectedLabel] = useState("Hello");
  const [customLabel, setCustomLabel] = useState("");
  const [countdown, setCountdown] = useState(0);
  const [stats, setStats] = useState({ counts: {}, total_sequences: 0, recorded_classes: 0 });
  const [trainStatus, setTrainStatus] = useState({
    state: "idle",
    epoch: 0,
    total_epochs: 35,
    loss: null,
    val_accuracy: null,
    metrics: null,
    error: null,
  });
  const [includeSynthetic, setIncludeSynthetic] = useState(true);
  const [epochs, setEpochs] = useState(35);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const fetchStats = async () => {
    try {
      const res = await fetch(apiUrl("/api/dataset/stats"));
      if (res.ok) {
        setStats(await res.json());
      }
    } catch {
      // ignore
    }
  };

  const fetchTrainStatus = async () => {
    try {
      const res = await fetch(apiUrl("/api/train/status"));
      if (res.ok) {
        const data = await res.json();
        setTrainStatus(data);
        return data;
      }
    } catch {
      // ignore
    }
    return null;
  };

  useEffect(() => {
    fetchStats();
    fetchTrainStatus();
  }, []);

  useEffect(() => {
    if (recordProgress?.state === "completed") {
      fetchStats();
    }
  }, [recordProgress]);

  useEffect(() => {
    const videoEl = videoRef.current;
    if (!videoEl) return;
    if (mediaStream) {
      videoEl.srcObject = mediaStream;
      videoEl.play().catch(() => {});
    } else {
      videoEl.srcObject = null;
    }
  }, [mediaStream]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    if (!cameraActive) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    drawHolisticSkeleton(ctx, prediction?.landmarks, canvas.width, canvas.height);
  }, [prediction, cameraActive]);

  useEffect(() => {
    if (trainStatus.state !== "running") return;
    const timer = setInterval(async () => {
      const latest = await fetchTrainStatus();
      if (latest && latest.state === "completed") {
        onModelRetrained?.();
      }
    }, 700);
    return () => clearInterval(timer);
  }, [trainStatus.state, onModelRetrained]);

  const activeLabel = customLabel.trim() || selectedLabel;

  const handleRecordClick = () => {
    if (!cameraActive || !activeLabel || countdown > 0 || recordProgress?.state === "recording") {
      return;
    }
    setCountdown(3);
    let left = 3;
    const timer = setInterval(() => {
      left -= 1;
      setCountdown(left);
      if (left <= 0) {
        clearInterval(timer);
        onStartRecord(activeLabel);
      }
    }, 650);
  };

  const handleClearLabel = async (label) => {
    await fetch(apiUrl(`/api/dataset/${encodeURIComponent(label)}`), { method: "DELETE" });
    fetchStats();
  };

  const handleTrainModel = async () => {
    try {
      const res = await fetch(apiUrl("/api/train"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          epochs: Number(epochs) || 35,
          batch_size: 16,
          learning_rate: 0.001,
          include_synthetic_starter: includeSynthetic,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setTrainStatus(data.status);
      }
    } catch {
      // ignore
    }
  };

  const metrics = trainStatus.metrics;
  const countsEntries = Object.entries(stats.counts || {});

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      {/* Left: Browser 30-Frame Sequence Recorder */}
      <div className="flex flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-4 shadow-xl lg:col-span-5">
        <div className="flex items-center justify-between gap-2">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-500/15 px-2.5 py-0.5 text-xs font-semibold text-indigo-300">
              Browser Dataset Collector
            </span>
            <h2 className="mt-1 text-lg font-bold text-white">
              Record 30-Frame Sign Sequences
            </h2>
          </div>
          {!cameraActive && (
            <button
              type="button"
              onClick={onToggleCamera}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-3 py-2 text-xs font-bold text-slate-950 hover:bg-emerald-400"
            >
              <Camera className="h-4 w-4" />
              <span>Start Camera</span>
            </button>
          )}
        </div>

        {/* Live Preview */}
        <div className="relative flex min-h-[220px] w-full items-center justify-center overflow-hidden rounded-2xl border border-slate-800 bg-slate-950">
          <div className="relative inline-flex max-h-[380px] items-center justify-center">
            <video
              ref={videoRef}
              muted
              playsInline
              onLoadedMetadata={(e) => {
                const c = canvasRef.current;
                if (c && e.currentTarget.videoWidth && e.currentTarget.videoHeight) {
                  c.width = e.currentTarget.videoWidth;
                  c.height = e.currentTarget.videoHeight;
                }
              }}
              className="block max-h-[380px] w-auto max-w-full -scale-x-100"
            />
            <canvas
              ref={canvasRef}
              width={640}
              height={360}
              className="pointer-events-none absolute inset-0 h-full w-full -scale-x-100"
            />
          </div>

          {countdown > 0 && (
            <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-950/70 backdrop-blur-sm">
              <span className="text-xs font-bold uppercase tracking-widest text-cyan-300">
                Get Ready to Sign &ldquo;{activeLabel}&rdquo;
              </span>
              <span className="mt-2 font-mono text-6xl font-black text-white">
                {countdown}
              </span>
            </div>
          )}

          {recordProgress?.state === "recording" && (
            <div className="absolute right-3 bottom-3 left-3 rounded-xl border border-emerald-400/60 bg-slate-950/90 p-3">
              <div className="flex items-center justify-between text-xs font-bold text-emerald-300">
                <span>Recording &ldquo;{recordProgress.label}&rdquo;...</span>
                <span className="font-mono">
                  {recordProgress.captured}/{recordProgress.total} frames
                </span>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-emerald-400 transition-all duration-75"
                  style={{
                    width: `${Math.round(
                      (recordProgress.captured / recordProgress.total) * 100
                    )}%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Sign Label Selector */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
          <div>
            <label
              htmlFor="sign-select"
              className="block text-xs font-semibold uppercase tracking-wider text-slate-400"
            >
              Select Starter Sign Phrase
            </label>
            <select
              id="sign-select"
              value={selectedLabel}
              onChange={(e) => {
                setSelectedLabel(e.target.value);
                setCustomLabel("");
              }}
              className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm font-semibold text-white"
            >
              {(vocabulary || []).map((item) => (
                <option key={item.gloss} value={item.gloss}>
                  {item.gloss} ({item.category})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="custom-sign-input"
              className="block text-xs font-semibold uppercase tracking-wider text-slate-400"
            >
              Or Enter Custom Sign Gloss
            </label>
            <div className="mt-1.5 flex items-center gap-2">
              <Plus className="h-4 w-4 text-slate-400" />
              <input
                id="custom-sign-input"
                type="text"
                value={customLabel}
                onChange={(e) => setCustomLabel(e.target.value)}
                placeholder="e.g., Allergy, Hungry, Call Home..."
                className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white placeholder-slate-500"
              />
            </div>
          </div>

          <button
            type="button"
            onClick={handleRecordClick}
            disabled={
              !cameraActive ||
              !activeLabel ||
              countdown > 0 ||
              recordProgress?.state === "recording"
            }
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-500 px-4 py-3 text-sm font-bold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Video className="h-4 w-4" />
            <span>
              {recordProgress?.state === "recording"
                ? `Capturing ${recordProgress.captured}/30...`
                : `Record 30-Frame Sequence ("${activeLabel}")`}
            </span>
          </button>

          {recordProgress?.state === "completed" && (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs font-semibold text-emerald-300">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>
                Saved 30-frame sequence for &ldquo;{recordProgress.label}&rdquo; (
                {recordProgress.saved_file})
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Right: Dataset Inventory + One-Click Training & Validation Metrics */}
      <div className="flex flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-4 shadow-xl lg:col-span-7">
        {/* Training Trigger Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/70 p-4">
          <div>
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-cyan-400" />
              <h2 className="text-base font-bold text-white">
                BiLSTM Training &amp; Hot-Reload
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              Recorded: <strong className="text-slate-200">{stats.total_sequences}</strong>{" "}
              sequences across{" "}
              <strong className="text-slate-200">{stats.recorded_classes}</strong> sign classes
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-1.5 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={includeSynthetic}
                onChange={(e) => setIncludeSynthetic(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-800"
              />
              <span>Synthetic Starter Fallback</span>
            </label>

            <div className="flex items-center gap-1.5 text-xs text-slate-300">
              <span>Epochs:</span>
              <input
                type="number"
                min={5}
                max={150}
                value={epochs}
                onChange={(e) => setEpochs(e.target.value)}
                className="w-16 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-xs text-white"
              />
            </div>

            <button
              type="button"
              onClick={handleTrainModel}
              disabled={trainStatus.state === "running"}
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-xs font-extrabold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
            >
              {trainStatus.state === "running" ? (
                <RefreshCw className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              <span>
                {trainStatus.state === "running" ? "Training BiLSTM..." : "Train Model"}
              </span>
            </button>
          </div>
        </div>

        {/* Training Progress / Error */}
        {trainStatus.state === "running" && (
          <div className="rounded-xl border border-cyan-500/40 bg-cyan-500/10 p-3">
            <div className="flex items-center justify-between text-xs font-semibold text-cyan-200">
              <span>
                Training Epoch {trainStatus.epoch}/{trainStatus.total_epochs}
              </span>
              <span className="font-mono">
                Loss: {trainStatus.loss ?? "—"} | Val Acc:{" "}
                {trainStatus.val_accuracy != null
                  ? `${Math.round(trainStatus.val_accuracy * 100)}%`
                  : "—"}
              </span>
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full bg-cyan-400 transition-all duration-200"
                style={{
                  width: `${Math.round(
                    ((trainStatus.epoch || 0) / Math.max(1, trainStatus.total_epochs || 1)) * 100
                  )}%`,
                }}
              />
            </div>
          </div>
        )}

        {trainStatus.state === "error" && (
          <div
            role="alert"
            className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200"
          >
            {trainStatus.error}
          </div>
        )}

        {/* Recorded Dataset Inventory Grid */}
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Dataset Inventory (30×258 .npy Sequences)
            </h3>
            <button
              type="button"
              onClick={fetchStats}
              className="inline-flex items-center gap-1 text-xs text-cyan-300 hover:text-cyan-200"
            >
              <RefreshCw className="h-3 w-3" />
              <span>Refresh</span>
            </button>
          </div>

          <div className="grid max-h-48 grid-cols-2 gap-2 overflow-y-auto pr-1 sm:grid-cols-3 md:grid-cols-4">
            {countsEntries.map(([label, count]) => (
              <div
                key={label}
                className={`flex items-center justify-between rounded-lg border px-2.5 py-2 text-xs ${
                  count > 0
                    ? "border-emerald-500/40 bg-emerald-950/25 text-white"
                    : "border-slate-800 bg-slate-900/70 text-slate-400"
                }`}
              >
                <div className="min-w-0">
                  <p className="truncate font-semibold">{label}</p>
                  <p className="font-mono text-[11px] text-slate-400">{count} seq</p>
                </div>
                {count > 0 && (
                  <button
                    type="button"
                    onClick={() => handleClearLabel(label)}
                    title={`Clear ${label} sequences`}
                    className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>

        {/* Validation Metrics & Confusion Matrix */}
        {metrics && (
          <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-200">
                <BarChart3 className="h-4 w-4 text-emerald-400" />
                <span>Validation Metrics Report</span>
              </div>
              {metrics.used_synthetic_bootstrap && (
                <span className="rounded-md bg-amber-500/15 px-2 py-0.5 text-[11px] font-semibold text-amber-300">
                  Synthetic Starter Calibration Included
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <div className="rounded-xl border border-slate-800 bg-slate-900 p-2.5">
                <p className="text-[11px] uppercase text-slate-400">Accuracy</p>
                <p className="font-mono text-xl font-bold text-emerald-300">
                  {Math.round((metrics.accuracy || 0) * 100)}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900 p-2.5">
                <p className="text-[11px] uppercase text-slate-400">Precision</p>
                <p className="font-mono text-xl font-bold text-cyan-300">
                  {Math.round((metrics.precision || 0) * 100)}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900 p-2.5">
                <p className="text-[11px] uppercase text-slate-400">Recall</p>
                <p className="font-mono text-xl font-bold text-indigo-300">
                  {Math.round((metrics.recall || 0) * 100)}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900 p-2.5">
                <p className="text-[11px] uppercase text-slate-400">F1-Score</p>
                <p className="font-mono text-xl font-bold text-amber-300">
                  {Math.round((metrics.f1_score || 0) * 100)}%
                </p>
              </div>
            </div>

            {/* Confusion Matrix */}
            {metrics.confusion_matrix && metrics.labels && (
              <div className="overflow-x-auto">
                <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Confusion Matrix (Rows: True • Cols: Predicted)
                </p>
                <table className="w-full border-collapse text-center font-mono text-[11px]">
                  <thead>
                    <tr>
                      <th className="border border-slate-800 bg-slate-900 px-2 py-1 text-left text-slate-400">
                        Class
                      </th>
                      {metrics.labels.map((lbl) => (
                        <th
                          key={lbl}
                          className="border border-slate-800 bg-slate-900 px-1.5 py-1 text-slate-300"
                          title={lbl}
                        >
                          {lbl.slice(0, 6)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.confusion_matrix.map((row, rIdx) => (
                      <tr key={metrics.labels[rIdx] || rIdx}>
                        <td className="border border-slate-800 bg-slate-900 px-2 py-1 text-left font-semibold text-slate-200">
                          {metrics.labels[rIdx]}
                        </td>
                        {row.map((val, cIdx) => (
                          <td
                            key={cIdx}
                            className={`border border-slate-800 px-1.5 py-1 ${
                              rIdx === cIdx && val > 0
                                ? "bg-emerald-500/25 font-bold text-emerald-200"
                                : val > 0
                                ? "bg-rose-500/20 text-rose-200"
                                : "text-slate-600"
                            }`}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
