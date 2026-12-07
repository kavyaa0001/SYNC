import React, { useEffect, useRef } from "react";
import {
  Camera,
  CameraOff,
  CheckCircle2,
  Delete,
  Eye,
  EyeOff,
  RotateCcw,
  Send,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
} from "lucide-react";
import { drawHolisticSkeleton } from "../constants/landmarks";

export default function SignCameraPanel({
  mediaStream,
  cameraActive,
  cameraError,
  onToggleCamera,
  showSkeleton,
  onToggleSkeleton,
  prediction,
  sentenceWords,
  onClearSentence,
  onBackspaceSentence,
  onSpeakSentence,
  onReplayLast,
  onSendSentenceToChat,
  ttsMuted,
  onToggleMute,
  ttsEngine,
  onChangeTtsEngine,
  autoAppend,
  onToggleAutoAppend,
  onResetBuffer,
  onConfirmCandidate,
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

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

    if (!showSkeleton || !cameraActive) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    drawHolisticSkeleton(ctx, prediction?.landmarks, canvas.width, canvas.height);
  }, [prediction, showSkeleton, cameraActive]);

  const confPct = Math.round((prediction?.confidence || 0) * 100);
  const confirmed = prediction?.confirmed_gloss;
  const rawTop = prediction?.raw_top_gloss;
  const thresholdPassed = Boolean(prediction?.threshold_passed);

  return (
    <div className="flex flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-4 shadow-xl">
      {/* Header Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-cyan-500/15 px-2.5 py-0.5 text-xs font-semibold text-cyan-300">
            Direction 1 • Sign-to-Speech
          </span>
          <h2 className="mt-1 text-lg font-bold text-white">
            Optical Sign Detection &amp; Skeleton View
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onToggleSkeleton}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
              showSkeleton
                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25"
                : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
            aria-pressed={showSkeleton}
          >
            {showSkeleton ? <Eye className="h-4 w-4" /> : <EyeOff className="h-4 w-4" />}
            <span>Skeleton {showSkeleton ? "ON" : "OFF"}</span>
          </button>

          <button
            type="button"
            onClick={onResetBuffer}
            title="Reset 30-frame buffer"
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-slate-700"
          >
            <RotateCcw className="h-4 w-4" />
            <span>Reset</span>
          </button>

          <button
            type="button"
            onClick={onToggleCamera}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-bold transition ${
              cameraActive
                ? "bg-rose-600 text-white hover:bg-rose-500"
                : "bg-emerald-500 text-slate-950 hover:bg-emerald-400"
            }`}
          >
            {cameraActive ? <CameraOff className="h-4 w-4" /> : <Camera className="h-4 w-4" />}
            <span>{cameraActive ? "Stop Camera" : "Start Camera"}</span>
          </button>
        </div>
      </div>

      {/* Live Video + Canvas Overlay */}
      <div className="relative flex min-h-[260px] w-full items-center justify-center overflow-hidden rounded-2xl border border-slate-800 bg-slate-950">
        <div className="relative inline-flex max-h-[440px] items-center justify-center">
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
            className={`block max-h-[440px] w-auto max-w-full -scale-x-100 ${
              cameraActive ? "opacity-100" : "opacity-20"
            }`}
          />
          <canvas
            ref={canvasRef}
            width={640}
            height={360}
            className="pointer-events-none absolute inset-0 h-full w-full -scale-x-100"
          />
        </div>

        {!cameraActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
            <Camera className="mb-3 h-12 w-12 text-slate-500" />
            <p className="text-base font-semibold text-slate-200">
              {cameraError || "Camera is paused"}
            </p>
            <p className="mt-1 max-w-sm text-xs text-slate-400">
              Click &ldquo;Start Camera&rdquo; to process frames locally in RAM at 25–30 FPS with
              MediaPipe Holistic.
            </p>
          </div>
        )}

        {/* Top-left Landmark Presence Pills */}
        {cameraActive && (
          <div className="absolute top-3 left-3 flex flex-wrap gap-1.5">
            <span
              className={`rounded-full px-2.5 py-1 text-[11px] font-semibold backdrop-blur-md ${
                prediction?.has_pose
                  ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/50"
                  : "bg-slate-900/75 text-slate-400"
              }`}
            >
              Pose {prediction?.has_pose ? "33/33" : "0"}
            </span>
            <span
              className={`rounded-full px-2.5 py-1 text-[11px] font-semibold backdrop-blur-md ${
                prediction?.has_left_hand
                  ? "bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400/50"
                  : "bg-slate-900/75 text-slate-400"
              }`}
            >
              L-Hand {prediction?.has_left_hand ? "21/21" : "0"}
            </span>
            <span
              className={`rounded-full px-2.5 py-1 text-[11px] font-semibold backdrop-blur-md ${
                prediction?.has_right_hand
                  ? "bg-amber-500/25 text-amber-200 ring-1 ring-amber-400/50"
                  : "bg-slate-900/75 text-slate-400"
              }`}
            >
              R-Hand {prediction?.has_right_hand ? "21/21" : "0"}
            </span>
          </div>
        )}

        {/* Bottom Live Gloss Banner */}
        {cameraActive && (
          <div className="absolute right-3 bottom-3 left-3 flex items-center justify-between gap-3 rounded-xl border border-slate-700/80 bg-slate-950/85 px-4 py-2 backdrop-blur-md">
            <div className="min-w-0">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                {confirmed ? "Confirmed Sign Gloss" : "Live Detection (≥85% Gate)"}
              </p>
              <p className="truncate text-lg font-extrabold tracking-tight text-white">
                {confirmed ||
                  (rawTop
                    ? `${rawTop} (${confPct}%)`
                    : prediction?.has_left_hand || prediction?.has_right_hand
                    ? "Buffering 30 frames..."
                    : "Waiting for hands...")}
              </p>
            </div>
            <div className="shrink-0 text-right">
              <span
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 font-mono text-sm font-bold ${
                  thresholdPassed
                    ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/50"
                    : "bg-slate-800 text-slate-300"
                }`}
              >
                {thresholdPassed && <CheckCircle2 className="h-4 w-4" />}
                {confPct}%
              </span>
              <p className="mt-0.5 text-[11px] text-slate-400">
                Votes: {prediction?.vote_count || 0}/{prediction?.voting_window || 5}
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Dedicated High-Contrast Live Sign-to-Text Readout (always visible on mobile & desktop) */}
      <div
        aria-live="polite"
        className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border p-3.5 ${
          confirmed
            ? "border-emerald-500/60 bg-emerald-950/30"
            : "border-slate-800 bg-slate-950/85"
        }`}
      >
        <div className="min-w-0 flex-1">
          <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
            Detected Sign Text
          </p>
          <p className="mt-0.5 truncate text-2xl font-black tracking-tight text-white">
            {confirmed ? (
              <span className="text-emerald-300">{confirmed}</span>
            ) : rawTop ? (
              <span>
                {rawTop}{" "}
                <span className="text-sm font-semibold text-amber-300">
                  ({confPct}% — tentative)
                </span>
              </span>
            ) : (
              <span className="text-sm font-medium text-slate-500">
                {cameraActive
                  ? "Show your sign gesture to the camera..."
                  : "Start camera to begin sign detection"}
              </span>
            )}
          </p>
        </div>

        {rawTop && !confirmed && onConfirmCandidate && (
          <button
            type="button"
            onClick={() => onConfirmCandidate(rawTop)}
            className="shrink-0 rounded-xl border border-cyan-500/50 bg-cyan-500/15 px-3 py-2 text-xs font-bold text-cyan-200 transition hover:bg-cyan-500/25"
          >
            + Confirm &ldquo;{rawTop}&rdquo;
          </button>
        )}
      </div>

      {/* Confidence Bar + Top Candidates */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
        <div className="mb-1.5 flex items-center justify-between text-xs">
          <span className="font-semibold text-slate-300">
            Softmax Confidence Gate (Threshold: 85%)
          </span>
          <span className="font-mono font-bold text-cyan-300">{confPct}%</span>
        </div>
        <div className="relative h-3 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            className={`h-full transition-all duration-150 ${
              thresholdPassed ? "bg-emerald-400" : "bg-cyan-500"
            }`}
            style={{ width: `${confPct}%` }}
          />
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-white"
            style={{ left: "85%" }}
            title="85% Softmax Threshold"
          />
        </div>
        {prediction?.top_k?.length > 0 && (
          <div className="mt-2.5 flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold text-slate-400">Top Matches:</span>
            {prediction.top_k.map((item) => (
              <button
                key={item.gloss}
                type="button"
                onClick={() => onConfirmCandidate?.(item.gloss)}
                title="Tap to confirm & speak this sign"
                className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1 text-xs text-slate-300 transition hover:border-cyan-500/50 hover:text-white"
              >
                <span className="font-semibold text-slate-100">{item.gloss}</span>{" "}
                <span className="font-mono text-slate-400">
                  {Math.round(item.confidence * 100)}%
                </span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Sentence Builder & TTS Audio Controls */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-bold text-slate-100">Sentence Builder &amp; Audio Output</h3>
          </div>
          <div className="flex items-center gap-2">
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={autoAppend}
                onChange={onToggleAutoAppend}
                className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              Auto-append
            </label>
            <select
              aria-label="TTS Engine"
              value={ttsEngine}
              onChange={(e) => onChangeTtsEngine(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
            >
              <option value="browser">Browser Speech TTS</option>
              <option value="pyttsx3">Local pyttsx3 TTS</option>
            </select>
            <button
              type="button"
              onClick={onToggleMute}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                ttsMuted
                  ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                  : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              }`}
            >
              {ttsMuted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
              <span>{ttsMuted ? "Muted" : "Audio ON"}</span>
            </button>
          </div>
        </div>

        <div
          className="mt-3 min-h-[3.25rem] rounded-xl border border-slate-800 bg-slate-900 px-3.5 py-2.5 text-lg font-semibold text-white"
          aria-live="polite"
        >
          {sentenceWords.length > 0 ? (
            sentenceWords.join(" ")
          ) : (
            <span className="text-sm font-normal text-slate-500">
              Confirmed signs (&ge;85%) will accumulate here automatically...
            </span>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onSpeakSentence}
            disabled={sentenceWords.length === 0}
            className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-3.5 py-2 text-xs font-bold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Volume2 className="h-4 w-4" />
            <span>Speak Sentence</span>
          </button>
          <button
            type="button"
            onClick={onReplayLast}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:bg-slate-700"
          >
            <RotateCcw className="h-4 w-4" />
            <span>Replay Last</span>
          </button>
          <button
            type="button"
            onClick={onSendSentenceToChat}
            disabled={sentenceWords.length === 0}
            className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-2 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-500/25 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Send className="h-4 w-4" />
            <span>Post to Chat</span>
          </button>
          <button
            type="button"
            onClick={onBackspaceSentence}
            disabled={sentenceWords.length === 0}
            className="ml-auto inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-800 px-2.5 py-2 text-xs text-slate-300 transition hover:bg-slate-700 disabled:opacity-40"
          >
            <Delete className="h-4 w-4" />
            <span>Undo</span>
          </button>
          <button
            type="button"
            onClick={onClearSentence}
            disabled={sentenceWords.length === 0}
            className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-800 px-2.5 py-2 text-xs text-slate-300 transition hover:bg-slate-700 disabled:opacity-40"
          >
            <Trash2 className="h-4 w-4" />
            <span>Clear</span>
          </button>
        </div>
      </div>
    </div>
  );
}
