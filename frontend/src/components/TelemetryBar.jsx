import React from "react";
import { Activity, Cpu, Gauge, Layers, ShieldCheck, Wifi, WifiOff } from "lucide-react";

export default function TelemetryBar({
  wsConnected,
  fps,
  latencyMs,
  bufferCount,
  bufferSize = 30,
  confidence,
  thresholdPassed,
  isStarterWeights,
}) {
  const confPct = Math.round((confidence || 0) * 100);
  const bufferPct = Math.min(100, Math.round(((bufferCount || 0) / bufferSize) * 100));
  const latencyOk = latencyMs > 0 ? latencyMs < 100 : true;
  const fpsOk = fps >= 20;

  return (
    <section
      aria-label="Live Performance Telemetry"
      className="grid grid-cols-2 gap-3 rounded-2xl border border-slate-800 bg-slate-900/90 p-3 shadow-lg lg:grid-cols-5"
    >
      {/* Connection & Privacy */}
      <div className="flex items-center gap-3 rounded-xl border border-slate-800/90 bg-slate-950/70 px-3.5 py-2.5">
        <div
          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
            wsConnected
              ? "bg-emerald-500/15 text-emerald-400"
              : "bg-rose-500/15 text-rose-400"
          }`}
        >
          {wsConnected ? <Wifi className="h-5 w-5" /> : <WifiOff className="h-5 w-5" />}
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-slate-400">
            <ShieldCheck className="h-3.5 w-3.5 text-cyan-400" />
            <span>In-RAM Stream</span>
          </div>
          <p className="truncate text-sm font-semibold text-slate-100">
            {wsConnected ? "Connected (Local CPU)" : "Disconnected"}
          </p>
          <p className="truncate text-[11px] text-slate-400">
            {isStarterWeights ? "Starter Weights Active" : "Custom Trained Model"}
          </p>
        </div>
      </div>

      {/* FPS Counter */}
      <div className="flex items-center gap-3 rounded-xl border border-slate-800/90 bg-slate-950/70 px-3.5 py-2.5">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400">
          <Activity className="h-5 w-5" />
        </div>
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Video Rate
          </p>
          <div className="flex items-baseline gap-1.5">
            <span className="font-mono text-xl font-bold text-slate-50">
              {fps ? fps.toFixed(1) : "0.0"}
            </span>
            <span className="text-xs font-medium text-slate-400">FPS</span>
          </div>
          <p className={`text-[11px] ${fpsOk ? "text-emerald-400" : "text-slate-400"}`}>
            Target: 25–30 FPS
          </p>
        </div>
      </div>

      {/* Inference Latency */}
      <div className="flex items-center gap-3 rounded-xl border border-slate-800/90 bg-slate-950/70 px-3.5 py-2.5">
        <div
          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
            latencyOk
              ? "bg-emerald-500/15 text-emerald-400"
              : "bg-amber-500/15 text-amber-400"
          }`}
        >
          <Cpu className="h-5 w-5" />
        </div>
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Inference Latency
          </p>
          <div className="flex items-baseline gap-1.5">
            <span
              className={`font-mono text-xl font-bold ${
                latencyOk ? "text-emerald-300" : "text-amber-300"
              }`}
            >
              {latencyMs ? latencyMs.toFixed(1) : "0.0"}
            </span>
            <span className="text-xs font-medium text-slate-400">ms</span>
          </div>
          <p className="text-[11px] text-emerald-400">Target: &lt;100 ms (BiLSTM)</p>
        </div>
      </div>

      {/* Active Buffer Status */}
      <div className="flex items-center gap-3 rounded-xl border border-slate-800/90 bg-slate-950/70 px-3.5 py-2.5">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-indigo-500/15 text-indigo-400">
          <Layers className="h-5 w-5" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Window Buffer</span>
            <span className="font-mono text-slate-200">
              {bufferCount}/{bufferSize}
            </span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full transition-all duration-150 ${
                bufferCount >= bufferSize ? "bg-indigo-400" : "bg-cyan-500"
              }`}
              style={{ width: `${bufferPct}%` }}
            />
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            {bufferCount >= bufferSize ? "1×30×258 Ready" : "Buffering frames..."}
          </p>
        </div>
      </div>

      {/* Model Confidence */}
      <div className="col-span-2 flex items-center gap-3 rounded-xl border border-slate-800/90 bg-slate-950/70 px-3.5 py-2.5 lg:col-span-1">
        <div
          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
            thresholdPassed
              ? "bg-emerald-500/15 text-emerald-400"
              : "bg-slate-800 text-slate-300"
          }`}
        >
          <Gauge className="h-5 w-5" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Confidence</span>
            <span
              className={`font-mono font-bold ${
                thresholdPassed ? "text-emerald-300" : "text-slate-200"
              }`}
            >
              {confPct}%
            </span>
          </div>
          <div className="relative mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full transition-all duration-150 ${
                thresholdPassed ? "bg-emerald-400" : "bg-amber-400"
              }`}
              style={{ width: `${confPct}%` }}
            />
            {/* 85% gate marker */}
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-white/80"
              style={{ left: "85%" }}
              title="85% Confidence Gate"
            />
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Gate: &ge;85% Softmax
          </p>
        </div>
      </div>
    </section>
  );
}
