import React, { useEffect, useRef, useState } from "react";
import {
  Hand,
  MessageSquare,
  Mic,
  MicOff,
  Send,
  Sparkles,
  Trash2,
  Volume2,
} from "lucide-react";
import { matchLocalPrompts } from "../constants/vocabulary";
import { apiUrl } from "../utils/api";
import { createSpeechRecognizer, isBrowserSTTSupported } from "../utils/speech";

export default function ConversationPanel({
  messages,
  onAddVoiceMessage,
  onQuickSignReply,
  onReplayMessage,
  onClearTranscript,
  vocabulary,
}) {
  const [listening, setListening] = useState(false);
  const [interimText, setInterimText] = useState("");
  const [liveCaption, setLiveCaption] = useState("");
  const [prompts, setPrompts] = useState([]);
  const [manualText, setManualText] = useState("");
  const [sttError, setSttError] = useState("");

  const recognizerRef = useRef(null);
  const transcriptEndRef = useRef(null);
  const sttSupported = isBrowserSTTSupported();

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    return () => {
      if (recognizerRef.current) {
        try {
          recognizerRef.current.stop();
        } catch {
          // ignore
        }
      }
    };
  }, []);

  const fetchPrompts = async (text) => {
    if (!text || !text.trim()) {
      setPrompts([]);
      return;
    }
    try {
      const res = await fetch(apiUrl("/api/speech-prompts"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (res.ok) {
        const data = await res.json();
        setPrompts(data.prompts || []);
        return;
      }
    } catch {
      // Fallback to local prompt matching
    }
    const local = matchLocalPrompts(text);
    if (local.length > 0) {
      setPrompts(local);
      return;
    }
    const lower = text.toLowerCase();
    setPrompts(
      (vocabulary || [])
        .filter((item) => lower.includes(item.gloss.toLowerCase()))
        .slice(0, 4)
    );
  };

  const handleToggleMic = () => {
    setSttError("");
    if (!sttSupported) {
      setSttError(
        "Browser Web Speech STT is unavailable here (use Chrome/Edge or type below)."
      );
      return;
    }

    if (listening && recognizerRef.current) {
      try {
        recognizerRef.current.stop();
      } catch {
        // ignore
      }
      setListening(false);
      return;
    }

    const recognizer = createSpeechRecognizer({
      onInterim: (text) => {
        setInterimText(text);
        if (text) {
          setLiveCaption(text);
          fetchPrompts(text);
        }
      },
      onFinal: (finalText) => {
        if (!finalText) return;
        setInterimText("");
        setLiveCaption(finalText);
        onAddVoiceMessage(finalText);
        fetchPrompts(finalText);
      },
      onError: (err) => {
        setSttError(`Microphone error: ${err}`);
        setListening(false);
      },
      onEnd: () => {
        setListening(false);
      },
    });

    if (recognizer) {
      recognizerRef.current = recognizer;
      try {
        recognizer.start();
        setListening(true);
      } catch (err) {
        setSttError(err?.message || "Could not start microphone");
        setListening(false);
      }
    }
  };

  const handleManualSubmit = (e) => {
    e.preventDefault();
    const cleaned = manualText.trim();
    if (!cleaned) return;
    setLiveCaption(cleaned);
    onAddVoiceMessage(cleaned);
    fetchPrompts(cleaned);
    setManualText("");
  };

  return (
    <div className="flex h-full flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-4 shadow-xl">
      {/* Direction 2 Header & Microphone Capture */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-semibold text-amber-300">
            Direction 2 • Speech-to-Visual
          </span>
          <h2 className="mt-1 text-lg font-bold text-white">
            Two-Way Transcript &amp; Visual Captions
          </h2>
        </div>

        <button
          type="button"
          onClick={handleToggleMic}
          className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold shadow transition ${
            listening
              ? "animate-pulse bg-rose-600 text-white hover:bg-rose-500"
              : "bg-amber-400 text-slate-950 hover:bg-amber-300"
          }`}
        >
          {listening ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
          <span>{listening ? "Stop Listening" : "Speak (Microphone)"}</span>
        </button>
      </div>

      {sttError && (
        <div
          role="alert"
          className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200"
        >
          {sttError}
        </div>
      )}

      {/* High-Contrast Large Visual Captions Box */}
      <div
        aria-live="polite"
        className="rounded-2xl border-2 border-amber-400/50 bg-slate-950 p-4 shadow-inner"
      >
        <div className="mb-1.5 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-amber-300">
          <span>High-Contrast Live Caption (Hearing → Deaf User)</span>
          {listening && (
            <span className="inline-flex items-center gap-1.5 text-rose-400">
              <span className="h-2 w-2 rounded-full bg-rose-500" />
              Listening
            </span>
          )}
        </div>
        <p className="min-h-[3.5rem] text-2xl font-extrabold leading-snug tracking-tight text-white">
          {interimText || liveCaption || (
            <span className="text-base font-medium text-slate-500">
              Tap &ldquo;Speak (Microphone)&rdquo; or type below to display large visual captions and
              contextual sign cues...
            </span>
          )}
        </p>

        {/* Contextual Sign Prompt Cards */}
        {prompts.length > 0 && (
          <div className="mt-3 border-t border-slate-800 pt-3">
            <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-cyan-300">
              <Sparkles className="h-3.5 w-3.5" />
              Contextual Sign Prompt Cards (Tap to Reply)
            </p>
            <div className="grid gap-2 sm:grid-cols-2">
              {prompts.map((p) => (
                <button
                  key={p.gloss}
                  type="button"
                  onClick={() => onQuickSignReply(p.gloss)}
                  className="group flex flex-col items-start rounded-xl border border-cyan-500/30 bg-slate-900 p-2.5 text-left transition hover:border-cyan-400 hover:bg-slate-800"
                >
                  <div className="flex w-full items-center justify-between">
                    <span className="text-sm font-bold text-cyan-200 group-hover:text-white">
                      {p.gloss}
                    </span>
                    <span className="rounded-md bg-slate-800 px-1.5 py-0.5 text-[10px] font-semibold text-slate-300">
                      {p.category}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-300">{p.cue}</p>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Quick Manual Speech Input (Accessibility & Fallback) */}
      <form onSubmit={handleManualSubmit} className="flex gap-2">
        <input
          type="text"
          value={manualText}
          onChange={(e) => setManualText(e.target.value)}
          placeholder="Type spoken response (e.g., 'Hello, do you need water or a doctor?')..."
          aria-label="Type spoken response"
          className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-amber-400 focus:outline-none"
        />
        <button
          type="submit"
          className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-amber-300"
        >
          <Send className="h-4 w-4" />
          <span>Display</span>
        </button>
      </form>

      {/* Two-Way Live Chat Transcript */}
      <div className="flex min-h-[260px] flex-1 flex-col rounded-2xl border border-slate-800 bg-slate-950/75 p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-300">
            <MessageSquare className="h-4 w-4 text-cyan-400" />
            <span>Two-Way Live Transcript</span>
          </div>
          {messages.length > 0 && (
            <button
              type="button"
              onClick={onClearTranscript}
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Clear</span>
            </button>
          )}
        </div>

        <div className="flex-1 space-y-2.5 overflow-y-auto pr-1" style={{ maxHeight: "340px" }}>
          {messages.length === 0 ? (
            <div className="flex h-full min-h-[180px] flex-col items-center justify-center text-center text-slate-500">
              <Hand className="mb-2 h-8 w-8 text-slate-600" />
              <p className="text-sm font-medium">Conversation transcript is empty</p>
              <p className="mt-1 max-w-xs text-xs">
                Confirmed signs (≥85%) and spoken voice captions appear here in chronological order.
              </p>
            </div>
          ) : (
            messages.map((msg) => {
              const isSign = msg.sender === "sign";
              return (
                <div
                  key={msg.id}
                  className={`flex flex-col rounded-xl border p-3 ${
                    isSign
                      ? "border-cyan-500/30 bg-cyan-950/30"
                      : "border-amber-500/30 bg-amber-950/25"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span
                      className={`font-bold uppercase tracking-wider ${
                        isSign ? "text-cyan-300" : "text-amber-300"
                      }`}
                    >
                      {isSign ? "Sign-to-Text (Deaf User)" : "Voice-to-Text (Hearing User)"}
                    </span>
                    <div className="flex items-center gap-2 text-slate-400">
                      {msg.confidence != null && (
                        <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                          {Math.round(msg.confidence * 100)}%
                        </span>
                      )}
                      <span>{msg.timestamp}</span>
                      {isSign && (
                        <button
                          type="button"
                          onClick={() => onReplayMessage(msg.text)}
                          title="Replay TTS Audio"
                          className="rounded p-1 text-cyan-300 hover:bg-cyan-500/20"
                        >
                          <Volume2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                  <p className="mt-1 text-base font-semibold text-white">{msg.text}</p>
                </div>
              );
            })
          )}
          <div ref={transcriptEndRef} />
        </div>

        {/* Quick Sign Assist Bar */}
        <div className="mt-3 border-t border-slate-800 pt-2.5">
          <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Quick Assistive Sign Replies
          </p>
          <div className="flex flex-wrap gap-1.5">
            {["Yes", "No", "Thank You", "Help", "Water", "Doctor", "Please", "Wait"].map(
              (gloss) => (
                <button
                  key={gloss}
                  type="button"
                  onClick={() => onQuickSignReply(gloss)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-semibold text-slate-200 transition hover:border-cyan-400 hover:text-cyan-200"
                >
                  {gloss}
                </button>
              )
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
