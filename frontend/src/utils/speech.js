// Browser-native Web Speech API helpers (TTS & STT) + offline pyttsx3 server bridge

import { apiUrl } from "./api";

export function isBrowserTTSSupported() {
  return typeof window !== "undefined" && "speechSynthesis" in window;
}

export function isBrowserSTTSupported() {
  return (
    typeof window !== "undefined" &&
    ("SpeechRecognition" in window || "webkitSpeechRecognition" in window)
  );
}

export async function speakText({ text, engine = "browser", muted = false }) {
  const cleaned = (text || "").trim();
  if (!cleaned || muted) return false;

  if (engine === "pyttsx3") {
    try {
      const res = await fetch(apiUrl("/api/tts"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: cleaned }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.queued && data.server_tts_ready) {
          return true;
        }
      }
    } catch {
      // Fallback transparently to Web Speech API
    }
  }

  if (isBrowserTTSSupported()) {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(cleaned);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;
    window.speechSynthesis.speak(utterance);
    return true;
  }

  return false;
}

export function createSpeechRecognizer({ onInterim, onFinal, onError, onEnd }) {
  const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) return null;

  const recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = "en-US";

  recognition.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const transcript = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        onFinal?.(transcript.trim());
      } else {
        interim += transcript;
      }
    }
    onInterim?.(interim.trim());
  };

  recognition.onerror = (event) => {
    onError?.(event.error || "speech-recognition-error");
  };

  recognition.onend = () => {
    onEnd?.();
  };

  return recognition;
}
