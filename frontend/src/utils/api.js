// Dynamic backend endpoint resolver supporting local proxy, VITE_BACKEND_URL, and runtime UI override

const STORAGE_KEY = "sync_backend_url";

export function getBackendBaseUrl() {
  if (typeof window !== "undefined") {
    const stored = (window.localStorage.getItem(STORAGE_KEY) || "").trim();
    if (stored) {
      return stored.replace(/\/+$/, "");
    }
  }
  const envUrl = (import.meta.env?.VITE_BACKEND_URL || "").trim();
  return envUrl ? envUrl.replace(/\/+$/, "") : "";
}

export function setBackendBaseUrl(url) {
  if (typeof window === "undefined") return;
  const cleaned = (url || "").trim().replace(/\/+$/, "");
  if (cleaned) {
    window.localStorage.setItem(STORAGE_KEY, cleaned);
  } else {
    window.localStorage.removeItem(STORAGE_KEY);
  }
}

export function apiUrl(path) {
  const base = getBackendBaseUrl();
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${base}${normalizedPath}`;
}

export function wsUrl(path) {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const base = getBackendBaseUrl();
  if (base) {
    const wsBase = base.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
    return `${wsBase}${normalizedPath}`;
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${normalizedPath}`;
}
