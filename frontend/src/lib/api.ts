/**
 * FieldSure AI — API client for the FastAPI backend.
 *
 *   GET    /health            service + knowledge-base status
 *   GET    /documents         indexed documents
 *   POST   /documents         upload + index a document
 *   DELETE /documents/{id}    remove a document
 *   POST   /query             grounded answer (JSON)
 *   POST   /query/stream      grounded answer (server-sent events)
 */

import {
  DocumentListResponse,
  HealthStatus,
  QueryMetadata,
  QueryResponse,
  SourceCitation,
  StreamEvent,
  UploadResponse,
} from "../types/rag";

export const DEFAULT_API_URL = process.env.NEXT_PUBLIC_RAG_API_URL || "http://localhost:8001";
const STORAGE_KEY = "fieldsure_api_url";

export const SUPPORTED_EXTENSIONS = [".pdf", ".md", ".txt"];
export const MAX_UPLOAD_MB = 25;

/** Error raised for any failed API call, with a message safe to show in the UI. */
export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved && saved.trim()) {
      return saved.trim().replace(/\/+$/, "");
    }
  }
  return DEFAULT_API_URL.replace(/\/+$/, "");
}

export function setApiBaseUrl(url: string): void {
  if (typeof window === "undefined") return;
  const cleaned = url.trim().replace(/\/+$/, "");
  if (!cleaned || cleaned === DEFAULT_API_URL.replace(/\/+$/, "")) {
    window.localStorage.removeItem(STORAGE_KEY);
  } else {
    window.localStorage.setItem(STORAGE_KEY, cleaned);
  }
}

function unreachable(baseUrl: string): ApiError {
  return new ApiError(
    `Can't reach the FieldSure API at ${baseUrl}. Check that the backend is running (uv run uvicorn src.server:app --port 8001).`
  );
}

async function readErrorDetail(response: Response, fallback: string): Promise<string> {
  try {
    const body = await response.json();
    if (Array.isArray(body.detail)) {
      return body.detail.map((item: { msg?: string }) => item.msg || "").filter(Boolean).join(", ") || fallback;
    }
    if (body.detail) return String(body.detail);
  } catch {
    // Non-JSON error body: fall back to the generic message.
  }
  return fallback;
}

async function request(path: string, init: RequestInit, baseUrl: string): Promise<Response> {
  try {
    return await fetch(`${baseUrl}${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw unreachable(baseUrl);
  }
}

function validateQuestion(question: string): string {
  const trimmed = question.trim();
  if (trimmed.length < 3) throw new ApiError("Questions need at least 3 characters.");
  if (trimmed.length > 1000) throw new ApiError("Questions can be at most 1,000 characters.");
  return trimmed;
}

export async function checkHealth(baseUrl: string = getApiBaseUrl()): Promise<HealthStatus> {
  const started = performance.now();
  const response = await request("/health", { headers: { Accept: "application/json" }, cache: "no-store" }, baseUrl);
  if (!response.ok) throw new ApiError(`Health check failed (HTTP ${response.status}).`, response.status);
  const data: HealthStatus = await response.json();
  return { ...data, latency_ms: Math.round(performance.now() - started) };
}

export async function listDocuments(baseUrl: string = getApiBaseUrl()): Promise<DocumentListResponse> {
  const response = await request("/documents", { headers: { Accept: "application/json" }, cache: "no-store" }, baseUrl);
  if (response.status === 404 || response.status === 405) {
    throw new ApiError(
      "This API doesn't manage documents. Start the knowledge-base server: uv run uvicorn src.server:app --port 8001",
      response.status
    );
  }
  if (!response.ok) {
    throw new ApiError(await readErrorDetail(response, `Couldn't load documents (HTTP ${response.status}).`), response.status);
  }
  return response.json();
}

export async function uploadDocument(file: File, baseUrl: string = getApiBaseUrl()): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await request("/documents", { method: "POST", body: formData }, baseUrl);
  if (!response.ok) {
    throw new ApiError(await readErrorDetail(response, `Upload failed (HTTP ${response.status}).`), response.status);
  }
  return response.json();
}

export async function deleteDocument(docId: string, baseUrl: string = getApiBaseUrl()): Promise<void> {
  const response = await request(`/documents/${encodeURIComponent(docId)}`, { method: "DELETE" }, baseUrl);
  if (!response.ok) {
    throw new ApiError(await readErrorDetail(response, `Couldn't remove the document (HTTP ${response.status}).`), response.status);
  }
}

export async function askQuestion(question: string, baseUrl: string = getApiBaseUrl()): Promise<QueryResponse> {
  const trimmed = validateQuestion(question);
  const response = await request(
    "/query",
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: trimmed }) },
    baseUrl
  );
  if (!response.ok) {
    throw new ApiError(await readErrorDetail(response, `The question failed (HTTP ${response.status}).`), response.status);
  }
  return response.json();
}

export interface StreamCallbacks {
  onCitations?: (sources: SourceCitation[], status: string | undefined, metadata: QueryMetadata | undefined) => void;
  onToken?: (token: string) => void;
  onError?: (message: string) => void;
  onDone?: () => void;
}

/**
 * Stream an answer from POST /query/stream (server-sent events).
 * Resolves when the stream ends; rejects with an AbortError if `signal` aborts.
 */
export async function streamAnswer(
  question: string,
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
  baseUrl: string = getApiBaseUrl()
): Promise<void> {
  const trimmed = validateQuestion(question);
  const response = await request(
    "/query/stream",
    {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ question: trimmed }),
      signal,
    },
    baseUrl
  );

  if (!response.ok || !response.body) {
    throw new ApiError(await readErrorDetail(response, `The answer couldn't start (HTTP ${response.status}).`), response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;

  const handle = (line: string) => {
    if (!line.startsWith("data:")) return;
    const payload = line.slice(5).trim();
    if (!payload) return;
    let event: StreamEvent;
    try {
      event = JSON.parse(payload);
    } catch {
      return; // ignore a malformed event rather than failing the whole answer
    }
    if (event.type === "citations") callbacks.onCitations?.(event.sources || [], event.status, event.metadata);
    else if (event.type === "token") callbacks.onToken?.(event.text);
    else if (event.type === "error") {
      finished = true;
      callbacks.onError?.(event.message || "The answer stopped before it finished. Ask again to retry.");
    } else if (event.type === "done") {
      finished = true;
      callbacks.onDone?.();
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      lines.forEach((line) => handle(line.trim()));
    }
    if (buffer.trim()) handle(buffer.trim());
  } finally {
    reader.releaseLock();
  }

  if (!finished) {
    callbacks.onError?.("The connection closed before the answer finished. Ask again to retry.");
  }
}
