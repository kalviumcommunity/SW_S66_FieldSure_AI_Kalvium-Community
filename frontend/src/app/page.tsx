"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AnswerCard } from "../components/AnswerCard";
import { UploadItem } from "../components/DocumentUploadWidget";
import { EmptyState } from "../components/EmptyState";
import { Header } from "../components/Header";
import { QueryInput, QueryInputHandle } from "../components/QueryInput";
import { SettingsModal } from "../components/SettingsModal";
import { Sidebar } from "../components/Sidebar";
import {
  MAX_UPLOAD_MB,
  SUPPORTED_EXTENSIONS,
  checkHealth,
  deleteDocument,
  listDocuments,
  streamAnswer,
  uploadDocument,
} from "../lib/api";
import { ConversationTurn, DocumentRecord, HealthStatus } from "../types/rag";

const FAST_POLL_MS = 3000;
const SLOW_POLL_MS = 20000;

function newId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function extensionOf(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot === -1 ? "" : name.slice(dot).toLowerCase();
}

export default function Home() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checking, setChecking] = useState(true);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [documentsLoading, setDocumentsLoading] = useState(false);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [busy, setBusy] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const threadRef = useRef<HTMLDivElement>(null);
  const followThreadRef = useRef(true);
  const composerRef = useRef<QueryInputHandle>(null);

  // -- backend status & documents ------------------------------------------
  const refreshDocuments = useCallback(async () => {
    setDocumentsLoading(true);
    try {
      const data = await listDocuments();
      setDocuments(data.documents);
      setDocumentsError(null);
    } catch (error) {
      setDocumentsError(error instanceof Error ? error.message : "Couldn't load documents.");
    } finally {
      setDocumentsLoading(false);
    }
  }, []);

  const refreshHealth = useCallback(async () => {
    setChecking(true);
    try {
      const data = await checkHealth();
      setHealth(data);
      setHealthError(null);
      return data;
    } catch (error) {
      setHealth(null);
      setHealthError(error instanceof Error ? error.message : "API unreachable.");
      return null;
    } finally {
      setChecking(false);
    }
  }, []);

  const knowledgeBaseReady = Boolean(health?.knowledge_base?.ready);
  const connected = Boolean(health) && !healthError;

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const tick = async () => {
      const data = await refreshHealth();
      if (cancelled) return;
      const ready = Boolean(data?.knowledge_base?.ready) || (data !== null && !data.knowledge_base);
      timer = window.setTimeout(tick, ready ? SLOW_POLL_MS : FAST_POLL_MS);
    };
    tick();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [refreshHealth]);

  // Load the document list whenever the knowledge base becomes reachable/ready.
  useEffect(() => {
    if (connected) refreshDocuments();
  }, [connected, knowledgeBaseReady, refreshDocuments]);

  // -- uploads -------------------------------------------------------------
  const updateUpload = (id: string, patch: Partial<UploadItem>) =>
    setUploads((items) => items.map((item) => (item.id === id ? { ...item, ...patch } : item)));

  const handleFiles = useCallback(
    async (files: File[]) => {
      const queued = files.map((file) => {
        const extension = extensionOf(file.name);
        let message: string | undefined;
        if (!SUPPORTED_EXTENSIONS.includes(extension)) message = "Unsupported type — use PDF, .md or .txt";
        else if (file.size > MAX_UPLOAD_MB * 1024 * 1024) message = `Larger than ${MAX_UPLOAD_MB} MB`;
        else if (file.size === 0) message = "The file is empty";
        return { file, item: { id: newId(), name: file.name, state: message ? "error" : "queued", message } as UploadItem };
      });
      setUploads((items) => [...queued.map((entry) => entry.item), ...items]);

      for (const { file, item } of queued) {
        if (item.state === "error") continue;
        updateUpload(item.id, { state: "uploading" });
        try {
          const result = await uploadDocument(file);
          const chunks = result.summary.chunks;
          if (result.status === "duplicate") updateUpload(item.id, { state: "duplicate", message: "Already indexed — skipped" });
          else if (result.status === "updated") updateUpload(item.id, { state: "updated", message: `Replaced older version · ${chunks} chunks` });
          else updateUpload(item.id, { state: "indexed", message: `Indexed · ${chunks} chunks` });
          window.setTimeout(() => setUploads((items) => items.filter((entry) => entry.id !== item.id)), 8000);
        } catch (error) {
          updateUpload(item.id, { state: "error", message: error instanceof Error ? error.message : "Upload failed" });
        }
      }
      await Promise.all([refreshDocuments(), refreshHealth()]);
    },
    [refreshDocuments, refreshHealth]
  );

  const openFilePicker = () => fileInputRef.current?.click();

  const removeDocument = async (doc: DocumentRecord) => {
    try {
      await deleteDocument(doc.doc_id);
    } catch (error) {
      setUploads((items) => [
        { id: newId(), name: doc.filename, state: "error", message: error instanceof Error ? error.message : "Couldn't remove" },
        ...items,
      ]);
    }
    await Promise.all([refreshDocuments(), refreshHealth()]);
  };

  // -- questions -----------------------------------------------------------
  const updateTurn = (id: string, change: (turn: ConversationTurn) => Partial<ConversationTurn>) =>
    setTurns((all) => all.map((turn) => (turn.id === id ? { ...turn, ...change(turn) } : turn)));

  const ask = useCallback(async (question: string) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const id = newId();
    followThreadRef.current = true;
    setBusy(true);
    setSidebarOpen(false);
    setTurns((all) => [
      ...all,
      { id, question, askedAt: new Date(), answer: "", sources: [], metadata: {}, state: "pending" },
    ]);

    try {
      await streamAnswer(
        question,
        {
          onCitations: (sources, status, metadata) =>
            updateTurn(id, () => ({
              sources,
              metadata: metadata || {},
              state: status === "refused_weak_context" ? "refused" : "streaming",
            })),
          onToken: (token) => updateTurn(id, (turn) => ({ answer: turn.answer + token })),
          onError: (message) => updateTurn(id, () => ({ state: "error", error: message })),
          onDone: () => updateTurn(id, (turn) => ({ state: turn.state === "refused" ? "refused" : "answered" })),
        },
        controller.signal
      );
    } catch (error) {
      if (controller.signal.aborted) {
        updateTurn(id, (turn) => ({ state: turn.state === "refused" ? "refused" : "stopped" }));
      } else {
        updateTurn(id, () => ({
          state: "error",
          error: error instanceof Error ? error.message : "The answer couldn't be completed.",
        }));
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setBusy(false);
      }
    }
  }, []);

  const stop = () => abortRef.current?.abort();

  const newConversation = () => {
    abortRef.current?.abort();
    setTurns([]);
    composerRef.current?.focus();
  };

  useEffect(() => () => abortRef.current?.abort(), []);

  // Keep the newest answer in view while it streams, unless the reader scrolled up.
  useEffect(() => {
    const thread = threadRef.current;
    if (thread && followThreadRef.current) thread.scrollTop = thread.scrollHeight;
  }, [turns]);

  useEffect(() => {
    if (!sidebarOpen) return;
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && setSidebarOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sidebarOpen]);

  const kbStats = health?.knowledge_base;

  return (
    <div className="app">
      <input
        ref={fileInputRef}
        type="file"
        accept={SUPPORTED_EXTENSIONS.join(",")}
        multiple
        hidden
        onChange={(event) => {
          const files = Array.from(event.target.files || []);
          event.target.value = "";
          if (files.length) handleFiles(files);
        }}
      />

      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        health={health}
        documents={documents}
        documentsLoading={documentsLoading}
        documentsError={connected ? documentsError : null}
        uploads={uploads}
        onPickFiles={openFilePicker}
        onDropFiles={handleFiles}
        onDismissUpload={(id) => setUploads((items) => items.filter((item) => item.id !== id))}
        onRemoveDocument={removeDocument}
        onOpenSettings={() => setSettingsOpen(true)}
      />
      {sidebarOpen && <div className="sidebar-scrim" onClick={() => setSidebarOpen(false)} aria-hidden="true" />}

      <main className="main">
        <Header
          health={health}
          healthError={healthError}
          checking={checking}
          documentCount={documents.length}
          hasConversation={turns.length > 0}
          onOpenSidebar={() => setSidebarOpen(true)}
          onRetryConnection={refreshHealth}
          onNewConversation={newConversation}
        />

        <div
          className="thread"
          ref={threadRef}
          onScroll={(event) => {
            const el = event.currentTarget;
            followThreadRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 160;
          }}
        >
          <div className="thread-inner">
            {turns.length === 0 ? (
              <EmptyState
                documentCount={documents.length}
                chunkCount={kbStats?.chunks ?? 0}
                connected={connected}
                onAsk={ask}
                onAddDocuments={openFilePicker}
              />
            ) : (
              turns.map((turn, index) => (
                <AnswerCard
                  key={turn.id}
                  turn={turn}
                  isLatest={index === turns.length - 1}
                  onAskAgain={ask}
                  onStop={stop}
                  onAddDocuments={openFilePicker}
                />
              ))
            )}
          </div>
        </div>

        <div className="composer-dock">
          <QueryInput ref={composerRef} onAsk={ask} onStop={stop} busy={busy} hasDocuments={documents.length > 0} />
        </div>
      </main>

      <SettingsModal
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        onConfigSaved={() => {
          refreshHealth();
          refreshDocuments();
        }}
      />
    </div>
  );
}
