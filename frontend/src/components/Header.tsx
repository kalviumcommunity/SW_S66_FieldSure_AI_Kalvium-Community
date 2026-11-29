"use client";

/** Top bar: documents toggle (small screens), connection status and conversation reset. */

import React from "react";
import { HealthStatus } from "../types/rag";
import { MenuIcon } from "./Icons";

interface HeaderProps {
  health: HealthStatus | null;
  healthError: string | null;
  checking: boolean;
  documentCount: number;
  hasConversation: boolean;
  onOpenSidebar: () => void;
  onRetryConnection: () => void;
  onNewConversation: () => void;
}

function connection(health: HealthStatus | null, healthError: string | null, checking: boolean) {
  if (healthError) return { tone: "offline", label: "API unreachable" };
  if (!health) return { tone: "checking", label: checking ? "Connecting…" : "Not connected" };
  const kb = health.knowledge_base;
  if (kb && !kb.ready) return kb.error ? { tone: "offline", label: "Knowledge base unavailable" } : { tone: "checking", label: "Loading search model…" };
  return { tone: "online", label: "Connected" };
}

export function Header({
  health,
  healthError,
  checking,
  documentCount,
  hasConversation,
  onOpenSidebar,
  onRetryConnection,
  onNewConversation,
}: HeaderProps) {
  const status = connection(health, healthError, checking);
  const kb = healthError ? null : health?.knowledge_base;

  return (
    <header className="topbar">
      <button type="button" className="btn btn-quiet menu-button" onClick={onOpenSidebar}>
        <MenuIcon size={16} />
        Documents{documentCount > 0 ? ` (${documentCount})` : ""}
      </button>

      {kb?.ready && (
        <p className="topbar-summary">
          {documentCount} {documentCount === 1 ? "document" : "documents"} · {kb.chunks} chunks indexed
        </p>
      )}

      <div className="topbar-status">
        <span className={`status-dot is-${status.tone}`} aria-hidden="true" />
        <span className="status-label" title={healthError || health?.knowledge_base?.error || undefined}>
          {status.label}
        </span>
        {status.tone === "offline" && (
          <button type="button" className="link-button" onClick={onRetryConnection}>
            Retry
          </button>
        )}
      </div>

      {hasConversation && (
        <button type="button" className="btn btn-quiet" onClick={onNewConversation}>
          New conversation
        </button>
      )}
    </header>
  );
}
