"use client";

/** Navy "library" panel: brand, document upload, indexed documents and system status. */

import React from "react";
import { DocumentRecord, HealthStatus } from "../types/rag";
import { DocumentLibrary } from "./DocumentLibrary";
import { DocumentUploadWidget, UploadItem } from "./DocumentUploadWidget";
import { CloseIcon } from "./Icons";

interface SidebarProps {
  open: boolean;
  onClose: () => void;
  health: HealthStatus | null;
  documents: DocumentRecord[];
  documentsLoading: boolean;
  documentsError: string | null;
  uploads: UploadItem[];
  onPickFiles: () => void;
  onDropFiles: (files: File[]) => void;
  onDismissUpload: (id: string) => void;
  onRemoveDocument: (doc: DocumentRecord) => Promise<void>;
  onOpenSettings: () => void;
}

function searchLabel(health: HealthStatus | null): string {
  const kb = health?.knowledge_base;
  if (!kb) return "—";
  if (!kb.ready) return kb.error ? "Unavailable" : "Loading model…";
  return kb.semantic_search ? "Semantic + keyword" : "Keyword only (offline fallback)";
}

function answersLabel(health: HealthStatus | null): string {
  if (!health?.answer_mode) return "—";
  return health.answer_mode === "llm" ? "LLM, grounded in sources" : "Quoted from documents";
}

export function Sidebar(props: SidebarProps) {
  const { open, onClose, health, documents } = props;
  const kb = health?.knowledge_base;

  return (
    <aside className={`sidebar${open ? " is-open" : ""}`} aria-label="Knowledge base">
      <div className="sidebar-brand">
        <div>
          <p className="wordmark">
            FieldSure<span className="wordmark-ai">AI</span>
          </p>
          <p className="brand-line">Answers from your field guidance, with sources</p>
        </div>
        <button type="button" className="icon-button sidebar-close" onClick={onClose} aria-label="Close documents panel">
          <CloseIcon size={16} />
        </button>
      </div>

      <section className="sidebar-section" aria-labelledby="documents-heading">
        <div className="section-head">
          <h2 id="documents-heading">Documents</h2>
          {documents.length > 0 && <span className="section-count">{documents.length}</span>}
        </div>
        <DocumentUploadWidget
          uploads={props.uploads}
          onPickFiles={props.onPickFiles}
          onDropFiles={props.onDropFiles}
          onDismiss={props.onDismissUpload}
        />
        <DocumentLibrary
          documents={documents}
          loading={props.documentsLoading}
          error={props.documentsError}
          onRemove={props.onRemoveDocument}
        />
      </section>

      <footer className="sidebar-foot">
        <dl className="system">
          <div>
            <dt>Search</dt>
            <dd title={kb?.embedding_description || undefined}>{searchLabel(health)}</dd>
          </div>
          <div>
            <dt>Answers</dt>
            <dd>{answersLabel(health)}</dd>
          </div>
          <div>
            <dt>Index</dt>
            <dd>{kb?.ready ? `${kb.chunks} chunks` : "—"}</dd>
          </div>
        </dl>
        <button type="button" className="sidebar-link" onClick={props.onOpenSettings}>
          Connection settings
        </button>
      </footer>
    </aside>
  );
}
