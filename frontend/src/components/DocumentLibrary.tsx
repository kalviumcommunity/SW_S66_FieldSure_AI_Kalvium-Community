"use client";

/** List of indexed documents with inline remove confirmation. */

import React, { useState } from "react";
import { DocumentRecord } from "../types/rag";
import { CloseIcon } from "./Icons";

interface DocumentLibraryProps {
  documents: DocumentRecord[];
  loading: boolean;
  error: string | null;
  onRemove: (doc: DocumentRecord) => Promise<void>;
}

function describe(doc: DocumentRecord): string {
  const parts = [doc.file_type.toUpperCase()];
  if (doc.pages) parts.push(`${doc.pages} ${doc.pages === 1 ? "page" : "pages"}`);
  parts.push(`${doc.chunks} ${doc.chunks === 1 ? "chunk" : "chunks"}`);
  return parts.join(" · ");
}

export function DocumentLibrary({ documents, loading, error, onRemove }: DocumentLibraryProps) {
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [removingId, setRemovingId] = useState<string | null>(null);

  if (error) {
    return <p className="library-message is-error">{error}</p>;
  }
  if (loading && !documents.length) {
    return <p className="library-message">Loading documents…</p>;
  }
  if (!documents.length) {
    return (
      <p className="library-message">
        Nothing indexed yet. Add the guidance documents FieldSure should answer from — the demo set is in{" "}
        <span className="mono">demo-documents/</span>.
      </p>
    );
  }

  return (
    <ul className="library">
      {documents.map((doc) => {
        const confirming = confirmId === doc.doc_id;
        const removing = removingId === doc.doc_id;
        return (
          <li key={doc.doc_id} className={`library-item${confirming ? " is-confirming" : ""}`}>
            <div className="library-text">
              <span className="library-title" title={doc.filename}>
                {doc.title}
              </span>
              <span className="library-meta">{describe(doc)}</span>
            </div>
            {confirming ? (
              <div className="library-confirm">
                <button
                  type="button"
                  className="confirm-yes"
                  disabled={removing}
                  onClick={async () => {
                    setRemovingId(doc.doc_id);
                    try {
                      await onRemove(doc);
                    } finally {
                      setRemovingId(null);
                      setConfirmId(null);
                    }
                  }}
                >
                  {removing ? "Removing…" : "Remove"}
                </button>
                <button type="button" className="confirm-no" onClick={() => setConfirmId(null)} disabled={removing}>
                  Keep
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="icon-button library-remove"
                onClick={() => setConfirmId(doc.doc_id)}
                aria-label={`Remove ${doc.title}`}
                title="Remove from knowledge base"
              >
                <CloseIcon size={13} />
              </button>
            )}
          </li>
        );
      })}
    </ul>
  );
}
