"use client";

/** Drop zone + per-file upload queue for adding documents to the knowledge base. */

import React, { useState } from "react";
import { MAX_UPLOAD_MB } from "../lib/api";
import { CloseIcon, UploadIcon } from "./Icons";

export type UploadState = "queued" | "uploading" | "indexed" | "updated" | "duplicate" | "error";

export interface UploadItem {
  id: string;
  name: string;
  state: UploadState;
  message?: string;
}

interface DocumentUploadWidgetProps {
  uploads: UploadItem[];
  onPickFiles: () => void;
  onDropFiles: (files: File[]) => void;
  onDismiss: (id: string) => void;
}

const STATE_LABEL: Record<UploadState, string> = {
  queued: "Waiting",
  uploading: "Reading and indexing…",
  indexed: "Indexed",
  updated: "Updated",
  duplicate: "Already indexed",
  error: "Not indexed",
};

export function DocumentUploadWidget({ uploads, onPickFiles, onDropFiles, onDismiss }: DocumentUploadWidgetProps) {
  const [dragging, setDragging] = useState(false);

  return (
    <div className="upload">
      <button
        type="button"
        className={`dropzone${dragging ? " is-dragging" : ""}`}
        onClick={onPickFiles}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          const files = Array.from(event.dataTransfer.files || []);
          if (files.length) onDropFiles(files);
        }}
      >
        <UploadIcon size={17} />
        <span className="dropzone-text">
          <span className="dropzone-title">Add documents</span>
          <span className="dropzone-sub">PDF, Markdown or text · up to {MAX_UPLOAD_MB} MB</span>
        </span>
      </button>

      {uploads.length > 0 && (
        <ul className="upload-queue" aria-live="polite">
          {uploads.map((item) => (
            <li key={item.id} className={`upload-item is-${item.state}`}>
              <span className="upload-name" title={item.name}>
                {item.name}
              </span>
              <span className="upload-state">
                {item.state === "uploading" && <span className="spinner" aria-hidden="true" />}
                {item.message || STATE_LABEL[item.state]}
              </span>
              {item.state !== "uploading" && item.state !== "queued" && (
                <button type="button" className="icon-button" onClick={() => onDismiss(item.id)} aria-label={`Dismiss ${item.name}`}>
                  <CloseIcon size={13} />
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
