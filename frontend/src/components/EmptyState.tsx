"use client";

/** Starting screen: prompts for documents first, then offers suggested questions. */

import React from "react";

export const SUGGESTED_QUESTIONS = [
  "What are the warning signs of severe dengue?",
  "Which painkillers should be avoided in dengue?",
  "When do malaria symptoms usually start after a mosquito bite?",
  "What can be used to clean hands when soap and water are not available?",
  "Is it safe to give a child several vaccines at once?",
  "What should a field worker do if they find someone with danger signs during a home visit?",
];

interface EmptyStateProps {
  documentCount: number;
  chunkCount: number;
  connected: boolean;
  onAsk: (question: string) => void;
  onAddDocuments: () => void;
}

export function EmptyState({ documentCount, chunkCount, connected, onAsk, onAddDocuments }: EmptyStateProps) {
  if (!connected) {
    return (
      <div className="empty">
        <h1>Connect to the FieldSure API</h1>
        <p className="empty-lead">
          The assistant needs its backend to search documents. Start it in a terminal from the project folder:
        </p>
        <pre className="command">uv run uvicorn src.server:app --host 127.0.0.1 --port 8001</pre>
        <p className="empty-note">This page reconnects automatically once the API is running.</p>
      </div>
    );
  }

  if (documentCount === 0) {
    return (
      <div className="empty">
        <h1>Start by adding your guidance documents</h1>
        <p className="empty-lead">
          FieldSure answers only from documents you add here, and cites the passage behind every statement. PDF,
          Markdown and plain-text files work.
        </p>
        <button type="button" className="btn btn-primary" onClick={onAddDocuments}>
          Add documents
        </button>
        <p className="empty-note">
          For a demonstration, add the five PDFs in <span className="mono">demo-documents/</span>.
        </p>
      </div>
    );
  }

  return (
    <div className="empty">
      <h1>Ask anything the documents cover</h1>
      <p className="empty-lead">
        Answers are quoted from {documentCount} indexed {documentCount === 1 ? "document" : "documents"} ({chunkCount}{" "}
        chunks), with each statement linked to its source passage. When the documents don&rsquo;t cover a question,
        FieldSure says so instead of guessing.
      </p>
      <div className="suggestions">
        <p className="eyebrow">Try asking</p>
        <ul>
          {SUGGESTED_QUESTIONS.map((question) => (
            <li key={question}>
              <button type="button" onClick={() => onAsk(question)}>
                {question}
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
