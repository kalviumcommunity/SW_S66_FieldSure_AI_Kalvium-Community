"use client";

/** Dialog for pointing the UI at a different FieldSure API URL. */

import React, { useEffect, useRef, useState } from "react";
import { DEFAULT_API_URL, checkHealth, getApiBaseUrl, setApiBaseUrl } from "../lib/api";
import { CloseIcon } from "./Icons";

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  onConfigSaved: () => void;
}

export function SettingsModal({ isOpen, onClose, onConfigSaved }: SettingsModalProps) {
  // Mounting the dialog only while open gives it fresh state every time it opens.
  if (!isOpen) return null;
  return <SettingsDialog onClose={onClose} onConfigSaved={onConfigSaved} />;
}

function SettingsDialog({ onClose, onConfigSaved }: Omit<SettingsModalProps, "isOpen">) {
  const [url, setUrl] = useState(() => getApiBaseUrl());
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);
  const [testing, setTesting] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const testConnection = async () => {
    setTesting(true);
    setResult(null);
    try {
      const health = await checkHealth(url.trim().replace(/\/+$/, ""));
      const kb = health.knowledge_base;
      const detail = kb ? `${kb.documents} documents indexed` : "legacy API without document management";
      setResult({ ok: true, text: `Connected in ${health.latency_ms} ms — ${detail}.` });
    } catch (error) {
      setResult({ ok: false, text: error instanceof Error ? error.message : "Connection failed." });
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="settings-title" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2 id="settings-title">Connection settings</h2>
          <button type="button" className="icon-button" onClick={onClose} aria-label="Close settings">
            <CloseIcon size={16} />
          </button>
        </div>
        <label htmlFor="api-url" className="field-label">
          FieldSure API address
        </label>
        <input
          id="api-url"
          ref={inputRef}
          className="field-input"
          value={url}
          onChange={(event) => setUrl(event.target.value)}
          placeholder={DEFAULT_API_URL}
          spellCheck={false}
        />
        <p className="field-help">The backend that serves /health, /documents and /query. Default: {DEFAULT_API_URL}</p>
        {result && <p className={`field-result${result.ok ? " is-ok" : " is-error"}`}>{result.text}</p>}
        <div className="modal-actions">
          <button
            type="button"
            className="link-button"
            onClick={() => {
              setUrl(DEFAULT_API_URL);
              setResult(null);
            }}
          >
            Use default
          </button>
          <span className="modal-spacer" />
          <button type="button" className="btn btn-secondary" onClick={testConnection} disabled={testing}>
            {testing ? "Testing…" : "Test connection"}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              setApiBaseUrl(url);
              onConfigSaved();
              onClose();
            }}
          >
            Save
          </button>
        </div>
      </div>
    </div>
  );
}
