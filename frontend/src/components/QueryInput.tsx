"use client";

/** Question composer: auto-growing textarea, Enter to send, Shift+Enter for a new line. */

import React, { forwardRef, useImperativeHandle, useLayoutEffect, useRef, useState } from "react";
import { SendIcon, StopIcon } from "./Icons";

const MAX_LENGTH = 1000;

export interface QueryInputHandle {
  focus: () => void;
}

interface QueryInputProps {
  onAsk: (question: string) => void;
  onStop: () => void;
  busy: boolean;
  hasDocuments: boolean;
}

export const QueryInput = forwardRef<QueryInputHandle, QueryInputProps>(function QueryInput(
  { onAsk, onStop, busy, hasDocuments },
  ref
) {
  const [question, setQuestion] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const trimmed = question.trim();
  const tooLong = question.length > MAX_LENGTH;
  const canSend = trimmed.length >= 3 && !tooLong && !busy;

  useImperativeHandle(ref, () => ({ focus: () => textareaRef.current?.focus() }));

  useLayoutEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 180)}px`;
  }, [question]);

  const submit = () => {
    if (!canSend) return;
    onAsk(trimmed);
    setQuestion("");
  };

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <label htmlFor="question" className="visually-hidden">
        Ask a question about the indexed documents
      </label>
      <textarea
        id="question"
        ref={textareaRef}
        value={question}
        rows={1}
        maxLength={MAX_LENGTH + 200}
        placeholder={hasDocuments ? "Ask about the indexed documents…" : "Add documents first, then ask a question…"}
        onChange={(event) => setQuestion(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            submit();
          }
        }}
      />
      <div className="composer-bar">
        <span className={`composer-hint${tooLong ? " is-error" : ""}`}>
          {tooLong
            ? `${question.length} / ${MAX_LENGTH} characters — shorten the question to send it`
            : question.length > 800
              ? `${question.length} / ${MAX_LENGTH} characters`
              : "Enter to send · Shift + Enter for a new line"}
        </span>
        {busy ? (
          <button type="button" className="btn btn-quiet composer-button" onClick={onStop}>
            <StopIcon size={15} />
            Stop
          </button>
        ) : (
          <button type="submit" className="btn btn-primary composer-button" disabled={!canSend}>
            Ask
            <SendIcon size={15} />
          </button>
        )}
      </div>
    </form>
  );
});
