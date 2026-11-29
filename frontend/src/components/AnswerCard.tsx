"use client";

/** One conversation turn: the question, the grounded answer (or refusal) and its sources. */

import React, { useState } from "react";
import { ConversationTurn, QueryMetadata } from "../types/rag";
import { AnswerText } from "./AnswerText";
import { SourcesList, sourceElementId } from "./SourcesList";

interface AnswerCardProps {
  turn: ConversationTurn;
  isLatest: boolean;
  onAskAgain: (question: string) => void;
  onStop: () => void;
  onAddDocuments: () => void;
}

function describeGenerator(metadata: QueryMetadata, sourceCount: number): string {
  const sources = `${sourceCount} ${sourceCount === 1 ? "source" : "sources"}`;
  const generator = metadata.generator || "";
  if (generator.startsWith("llm:")) return `Written by ${generator.slice(4)} from ${sources}`;
  return `Quoted from ${sources}`;
}

function refusalDetail(metadata: QueryMetadata): string | null {
  const top = typeof metadata.top_score === "number" ? metadata.top_score.toFixed(2) : null;
  const threshold = typeof metadata.threshold === "number" ? metadata.threshold.toFixed(2) : null;
  switch (metadata.refusal_reason) {
    case "unknown_terms":
      return metadata.unknown_terms?.length ? `Not mentioned in any document: ${metadata.unknown_terms.join(", ")}.` : null;
    case "below_threshold":
    case "no_results":
      return top && threshold ? `Closest passage scored ${top}, below the ${threshold} evidence threshold.` : null;
    case "no_supporting_statement":
      return "Related passages were found, but none of them states an answer.";
    default:
      return null;
  }
}

function timeLabel(date: Date): string {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function AnswerCard({ turn, isLatest, onAskAgain, onStop, onAddDocuments }: AnswerCardProps) {
  const [openSources, setOpenSources] = useState<number[]>([1]);
  const [copied, setCopied] = useState(false);
  const { metadata, state, sources } = turn;
  const isRefusal = state === "refused";
  const isStreaming = state === "streaming";
  const isEmptyKnowledgeBase = metadata.refusal_reason === "empty_knowledge_base";

  const toggleSource = (index: number) =>
    setOpenSources((current) => (current.includes(index) ? current.filter((i) => i !== index) : [...current, index]));

  const revealSource = (index: number) => {
    setOpenSources((current) => (current.includes(index) ? current : [...current, index]));
    const element = document.getElementById(sourceElementId(turn.id, index));
    if (element) {
      const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      element.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
      element.classList.remove("is-flashing");
      void element.offsetWidth; // restart the highlight animation
      element.classList.add("is-flashing");
    }
  };

  const copyAnswer = async () => {
    try {
      await navigator.clipboard.writeText(turn.answer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <article className={`turn turn-${state}`} aria-live={isLatest ? "polite" : undefined} aria-busy={state === "pending" || isStreaming}>
      <header className="turn-question">
        <p className="eyebrow">
          Question <time dateTime={turn.askedAt.toISOString()}>{timeLabel(turn.askedAt)}</time>
        </p>
        <h2>{turn.question}</h2>
      </header>

      {state === "pending" && (
        <div className="turn-pending" role="status">
          <span className="pending-bar" aria-hidden="true" />
          Searching the indexed documents
        </div>
      )}

      {(state === "answered" || isStreaming || (state === "stopped" && turn.answer)) && !isRefusal && (
        <>
          <p className="turn-status">
            <span className="status-mark status-mark-ok" aria-hidden="true" />
            {describeGenerator(metadata, sources.length)}
            {typeof metadata.top_score === "number" && <span>best match {metadata.top_score.toFixed(2)}</span>}
            {typeof metadata.retrieval_ms === "number" && <span>{metadata.retrieval_ms} ms search</span>}
          </p>
          <AnswerText text={turn.answer} sourceCount={sources.length} onCite={revealSource} streaming={isStreaming} />
          {metadata.note && <p className="turn-note">{metadata.note}</p>}
        </>
      )}

      {isRefusal && (
        <div className="refusal">
          <p className="refusal-title">{isEmptyKnowledgeBase ? "No documents to search yet" : "Not covered by the indexed documents"}</p>
          <p>{turn.answer}</p>
          {refusalDetail(metadata) && <p className="refusal-detail">{refusalDetail(metadata)}</p>}
          {isEmptyKnowledgeBase && (
            <button type="button" className="btn btn-secondary" onClick={onAddDocuments}>
              Add documents
            </button>
          )}
        </div>
      )}

      {state === "error" && (
        <div className="turn-error" role="alert">
          <p>{turn.error || "The answer couldn't be completed."}</p>
          <button type="button" className="btn btn-secondary" onClick={() => onAskAgain(turn.question)}>
            Ask again
          </button>
        </div>
      )}

      {state === "stopped" && (
        <p className="turn-note">
          Stopped before the answer finished.{" "}
          <button type="button" className="link-button" onClick={() => onAskAgain(turn.question)}>
            Ask again
          </button>
        </p>
      )}

      {!isRefusal && sources.length > 0 && (
        <SourcesList turnId={turn.id} sources={sources} openSources={openSources} onToggle={toggleSource} />
      )}

      {(state === "answered" || isStreaming) && (
        <footer className="turn-footer">
          {metadata.notice && state === "answered" && <p className="notice">{metadata.notice}</p>}
          <div className="turn-actions">
            {isStreaming ? (
              <button type="button" className="link-button" onClick={onStop}>
                Stop
              </button>
            ) : (
              <button type="button" className="link-button" onClick={copyAnswer}>
                {copied ? "Copied" : "Copy answer"}
              </button>
            )}
          </div>
        </footer>
      )}
    </article>
  );
}
