"use client";

/**
 * Renders answer text safely (no HTML injection): paragraphs, "- " bullet lists,
 * **bold**, and [n] citation markers as buttons that reveal the cited passage.
 */

import React from "react";

interface AnswerTextProps {
  text: string;
  sourceCount: number;
  onCite?: (index: number) => void;
  streaming?: boolean;
}

function renderInline(text: string, sourceCount: number, onCite?: (index: number) => void): React.ReactNode[] {
  const parts = text.split(/(\[\d{1,2}\]|\*\*[^*]+\*\*)/g).filter((part) => part !== "");
  return parts.map((part, index) => {
    const citation = part.match(/^\[(\d{1,2})\]$/);
    if (citation) {
      const number = Number(citation[1]);
      if (number >= 1 && number <= sourceCount) {
        return (
          <button
            key={index}
            type="button"
            className="cite-chip"
            onClick={() => onCite?.(number)}
            aria-label={`Show source ${number}`}
          >
            {number}
          </button>
        );
      }
      return null;
    }
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    }
    return <React.Fragment key={index}>{part}</React.Fragment>;
  });
}

export function AnswerText({ text, sourceCount, onCite, streaming }: AnswerTextProps) {
  const lines = text.split("\n");
  const blocks: React.ReactNode[] = [];
  let listItems: string[] = [];

  const flushList = () => {
    if (listItems.length) {
      blocks.push(
        <ul key={`list-${blocks.length}`}>
          {listItems.map((item, index) => (
            <li key={index}>{renderInline(item, sourceCount, onCite)}</li>
          ))}
        </ul>
      );
      listItems = [];
    }
  };

  lines.forEach((line) => {
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    if (bullet) {
      listItems.push(bullet[1]);
      return;
    }
    flushList();
    if (line.trim()) {
      blocks.push(<p key={`p-${blocks.length}`}>{renderInline(line, sourceCount, onCite)}</p>);
    }
  });
  flushList();

  return (
    <div className={`answer-text${streaming ? " is-streaming" : ""}`}>
      {blocks}
      {streaming && <span className="caret" aria-hidden="true" />}
    </div>
  );
}
