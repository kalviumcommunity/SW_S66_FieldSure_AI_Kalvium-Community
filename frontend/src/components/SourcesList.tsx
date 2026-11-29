"use client";

import React from "react";
import { SourceCitation } from "../types/rag";
import { PassageText } from "./PassageText";

interface SourcesListProps {
  turnId: string;
  sources: SourceCitation[];
  openSources: number[];
  onToggle: (index: number) => void;
}

function pageLabel(source: SourceCitation): string | null {
  if (!source.page_start) return null;
  if (source.page_end && source.page_end !== source.page_start) return `pages ${source.page_start}–${source.page_end}`;
  return `page ${source.page_start}`;
}

function formatScore(value: number | null | undefined): string | null {
  return typeof value === "number" ? value.toFixed(2) : null;
}

export function sourceElementId(turnId: string, index: number): string {
  return `${turnId}-source-${index}`;
}

export function SourcesList({ turnId, sources, openSources, onToggle }: SourcesListProps) {
  if (!sources.length) return null;

  return (
    <section className="sources" aria-label="Sources">
      <h3 className="eyebrow">Sources</h3>
      <ol className="source-list">
        {sources.map((source, position) => {
          const index = position + 1;
          const open = openSources.includes(index);
          const title = source.title || source.document || source.source;
          const meta = [source.section, pageLabel(source), source.filename].filter(Boolean).join(" · ");
          const score = formatScore(source.score);
          const semantic = formatScore(source.semantic_score);
          const keyword = formatScore(source.keyword_score);
          const panelId = `${sourceElementId(turnId, index)}-passage`;

          return (
            <li key={source.chunk_id || index} id={sourceElementId(turnId, index)} className={`source${open ? " is-open" : ""}`}>
              <button
                type="button"
                className="source-head"
                onClick={() => onToggle(index)}
                aria-expanded={open}
                aria-controls={panelId}
              >
                <span className="source-num">{index}</span>
                <span className="source-main">
                  <span className="source-title">{title}</span>
                  {meta && <span className="source-meta">{meta}</span>}
                </span>
                {score && (
                  <span className="source-score" title="Hybrid relevance score (semantic + keyword)">
                    {score}
                  </span>
                )}
              </button>
              {open && (
                <div className="source-body" id={panelId}>
                  {source.text ? (
                    <PassageText text={source.text} highlights={source.highlights} />
                  ) : (
                    <p className="passage passage-missing">The API did not return the passage text for this source.</p>
                  )}
                  <p className="source-foot">
                    {source.chunk_id && <span className="mono">{source.chunk_id}</span>}
                    {semantic && <span>semantic {semantic}</span>}
                    {keyword && <span>keyword {keyword}</span>}
                    {source.highlights && source.highlights.length > 0 && <span>highlighted text is quoted in the answer</span>}
                  </p>
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
