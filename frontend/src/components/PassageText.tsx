/**
 * Shows a retrieved passage with the exact spans quoted in the answer highlighted.
 * Matching tolerates whitespace differences (line breaks vs. spaces).
 */

import React from "react";

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function findRanges(text: string, highlights: string[]): Array<[number, number]> {
  const ranges: Array<[number, number]> = [];
  for (const highlight of highlights) {
    const words = highlight.trim().split(/\s+/).filter(Boolean);
    if (!words.length) continue;
    const pattern = new RegExp(words.map(escapeRegExp).join("\\s+"));
    const match = pattern.exec(text);
    if (match) ranges.push([match.index, match.index + match[0].length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  const merged: Array<[number, number]> = [];
  for (const range of ranges) {
    const last = merged[merged.length - 1];
    if (last && range[0] <= last[1]) last[1] = Math.max(last[1], range[1]);
    else merged.push([...range] as [number, number]);
  }
  return merged;
}

export function PassageText({ text: rawText, highlights = [] }: { text: string; highlights?: string[] }) {
  // Show Markdown-style list markers as bullets (same length, so highlight offsets still line up).
  const text = rawText.replace(/^- /gm, "• ");
  const ranges = findRanges(text, highlights);
  if (!ranges.length) return <p className="passage">{text}</p>;

  const pieces: React.ReactNode[] = [];
  let cursor = 0;
  ranges.forEach(([start, end], index) => {
    if (start > cursor) pieces.push(text.slice(cursor, start));
    pieces.push(<mark key={index}>{text.slice(start, end)}</mark>);
    cursor = end;
  });
  if (cursor < text.length) pieces.push(text.slice(cursor));
  return <p className="passage">{pieces}</p>;
}
