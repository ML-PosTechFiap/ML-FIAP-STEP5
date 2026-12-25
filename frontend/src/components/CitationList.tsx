import { useState } from "react";

export interface CitationItem {
  doc_id: string;
  chunk_id: string;
  score: number;
  snippet: string;
}

export function CitationList({ citations }: { citations: CitationItem[] }) {
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);

  if (!citations.length) return null;

  return (
    <div className="mt-3 space-y-2" data-testid="citation-list">
      <div className="flex flex-wrap gap-2">
        {citations.map((c, idx) => (
          <button
            key={`${c.doc_id}-${c.chunk_id}-${idx}`}
            type="button"
            aria-expanded={selectedIdx === idx}
            onClick={() => setSelectedIdx(selectedIdx === idx ? null : idx)}
            className="rounded border px-2 py-1 text-xs font-medium hover:bg-slate-100"
          >
            {c.doc_id} · {c.chunk_id} ({c.score.toFixed(2)})
          </button>
        ))}
      </div>
      {selectedIdx !== null && citations[selectedIdx] && (
        <blockquote
          className="rounded border-l-2 border-slate-400 bg-slate-50 p-2 text-xs text-slate-700"
          data-testid="citation-snippet"
        >
          {citations[selectedIdx].snippet}
        </blockquote>
      )}
    </div>
  );
}
