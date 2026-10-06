import type { Citation, DocumentMeta } from "@/lib/api";
import { PageRender } from "./PageRender";

export function ProofPanel({
  doc,
  page,
  citation,
  onClose,
}: {
  doc: DocumentMeta;
  page: number;
  citation: Citation | null;
  onClose: () => void;
}) {
  const current = doc.pages.find((p) => p.number === page) ?? doc.pages[0]!;
  const showRegion = citation?.page === current.number;

  return (
    <aside className="flex h-full w-[300px] shrink-0 flex-col border-l border-border bg-surface-sunken xl:w-[380px]">
      <div className="flex items-center justify-between gap-2 border-b border-border px-3.5 py-2.5">
        <div className="min-w-0">
          <p className="truncate text-[11px] font-semibold tracking-tight">
            Page {current.number} · {current.title}
          </p>
          <p className="text-[11px] text-muted-foreground">
            {showRegion ? "Cited passage highlighted" : "Source view"}
          </p>
        </div>
        <button
          onClick={onClose}
          aria-label="Collapse source panel"
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path
              d="M9 6l6 6-6 6"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </button>
      </div>

      <div className="rail-scroll flex-1 overflow-y-auto p-4">
        <div className="relative min-h-[26rem] w-full overflow-hidden rounded-[3px] page-sheet">
          <PageRender
            key={`${current.number}-${showRegion ? "cited" : "plain"}`}
            page={current}
            scale="full"
            region={citation?.region}
            showRegion={showRegion}
          />
        </div>

        {showRegion && citation ? (
          <div className="mt-4 rounded-md border border-cite-border/70 bg-cite-soft p-3">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-semibold tracking-tight text-cite-foreground">
                Matched passage
              </span>
              <span className="tabular-nums text-[11px] text-cite-foreground/80">
                {Math.round(citation.confidence * 100)}% match
              </span>
            </div>
            <p className="font-serif text-[13px] leading-6 text-foreground/85">
              “{citation.quote}”
            </p>
          </div>
        ) : (
          <p className="mt-4 text-[12px] leading-6 text-muted-foreground">
            Select a citation in the conversation to see the exact region an answer was drawn from.
          </p>
        )}
      </div>
    </aside>
  );
}
