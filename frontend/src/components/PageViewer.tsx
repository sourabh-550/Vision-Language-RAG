import { useState } from "react";

import { pageImageUrl } from "@/lib/api";
import type { Box } from "@/lib/api";
import { A4_ASPECT } from "@/lib/clipping";

import { Glyph } from "./Glyph";
import { Highlights } from "./Highlights";

type Fit = "page" | "width";

interface Props {
  docId: string;
  page: number;
  pageCount: number;
  /** The cited places on this page. */
  boxes: Box[];
  /** Changes each time other evidence is shown, which replays the marker sweep. */
  sweepKey: string;
  onPage: (page: number) => void;
}

const arrow =
  "flex size-7 items-center justify-center rounded-control hover:bg-rule disabled:text-rule";

/** The hero of the app: the page itself on the desk, with the evidence marked on it. */
export function PageViewer({ docId, page, pageCount, boxes, sweepKey, onPage }: Props) {
  const [fit, setFit] = useState<Fit>("page");
  const [aspect, setAspect] = useState(A4_ASPECT);

  // "cq" units measure the desk area around the page, so the page can be as large as
  // possible in both directions without any script measuring the window.
  const width = fit === "page" ? `min(100cqw, calc(100cqh * ${aspect}))` : "100%";

  return (
    <section aria-label="Page" className="flex min-h-0 min-w-0 flex-1 flex-col bg-desk">
      <div className="flex h-10 shrink-0 items-center justify-center gap-2 text-sm">
        <button
          type="button"
          aria-label="Previous page"
          disabled={page <= 1}
          onClick={() => onPage(page - 1)}
          className={arrow}
        >
          <Glyph name="previous" />
        </button>
        <p>
          {page} of {pageCount}
        </p>
        <button
          type="button"
          aria-label="Next page"
          disabled={page >= pageCount}
          onClick={() => onPage(page + 1)}
          className={arrow}
        >
          <Glyph name="next" />
        </button>
        {(["page", "width"] as const).map((mode) => (
          <button
            key={mode}
            type="button"
            aria-pressed={fit === mode}
            onClick={() => setFit(mode)}
            className={`ml-2 rounded-control ${
              fit === mode ? "font-semibold underline underline-offset-4" : "text-graphite"
            }`}
          >
            Fit {mode}
          </button>
        ))}
      </div>

      <div className="min-h-0 flex-1 overflow-auto px-5 pb-5">
        <div className="flex size-full justify-center [container-type:size]">
          <div
            className="relative shrink-0 self-start rounded-page bg-paper shadow-page"
            style={{ width, aspectRatio: aspect }}
          >
            <img
              src={pageImageUrl(docId, page)}
              alt={`Page ${page}`}
              className="block size-full rounded-page"
              onLoad={(event) =>
                setAspect(event.currentTarget.naturalWidth / event.currentTarget.naturalHeight)
              }
            />
            <Highlights key={sweepKey} boxes={boxes} sweep />
          </div>
        </div>
      </div>
    </section>
  );
}
