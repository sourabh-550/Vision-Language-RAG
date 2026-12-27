import { useEffect, useRef } from "react";

import { PageImage } from "./PageImage";

interface Props {
  docId: string;
  pageCount: number;
  current: number;
  /** Pages that hold the selected answer's evidence; they get a marker tab. */
  cited: number[];
  onPage: (page: number) => void;
}

/** Every page, small. A column on the right on desktop, a row under the page on phones. */
export function ThumbnailStrip({ docId, pageCount, current, cited, onPage }: Props) {
  const pages = Array.from({ length: pageCount }, (_, index) => index + 1);
  const strip = useRef<HTMLElement>(null);

  // In a long document, keep the open page's thumbnail in view.
  useEffect(() => {
    strip.current
      ?.querySelector("[aria-current]")
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [current]);

  return (
    <nav
      ref={strip}
      aria-label="Pages"
      className="flex shrink-0 gap-2 overflow-x-auto px-2 py-2 lg:w-24 lg:flex-col lg:items-center lg:overflow-x-hidden lg:overflow-y-auto lg:py-1"
    >
      {pages.map((page) => {
        const isCited = cited.includes(page);
        const isCurrent = page === current;
        return (
          <button
            key={page}
            type="button"
            aria-label={`Page ${page}${isCited ? ", holds the evidence" : ""}`}
            aria-current={isCurrent ? "page" : undefined}
            onClick={() => onPage(page)}
            className={`group relative w-16 shrink-0 rounded-control p-1.5 text-center text-sm transition-colors duration-150 lg:w-[76px] ${
              isCurrent ? "bg-pen text-paper" : "text-slate hover:bg-pen-tint"
            }`}
          >
            <PageImage docId={docId} page={page} alt="" className="w-full shadow-page" />
            <span className="mt-1 block font-semibold">{page}</span>
            {isCited && (
              // The ink edge keeps the tab visible for people who see yellow poorly.
              <span className="absolute top-3 right-0 h-5 w-3 rounded-l-[3px] border-2 border-r-0 border-ink bg-marker" />
            )}
          </button>
        );
      })}
    </nav>
  );
}
