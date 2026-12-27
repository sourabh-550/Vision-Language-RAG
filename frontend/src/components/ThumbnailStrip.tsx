import { PageImage } from "./PageImage";

interface Props {
  docId: string;
  pageCount: number;
  current: number;
  /** Pages the selected answer cites; they get a marker tab. */
  cited: number[];
  onPage: (page: number) => void;
}

/** Every page, small. A column on the right on desktop, a row under the page on phones. */
export function ThumbnailStrip({ docId, pageCount, current, cited, onPage }: Props) {
  const pages = Array.from({ length: pageCount }, (_, index) => index + 1);

  return (
    <nav
      aria-label="Pages"
      className="flex shrink-0 gap-3 overflow-x-auto border-t border-rule bg-panel px-4 py-3 lg:w-[88px] lg:flex-col lg:items-center lg:overflow-x-hidden lg:overflow-y-auto lg:border-t-0 lg:border-l lg:px-0 lg:py-4"
    >
      {pages.map((page) => {
        const isCited = cited.includes(page);
        return (
          <button
            key={page}
            type="button"
            aria-label={`Page ${page}${isCited ? ", cited by the selected answer" : ""}`}
            aria-current={page === current ? "page" : undefined}
            onClick={() => onPage(page)}
            className="relative w-14 shrink-0 rounded-page text-center text-xs text-graphite"
          >
            {isCited && (
              // The ink edge keeps the tab visible for people who see yellow poorly.
              <span className="absolute top-2 -left-2 h-4 w-2 border border-r-0 border-ink bg-marker" />
            )}
            <PageImage
              docId={docId}
              page={page}
              alt=""
              className={`w-full ${page === current ? "outline-2 outline-ink" : ""}`}
            />
            <span className="mt-1 block">{page}</span>
          </button>
        );
      })}
    </nav>
  );
}
