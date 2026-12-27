import type { Doc } from "@/lib/api";
import { readingLine } from "@/lib/format";

import { PageImage } from "./PageImage";
import { ProgressBar } from "./ProgressBar";

/** Shown while a document is still being read: its pages appear one by one. */
export function IndexingGrid({ doc }: { doc: Doc }) {
  const reading = doc.stage === "embedding";
  const pages = Array.from({ length: doc.page_count }, (_, index) => index + 1);

  return (
    <section className="min-h-0 flex-1 overflow-y-auto rounded-panel bg-tint px-5 py-10">
      <div className="mx-auto max-w-4xl">
        <p role="status" className="heading text-3xl">
          {readingLine(doc)}
        </p>
        <p className="mt-2 mb-5 text-[17px] text-slate">You can ask when all pages are read.</p>
        <ProgressBar done={doc.pages_done} total={doc.page_count} label="Pages read" />
        <ol className="mt-10 grid grid-cols-[repeat(auto-fill,minmax(110px,1fr))] gap-5">
          {pages.map((page) => {
            const ready = reading || page <= doc.pages_done;
            const now = page === doc.pages_done + 1;
            return (
              <li key={page} className="relative overflow-hidden rounded-page shadow-page">
                {ready ? (
                  <PageImage
                    docId={doc.doc_id}
                    page={page}
                    alt={`Page ${page}`}
                    className={`w-full transition-opacity duration-500 ${
                      reading && page > doc.pages_done ? "opacity-45" : ""
                    }`}
                  />
                ) : (
                  <span className="heading flex aspect-[1241/1754] items-center justify-center bg-paper/50 text-2xl text-slate">
                    {page}
                  </span>
                )}
                {now && (
                  <span className="scan absolute inset-x-0 h-[6%] border-y-2 border-pen bg-pen/15" />
                )}
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
