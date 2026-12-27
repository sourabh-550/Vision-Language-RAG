import type { Doc } from "@/lib/api";
import { readingLine } from "@/lib/format";

import { PageImage } from "./PageImage";
import { ProgressBar } from "./ProgressBar";

/** Shown while a document is still being read: its pages appear one by one. */
export function IndexingGrid({ doc }: { doc: Doc }) {
  const reading = doc.stage === "embedding";
  const pages = Array.from({ length: doc.page_count }, (_, index) => index + 1);

  return (
    <section className="min-h-0 flex-1 overflow-y-auto bg-desk px-5 py-8">
      <div className="mx-auto max-w-3xl">
        <p role="status" className="heading text-lg">
          {readingLine(doc)}. You can ask when this is done.
        </p>
        <ProgressBar done={doc.pages_done} total={doc.page_count} label="Pages read" />
        <ol className="mt-8 grid grid-cols-[repeat(auto-fill,minmax(88px,1fr))] gap-4">
          {pages.map((page) => (
            <li key={page}>
              {reading || page <= doc.pages_done ? (
                <PageImage
                  docId={doc.doc_id}
                  page={page}
                  alt={`Page ${page}`}
                  className={`w-full ${reading && page > doc.pages_done ? "opacity-40" : ""}`}
                />
              ) : (
                <span className="flex aspect-[1241/1754] items-center justify-center rounded-page border border-rule bg-panel text-sm text-graphite">
                  {page}
                </span>
              )}
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
