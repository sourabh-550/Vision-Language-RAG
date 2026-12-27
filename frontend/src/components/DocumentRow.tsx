import { Link } from "@tanstack/react-router";
import { useState } from "react";

import type { Doc } from "@/lib/api";
import { count, readingLine } from "@/lib/format";

import { Button } from "./Button";
import { PageImage } from "./PageImage";
import { ProgressBar } from "./ProgressBar";

/** One line of the library: the document, its state, and a quiet way to delete it. */
export function DocumentRow({ doc, onDelete }: { doc: Doc; onDelete: () => void }) {
  const [confirming, setConfirming] = useState(false);

  return (
    <li className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-2 border-b border-rule py-3">
      <Link
        to="/d/$docId"
        params={{ docId: doc.doc_id }}
        className="flex min-w-0 items-center gap-4 rounded-control hover:bg-panel"
      >
        <PageImage
          key={String(
            doc.stage === "queued" || (doc.stage === "rendering" && doc.pages_done === 0),
          )}
          docId={doc.doc_id}
          page={1}
          alt=""
          className="w-11 shrink-0"
        />
        <span className="min-w-0 flex-1">
          <span className="block truncate font-semibold">{doc.filename}</span>
          <span className="block text-sm text-graphite">
            {count(doc.page_count, "page")}, {count(doc.question_count, "question")}
          </span>
          {doc.status === "indexing" && (
            <span className="mt-1 block max-w-64 text-sm">
              {readingLine(doc)}
              <ProgressBar done={doc.pages_done} total={doc.page_count} label="Pages read" />
            </span>
          )}
          {doc.status === "failed" && (
            <span className="mt-1 block text-sm text-doubt">{doc.error}</span>
          )}
        </span>
      </Link>

      {confirming ? (
        <p className="col-span-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
          Delete this document and its answers?
          <Button look="text" onClick={onDelete}>
            Delete
          </Button>
          <Button look="text" onClick={() => setConfirming(false)} autoFocus>
            Keep
          </Button>
        </p>
      ) : (
        <Button
          look="text"
          className="text-graphite"
          aria-label={`Delete ${doc.filename}`}
          onClick={() => setConfirming(true)}
        >
          Delete
        </Button>
      )}
    </li>
  );
}
