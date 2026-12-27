import { Link } from "@tanstack/react-router";
import { useState } from "react";

import type { Doc } from "@/lib/api";
import { count, readingLine } from "@/lib/format";

import { Button } from "../Button";
import { Glyph } from "../Glyph";
import { PageImage } from "../PageImage";
import { ProgressBar } from "../ProgressBar";

/** How the first three pages lie on each other, and where they go when pointed at. */
const layers = [
  "z-10 group-hover:-translate-y-1",
  "translate-x-2 rotate-3 group-hover:translate-x-[34%] group-hover:rotate-6",
  "-translate-x-2 -rotate-3 group-hover:-translate-x-[34%] group-hover:-rotate-6",
];

/** A document as a small stack of its real first pages. */
export function DocumentCard({ doc, onDelete }: { doc: Doc; onDelete: () => void }) {
  const [confirming, setConfirming] = useState(false);
  // Before the first page is rendered there is no image, so it is asked for again after that.
  const rendered = !(doc.stage === "queued" || (doc.stage === "rendering" && !doc.pages_done));

  return (
    <li className="flex flex-col overflow-hidden rounded-panel bg-paper shadow-panel transition-shadow duration-300 hover:shadow-float">
      <Link to="/d/$docId" params={{ docId: doc.doc_id }} className="group flex flex-1 flex-col">
        <span className="relative block h-52 overflow-hidden bg-tint">
          {layers.slice(0, doc.page_count).map((layer, index) => (
            <span
              key={`${index} ${rendered}`}
              className={`absolute top-7 left-1/2 -ml-[72px] w-36 transition-transform duration-500 ease-glide ${layer}`}
            >
              <PageImage
                docId={doc.doc_id}
                page={index + 1}
                alt=""
                className="w-full shadow-page"
              />
            </span>
          ))}
        </span>
        <span className="block px-5 pt-4">
          <span className="heading block truncate text-xl group-hover:text-pen">
            {doc.filename}
          </span>
          {doc.status === "indexing" ? (
            <span className="mt-1 block space-y-2 pb-1 text-slate">
              <span className="block">{readingLine(doc)}</span>
              <ProgressBar done={doc.pages_done} total={doc.page_count} label="Pages read" />
            </span>
          ) : (
            <span className={`mt-1 block ${doc.status === "failed" ? "text-doubt" : "text-slate"}`}>
              {doc.status === "failed"
                ? doc.error
                : `${count(doc.page_count, "page")}, ${count(doc.question_count, "question")}`}
            </span>
          )}
        </span>
      </Link>

      {confirming ? (
        <div className="px-5 pt-2 pb-4">
          <p className="text-[15px]">Delete this document and its answers?</p>
          <div className="mt-2 flex gap-2">
            <Button look="danger" onClick={onDelete}>
              Delete
            </Button>
            <Button look="quiet" onClick={() => setConfirming(false)} autoFocus>
              Keep
            </Button>
          </div>
        </div>
      ) : (
        <div className="px-3 pt-1 pb-3">
          <Button
            look="quiet"
            className="text-[15px]"
            aria-label={`Delete ${doc.filename}`}
            onClick={() => setConfirming(true)}
          >
            <Glyph name="trash" />
            Delete
          </Button>
        </div>
      )}
    </li>
  );
}
