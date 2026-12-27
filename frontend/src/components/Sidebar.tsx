import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate } from "@tanstack/react-router";

import type { Doc } from "@/lib/api";
import { count, readingLine } from "@/lib/format";
import { useLibrary } from "@/lib/library";
import { documentsQuery } from "@/lib/queries";

import { ChoosePdf } from "./ChoosePdf";
import { PageImage } from "./PageImage";
import { WordMark } from "./WordMark";

/** All documents, so another one is a click away. Wide screens only; elsewhere the library does this. */
export function Sidebar({ currentId }: { currentId: string }) {
  const navigate = useNavigate();
  const documents = useQuery(documentsQuery);
  const { upload } = useLibrary(
    (doc) => void navigate({ to: "/d/$docId", params: { docId: doc.doc_id } }),
  );

  return (
    <aside className="hidden w-64 shrink-0 flex-col gap-4 overflow-y-auto py-4 pl-4 xl:flex">
      <WordMark />
      <ChoosePdf look="outline" onFile={upload.mutate} busy={upload.isPending} />
      {upload.error && (
        <p role="alert" className="text-[15px] font-medium text-doubt">
          {upload.error.message}
        </p>
      )}
      <nav aria-label="Your documents">
        <ul className="space-y-1">
          {documents.data?.map((doc) => (
            <li key={doc.doc_id}>
              <Link
                to="/d/$docId"
                params={{ docId: doc.doc_id }}
                aria-current={doc.doc_id === currentId ? "page" : undefined}
                className={`flex items-center gap-3 rounded-control p-2 transition-colors duration-150 ${
                  doc.doc_id === currentId ? "bg-paper shadow-panel" : "hover:bg-pen-tint"
                }`}
              >
                <PageImage
                  docId={doc.doc_id}
                  page={1}
                  alt=""
                  className="w-8 shrink-0 shadow-page"
                />
                <span className="min-w-0">
                  <span className="block truncate font-semibold">{doc.filename}</span>
                  <span className="block truncate text-sm text-slate">{stateLine(doc)}</span>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      </nav>
    </aside>
  );
}

function stateLine(doc: Doc): string {
  if (doc.status === "indexing") return readingLine(doc);
  if (doc.status === "failed") return "Could not be read";
  return `${count(doc.page_count, "page")}, ${count(doc.question_count, "question")}`;
}
