import { useQuery } from "@tanstack/react-query";
import { Link, createFileRoute } from "@tanstack/react-router";
import { useState } from "react";

import { IndexingGrid } from "@/components/IndexingGrid";
import { PageViewer } from "@/components/PageViewer";
import { QuestionColumn } from "@/components/QuestionColumn";
import { ServerDown } from "@/components/ServerDown";
import { ThumbnailStrip } from "@/components/ThumbnailStrip";
import { TopBar } from "@/components/TopBar";
import { ViewTabs } from "@/components/ViewTabs";
import type { View } from "@/components/ViewTabs";
import { ApiError } from "@/lib/api";
import { documentQuery, questionsQuery } from "@/lib/queries";

export const Route = createFileRoute("/d/$docId")({
  // The page being looked at is part of the address (?page=3), so it survives a reload.
  validateSearch: (search: Record<string, unknown>): { page?: number } => {
    const page = Number(search["page"]);
    return Number.isInteger(page) && page > 0 ? { page } : {};
  },
  // The DocLens server runs on the user's computer, so only their browser can load from it.
  ssr: false,
  // Loaded here only for the page title; the screen itself handles "not there" and errors.
  loader: ({ context, params }) =>
    context.queryClient.ensureQueryData(documentQuery(params.docId)).catch(() => null),
  head: ({ loaderData }) => ({
    meta: [
      { title: loaderData ? `${loaderData.filename} - DocLens` : "DocLens" },
      { name: "description", content: "Questions, answers and the pages that prove them." },
      { name: "robots", content: "noindex" },
    ],
  }),
  component: Workspace,
});

/** Screen 2: questions on the left, the page in the middle, all pages on the right. */
function Workspace() {
  const { docId } = Route.useParams();
  const search = Route.useSearch();
  const navigate = Route.useNavigate();

  const document = useQuery(documentQuery(docId));
  const doc = document.data;
  const questions = useQuery({ ...questionsQuery(docId), enabled: doc?.status === "ready" });

  // The answer whose citations are marked on the page: the one last clicked.
  const [pickedId, setPickedId] = useState<string | null>(null);
  const [sweepKey, setSweepKey] = useState(0);
  const [view, setView] = useState<View>("answers");

  if (!doc || doc.status !== "ready") {
    const unreachable = document.error instanceof ApiError && document.error.unreachable;
    const problem = doc?.error ?? document.error?.message;
    return (
      <div className="flex h-dvh flex-col overflow-hidden">
        <TopBar doc={doc} />
        {doc?.status === "indexing" ? (
          <IndexingGrid doc={doc} />
        ) : (
          <main className="flex-1 bg-desk px-5 py-10">
            {unreachable && <ServerDown onRetry={() => void document.refetch()} />}
            {!unreachable && problem && (
              <div role="alert" className="max-w-md">
                <p className="text-doubt">{problem}</p>
                <Link
                  to="/"
                  className="mt-4 inline-block rounded-control underline underline-offset-4"
                >
                  Add the PDF again
                </Link>
              </div>
            )}
            {document.isPending && <p className="text-graphite">Opening the document</p>}
          </main>
        )}
      </div>
    );
  }

  const list = questions.data ?? [];
  // Until an answer is clicked, the newest one that cites a page is the selected one.
  const selected =
    list.find((question) => question.id === pickedId) ??
    [...list].reverse().find((question) => question.result?.citations.length);
  const citations = selected?.result?.citations ?? [];
  const page = Math.min(search.page ?? citations[0]?.page ?? 1, doc.page_count);

  const showPage = (next: number) =>
    void navigate({ to: ".", search: { page: next }, replace: true });

  function openCitation(questionId: string, citedPage: number) {
    setPickedId(questionId);
    setSweepKey((key) => key + 1); // replays the marker stroke
    setView("page");
    showPage(citedPage);
  }

  /** A new question lets go of the old citation, so its own page opens when the answer arrives. */
  function followNewest() {
    setPickedId(null);
    void navigate({ to: ".", search: {}, replace: true });
  }

  return (
    <div className="flex h-dvh flex-col overflow-hidden">
      <TopBar doc={doc} />
      <ViewTabs view={view} onChange={setView} />
      <main className="flex min-h-0 flex-1">
        <div
          className={`${view === "answers" ? "flex" : "hidden"} min-w-0 flex-1 border-rule lg:flex lg:w-[440px] lg:flex-none lg:border-r`}
        >
          <QuestionColumn
            doc={doc}
            questions={list}
            loadError={questions.error?.message ?? null}
            selectedId={selected?.id}
            onOpenCitation={openCitation}
            onAsked={followNewest}
          />
        </div>
        <div
          className={`${view === "page" ? "flex" : "hidden"} min-w-0 flex-1 flex-col lg:flex lg:flex-row`}
        >
          <PageViewer
            docId={docId}
            page={page}
            pageCount={doc.page_count}
            boxes={citations.filter((c) => c.page === page).flatMap((c) => c.boxes)}
            sweepKey={`${selected?.id} ${page} ${sweepKey}`}
            onPage={showPage}
          />
          <ThumbnailStrip
            docId={docId}
            pageCount={doc.page_count}
            current={page}
            cited={citations.map((c) => c.page)}
            onPage={showPage}
          />
        </div>
      </main>
    </div>
  );
}
