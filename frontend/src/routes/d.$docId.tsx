import { useQuery } from "@tanstack/react-query";
import { Link, createFileRoute } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";

import { Button } from "@/components/Button";
import { Glyph } from "@/components/Glyph";
import { IndexingGrid } from "@/components/IndexingGrid";
import { PageStage } from "@/components/PageStage";
import type { ViewMode } from "@/components/PageStage";
import { QuestionPanel } from "@/components/QuestionPanel";
import { ServerDown } from "@/components/ServerDown";
import { Shortcuts } from "@/components/Shortcuts";
import { Sidebar } from "@/components/Sidebar";
import { ThumbnailStrip } from "@/components/ThumbnailStrip";
import { TopBar } from "@/components/TopBar";
import { ViewTabs } from "@/components/ViewTabs";
import type { View } from "@/components/ViewTabs";
import { ApiError, getQuestion } from "@/lib/api";
import type { Doc, Question } from "@/lib/api";
import { documentQuery, isRunning, questionsQuery } from "@/lib/queries";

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
  component: DocumentScreen,
});

/** Remembers whether the sidebar is open, so it stays as it was left. */
function useSidebar() {
  const [open, setOpen] = useState(() => localStorage.getItem("doclens-sidebar") !== "closed");
  useEffect(() => localStorage.setItem("doclens-sidebar", open ? "open" : "closed"), [open]);
  return [open, () => setOpen((value) => !value)] as const;
}

/** The frame around every state of a document: sidebar, bar, and what is happening to it. */
function DocumentScreen() {
  const { docId } = Route.useParams();
  const document = useQuery(documentQuery(docId));
  const doc = document.data;
  const [sidebar, toggleSidebar] = useSidebar();
  const [help, setHelp] = useState(false);

  let content: ReactNode;
  if (doc?.status === "ready") {
    // The key starts a fresh workspace for each document: no old selection, no old zoom.
    content = <Workspace key={docId} doc={doc} onHelp={() => setHelp(true)} />;
  } else if (doc?.status === "indexing") {
    content = <IndexingGrid doc={doc} />;
  } else {
    const unreachable = document.error instanceof ApiError && document.error.unreachable;
    const problem = doc?.error ?? document.error?.message;
    content = (
      <main className="flex-1 rounded-panel bg-tint p-6">
        {unreachable && <ServerDown onRetry={() => void document.refetch()} />}
        {!unreachable && problem && (
          <div role="alert" className="max-w-xl rounded-panel bg-paper p-6 shadow-panel">
            <p className="text-[17px] font-semibold text-doubt">{problem}</p>
            <Link
              to="/"
              className="mt-4 inline-block rounded-control font-semibold text-pen underline underline-offset-4"
            >
              Add the PDF again
            </Link>
          </div>
        )}
        {document.isPending && <p className="text-slate">Opening the document</p>}
      </main>
    );
  }

  return (
    <div className="flex h-dvh overflow-hidden">
      {sidebar && <Sidebar currentId={docId} />}
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar doc={doc}>
          <Button
            look="quiet"
            className="max-xl:hidden"
            aria-pressed={sidebar}
            onClick={toggleSidebar}
          >
            <Glyph name="sidebar" />
            {sidebar ? "Hide documents" : "Show documents"}
          </Button>
          <Button look="quiet" onClick={() => setHelp(true)}>
            <Glyph name="keyboard" />
            Shortcuts
          </Button>
        </TopBar>
        <div className="flex min-h-0 flex-1 flex-col px-3 pb-3">{content}</div>
      </div>
      <Shortcuts open={help} onClose={() => setHelp(false)} />
    </div>
  );
}

/** Pages are being looked at right now (not merely waiting for the free plan's limit). */
function useIsLooking(questions: Question[]): boolean {
  const running = questions.find(isRunning);
  // Reads what the question's own card keeps fetching; it does not fetch anything itself.
  const { data } = useQuery({
    queryKey: ["question", running?.id ?? ""],
    queryFn: () => getQuestion(running?.id ?? ""),
    enabled: false,
  });
  const status = running && (data?.status ?? running.status);
  return status === "searching" || status === "reading";
}

/** Questions on the left, the page in the middle, all pages on the right. */
function Workspace({ doc, onHelp }: { doc: Doc; onHelp: () => void }) {
  const docId = doc.doc_id;
  const search = Route.useSearch();
  const navigate = Route.useNavigate();
  const questions = useQuery(questionsQuery(docId));

  // The open answer, whose evidence is marked on the page: the one last clicked.
  const [pickedId, setPickedId] = useState<string | null>(null);
  const [sweepKey, setSweepKey] = useState(0);
  const [view, setView] = useState<View>("answers");
  const [mode, setMode] = useState<ViewMode>("page");

  const list = questions.data ?? [];
  // Until an answer is clicked, the newest finished one is open.
  const selected =
    list.find((question) => question.id === pickedId) ??
    [...list].reverse().find((question) => question.result);
  const citations = selected?.result?.citations ?? [];
  const page = Math.min(search.page ?? citations[0]?.page ?? 1, doc.page_count);
  const here = citations.filter((citation) => citation.page === page);
  const looking = useIsLooking(list);

  function showPage(next: number) {
    setMode((old) => (old === "width" ? old : "page"));
    void navigate({ to: ".", search: { page: next }, replace: true });
  }

  /** Opens an answer from the history and shows its page. */
  function select(question: Question) {
    setPickedId(question.id);
    setSweepKey((key) => key + 1); // replays the marker stroke
    showPage(question.result?.citations[0]?.page ?? page);
  }

  /** Goes from a clipping to its place on the page, close up. */
  function openCitation(questionId: string, citedPage: number) {
    setPickedId(questionId);
    setSweepKey((key) => key + 1);
    setView("page");
    showPage(citedPage);
    setMode("answer");
  }

  /** A new question lets go of the old evidence, so its own page opens when the answer arrives. */
  function followNewest() {
    setPickedId(null);
    setMode("page");
    void navigate({ to: ".", search: {}, replace: true });
  }

  // The listener is added once; it always runs the newest version of this function.
  const onKey = useRef<(event: KeyboardEvent) => void>(() => {});
  onKey.current = (event) => {
    const target = event.target as HTMLElement;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (target.closest("textarea, input, dialog")) return;

    if (event.key === "/") window.document.getElementById("question")?.focus();
    else if (event.key === "ArrowLeft" && page > 1) showPage(page - 1);
    else if (event.key === "ArrowRight" && page < doc.page_count) showPage(page + 1);
    else if (event.key === "e" && here.some(({ boxes }) => boxes.length)) setMode("answer");
    else if (event.key === "f") setMode("page");
    else if (event.key === "?") onHelp();
    else return;
    event.preventDefault();
  };
  useEffect(() => {
    const listen = (event: KeyboardEvent) => onKey.current(event);
    window.addEventListener("keydown", listen);
    return () => window.removeEventListener("keydown", listen);
  }, []);

  return (
    <>
      <ViewTabs view={view} onChange={setView} />
      <main className="flex min-h-0 flex-1 gap-3">
        <div
          className={`${view === "answers" ? "flex" : "hidden"} min-w-0 flex-1 lg:flex lg:w-[360px] lg:flex-none xl:w-[400px]`}
        >
          <QuestionPanel
            doc={doc}
            questions={list}
            loading={questions.isPending}
            loadError={questions.error?.message ?? null}
            selectedId={selected?.id}
            onSelect={select}
            onOpenCitation={openCitation}
            onAsked={followNewest}
          />
        </div>
        <div
          className={`${view === "page" ? "flex" : "hidden"} min-w-0 flex-1 flex-col lg:flex lg:flex-row`}
        >
          <PageStage
            docId={docId}
            page={page}
            pageCount={doc.page_count}
            boxes={here.flatMap((citation) => citation.boxes)}
            warning={here.find((citation) => citation.status === "not_on_page")?.reason ?? null}
            busy={looking}
            sweepKey={`${selected?.id} ${page} ${sweepKey}`}
            mode={mode}
            onMode={setMode}
            onPage={showPage}
          />
          <ThumbnailStrip
            docId={docId}
            pageCount={doc.page_count}
            current={page}
            cited={citations.filter((c) => c.status !== "not_on_page").map((c) => c.page)}
            onPage={showPage}
          />
        </div>
      </main>
    </>
  );
}
