import { useEffect, useRef, useState } from "react";
import type { ChatMessage, Citation, DocumentMeta } from "@/lib/api";
import { SUGGESTED_QUESTIONS } from "@/lib/api";
import { cn } from "@/lib/utils";
import { PageRender } from "./PageRender";

function CitationChip({
  citation,
  doc,
  active,
  onOpen,
}: {
  citation: Citation;
  doc: DocumentMeta;
  active: boolean;
  onOpen: () => void;
}) {
  const page = doc.pages.find((p) => p.number === citation.page);
  if (!page) return null;

  return (
    <button
      onClick={onOpen}
      className={cn(
        "flex animate-cite-reveal items-center gap-2.5 rounded-md border bg-cite-soft px-2 py-1.5 text-left transition-colors",
        active ? "border-cite" : "border-cite-border/70 hover:border-cite",
      )}
    >
      <span className="h-9 w-[27px] shrink-0 overflow-hidden rounded-[2px] border border-cite-border/80 bg-paper">
        <PageRender page={page} scale="chip" />
      </span>
      <span className="min-w-0">
        <span className="block text-[11px] font-semibold tracking-tight text-cite-foreground">
          Page {citation.page} · {page.title}
        </span>
        <span className="block max-w-[26rem] truncate font-serif text-[12px] text-foreground/70">
          “{citation.quote}”
        </span>
      </span>
    </button>
  );
}

function Thinking() {
  return (
    <div className="flex items-center gap-2 py-1">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="h-1.5 w-1.5 rounded-full bg-primary"
          style={{ animation: `think-pulse 1.1s ${i * 0.16}s infinite ease-in-out` }}
        />
      ))}
      <span className="ml-1 text-[13px] text-muted-foreground">Searching pages…</span>
    </div>
  );
}

export function ChatPane({
  doc,
  messages,
  pending,
  activeCitation,
  onAsk,
  onOpenCitation,
}: {
  doc: DocumentMeta;
  messages: ChatMessage[];
  pending: boolean;
  activeCitation: Citation | null;
  onAsk: (q: string) => void;
  onOpenCitation: (c: Citation) => void;
}) {
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, pending]);

  const submit = (value: string) => {
    const q = value.trim();
    if (!q || pending) return;
    setDraft("");
    onAsk(q);
  };

  return (
    <section className="flex min-w-0 flex-1 flex-col bg-background">
      <div className="rail-scroll flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-[46rem] px-5 py-7 sm:px-8">
          {messages.length === 0 && !pending ? (
            <div className="pt-6">
              <h2 className="text-xl font-semibold tracking-tight">
                Ask anything about this document
              </h2>
              <p className="mt-2 max-w-md text-[14px] leading-6 text-muted-foreground">
                All {doc.pageCount} pages are indexed. Answers will cite the page they came from —
                open the citation to see the passage highlighted.
              </p>
              <div className="mt-6 space-y-2">
                {SUGGESTED_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    onClick={() => submit(q)}
                    className="flex w-full items-center justify-between gap-4 rounded-md border border-border bg-surface px-3.5 py-2.5 text-left text-[14px] transition-colors hover:border-primary/60 hover:bg-primary-soft/50"
                  >
                    <span>{q}</span>
                    <svg
                      width="14"
                      height="14"
                      viewBox="0 0 24 24"
                      fill="none"
                      className="shrink-0 text-muted-foreground"
                      aria-hidden="true"
                    >
                      <path
                        d="M5 12h13m0 0l-5-5m5 5l-5 5"
                        stroke="currentColor"
                        strokeWidth="1.7"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          <div className="space-y-7">
            {messages.map((m) =>
              m.role === "user" ? (
                <div key={m.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-md rounded-br-[3px] bg-primary px-3.5 py-2.5 text-[14px] leading-6 text-primary-foreground">
                    {m.content}
                  </div>
                </div>
              ) : (
                <div key={m.id} className="animate-answer-rise">
                  <div className="mb-2 flex items-center gap-2">
                    <span className="h-1.5 w-1.5 rounded-full bg-primary" />
                    <span className="text-[11px] font-semibold tracking-tight text-muted-foreground">
                      DocLens
                    </span>
                  </div>
                  <p className="max-w-[42rem] text-[15px] leading-7 text-foreground">{m.content}</p>

                  {m.citations?.length ? (
                    <div className="mt-3.5">
                      <p className="mb-1.5 text-[11px] font-semibold tracking-tight text-cite-foreground">
                        Source
                      </p>
                      <div className="flex flex-wrap gap-2">
                        {m.citations.map((c) => (
                          <CitationChip
                            key={`${m.id}-${c.page}`}
                            citation={c}
                            doc={doc}
                            active={activeCitation?.page === c.page}
                            onOpen={() => onOpenCitation(c)}
                          />
                        ))}
                      </div>
                    </div>
                  ) : null}
                </div>
              ),
            )}
            {pending ? <Thinking /> : null}
          </div>
          <div ref={endRef} className="h-2" />
        </div>
      </div>

      <div className="border-t border-border bg-surface/80 backdrop-blur">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit(draft);
          }}
          className="mx-auto w-full max-w-[46rem] px-5 py-4 sm:px-8"
        >
          <div className="flex items-end gap-2 rounded-lg border border-input bg-paper p-1.5 pl-3.5 transition-colors focus-within:border-primary focus-within:ring-4 focus-within:ring-primary-soft">
            <textarea
              rows={1}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit(draft);
                }
              }}
              placeholder="Ask about this document…"
              className="max-h-32 min-h-9 flex-1 resize-none bg-transparent py-2 text-[14px] leading-6 outline-none placeholder:text-muted-foreground/80"
            />
            <button
              type="submit"
              disabled={!draft.trim() || pending}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-primary text-primary-foreground transition-opacity disabled:opacity-35"
              aria-label="Send question"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M12 19V5m0 0l-6 6m6-6l6 6"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </button>
          </div>
          <p className="mt-2 text-[11px] text-muted-foreground">
            Answers are grounded in this document only. Every claim carries a page citation.
          </p>
        </form>
      </div>
    </section>
  );
}
