import { useMemo, useState } from "react";
import type { ChatMessage, Citation, DocumentMeta } from "@/lib/api";
import { askQuestion } from "@/lib/api";
import { ChatPane } from "./ChatPane";
import { PageRail } from "./PageRail";
import { ProofPanel } from "./ProofPanel";
import { Mark } from "./UploadScreen";

export function Workspace({
  doc,
  initialMessages,
  onReset,
}: {
  doc: DocumentMeta;
  initialMessages: ChatMessage[];
  onReset: () => void;
}) {
  const [messages, setMessages] = useState<ChatMessage[]>(initialMessages);
  const [pending, setPending] = useState(false);
  const lastSeed = initialMessages.at(-1)?.citations?.[0] ?? null;
  const [citation, setCitation] = useState<Citation | null>(lastSeed);
  const [page, setPage] = useState(lastSeed?.page ?? 1);
  const [proofOpen, setProofOpen] = useState(true);

  const citedPages = useMemo(
    () => [...new Set(messages.flatMap((m) => m.citations?.map((c) => c.page) ?? []))],
    [messages],
  );

  const openCitation = (c: Citation) => {
    setCitation(c);
    setPage(c.page);
    setProofOpen(true);
  };

  const ask = async (question: string) => {
    setMessages((prev) => [
      ...prev,
      {
        id: `u_${Date.now()}`,
        role: "user",
        content: question,
        createdAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      },
    ]);
    setPending(true);
    const answer = await askQuestion(question);
    setPending(false);
    setMessages((prev) => [...prev, answer]);
    if (answer.citations?.[0]) openCitation(answer.citations[0]);
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-background">
      <header className="flex h-13 shrink-0 items-center gap-4 border-b border-border bg-surface px-4 py-2.5">
        <div className="flex min-w-0 flex-1 items-center gap-3">
          <Mark />
          <div className="min-w-0">
            <p className="truncate text-[13px] font-semibold tracking-tight">{doc.filename}</p>
            <p className="truncate text-[11px] text-muted-foreground">
              {doc.pageCount} pages · indexed {doc.indexedAt}
            </p>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <button
            onClick={() => setProofOpen((v) => !v)}
            className="rounded-md border border-border px-2.5 py-1.5 text-[12px] font-medium text-muted-foreground transition-colors hover:border-border-strong hover:text-foreground"
          >
            {proofOpen ? "Hide source" : "Show source"}
          </button>
          <button
            onClick={onReset}
            className="rounded-md bg-primary px-2.5 py-1.5 text-[12px] font-medium text-primary-foreground"
          >
            New document
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <div className="hidden sm:flex">
          <PageRail
            doc={doc}
            activePage={page}
            citedPages={citedPages}
            onSelect={(p) => {
              setPage(p);
              setProofOpen(true);
            }}
          />
        </div>

        <ChatPane
          doc={doc}
          messages={messages}
          pending={pending}
          activeCitation={citation}
          onAsk={ask}
          onOpenCitation={openCitation}
        />

        {proofOpen ? (
          <div className="hidden md:flex">
            <ProofPanel
              doc={doc}
              page={page}
              citation={citation}
              onClose={() => setProofOpen(false)}
            />
          </div>
        ) : null}
      </div>
    </div>
  );
}
