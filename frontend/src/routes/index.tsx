import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import type { DocumentMeta, IndexingStatus } from "@/lib/api";
import { SEED_MESSAGES, trackIndexing, uploadDocument } from "@/lib/api";
import { ProcessingScreen } from "@/components/doclens/ProcessingScreen";
import { UploadScreen } from "@/components/doclens/UploadScreen";
import { Workspace } from "@/components/doclens/Workspace";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "DocLens — Ask your PDF, see the page it came from" },
      {
        name: "description",
        content:
          "DocLens is a vision-language document assistant: ask questions about a PDF in plain English and get answers traced back to the exact source page.",
      },
      { property: "og:title", content: "DocLens — Verifiable answers from your documents" },
      {
        property: "og:description",
        content:
          "Upload a PDF, ask questions, and check every answer against the highlighted page it was drawn from.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: DocLens,
});

type Phase = "upload" | "processing" | "ready";

function DocLens() {
  const [phase, setPhase] = useState<Phase>("upload");
  const [doc, setDoc] = useState<DocumentMeta | null>(null);
  const [status, setStatus] = useState<IndexingStatus | null>(null);

  const handleUpload = async (file?: File) => {
    const uploaded = await uploadDocument(file);
    setDoc(uploaded);
    setStatus({
      stage: "reading",
      label: "Reading document structure",
      progress: 0,
      pagesIndexed: 0,
      pageCount: uploaded.pageCount,
    });
    setPhase("processing");
    await trackIndexing(uploaded.pageCount, setStatus);
    setPhase("ready");
  };

  if (phase === "upload" || !doc) return <UploadScreen onUpload={handleUpload} />;

  if (phase === "processing" && status) return <ProcessingScreen doc={doc} status={status} />;

  return (
    <Workspace
      doc={doc}
      initialMessages={SEED_MESSAGES}
      onReset={() => {
        setDoc(null);
        setStatus(null);
        setPhase("upload");
      }}
    />
  );
}
