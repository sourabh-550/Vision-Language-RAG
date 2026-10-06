import type { DocumentMeta, IndexingStatus } from "@/lib/api";
import { cn } from "@/lib/utils";
import { PageRender } from "./PageRender";
import { Mark } from "./UploadScreen";

const STAGES: Array<{ key: IndexingStatus["stage"]; label: string }> = [
  { key: "reading", label: "Reading document structure" },
  { key: "rendering", label: "Rendering page images" },
  { key: "embedding", label: "Building visual + text embeddings" },
];

export function ProcessingScreen({
  doc,
  status,
}: {
  doc: DocumentMeta;
  status: IndexingStatus;
}) {
  const stageIndex = STAGES.findIndex((s) => s.key === status.stage);

  return (
    <div className="mx-auto flex min-h-screen w-full max-w-2xl flex-col justify-center px-6 py-16">
      <div className="mb-8 flex items-center gap-2.5">
        <Mark />
        <span className="text-[15px] font-semibold tracking-tight">DocLens</span>
      </div>

      <h1 className="text-2xl font-semibold tracking-tight">Indexing your document</h1>
      <p className="mt-2 text-[15px] text-muted-foreground">
        <span className="font-medium text-foreground">{doc.filename}</span> · {doc.pageCount} pages
        · {doc.sizeLabel}
      </p>

      <div className="mt-8">
        <div className="flex items-baseline justify-between">
          <span className="text-[13px] font-medium">{status.label}</span>
          <span className="tabular-nums text-[13px] text-muted-foreground">
            {status.progress}%
          </span>
        </div>
        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-muted">
          <div
            className="h-full rounded-full bg-primary transition-[width] duration-200 ease-out"
            style={{ width: `${status.progress}%` }}
          />
        </div>
      </div>

      <ol className="mt-6 space-y-2.5">
        {STAGES.map((stage, i) => {
          const done = status.stage === "done" || i < stageIndex;
          const active = i === stageIndex && status.stage !== "done";
          return (
            <li key={stage.key} className="flex items-center gap-2.5 text-[13px]">
              <span
                className={cn(
                  "flex h-4 w-4 shrink-0 items-center justify-center rounded-full border",
                  done && "border-primary bg-primary text-primary-foreground",
                  active && "border-primary text-primary",
                  !done && !active && "border-border-strong text-transparent",
                )}
              >
                {done ? (
                  <svg width="9" height="9" viewBox="0 0 12 12" fill="none" aria-hidden="true">
                    <path
                      d="M2.5 6.3l2.4 2.4L9.5 4"
                      stroke="currentColor"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                ) : active ? (
                  <span className="h-1.5 w-1.5 rounded-full bg-primary" />
                ) : null}
              </span>
              <span className={cn(done || active ? "text-foreground" : "text-muted-foreground")}>
                {stage.label}
              </span>
            </li>
          );
        })}
      </ol>

      <div className="mt-10">
        <p className="mb-3 text-[11px] font-semibold tracking-tight text-muted-foreground">
          Pages indexed · {status.pagesIndexed} of {status.pageCount}
        </p>
        <div className="flex gap-2.5">
          {doc.pages.map((page, i) => {
            const ready = status.stage === "done" || i < status.pagesIndexed;
            return (
              <div
                key={page.number}
                className={cn(
                  "relative aspect-[3/4] w-[62px] overflow-hidden rounded-[3px] border transition-all duration-300",
                  ready
                    ? "border-border opacity-100 shadow-page"
                    : "border-dashed border-border-strong opacity-35",
                )}
              >
                <PageRender page={page} scale="thumb" />
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
