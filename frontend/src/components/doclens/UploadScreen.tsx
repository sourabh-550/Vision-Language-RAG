import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";
import { checkHealth } from "@/lib/backend";

export function UploadScreen({ onUpload }: { onUpload: (file?: File) => void }) {
  const [dragging, setDragging] = useState(false);
  const [backendStatus, setBackendStatus] = useState<"checking" | "connected" | "offline">(
    "checking",
  );

  useEffect(() => {
    checkHealth().then((res) => setBackendStatus(res ? "connected" : "offline"));
  }, []);

  return (
    <div className="mx-auto flex min-h-screen w-full max-w-3xl flex-col justify-center px-6 py-16">
      <div className="mb-10">
        <div className="mb-5 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <Mark />
            <span className="text-[15px] font-semibold tracking-tight">DocLens</span>
          </div>
          <div className="flex items-center gap-1.5 text-[12px]">
            <span
              className={cn(
                "inline-block h-2 w-2 rounded-full",
                backendStatus === "connected" && "bg-emerald-500",
                backendStatus === "offline" && "bg-red-500",
                backendStatus === "checking" && "bg-yellow-500 animate-pulse",
              )}
            />
            <span className="text-muted-foreground">
              {backendStatus === "connected" && "Backend Connected"}
              {backendStatus === "offline" && "Backend Offline"}
              {backendStatus === "checking" && "Checking…"}
            </span>
          </div>
        </div>
        <h1 className="max-w-xl text-3xl font-semibold leading-[1.15] tracking-tight sm:text-4xl">
          Ask a question about your PDF and see the page the answer came from.
        </h1>
        <p className="mt-4 max-w-xl text-[15px] leading-7 text-muted-foreground">
          Upload a document. DocLens reads every page — text and layout — then answers your
          questions in plain English. Every answer links back to the page it was taken from, with
          the relevant part boxed, so you can check it yourself instead of taking its word for it.
        </p>
      </div>

      <label
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          onUpload(e.dataTransfer.files?.[0]);
        }}
        className={cn(
          "group flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed bg-surface px-6 py-14 text-center transition-colors duration-200",
          dragging
            ? "border-primary bg-primary-soft"
            : "border-border-strong hover:border-primary/60 hover:bg-primary-soft/40",
        )}
      >
        <input
          type="file"
          accept="application/pdf"
          className="sr-only"
          onChange={(e) => onUpload(e.target.files?.[0] ?? undefined)}
        />
        <div
          className={cn(
            "mb-4 flex h-11 w-11 items-center justify-center rounded-md border transition-colors",
            dragging
              ? "border-primary bg-paper text-primary"
              : "border-border bg-paper text-primary",
          )}
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path
              d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>
        <p className="text-[15px] font-medium">Drop a PDF here, or click to choose a file</p>
        <p className="mt-1.5 text-[13px] text-muted-foreground">
          Up to 50 pages · Nothing is stored after your session ends
        </p>
      </label>

      <div className="mt-8 grid gap-x-8 gap-y-4 border-t border-border pt-6 sm:grid-cols-3">
        {[
          ["Reads the page, not just the text", "Tables, figures and layout are indexed visually."],
          ["Answers cite their source", "Each answer carries the page it came from."],
          ["Check it yourself", "Open the cited page with the passage boxed."],
        ].map(([title, body]) => (
          <div key={title}>
            <p className="text-[13px] font-semibold tracking-tight">{title}</p>
            <p className="mt-1 text-[13px] leading-6 text-muted-foreground">{body}</p>
          </div>
        ))}
      </div>

      <p className="mt-8 text-[13px] text-muted-foreground">
        No file handy?{" "}
        <button
          onClick={() => onUpload()}
          className="font-medium text-primary underline-offset-4 hover:underline"
        >
          Use the sample annual report
        </button>
      </p>
    </div>
  );
}

export function Mark() {
  return (
    <span className="flex h-7 w-7 items-center justify-center rounded-[6px] bg-primary text-primary-foreground">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <rect x="4" y="3" width="12" height="16" rx="1.5" stroke="currentColor" strokeWidth="1.7" />
        <circle cx="15.5" cy="14.5" r="4.5" stroke="currentColor" strokeWidth="1.7" />
        <path d="M19 18l2.5 2.5" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
      </svg>
    </span>
  );
}
