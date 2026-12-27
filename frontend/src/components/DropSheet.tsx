import { useRef, useState } from "react";

import { Button } from "./Button";

/** The drop area, drawn like an empty sheet of A4 with a folded corner (shorter on phones). */
export function DropSheet({ onFile, busy }: { onFile: (file: File) => void; busy: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault(); // without this the browser opens the file instead
        setOver(true);
      }}
      onDragLeave={(event) => {
        // Moving onto the text inside the sheet also fires "leave"; ignore that.
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false);
      }}
      onDrop={(event) => {
        event.preventDefault();
        setOver(false);
        const file = event.dataTransfer.files[0];
        if (file) onFile(file);
      }}
      className={`relative flex w-full max-w-[280px] py-10 lg:aspect-[210/297] lg:py-0 flex-col items-center justify-center gap-4 rounded-page border px-6 text-center ${
        over ? "border-ink bg-marker" : "border-rule bg-paper"
      }`}
    >
      {/* The fold: one triangle hides the sheet's corner, the other is the turned-over paper.
          The first reaches 1px past the edge, or the border shows through on scaled screens. */}
      <svg
        viewBox="0 0 28 28"
        aria-hidden="true"
        className="absolute -top-px -right-px size-7 overflow-visible"
      >
        <path d="M0 0V-1H29V28H28Z" className="fill-panel" />
        <path d="M0 0V28H28Z" strokeLinejoin="round" className="fill-desk stroke-rule" />
      </svg>

      <p className="heading text-lg">{busy ? "Adding the PDF" : "Drop a PDF here"}</p>
      <Button onClick={() => input.current?.click()} disabled={busy}>
        Choose a file
      </Button>
      <input
        ref={input}
        type="file"
        accept="application/pdf,.pdf"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) onFile(file);
          event.target.value = ""; // so the same file can be chosen again
        }}
      />
    </div>
  );
}
