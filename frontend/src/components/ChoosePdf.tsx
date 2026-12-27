import { useRef } from "react";

import { Button } from "./Button";
import { Glyph } from "./Glyph";

interface Props {
  onFile: (file: File) => void;
  busy: boolean;
  className?: string;
  look?: "primary" | "outline";
}

/** The button that opens the computer's own file window. */
export function ChoosePdf({ onFile, busy, className = "", look = "primary" }: Props) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <Button
        look={look}
        className={className}
        disabled={busy}
        onClick={() => input.current?.click()}
      >
        <Glyph name="upload" />
        {busy ? "Adding the PDF" : "Choose a PDF"}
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
    </>
  );
}
