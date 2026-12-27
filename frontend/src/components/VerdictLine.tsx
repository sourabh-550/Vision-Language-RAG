import type { Verdict } from "@/lib/api";
import { verdictLook } from "@/lib/verdict";

import { Glyph } from "./Glyph";

/** How far the answer could be trusted: always a symbol AND words, never colour alone. */
export function VerdictLine({ verdict, sentence }: { verdict: Verdict; sentence: string }) {
  const look = verdictLook[verdict];
  return (
    <p
      className={`flex gap-2.5 rounded-control px-3 py-2 text-[15px] leading-snug font-semibold ${look.tint} ${look.text}`}
    >
      <Glyph name={look.glyph} className="mt-0.5" />
      <span>{sentence}</span>
    </p>
  );
}
