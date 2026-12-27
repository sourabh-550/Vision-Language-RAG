import type { ReactNode } from "react";

import type { VerdictGlyph } from "@/lib/verdict";

export type GlyphName =
  | VerdictGlyph
  | "previous"
  | "next"
  | "plus"
  | "minus"
  | "close"
  | "trash"
  | "copy"
  | "replay"
  | "sidebar"
  | "keyboard"
  | "target"
  | "down"
  | "up"
  | "upload"
  | "lock";

// Hand-drawn on a 16 by 16 grid, so the app needs no icon library.
const shapes: Record<GlyphName, ReactNode> = {
  check: <path d="M3 8.5l3.2 3.2L13 4.8" />,
  partly: (
    <>
      <circle cx="8" cy="8" r="6" />
      <path d="M8 2a6 6 0 0 0 0 12z" fill="currentColor" />
    </>
  ),
  eye: (
    <>
      <path d="M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8s-2.4 4.5-6.5 4.5S1.5 8 1.5 8z" />
      <circle cx="8" cy="8" r="2" />
    </>
  ),
  warning: (
    <>
      <path d="M8 2.2l6.5 11.3h-13z" />
      <path d="M8 6.5v3.2M8 11.6v.1" />
    </>
  ),
  none: (
    <>
      <circle cx="8" cy="8" r="6" />
      <path d="M5 8h6" />
    </>
  ),
  previous: <path d="M10 3L5 8l5 5" />,
  next: <path d="M6 3l5 5-5 5" />,
  down: <path d="M3 6l5 5 5-5" />,
  up: <path d="M8 13V3.5M3.8 7.5L8 3.2l4.2 4.3" />,
  plus: <path d="M8 3v10M3 8h10" />,
  minus: <path d="M3 8h10" />,
  close: <path d="M4 4l8 8M12 4l-8 8" />,
  trash: <path d="M2.8 4.300h10.400M6 4.300V2.500h4v1.800M4.2 4.300l.6 9.200h6.400l.6-9.2" />,
  copy: (
    <>
      <path d="M5.5 5.500h8v8h-8z" />
      <path d="M10.5 5.500v-3h-8v8h3" />
    </>
  ),
  replay: <path d="M3 8a5 5 0 1 0 1.7-3.700L3 5.800M3 2.500v3.300h3.3" />,
  sidebar: <path d="M2 3h12v10H2zM6 3v10" />,
  keyboard: (
    <path d="M1.5 4h13v8h-13zM4 6.700h.1M6.7 6.700h.1M9.3 6.700h.1M12 6.700h.1M5 9.500h6" />
  ),
  target: (
    <>
      <path d="M2 5V2h3M11 2h3v3M14 11v3h-3M5 14H2v-3" />
      <path d="M5 8h6" strokeWidth="3" />
    </>
  ),
  upload: <path d="M8 10.500V2.500M4.8 5.500L8 2.300l3.2 3.200M2.5 10v3.500h11V10" />,
  lock: <path d="M3.5 7h9v6.500h-9zM5.5 7V5a2.5 2.5 0 0 1 5 0v2" />,
};

/** A small line drawing. It is decoration: the text or label next to it says the same thing. */
export function Glyph({ name, className = "" }: { name: GlyphName; className?: string }) {
  return (
    <svg
      viewBox="0 0 16 16"
      width="16"
      height="16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={`shrink-0 ${className}`}
    >
      {shapes[name]}
    </svg>
  );
}
