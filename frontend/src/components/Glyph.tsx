import type { ReactNode } from "react";

export type GlyphName = "check" | "partly" | "eye" | "warning" | "none" | "previous" | "next";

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
};

/** A small line drawing. It is decoration: the text next to it always says the same thing. */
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
