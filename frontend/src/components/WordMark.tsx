import { Link } from "@tanstack/react-router";

/** A line of text runs through a lens; inside the lens it is larger and highlighted. */
export function Mark({ className = "size-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={className} fill="none">
      <path d="M1.5 16h4M26.5 16h4" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
      <circle cx="16" cy="16" r="10.5" className="fill-paper stroke-pen" strokeWidth="3" />
      <path d="M10 13h12v6H10z" className="fill-marker" />
    </svg>
  );
}

/** The name of the app. It always leads back to the library. */
export function WordMark() {
  return (
    <Link
      to="/"
      className="heading flex shrink-0 items-center gap-2 rounded-control text-xl text-ink"
    >
      <Mark />
      DocLens
    </Link>
  );
}
