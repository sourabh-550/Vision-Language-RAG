import { Link } from "@tanstack/react-router";

/** The name of the app. It always leads back to the library. */
export function WordMark() {
  return (
    <Link to="/" className="heading shrink-0 rounded-control text-lg tracking-tight text-ink">
      DocLens
    </Link>
  );
}
