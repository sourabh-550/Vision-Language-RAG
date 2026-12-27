import { Button } from "./Button";

/** Shown instead of the data when the backend on this computer does not answer. */
export function ServerDown({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="max-w-md">
      <p className="heading text-xl">DocLens can't reach its server.</p>
      <p className="mt-3 text-graphite">
        In the project folder, start it with:{" "}
        <span className="font-semibold break-words text-ink">
          uvicorn backend.app.main:app --port 8000
        </span>
      </p>
      <Button className="mt-5" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}
