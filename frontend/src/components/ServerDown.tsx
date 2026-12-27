import { Button } from "./Button";

/** Shown instead of the data when the backend on this computer does not answer. */
export function ServerDown({ onRetry }: { onRetry: () => void }) {
  return (
    <div role="alert" className="max-w-xl rounded-panel bg-paper p-6 shadow-panel">
      <p className="heading text-2xl">DocLens can't reach its server.</p>
      <p className="mt-2 text-[17px] text-slate">In the project folder, start it with:</p>
      <p className="mt-3 rounded-control bg-canvas px-4 py-3 font-semibold break-words select-all">
        uvicorn backend.app.main:app --port 8000
      </p>
      <Button className="mt-5" onClick={onRetry}>
        Try again
      </Button>
    </div>
  );
}
