import { useEffect, useRef } from "react";

import { Glyph } from "./Glyph";

const keys: [string, string][] = [
  ["/", "Write a question"],
  ["Enter", "Ask it"],
  ["Left, Right", "Previous or next page"],
  ["E", "Zoom to the answer on the page"],
  ["F", "Fit the whole page"],
  ["?", "Show this list"],
];

/** The list of keyboard shortcuts, in the browser's own dialog (Escape closes it). */
export function Shortcuts({ open, onClose }: { open: boolean; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    if (open) dialog.current?.showModal();
    else dialog.current?.close();
  }, [open]);

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose(); // a click outside the sheet
      }}
      aria-labelledby="shortcuts-title"
      className="m-auto w-[min(92vw,420px)] rounded-panel bg-paper text-ink shadow-float backdrop:bg-ink/40 open:arrive"
    >
      <div className="p-6">
        <div className="flex items-center justify-between">
          <h2 id="shortcuts-title" className="heading text-2xl">
            Keyboard shortcuts
          </h2>
          <button
            type="button"
            aria-label="Close"
            onClick={onClose}
            className="flex size-9 items-center justify-center rounded-control hover:bg-canvas"
          >
            <Glyph name="close" />
          </button>
        </div>
        <dl className="mt-4 divide-y divide-rule">
          {keys.map(([key, meaning]) => (
            <div key={key} className="flex items-center justify-between py-2.5">
              <dt>{meaning}</dt>
              <dd className="rounded-control border border-rule bg-canvas px-2.5 py-0.5 text-[15px] font-semibold">
                {key}
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </dialog>
  );
}
