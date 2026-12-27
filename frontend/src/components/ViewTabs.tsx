export type View = "answers" | "page";

const labels: Record<View, string> = { answers: "Answers", page: "Page" };

/** On small screens the questions and the page do not fit side by side, so they are tabs. */
export function ViewTabs({ view, onChange }: { view: View; onChange: (view: View) => void }) {
  return (
    <nav aria-label="View" className="flex shrink-0 gap-1 px-3 pb-2 lg:hidden">
      {(["answers", "page"] as const).map((name) => (
        <button
          key={name}
          type="button"
          aria-pressed={view === name}
          onClick={() => onChange(name)}
          className={`h-10 flex-1 rounded-control font-semibold transition-colors duration-150 ${
            view === name ? "bg-ink text-paper" : "text-slate hover:bg-pen-tint"
          }`}
        >
          {labels[name]}
        </button>
      ))}
    </nav>
  );
}
