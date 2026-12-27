export type View = "answers" | "page";

const labels: Record<View, string> = { answers: "Answers", page: "Page" };

/** On small screens the questions and the page do not fit side by side, so they are tabs. */
export function ViewTabs({ view, onChange }: { view: View; onChange: (view: View) => void }) {
  return (
    <nav aria-label="View" className="flex shrink-0 border-b border-rule bg-paper lg:hidden">
      {(["answers", "page"] as const).map((name) => (
        <button
          key={name}
          type="button"
          aria-pressed={view === name}
          onClick={() => onChange(name)}
          className={`h-10 flex-1 border-b-2 text-sm -outline-offset-2 ${
            view === name ? "border-ink font-semibold" : "border-transparent text-graphite"
          }`}
        >
          {labels[name]}
        </button>
      ))}
    </nav>
  );
}
