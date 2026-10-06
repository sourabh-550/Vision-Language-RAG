import type { DocumentMeta } from "@/lib/api";
import { cn } from "@/lib/utils";
import { PageRender } from "./PageRender";

export function PageRail({
  doc,
  activePage,
  citedPages,
  onSelect,
}: {
  doc: DocumentMeta;
  activePage: number;
  citedPages: number[];
  onSelect: (page: number) => void;
}) {
  return (
    <aside className="flex h-full w-[132px] shrink-0 flex-col border-r border-border bg-surface-sunken lg:w-[164px]">
      <div className="flex items-center justify-between gap-2 border-b border-border px-3 py-2.5">
        <span className="text-[11px] font-semibold tracking-tight text-muted-foreground">
          Pages
        </span>
        <span className="tabular-nums text-[11px] text-muted-foreground/80">{doc.pageCount}</span>
      </div>

      <div className="rail-scroll flex-1 space-y-2.5 overflow-y-auto p-3">
        {doc.pages.map((page) => {
          const active = page.number === activePage;
          const cited = citedPages.includes(page.number);
          return (
            <button
              key={page.number}
              onClick={() => onSelect(page.number)}
              aria-current={active ? "true" : undefined}
              className={cn(
                "group block w-full text-left transition-transform duration-200",
                active ? "translate-x-0" : "hover:-translate-y-0.5",
              )}
            >
              <div
                className={cn(
                  "relative aspect-[3/4] w-full overflow-hidden rounded-[3px] border transition-colors",
                  active
                    ? "border-primary shadow-[0_0_0_2px_var(--color-primary-soft)]"
                    : "border-border shadow-page",
                )}
              >
                <PageRender page={page} scale="thumb" />
                {cited ? (
                  <span
                    title="Cited in this conversation"
                    className="absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-cite ring-2 ring-cite-soft"
                  />
                ) : null}
              </div>
              <div className="mt-1.5 flex items-baseline gap-1.5 px-0.5">
                <span
                  className={cn(
                    "tabular-nums text-[11px] font-semibold",
                    active ? "text-primary" : "text-muted-foreground",
                  )}
                >
                  {page.number}
                </span>
                <span
                  className={cn(
                    "truncate text-[11px]",
                    active ? "text-foreground" : "text-muted-foreground/80",
                  )}
                >
                  {page.title}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </aside>
  );
}
