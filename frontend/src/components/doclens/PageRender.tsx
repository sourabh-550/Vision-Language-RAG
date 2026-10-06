import type { DocPage, Region } from "@/lib/api";
import { cn } from "@/lib/utils";

/**
 * Renders a document page as actual paper — serif body copy, ruled grain,
 * optional highlighted region. Scales down cleanly for thumbnails.
 */
export function PageRender({
  page,
  scale = "full",
  region,
  showRegion = false,
}: {
  page: DocPage;
  scale?: "thumb" | "chip" | "full";
  region?: Region | undefined;
  showRegion?: boolean;
}) {
  const thumb = scale === "thumb";
  const chip = scale === "chip";

  return (
    <div className="relative h-full w-full overflow-hidden bg-paper page-grain">
      <div
        className={cn(
          "flex h-full w-full flex-col font-serif text-foreground",
          chip && "gap-[2px] p-[5px]",
          thumb && "gap-[3px] p-2.5",
          scale === "full" && "gap-3 p-7 sm:p-9",
        )}
      >
        {page.blocks.map((block, i) => {
          if (block.kind === "heading") {
            return (
              <h3
                key={i}
                className={cn(
                  "font-semibold tracking-tight",
                  chip && "text-[3px] leading-[1.3]",
                  thumb && "text-[5.5px] leading-[1.3]",
                  scale === "full" && "mb-1 text-xl sm:text-2xl",
                )}
              >
                {block.text}
              </h3>
            );
          }

          if (block.kind === "metric") {
            return (
              <div
                key={i}
                className={cn(
                  "flex items-baseline justify-between border-y border-border/70",
                  chip && "py-[1px]",
                  thumb && "py-[2px]",
                  scale === "full" && "py-2",
                )}
              >
                <span
                  className={cn(
                    "font-sans text-muted-foreground",
                    chip && "text-[2.5px]",
                    thumb && "text-[4.5px]",
                    scale === "full" && "text-sm",
                  )}
                >
                  {block.label}
                </span>
                <span
                  className={cn(
                    "font-semibold tabular-nums",
                    chip && "text-[3px]",
                    thumb && "text-[5px]",
                    scale === "full" && "text-base",
                  )}
                >
                  {block.value}
                  {block.delta ? (
                    <span
                      className={cn(
                        "ml-1.5 font-sans font-medium text-primary",
                        chip && "ml-[1px] text-[2.5px]",
                        thumb && "ml-[2px] text-[4px]",
                        scale === "full" && "text-xs",
                      )}
                    >
                      {block.delta}
                    </span>
                  ) : null}
                </span>
              </div>
            );
          }

          if (block.kind === "row") {
            return (
              <div
                key={i}
                className={cn(
                  "grid items-baseline border-b border-border/60",
                  block.head && "border-b-border-strong",
                  chip && "gap-[2px] py-[1px]",
                  thumb && "gap-[3px] py-[2px]",
                  scale === "full" && "gap-3 py-1.5",
                )}
                style={{ gridTemplateColumns: `1.6fr repeat(${block.cells.length - 1}, 1fr)` }}
              >
                {block.cells.map((cell, c) => (
                  <span
                    key={c}
                    className={cn(
                      "truncate font-sans tabular-nums",
                      c === 0 ? "text-left" : "text-right",
                      block.head
                        ? "font-semibold uppercase tracking-wide text-muted-foreground"
                        : "text-foreground",
                      chip && "text-[2.5px]",
                      thumb && "text-[4.5px]",
                      scale === "full" && (block.head ? "text-[11px]" : "text-sm"),
                    )}
                  >
                    {cell}
                  </span>
                ))}
              </div>
            );
          }

          return (
            <p
              key={i}
              className={cn(
                "text-muted-foreground",
                chip && "text-[2.5px] leading-[1.5]",
                thumb && "text-[4.5px] leading-[1.55]",
                scale === "full" && "text-[15px] leading-7 text-foreground/85",
              )}
            >
              {block.text}
            </p>
          );
        })}
      </div>

      {showRegion && region ? (
        <div
          className="pointer-events-none absolute animate-proof-frame rounded-[3px] border-2 border-cite bg-cite/12 ring-4 ring-cite/10"
          style={{
            top: `${region.top}%`,
            left: `${region.left}%`,
            width: `${region.width}%`,
            height: `${region.height}%`,
          }}
        />
      ) : null}

      <div
        className={cn(
          "absolute bottom-0 right-0 font-sans tabular-nums text-muted-foreground/70",
          chip && "hidden",
          thumb && "p-1 text-[4px]",
          scale === "full" && "p-4 text-[11px]",
        )}
      >
        {page.number}
      </div>
    </div>
  );
}
