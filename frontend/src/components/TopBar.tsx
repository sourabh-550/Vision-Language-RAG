import type { Doc } from "@/lib/api";
import { count } from "@/lib/format";

import { WordMark } from "./WordMark";

/** The 48px bar of the workspace: where you are and how to get back. */
export function TopBar({ doc }: { doc: Doc | undefined }) {
  return (
    <header className="flex h-12 shrink-0 items-center gap-4 border-b border-rule bg-paper px-4">
      <WordMark />
      {doc && (
        <>
          <h1 className="min-w-0 truncate text-sm font-semibold">{doc.filename}</h1>
          <p className="shrink-0 text-sm text-graphite">{count(doc.page_count, "page")}</p>
        </>
      )}
    </header>
  );
}
