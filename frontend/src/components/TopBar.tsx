import { Link } from "@tanstack/react-router";
import type { ReactNode } from "react";

import type { Doc } from "@/lib/api";
import { count } from "@/lib/format";

import { Glyph } from "./Glyph";

/** Where you are, how to get back, and the workspace's own switches on the right. */
export function TopBar({ doc, children }: { doc: Doc | undefined; children?: ReactNode }) {
  return (
    <header className="flex h-14 shrink-0 items-center gap-3 px-3">
      <Link
        to="/"
        className="flex h-9 shrink-0 items-center gap-1.5 rounded-control pr-2.5 pl-1.5 font-semibold text-slate hover:bg-pen-tint hover:text-pen-deep"
      >
        <Glyph name="previous" />
        Library
      </Link>
      {doc && (
        <>
          <h1 className="heading min-w-0 truncate text-lg">{doc.filename}</h1>
          <p className="hidden shrink-0 text-[15px] text-slate sm:block">
            {count(doc.page_count, "page")}
          </p>
        </>
      )}
      <div className="ml-auto flex shrink-0 items-center gap-1 max-lg:hidden">{children}</div>
    </header>
  );
}
