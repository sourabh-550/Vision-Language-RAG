import type { Result } from "@/lib/api";
import { count } from "@/lib/format";

import { Glyph } from "./Glyph";
import { RankingChart } from "./RankingChart";

/** "How the page was found": the two search steps, closed until someone wants to see them. */
export function RankingDisclosure({ result }: { result: Result }) {
  const waited =
    result.wait_seconds > 1
      ? `, ${Math.round(result.wait_seconds)} s of it waiting for the free plan's limit`
      : "";

  return (
    <details className="group text-[15px]">
      <summary className="flex w-fit cursor-pointer list-none items-center gap-2 rounded-control font-semibold text-slate hover:text-pen [&::-webkit-details-marker]:hidden">
        <Glyph name="down" className="transition-[rotate] duration-200 group-open:rotate-180" />
        How the page was found
      </summary>
      <p className="mt-3 text-slate">
        A fast search shortlists pages, then a closer comparison of every question word reorders
        them. The model read the {result.pages_sent.length} pages in blue.
      </p>
      <RankingChart ranking={result.ranking} sent={result.pages_sent} />
      <p className="mt-3 text-sm text-slate">
        {count(result.tokens, "token")}, {result.seconds.toFixed(1)} s{waited}.
        {result.cached && " Answered from an earlier identical question."}
      </p>
    </details>
  );
}
