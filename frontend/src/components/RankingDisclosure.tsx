import type { Result } from "@/lib/api";
import { count } from "@/lib/format";

/** "How the page was found": the two search steps, closed until someone wants to see them. */
export function RankingDisclosure({ result }: { result: Result }) {
  const ranking = [...result.ranking].sort((a, b) => a.rank - b.rank);
  const waited =
    result.wait_seconds > 1
      ? `, ${Math.round(result.wait_seconds)} s of it waiting for the free plan's limit`
      : "";

  return (
    <details className="mt-4 text-sm">
      <summary className="w-fit cursor-pointer rounded-control text-graphite underline underline-offset-4">
        How the page was found
      </summary>
      <p className="mt-3">
        A fast search shortlists pages, then a closer comparison of every question word reorders
        them. The top {result.pages_sent.length} are read.
      </p>
      <table className="mt-3 w-full text-left">
        <thead>
          <tr className="border-b border-rule text-graphite">
            <th className="py-1 pr-3 font-medium">Page</th>
            <th className="py-1 pr-3 font-medium">After the first search</th>
            <th className="py-1 pr-3 font-medium">After the second look</th>
            <th className="py-1 font-medium">Sent to the model</th>
          </tr>
        </thead>
        <tbody>
          {ranking.map((row) => {
            const sent = result.pages_sent.includes(row.page);
            return (
              <tr key={row.page} className={`border-b border-rule ${sent ? "font-semibold" : ""}`}>
                <td className="py-1 pr-3">{row.page}</td>
                <td className="py-1 pr-3">{row.first_rank}</td>
                <td className="py-1 pr-3">{row.rank}</td>
                <td className="py-1">{sent ? "Read" : "Not read"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-3 text-graphite">
        {count(result.tokens, "token")}, {result.seconds.toFixed(1)} s{waited}
      </p>
      {result.cached && (
        <p className="text-graphite">Answered from an earlier identical question</p>
      )}
    </details>
  );
}
