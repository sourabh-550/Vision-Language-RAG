import type { Ranked } from "@/lib/api";

const ROW = 30;
const WIDTH = 340;
const LEFT = 104;
const RIGHT = 236;
const MOST = 8;

/**
 * How the second look changed the order: each line is one page, from its place after the
 * first search to its final place. Blue pages were read by the model.
 */
export function RankingChart({ ranking, sent }: { ranking: Ranked[]; sent: number[] }) {
  const after = [...ranking].sort((a, b) => a.rank - b.rank).slice(0, MOST);
  const before = [...after].sort((a, b) => a.first_rank - b.first_rank);
  const middle = (index: number) => index * ROW + ROW / 2;

  return (
    <figure className="mt-3">
      <div className="flex justify-between text-sm text-slate">
        <span>First search</span>
        <span>Second look</span>
      </div>
      <svg
        viewBox={`0 0 ${WIDTH} ${after.length * ROW}`}
        className="mt-1 w-full"
        aria-hidden="true"
      >
        {/* Grey lines first, so the pages that were read lie on top. */}
        {[...after].reverse().map((row) => {
          const read = sent.includes(row.page);
          const from = middle(before.indexOf(row));
          const to = middle(after.indexOf(row));
          const bend = (LEFT + RIGHT) / 2;
          return (
            <g key={row.page} className={read ? "text-pen" : "text-slate"}>
              <path
                d={`M${LEFT} ${from}C${bend} ${from} ${bend} ${to} ${RIGHT} ${to}`}
                fill="none"
                stroke="currentColor"
                strokeWidth={read ? 3 : 1.5}
                opacity={read ? 1 : 0.45}
              />
              <circle cx={LEFT} cy={from} r="4" fill="currentColor" />
              <circle cx={RIGHT} cy={to} r="4" fill="currentColor" />
              <text x="0" y={from + 5} fontSize="15" fill="currentColor">
                {row.first_rank}. Page {row.page}
              </text>
              <text
                x={RIGHT + 14}
                y={to + 5}
                fontSize="15"
                fontWeight={read ? 700 : 400}
                fill="currentColor"
              >
                {row.rank}. Page {row.page}
              </text>
            </g>
          );
        })}
      </svg>
      <table className="sr-only">
        <caption>Place of each page after the first search and after the second look</caption>
        <tbody>
          {after.map((row) => (
            <tr key={row.page}>
              <th scope="row">Page {row.page}</th>
              <td>{row.first_rank}</td>
              <td>{row.rank}</td>
              <td>{sent.includes(row.page) ? "Read by the model" : "Not read"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {ranking.length > MOST && (
        <figcaption className="text-sm text-slate">
          The best {MOST} of {ranking.length} pages.
        </figcaption>
      )}
    </figure>
  );
}
