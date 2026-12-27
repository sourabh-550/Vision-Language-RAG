import type { Result, Verdict } from "@/lib/api";
import { pageList } from "@/lib/format";

import { Glyph } from "./Glyph";
import type { GlyphName } from "./Glyph";

interface Line {
  glyph: GlyphName;
  colour: string;
  text: (result: Result) => string;
}

const lines: Record<Verdict, Line> = {
  confirmed: {
    glyph: "check",
    colour: "text-pass",
    text: ({ citations }) => {
      const pages = citations.map((citation) => citation.page);
      const quote = citations.length > 1 ? "quotes are" : "quote is";
      return `Checked: the ${quote} on ${pageList(pages)}.`;
    },
  },
  partly: {
    glyph: "partly",
    colour: "text-look",
    text: () => "Partly checked. Compare the clippings below.",
  },
  look: {
    glyph: "eye",
    colour: "text-look",
    text: () => "Couldn't be checked automatically. Look at the page.",
  },
  doubtful: {
    glyph: "warning",
    colour: "text-doubt",
    text: ({ citations }) => {
      const reason = citations.find((citation) => citation.reason)?.reason;
      return reason ? `Doubtful. ${reason}` : "Doubtful.";
    },
  },
  not_found: {
    glyph: "none",
    colour: "text-ink",
    text: ({ pages_sent }) => `Pages searched: ${pages_sent.join(", ")}`,
  },
};

/** How far the answer could be trusted: always a glyph AND words, never colour alone. */
export function VerdictLine({ result }: { result: Result }) {
  const line = lines[result.verdict];
  return (
    <p className={`mt-2 flex gap-2 text-sm font-medium ${line.colour}`}>
      <Glyph name={line.glyph} className="mt-0.5" />
      {line.text(result)}
    </p>
  );
}
