// What each verdict means on screen: a symbol, a colour and words, never colour alone.
import type { Result, Verdict } from "./api";
import { pageList } from "./format";

export type VerdictGlyph = "check" | "partly" | "eye" | "warning" | "none";

interface Look {
  glyph: VerdictGlyph;
  /** One or two words, for closed questions in the history. */
  short: string;
  text: string;
  tint: string;
}

export const verdictLook: Record<Verdict, Look> = {
  confirmed: { glyph: "check", short: "Checked", text: "text-pass", tint: "bg-pass-tint" },
  partly: { glyph: "partly", short: "Partly checked", text: "text-look", tint: "bg-look-tint" },
  look: { glyph: "eye", short: "Look at the page", text: "text-look", tint: "bg-look-tint" },
  doubtful: { glyph: "warning", short: "Doubtful", text: "text-doubt", tint: "bg-doubt-tint" },
  not_found: { glyph: "none", short: "Not found", text: "text-ink", tint: "bg-canvas" },
};

/** The full sentence that says how far an answer could be checked. */
export function verdictSentence(result: Result): string {
  const { citations, pages_sent, verdict } = result;
  switch (verdict) {
    case "confirmed": {
      const quote = citations.length > 1 ? "quotes are" : "quote is";
      return `Checked: the ${quote} on ${pageList(citations.map(({ page }) => page))}.`;
    }
    case "partly":
      return "Partly checked. Compare the clippings below.";
    case "look":
      return "Couldn't be checked automatically. Look at the page.";
    case "doubtful": {
      const reason = citations.find((citation) => citation.reason)?.reason;
      return reason ? `Doubtful. ${reason}` : "Doubtful.";
    }
    case "not_found":
      return `Pages searched: ${pages_sent.join(", ")}`;
  }
}

/** The words shown as the answer. */
export function answerText(result: Result): string {
  return result.verdict === "not_found" ? "Not in the pages searched." : result.answer;
}
