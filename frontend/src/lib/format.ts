// Small helpers that turn numbers into the words shown on screen.
import type { Doc } from "./api";

/** "1 page", "5 pages" */
export function count(n: number, noun: string): string {
  return `${n.toLocaleString("en-US")} ${noun}${n === 1 ? "" : "s"}`;
}

/** What is happening to a document right now, for example "Reading page 7 of 23". */
export function readingLine(doc: Doc): string {
  if (doc.stage === "queued" || doc.stage === null) return "Waiting for the document before it";
  // `pages_done` pages are finished, so the next one is being worked on.
  const page = Math.min(doc.pages_done + 1, doc.page_count);
  return `${doc.stage === "rendering" ? "Preparing" : "Reading"} page ${page} of ${doc.page_count}`;
}

/** "page 3", "pages 3 and 4", "pages 1, 3 and 4" */
export function pageList(pages: number[]): string {
  const unique = [...new Set(pages)];
  const last = unique.pop();
  if (unique.length === 0) return `page ${last}`;
  return `pages ${unique.join(", ")} and ${last}`;
}
