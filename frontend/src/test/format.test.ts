import { describe, expect, it } from "vitest";

import type { Doc } from "@/lib/api";
import { count, pageList, readingLine } from "@/lib/format";

const doc: Doc = {
  doc_id: "1",
  filename: "a.pdf",
  page_count: 23,
  size_bytes: 1,
  status: "indexing",
  stage: "embedding",
  pages_done: 6,
  error: null,
  created_at: "",
  question_count: 0,
};

describe("words on screen", () => {
  it("counts with the right plural", () => {
    expect(count(1, "page")).toBe("1 page");
    expect(count(5576, "token")).toBe("5,576 tokens");
  });

  it("names the page being worked on, not the last finished one", () => {
    expect(readingLine(doc)).toBe("Reading page 7 of 23");
    expect(readingLine({ ...doc, stage: "rendering", pages_done: 0 })).toBe(
      "Preparing page 1 of 23",
    );
    expect(readingLine({ ...doc, pages_done: 23 })).toBe("Reading page 23 of 23");
    expect(readingLine({ ...doc, stage: "queued" })).toBe("Waiting for the document before it");
  });

  it("lists each cited page once", () => {
    expect(pageList([3])).toBe("page 3");
    expect(pageList([1, 3, 1])).toBe("pages 1 and 3");
    expect(pageList([1, 3, 4])).toBe("pages 1, 3 and 4");
  });
});
