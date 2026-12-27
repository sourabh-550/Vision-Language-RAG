import { describe, expect, it } from "vitest";

import { ApiError } from "@/lib/api";
import { nextFetch } from "@/lib/queries";

describe("nextFetch", () => {
  it("asks every second while something is running, and stops when nothing is", () => {
    expect(nextFetch(null, true)).toBe(1000);
    expect(nextFetch(null, false)).toBe(false);
  });

  it("keeps trying a server that does not answer", () => {
    expect(nextFetch(new ApiError("No answer", true), false)).toBe(3000);
  });

  it("does not repeat a call the server refused, such as a missing document", () => {
    expect(nextFetch(new ApiError("This document is not in the library."), false)).toBe(false);
  });
});
