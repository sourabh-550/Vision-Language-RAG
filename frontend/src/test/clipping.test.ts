import { describe, expect, it } from "vitest";

import { clipRegion } from "@/lib/clipping";

describe("clipRegion", () => {
  it("widens the union of the boxes to 60% of the page and adds 1.5% above and below", () => {
    const region = clipRegion([
      [0.1608, 0.249, 0.2453, 0.2677],
      [0.6631, 0.249, 0.6963, 0.2677],
    ]);

    expect(region.width).toBeCloseTo(0.6);
    // centred on the middle of the union: (0.1608 + 0.6963) / 2 - 0.3
    expect(region.x).toBeCloseTo(0.12855);
    expect(region.y).toBeCloseTo(0.234);
    expect(region.height).toBeCloseTo(0.0487);
  });

  it("keeps a wide union as it is", () => {
    const region = clipRegion([[0.1, 0.5, 0.9, 0.52]]);

    expect(region.x).toBeCloseTo(0.1);
    expect(region.width).toBeCloseTo(0.8);
  });

  it("stays inside the page at its edges", () => {
    const region = clipRegion([[0.9, 0.005, 0.98, 0.02]]);

    expect(region.x).toBeCloseTo(0.4);
    expect(region.y).toBe(0);
    expect(region.height).toBeCloseTo(0.035);
  });
});
