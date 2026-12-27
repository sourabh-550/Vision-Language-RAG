import { describe, expect, it } from "vitest";

import {
  MAX_SCALE,
  TOOLBAR,
  closeUp,
  fittedSize,
  fullWidth,
  wholePage,
  zoomAt,
} from "@/lib/camera";

const frame = { width: 800, height: 900 };
const aspect = 1241 / 1754;
const page = fittedSize(frame, aspect);

describe("camera", () => {
  it("fits the whole page above the toolbar, in the middle", () => {
    const camera = wholePage(frame, page);
    expect(camera.scale).toBe(1);
    expect(camera.x).toBeCloseTo((frame.width - page.width) / 2);
    expect(camera.y + page.height).toBeLessThanOrEqual(frame.height - TOOLBAR + 0.01);
  });

  it("uses the full width and starts at the top", () => {
    const camera = fullWidth(frame, page);
    expect(page.width * camera.scale).toBeCloseTo(frame.width - 48);
    expect(camera.y).toBe(24);
  });

  it("brings the answer to the middle of the frame", () => {
    const region = { x: 0.15, y: 0.4, width: 0.6, height: 0.04 };
    const camera = closeUp(region, frame, page);
    expect(camera.scale).toBeGreaterThan(1);
    expect(camera.x + 0.45 * page.width * camera.scale).toBeCloseTo(frame.width / 2);
    expect(camera.y + 0.42 * page.height * camera.scale).toBeCloseTo((frame.height - TOOLBAR) / 2);
  });

  it("does not leave an empty gap above an answer at the top of the page", () => {
    const camera = closeUp({ x: 0.2, y: 0, width: 0.6, height: 0.03 }, frame, page);
    expect(camera.y).toBe(24);
  });

  it("keeps the spot under the pointer while zooming", () => {
    const start = closeUp({ x: 0.2, y: 0.5, width: 0.6, height: 0.03 }, frame, page);
    const at = { x: 400, y: 400 };
    const end = zoomAt(start, 1.2, at, frame, page);
    expect((at.x - end.x) / end.scale).toBeCloseTo((at.x - start.x) / start.scale);
    expect((at.y - end.y) / end.scale).toBeCloseTo((at.y - start.y) / start.scale);
  });

  it("stops at the largest and the smallest size", () => {
    const start = wholePage(frame, page);
    expect(zoomAt(start, 100, { x: 0, y: 0 }, frame, page).scale).toBe(MAX_SCALE);
    expect(zoomAt(start, 0.01, { x: 0, y: 0 }, frame, page)).toEqual(start);
  });
});
