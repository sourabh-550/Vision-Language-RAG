// The geometry of a clipping: which part of the page to cut out around a citation.
import type { Box } from "./api";

/** Width divided by height of a page, used until the real image has loaded. */
export const A4_ASPECT = 1241 / 1754;

/** A clipping is at least this share of the page width, so the words around it give context. */
const MIN_WIDTH = 0.6;
/** Extra room above and below, as a share of the page height. */
const PAD_Y = 0.015;

/** A part of the page, in shares of the page (0..1). */
export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** The union of the boxes, widened and padded, and kept inside the page. */
export function clipRegion(boxes: Box[]): Region {
  const left = Math.min(...boxes.map((box) => box[0]));
  const top = Math.min(...boxes.map((box) => box[1]));
  const right = Math.max(...boxes.map((box) => box[2]));
  const bottom = Math.max(...boxes.map((box) => box[3]));

  const width = Math.min(1, Math.max(right - left, MIN_WIDTH));
  // Widen around the middle of the boxes, then slide back in if that leaves the page.
  const centred = (left + right) / 2 - width / 2;
  const x = Math.min(Math.max(centred, 0), 1 - width);

  const y = Math.max(0, top - PAD_Y);
  const height = Math.min(1, bottom + PAD_Y) - y;
  return { x, y, width, height };
}
