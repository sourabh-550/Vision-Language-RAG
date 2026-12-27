// The geometry of looking at a page: how large it is drawn and where it sits in its frame.
import type { Region } from "./clipping";

export interface Size {
  width: number;
  height: number;
}

/** The page is drawn `scale` times its fitted size, with its top left corner at x, y. */
export interface Camera {
  scale: number;
  x: number;
  y: number;
}

export interface Point {
  x: number;
  y: number;
}

/** Free space kept around the page, in pixels. */
const MARGIN = 24;
/** Room for the floating toolbar under the page. */
export const TOOLBAR = 72;
export const MIN_SCALE = 1;
export const MAX_SCALE = 5;
/** When zooming to an answer, the marked region fills this share of the frame's width. */
const REGION_SHARE = 0.86;

const between = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** The size at which the whole page is visible: this is what scale 1 means. */
export function fittedSize(frame: Size, aspect: number): Size {
  const width = Math.max(
    1,
    Math.min(frame.width - 2 * MARGIN, (frame.height - MARGIN - TOOLBAR) * aspect),
  );
  return { width, height: width / aspect };
}

/** One axis: centre the page when it is smaller than the frame, else keep its edges in reach. */
function settle(position: number, page: number, frame: number, before: number, after: number) {
  const room = frame - before - after;
  if (page <= room) return before + (room - page) / 2;
  return between(position, frame - after - page, before);
}

/** Keeps the scale sensible and the page inside its frame, whatever was asked for. */
export function settleCamera(camera: Camera, frame: Size, page: Size): Camera {
  const scale = between(camera.scale, MIN_SCALE, MAX_SCALE);
  return {
    scale,
    x: settle(camera.x, page.width * scale, frame.width, MARGIN, MARGIN),
    y: settle(camera.y, page.height * scale, frame.height, MARGIN, TOOLBAR),
  };
}

/** The whole page. */
export function wholePage(frame: Size, page: Size): Camera {
  return settleCamera({ scale: 1, x: 0, y: 0 }, frame, page);
}

/** The full width of the page, starting at its top. */
export function fullWidth(frame: Size, page: Size): Camera {
  return settleCamera(
    { scale: (frame.width - 2 * MARGIN) / page.width, x: 0, y: MARGIN },
    frame,
    page,
  );
}

/** Close up on one region of the page, with the region in the middle of the frame. */
export function closeUp(region: Region, frame: Size, page: Size): Camera {
  const wanted = (frame.width * REGION_SHARE) / (region.width * page.width);
  const scale = between(wanted, MIN_SCALE, MAX_SCALE);
  const middleX = (region.x + region.width / 2) * page.width * scale;
  const middleY = (region.y + region.height / 2) * page.height * scale;
  return settleCamera(
    { scale, x: frame.width / 2 - middleX, y: (frame.height - TOOLBAR) / 2 - middleY },
    frame,
    page,
  );
}

/** Zooms by a factor and keeps the spot under the pointer where it is. */
export function zoomAt(camera: Camera, factor: number, at: Point, frame: Size, page: Size): Camera {
  const scale = between(camera.scale * factor, MIN_SCALE, MAX_SCALE);
  const ratio = scale / camera.scale;
  return settleCamera(
    { scale, x: at.x - (at.x - camera.x) * ratio, y: at.y - (at.y - camera.y) * ratio },
    frame,
    page,
  );
}
