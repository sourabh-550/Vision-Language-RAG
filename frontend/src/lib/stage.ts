// Arranging page images on the home page's stages.

/**
 * Where one page lies on a stage. Everything is a share of the stage's width (0..100), so the
 * same arrangement works at any size: x and y are the page's top left corner.
 */
export interface Place {
  x: number;
  y: number;
  scale: number;
  opacity?: number;
  z?: number;
}

/** Puts one point of a page (shares of its width and height) at a point of the stage. */
export function lookAt(
  point: { x: number; y: number; scale: number },
  at: { x: number; y: number },
): Place {
  const height = 100 * (1754 / 1241);
  return {
    x: at.x - point.x * 100 * point.scale,
    y: at.y - point.y * height * point.scale,
    scale: point.scale,
    z: 5,
  };
}
