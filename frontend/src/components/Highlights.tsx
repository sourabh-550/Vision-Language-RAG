import type { Box } from "@/lib/api";

const percent = (share: number) => `${share * 100}%`;

/**
 * Marker-yellow strokes over a page image. They sit in percent of the page, so they stay in
 * place at any size, and "multiply" lets the print show through like a real marker.
 */
export function Highlights({ boxes, sweep = false }: { boxes: Box[]; sweep?: boolean }) {
  return boxes.map(([x0, y0, x1, y1], index) => (
    <span
      key={index}
      className={`absolute rounded-[2px] bg-marker mix-blend-multiply ${sweep ? "marker-sweep" : ""}`}
      style={{
        left: percent(x0),
        top: percent(y0),
        width: percent(x1 - x0),
        height: percent(y1 - y0),
        // Several strokes are drawn one after the other.
        animationDelay: sweep ? `${260 + index * 220}ms` : undefined,
      }}
    />
  ));
}
