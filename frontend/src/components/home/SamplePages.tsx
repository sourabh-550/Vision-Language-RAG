import type { ReactNode } from "react";

import { samplePages } from "@/lib/sample";
import type { Place } from "@/lib/stage";

interface Props {
  /** Five places, for page 1 to page 5. */
  places: Place[];
  /** Extra drawings on one page, for example the marked words. */
  on?: { page: number; children: ReactNode };
  /** Pages that are being looked at get the moving light. */
  scanning?: number[];
}

/** The sample report's five real pages. Changing their places makes them glide there. */
export function SamplePages({ places, on, scanning = [] }: Props) {
  return samplePages.map((src, index) => {
    const page = index + 1;
    const place = places[index];
    if (!place) return null;
    return (
      <div
        key={page}
        className="absolute top-0 left-0 w-full origin-top-left transition-[transform,opacity] duration-1000 ease-glide"
        style={{
          transform: `translate(${place.x}cqw, ${place.y}cqw) scale(${place.scale})`,
          opacity: place.opacity ?? 1,
          zIndex: place.z ?? 1,
        }}
      >
        <div
          className="relative overflow-hidden bg-paper"
          style={{
            // The page is drawn large and scaled down, so its shadow is scaled up to match.
            boxShadow: `0 0 0 ${0.6 / place.scale}px rgb(20 27 51 / 0.16), 0 ${10 / place.scale}px ${28 / place.scale}px -${6 / place.scale}px rgb(20 27 51 / 0.34)`,
          }}
        >
          <img src={src} alt={`Page ${page} of the sample report`} className="block w-full" />
          {on?.page === page && on.children}
          {scanning.includes(page) && (
            <span className="scan absolute inset-x-0 h-[6%] border-y-8 border-pen bg-pen/20" />
          )}
        </div>
      </div>
    );
  });
}
