import { useState } from "react";

import { pageImageUrl } from "@/lib/api";
import type { Citation } from "@/lib/api";
import { A4_ASPECT, clipRegion } from "@/lib/clipping";

import { Highlights } from "./Highlights";

const percent = (share: number) => `${share * 100}%`;

interface Props {
  docId: string;
  citation: Citation;
  /** Shown when the verdict line does not already give this citation's reason. */
  reason: string | null;
  onOpen: () => void;
}

/**
 * The proof: a strip cut out of the real page image around the cited words.
 * No canvas is needed. The frame has the shape of the region and hides what overflows;
 * inside it the whole page is scaled up and shifted until the region fills the frame.
 * Its line is an outline, not a border: a border takes 2px off the height and squashes the page.
 */
export function Clipping({ docId, citation, reason, onOpen }: Props) {
  const [pageAspect, setPageAspect] = useState(A4_ASPECT);
  const region = clipRegion(citation.boxes);

  return (
    <button type="button" onClick={onOpen} className="mt-3 block w-full rounded-page text-left">
      <span
        className="relative isolate block overflow-hidden rounded-page bg-paper outline-1 -outline-offset-1 outline-rule"
        style={{ aspectRatio: (region.width * pageAspect) / region.height }}
      >
        <span
          className="absolute"
          style={{
            width: percent(1 / region.width),
            height: percent(1 / region.height),
            left: percent(-region.x / region.width),
            top: percent(-region.y / region.height),
          }}
        >
          <img
            src={pageImageUrl(docId, citation.page)}
            alt={`Clipping from page ${citation.page}: "${citation.quote}"`}
            className="block size-full"
            onLoad={(event) =>
              setPageAspect(event.currentTarget.naturalWidth / event.currentTarget.naturalHeight)
            }
          />
          <Highlights boxes={citation.boxes} />
        </span>
      </span>
      <span className="mt-1 block text-xs text-graphite">
        Page {citation.page}
        {reason && <span className="text-doubt">. {reason}</span>}
      </span>
    </button>
  );
}
