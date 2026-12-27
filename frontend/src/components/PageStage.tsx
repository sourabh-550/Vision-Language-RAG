import { useEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";

import { pageImageUrl } from "@/lib/api";
import type { Box } from "@/lib/api";
import { closeUp, fittedSize, fullWidth, settleCamera, wholePage, zoomAt } from "@/lib/camera";
import type { Camera, Point, Size } from "@/lib/camera";
import { A4_ASPECT, clipRegion } from "@/lib/clipping";

import { Glyph } from "./Glyph";
import type { GlyphName } from "./Glyph";
import { Highlights } from "./Highlights";

/** "free" is what the view becomes after dragging, scrolling or using + and -. */
export type ViewMode = "page" | "width" | "answer" | "free";

interface Props {
  docId: string;
  page: number;
  pageCount: number;
  /** The cited places on this page. */
  boxes: Box[];
  /** Said over the page when a quote was looked for here and not found. */
  warning: string | null;
  /** True while a question is being searched or read. */
  busy: boolean;
  /** Changes each time other evidence is shown, which replays the marker stroke. */
  sweepKey: string;
  mode: ViewMode;
  onMode: (mode: ViewMode) => void;
  onPage: (page: number) => void;
}

/** The hero of the app: the page itself, which can be moved and enlarged like a real sheet. */
export function PageStage(props: Props) {
  const { docId, page, pageCount, boxes, warning, busy, sweepKey, mode, onMode, onPage } = props;
  const frameRef = useRef<HTMLDivElement>(null);
  const [frame, setFrame] = useState<Size | null>(null);
  const [aspect, setAspect] = useState(A4_ASPECT);
  const [free, setFree] = useState<Camera>({ scale: 1, x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    const element = frameRef.current;
    if (!element) return;
    const observer = new ResizeObserver(() => {
      setFrame({ width: element.clientWidth, height: element.clientHeight });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // The view is worked out from the mode each time, so it stays right when the window changes.
  const size = frame && frame.width > 0 ? fittedSize(frame, aspect) : null;
  let camera = free;
  if (frame && size) {
    if (mode === "answer" && boxes.length > 0) camera = closeUp(clipRegion(boxes), frame, size);
    else if (mode === "width") camera = fullWidth(frame, size);
    else if (mode === "free") camera = settleCamera(free, frame, size);
    else camera = wholePage(frame, size);
  }

  function move(next: Camera) {
    if (!frame || !size) return;
    setFree(settleCamera(next, frame, size));
    onMode("free");
  }

  function zoom(factor: number, at?: Point) {
    if (!frame || !size) return;
    move(zoomAt(camera, factor, at ?? { x: frame.width / 2, y: frame.height / 2 }, frame, size));
  }

  // The wheel moves the page; with Ctrl (or a touchpad pinch) it zooms. React's own onWheel
  // cannot stop the browser from zooming the whole window, so the listener is added here.
  const onWheel = useRef<(event: WheelEvent) => void>(() => {});
  onWheel.current = (event) => {
    event.preventDefault();
    const place = frameRef.current?.getBoundingClientRect();
    if (!place) return;
    if (event.ctrlKey) {
      zoom(Math.exp(-event.deltaY / 240), {
        x: event.clientX - place.left,
        y: event.clientY - place.top,
      });
    } else {
      move({ ...camera, x: camera.x - event.deltaX, y: camera.y - event.deltaY });
    }
  };
  useEffect(() => {
    const element = frameRef.current;
    const listen = (event: WheelEvent) => onWheel.current(event);
    element?.addEventListener("wheel", listen, { passive: false });
    return () => element?.removeEventListener("wheel", listen);
  }, []);

  // One finger or the mouse drags; two fingers zoom around the point between them.
  const pointers = useRef(new Map<number, Point>());

  function onPointerMove(event: PointerEvent<HTMLDivElement>) {
    const before = pointers.current.get(event.pointerId);
    if (!before) return;
    const now = { x: event.clientX, y: event.clientY };
    const other = [...pointers.current].find(([id]) => id !== event.pointerId)?.[1];
    pointers.current.set(event.pointerId, now);

    if (other) {
      const place = event.currentTarget.getBoundingClientRect();
      const spread = (point: Point) => Math.hypot(point.x - other.x, point.y - other.y);
      zoom(spread(now) / Math.max(1, spread(before)), {
        x: (now.x + other.x) / 2 - place.left,
        y: (now.y + other.y) / 2 - place.top,
      });
    } else {
      move({ ...camera, x: camera.x + now.x - before.x, y: camera.y + now.y - before.y });
    }
  }

  function release(event: PointerEvent<HTMLDivElement>) {
    pointers.current.delete(event.pointerId);
    setDragging(pointers.current.size > 0);
  }

  const glide = dragging || mode === "free" ? "" : "transition-transform duration-700 ease-glide";

  return (
    <section
      aria-label="Page"
      className="@container relative min-h-0 min-w-0 flex-1 overflow-hidden rounded-panel bg-tint"
    >
      <div
        ref={frameRef}
        className={`absolute inset-x-0 bottom-0 touch-none select-none ${
          // The warning gets its own room, so it never covers the page it is about.
          warning ? "top-20 @lg:top-14" : "top-0"
        } ${dragging ? "cursor-grabbing" : "cursor-grab"}`}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
          setDragging(true);
        }}
        onPointerMove={onPointerMove}
        onPointerUp={release}
        onPointerCancel={release}
      >
        {size && (
          <div
            className={`absolute top-0 left-0 origin-top-left rounded-page bg-paper shadow-page ${glide}`}
            style={{
              ...size,
              transform: `translate(${camera.x}px, ${camera.y}px) scale(${camera.scale})`,
            }}
          >
            <img
              src={pageImageUrl(docId, page)}
              alt={`Page ${page}`}
              draggable={false}
              className="block size-full rounded-page"
              onLoad={(event) =>
                setAspect(event.currentTarget.naturalWidth / event.currentTarget.naturalHeight)
              }
            />
            <Highlights key={sweepKey} boxes={boxes} sweep />
            {busy && (
              <span className="pointer-events-none absolute inset-0 overflow-hidden rounded-page">
                <span className="scan absolute inset-x-0 h-[4%] border-y-2 border-pen bg-pen/15" />
              </span>
            )}
          </div>
        )}
      </div>

      {warning && (
        <p
          key={sweepKey}
          className="arrive absolute inset-x-4 top-4 mx-auto flex w-fit max-w-lg gap-2.5 rounded-control bg-doubt px-4 py-2.5 font-semibold text-paper shadow-float"
        >
          <Glyph name="warning" className="mt-1" />
          {warning}
        </p>
      )}

      <div
        role="toolbar"
        aria-label="Page view"
        className="absolute bottom-4 left-1/2 flex -translate-x-1/2 items-center gap-0.5 rounded-panel bg-paper p-1.5 whitespace-nowrap shadow-float"
      >
        <Tool
          label="Previous page"
          glyph="previous"
          disabled={page <= 1}
          onClick={() => onPage(page - 1)}
        />
        <p className="min-w-14 text-center text-[15px] font-semibold">
          {page} of {pageCount}
        </p>
        <Tool
          label="Next page"
          glyph="next"
          disabled={page >= pageCount}
          onClick={() => onPage(page + 1)}
        />
        <span className="mx-1 h-6 w-px bg-rule" />
        <Tool
          label="Zoom out"
          glyph="minus"
          disabled={camera.scale <= 1}
          onClick={() => zoom(1 / 1.25)}
        />
        <Tool
          label="Zoom in"
          glyph="plus"
          disabled={camera.scale >= 5}
          onClick={() => zoom(1.25)}
        />
        <span className="mx-1 h-6 w-px bg-rule" />
        {(["page", "width"] as const).map((fit) => (
          <button
            key={fit}
            type="button"
            aria-pressed={mode === fit}
            onClick={() => onMode(fit)}
            className={`h-9 rounded-control px-2.5 text-[15px] font-semibold ${
              mode === fit ? "bg-pen-tint text-pen-deep" : "text-slate hover:bg-canvas"
            } ${fit === "width" ? "hidden @md:block" : ""}`}
          >
            Fit {fit}
          </button>
        ))}
        {boxes.length > 0 && (
          <button
            type="button"
            aria-pressed={mode === "answer"}
            onClick={() => onMode("answer")}
            className="ml-1 flex h-9 items-center gap-2 rounded-control bg-marker px-3 text-[15px] font-semibold text-ink"
          >
            <Glyph name="target" />
            <span className="sr-only @xl:not-sr-only @xl:whitespace-nowrap">Zoom to answer</span>
          </button>
        )}
      </div>
    </section>
  );
}

interface ToolProps {
  label: string;
  glyph: GlyphName;
  disabled: boolean;
  onClick: () => void;
}

function Tool({ label, glyph, disabled, onClick }: ToolProps) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className="flex size-9 items-center justify-center rounded-control hover:bg-canvas disabled:cursor-default disabled:text-rule disabled:hover:bg-transparent"
    >
      <Glyph name={glyph} />
    </button>
  );
}
