import { useEffect, useRef, useState } from "react";

/** The whole home page takes a dropped PDF; this sheet shows it while a file is held over it. */
export function DropAnywhere({ onFile }: { onFile: (file: File) => void }) {
  const [over, setOver] = useState(false);
  const newest = useRef(onFile);
  newest.current = onFile;

  useEffect(() => {
    // Entering a child also fires "leave" on its parent, so entries and exits are counted.
    let depth = 0;
    const holdsFile = (event: DragEvent) => event.dataTransfer?.types.includes("Files") ?? false;

    const enter = (event: DragEvent) => {
      if (!holdsFile(event)) return;
      depth += 1;
      setOver(true);
    };
    const leave = () => {
      depth = Math.max(0, depth - 1);
      if (depth === 0) setOver(false);
    };
    const hold = (event: DragEvent) => {
      if (holdsFile(event)) event.preventDefault(); // else the browser opens the file itself
    };
    const drop = (event: DragEvent) => {
      if (!holdsFile(event)) return;
      event.preventDefault();
      depth = 0;
      setOver(false);
      const file = event.dataTransfer?.files[0];
      if (file) newest.current(file);
    };

    window.addEventListener("dragenter", enter);
    window.addEventListener("dragleave", leave);
    window.addEventListener("dragover", hold);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("dragover", hold);
      window.removeEventListener("drop", drop);
    };
  }, []);

  if (!over) return null;
  return (
    <div className="pointer-events-none fixed inset-0 z-50 bg-pen/90 p-5 text-paper">
      <div className="flex size-full items-center justify-center rounded-stage border-4 border-dashed border-paper/70">
        <p className="heading text-5xl">Drop the PDF here</p>
      </div>
    </div>
  );
}
