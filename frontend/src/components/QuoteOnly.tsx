import type { Citation } from "@/lib/api";

import { Button } from "./Button";

interface Props {
  citation: Citation;
  /** Shown when the verdict line does not already give this citation's reason. */
  reason: string | null;
  onOpen: () => void;
}

/** A citation whose words could not be located on the page, so there is nothing to cut out. */
export function QuoteOnly({ citation, reason, onOpen }: Props) {
  return (
    <div className="mt-3 text-sm">
      <p>“{citation.quote}”</p>
      {reason && <p className="mt-1 text-graphite">{reason}</p>}
      <Button look="outline" className="mt-2" onClick={onOpen}>
        Open page {citation.page}
      </Button>
    </div>
  );
}
