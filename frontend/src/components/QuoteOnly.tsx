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
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-control border border-rule py-2 pr-2 pl-3">
      <p className="min-w-0 text-[15px]">
        The model quoted “{citation.quote}”
        {reason && <span className="block text-sm text-slate">{reason}</span>}
      </p>
      <Button look="outline" className="text-sm" onClick={onOpen}>
        Open page {citation.page}
      </Button>
    </div>
  );
}
