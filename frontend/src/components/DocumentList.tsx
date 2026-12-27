import { SAMPLE_FILENAME } from "@/lib/api";
import type { Doc } from "@/lib/api";

import { Button } from "./Button";
import { DocumentRow } from "./DocumentRow";

interface Props {
  docs: Doc[];
  onDelete: (docId: string) => void;
  onAddSample: () => void;
}

/** "Your documents": hairline rows, or an invitation to try the sample report. */
export function DocumentList({ docs, onDelete, onAddSample }: Props) {
  if (docs.length === 0) {
    return (
      <div>
        <p className="text-graphite">No documents yet.</p>
        <Button className="mt-4" onClick={onAddSample}>
          Try the sample report
        </Button>
      </div>
    );
  }

  const hasSample = docs.some((doc) => doc.filename === SAMPLE_FILENAME);
  return (
    <>
      <ul className="border-t border-rule">
        {docs.map((doc) => (
          <DocumentRow key={doc.doc_id} doc={doc} onDelete={() => onDelete(doc.doc_id)} />
        ))}
      </ul>
      {!hasSample && (
        <Button look="text" className="mt-4" onClick={onAddSample}>
          Add the sample report
        </Button>
      )}
    </>
  );
}
