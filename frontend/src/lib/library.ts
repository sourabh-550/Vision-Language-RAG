// Adding and deleting documents, shared by the home page and the sidebar.
import { useMutation, useQueryClient } from "@tanstack/react-query";

import { addSampleDocument, deleteDocument, uploadDocument } from "./api";
import type { Doc } from "./api";
import { documentsQuery } from "./queries";

/** Only PDFs go to the server; anything else is turned away with a plain sentence. */
function addPdf(file: File) {
  const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
  return isPdf ? uploadDocument(file) : Promise.reject(new Error("That file is not a PDF."));
}

export function useLibrary(onAdded?: (doc: Doc) => void) {
  const queryClient = useQueryClient();
  const refresh = () => queryClient.invalidateQueries({ queryKey: documentsQuery.queryKey });
  const added = (doc: Doc) => {
    onAdded?.(doc);
    return refresh();
  };

  const upload = useMutation({ mutationFn: addPdf, onSuccess: added });
  const addSample = useMutation({ mutationFn: addSampleDocument, onSuccess: added });
  const remove = useMutation({ mutationFn: deleteDocument, onSuccess: refresh });
  return { upload, addSample, remove };
}
