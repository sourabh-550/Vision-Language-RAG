import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";

import { DocumentList } from "@/components/DocumentList";
import { DropSheet } from "@/components/DropSheet";
import { ServerDown } from "@/components/ServerDown";
import { WordMark } from "@/components/WordMark";
import { ApiError, addSampleDocument, deleteDocument, uploadDocument } from "@/lib/api";
import { documentsQuery, healthQuery } from "@/lib/queries";

const DESCRIPTION =
  "Ask a PDF a question, then check the answer on the page it came from. No OCR: DocLens reads the page images.";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "DocLens" },
      { name: "description", content: DESCRIPTION },
      { property: "og:title", content: "DocLens" },
      { property: "og:description", content: DESCRIPTION },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: Library,
});

/** Only PDFs go to the server; anything else is turned away with a plain sentence. */
function addPdf(file: File) {
  const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
  return isPdf ? uploadDocument(file) : Promise.reject(new Error("That file is not a PDF."));
}

/**
 * Screen 1: add a PDF on the left, pick a document on the right.
 * The data is fetched in the browser (not while the page is built on the web server),
 * because the DocLens server runs on the user's own computer.
 */
function Library() {
  const queryClient = useQueryClient();
  const health = useQuery(healthQuery);
  const documents = useQuery(documentsQuery);

  const refresh = () => queryClient.invalidateQueries({ queryKey: documentsQuery.queryKey });
  const upload = useMutation({ mutationFn: addPdf, onSuccess: refresh });
  const addSample = useMutation({ mutationFn: addSampleDocument, onSuccess: refresh });
  const remove = useMutation({ mutationFn: deleteDocument, onSuccess: refresh });

  const unreachable = documents.error instanceof ApiError && documents.error.unreachable;
  const listError = documents.error ?? addSample.error ?? remove.error;

  return (
    <main className="min-h-dvh lg:grid lg:grid-cols-[2fr_3fr]">
      <section className="border-b border-rule bg-panel px-5 py-8 lg:border-r lg:border-b-0 lg:px-12 lg:py-10">
        <WordMark />
        <h1 className="heading mt-10 max-w-[16ch] text-3xl leading-tight lg:text-4xl">
          Ask a PDF. Check the answer on the page.
        </h1>
        <div className="mt-8">
          <DropSheet onFile={upload.mutate} busy={upload.isPending} />
        </div>
        {upload.error && (
          <p role="alert" className="mt-3 text-sm text-doubt">
            {upload.error.message}
          </p>
        )}
        <p className="mt-4 max-w-[46ch] text-sm text-graphite">
          {health.data && `Up to ${health.data.max_pages} pages and ${health.data.max_mb} MB. `}
          Files stay on this computer; page images are sent to Jina and Groq to be read.
        </p>
      </section>

      <section className="bg-paper px-5 py-8 lg:px-12 lg:py-10">
        {unreachable ? (
          <ServerDown
            onRetry={() => {
              void health.refetch();
              void documents.refetch();
            }}
          />
        ) : (
          <>
            <h2 className="heading text-xl">Your documents</h2>
            <div className="mt-5">
              {documents.isPending && <p className="text-graphite">Looking for your documents</p>}
              {listError && (
                <p role="alert" className="mb-3 text-sm text-doubt">
                  {listError.message}
                </p>
              )}
              {documents.data && (
                <DocumentList
                  docs={documents.data}
                  onDelete={remove.mutate}
                  onAddSample={addSample.mutate}
                />
              )}
            </div>
          </>
        )}
      </section>
    </main>
  );
}
