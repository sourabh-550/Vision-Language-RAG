import { useQuery } from "@tanstack/react-query";
import { Link, createFileRoute } from "@tanstack/react-router";

import { Button } from "@/components/Button";
import { ChoosePdf } from "@/components/ChoosePdf";
import { ServerDown } from "@/components/ServerDown";
import { WordMark } from "@/components/WordMark";
import { Demo } from "@/components/home/Demo";
import { DocumentCard } from "@/components/home/DocumentCard";
import { DropAnywhere } from "@/components/home/DropAnywhere";
import { HowItWorks } from "@/components/home/HowItWorks";
import { Results } from "@/components/home/Results";
import { ApiError, SAMPLE_FILENAME } from "@/lib/api";
import { useLibrary } from "@/lib/library";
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

const links = [
  { href: "#documents", label: "Your documents" },
  { href: "#how", label: "How it works" },
  { href: "#results", label: "Test results" },
];

/**
 * Screen 1: what DocLens does, shown with a real answer, and the documents to open.
 * The data is fetched in the browser (not while the page is built on the web server),
 * because the DocLens server runs on the user's own computer.
 */
function Library() {
  const health = useQuery(healthQuery);
  const documents = useQuery(documentsQuery);
  const { upload, addSample, remove } = useLibrary(() =>
    document.getElementById("documents")?.scrollIntoView(),
  );

  const unreachable = documents.error instanceof ApiError && documents.error.unreachable;
  const listError = documents.error ?? addSample.error ?? remove.error;
  const docs = documents.data ?? [];
  const sample = docs.find((doc) => doc.filename === SAMPLE_FILENAME);

  return (
    <>
      <DropAnywhere onFile={upload.mutate} />
      <header className="sticky top-0 z-30 bg-canvas">
        <div className="mx-auto flex h-18 max-w-7xl items-center gap-8 px-5 lg:px-10">
          <WordMark />
          <nav aria-label="On this page" className="hidden gap-1 md:flex">
            {links.map((link) => (
              <a
                key={link.href}
                href={link.href}
                className="rounded-control px-3 py-1.5 font-medium text-slate hover:bg-pen-tint hover:text-pen-deep"
              >
                {link.label}
              </a>
            ))}
          </nav>
          <div className="ml-auto">
            <ChoosePdf look="outline" onFile={upload.mutate} busy={upload.isPending} />
          </div>
        </div>
      </header>

      <main>
        <section className="mx-auto grid max-w-7xl gap-12 px-5 pt-8 lg:grid-cols-[minmax(0,6fr)_minmax(0,7fr)] lg:gap-14 lg:px-10 lg:pt-12">
          <div className="lg:pt-10">
            <h1 className="heading text-5xl leading-[1.02] sm:text-6xl xl:text-7xl">
              Ask a PDF. See where the answer is printed.
            </h1>
            <p className="mt-6 max-w-[46ch] text-xl leading-relaxed text-slate">
              DocLens reads the pages as pictures, answers your question, then checks its own answer
              on the page. If it can't find the proof, it says so.
            </p>
            <div className="mt-8 flex flex-wrap items-center gap-x-6 gap-y-4">
              <ChoosePdf
                className="px-6 py-3 text-lg"
                onFile={upload.mutate}
                busy={upload.isPending}
              />
              {sample && (
                <Link
                  to="/d/$docId"
                  params={{ docId: sample.doc_id }}
                  className="rounded-control text-lg font-semibold text-pen underline decoration-pen/35 underline-offset-4 hover:decoration-pen"
                >
                  Open the sample report
                </Link>
              )}
              {documents.data && !sample && (
                <Button look="text" className="text-lg" onClick={() => addSample.mutate()}>
                  Try the sample report
                </Button>
              )}
            </div>
            {upload.error && (
              <p role="alert" className="mt-4 font-medium text-doubt">
                {upload.error.message}
              </p>
            )}
            <p className="mt-5 max-w-[52ch] text-[15px] leading-relaxed text-slate">
              Or drop a PDF anywhere on this page.
              {health.data &&
                ` Up to ${health.data.max_pages} pages and ${health.data.max_mb} MB.`}{" "}
              Files stay on this computer; page images are sent to Jina and Groq to be read.
            </p>
          </div>
          <Demo />
        </section>

        <section
          id="documents"
          aria-labelledby="documents-title"
          className="mx-auto max-w-7xl px-5 pt-24 lg:px-10"
        >
          <h2 id="documents-title" className="heading text-4xl">
            Your documents
          </h2>
          <div className="mt-7">
            {unreachable ? (
              <ServerDown
                onRetry={() => {
                  void health.refetch();
                  void documents.refetch();
                }}
              />
            ) : (
              <>
                {documents.isPending && <p className="text-slate">Loading your documents</p>}
                {listError && (
                  <p role="alert" className="mb-5 font-medium text-doubt">
                    {listError.message}
                  </p>
                )}
                {documents.data && docs.length === 0 && (
                  <p className="max-w-[50ch] text-lg text-slate">
                    No documents yet. Choose a PDF, or start with the sample report to see how it
                    works.
                  </p>
                )}
                <ul className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,280px),1fr))] gap-6">
                  {docs.map((doc) => (
                    <DocumentCard
                      key={doc.doc_id}
                      doc={doc}
                      onDelete={() => remove.mutate(doc.doc_id)}
                    />
                  ))}
                </ul>
              </>
            )}
          </div>
        </section>

        <HowItWorks />
        <Results />
      </main>

      <footer className="bg-ink text-tint">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 border-t border-paper/20 px-5 py-8 lg:px-10">
          <p>DocLens is a B.Tech final-year project.</p>
          <p>Pages are searched with Jina Embeddings v4 and read by a Qwen vision model on Groq.</p>
        </div>
      </footer>
    </>
  );
}
