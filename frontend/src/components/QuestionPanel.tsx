import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { SAMPLE_FILENAME, askQuestion } from "@/lib/api";
import type { Doc, Question } from "@/lib/api";
import { documentsQuery, questionsQuery } from "@/lib/queries";
import { SAMPLE_QUESTIONS } from "@/lib/sample";

import { Glyph } from "./Glyph";
import { QuestionBox } from "./QuestionBox";
import { QuestionCard } from "./QuestionCard";

interface Props {
  doc: Doc;
  questions: Question[];
  /** True until the saved questions have arrived. */
  loading: boolean;
  /** Problem while loading the questions, if any. */
  loadError: string | null;
  selectedId: string | undefined;
  onSelect: (question: Question) => void;
  onOpenCitation: (questionId: string, page: number) => void;
  onAsked: () => void;
}

/** Every question from oldest to newest, and the box to ask the next one. */
export function QuestionPanel(props: Props) {
  const { doc, questions, loading, loadError, selectedId } = props;
  const { onSelect, onOpenCitation, onAsked } = props;
  const queryClient = useQueryClient();
  const end = useRef<HTMLDivElement>(null);

  const ask = useMutation({
    mutationFn: (question: string) => askQuestion(doc.doc_id, question),
    onSuccess: (added) => {
      onAsked();
      // Show the new question at once instead of waiting for the next fetch of the list.
      queryClient.setQueryData(questionsQuery(doc.doc_id).queryKey, (old) => [
        ...(old ?? []),
        added,
      ]);
      // The sidebar shows how many questions each document has.
      void queryClient.invalidateQueries({ queryKey: documentsQuery.queryKey, exact: true });
    },
  });

  // Keep the newest question in view, like the last line of a growing page.
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [questions.length]);

  const error = ask.error?.message ?? loadError;
  const asked = questions.map((question) => question.question);
  const ideas =
    doc.filename === SAMPLE_FILENAME ? SAMPLE_QUESTIONS.filter((q) => !asked.includes(q)) : [];

  return (
    <section aria-label="Questions" className="flex min-h-0 min-w-0 flex-1 flex-col">
      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto px-1 pt-1 pb-4">
        {questions.length === 0 && !loading && !loadError && (
          <div className="px-4 pt-6">
            <h2 className="heading text-3xl">Ask about this document</h2>
            <p className="mt-3 text-[17px] text-slate">
              Specific questions work best: a figure, a name, a date, a row in a table.
            </p>
          </div>
        )}
        {questions.map((question) => (
          <QuestionCard
            key={question.id}
            question={question}
            pageCount={doc.page_count}
            selected={question.id === selectedId}
            onSelect={() => onSelect(question)}
            onOpenPage={(page) => onOpenCitation(question.id, page)}
            onAskAgain={() => ask.mutate(question.question)}
          />
        ))}
        <div ref={end} />
      </div>

      {error && (
        <p role="alert" className="px-4 py-2 text-[15px] font-medium text-doubt">
          {error}
        </p>
      )}
      {ideas.length > 0 && (
        <ul aria-label="Questions to try" className="pb-2">
          {ideas.map((idea) => (
            <li key={idea}>
              <button
                type="button"
                onClick={() => ask.mutate(idea)}
                className="flex w-full items-center gap-2.5 rounded-control px-4 py-1.5 text-left text-[15px] font-medium text-pen hover:bg-pen-tint"
              >
                <Glyph name="plus" />
                {idea}
              </button>
            </li>
          ))}
        </ul>
      )}
      <QuestionBox onAsk={ask.mutate} />
    </section>
  );
}
