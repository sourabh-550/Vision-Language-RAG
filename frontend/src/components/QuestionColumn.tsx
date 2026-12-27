import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { askQuestion } from "@/lib/api";
import type { Doc, Question } from "@/lib/api";
import { questionsQuery } from "@/lib/queries";

import { EmptyQuestions } from "./EmptyQuestions";
import { QuestionBlock } from "./QuestionBlock";
import { QuestionBox } from "./QuestionBox";

interface Props {
  doc: Doc;
  questions: Question[];
  /** Problem while loading the questions, if any. */
  loadError: string | null;
  selectedId: string | undefined;
  onOpenCitation: (questionId: string, page: number) => void;
  onAsked: () => void;
}

/** The left column: every question from oldest to newest, and the box to ask the next one. */
export function QuestionColumn({
  doc,
  questions,
  loadError,
  selectedId,
  onOpenCitation,
  onAsked,
}: Props) {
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
    },
  });

  // Keep the newest question in view, like the last line of a growing page.
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [questions.length]);

  const error = ask.error?.message ?? loadError;

  return (
    <section aria-label="Questions" className="flex min-h-0 min-w-0 flex-1 flex-col bg-panel">
      <div className="min-h-0 flex-1 overflow-y-auto">
        {questions.length === 0 && !loadError && (
          <EmptyQuestions filename={doc.filename} onAsk={ask.mutate} />
        )}
        {questions.map((question) => (
          <QuestionBlock
            key={question.id}
            question={question}
            pageCount={doc.page_count}
            selected={question.id === selectedId}
            onOpenPage={(page) => onOpenCitation(question.id, page)}
            onAskAgain={() => ask.mutate(question.question)}
          />
        ))}
        <div ref={end} />
      </div>
      {error && (
        <p role="alert" className="border-t border-rule px-5 py-2 text-sm text-doubt">
          {error}
        </p>
      )}
      <QuestionBox onAsk={ask.mutate} />
    </section>
  );
}
