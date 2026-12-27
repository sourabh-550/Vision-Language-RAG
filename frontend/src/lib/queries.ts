// What to fetch and when to fetch it again. Components only say which data they need.
import { queryOptions, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";

import { ApiError, getDocument, getHealth, getQuestion, listDocuments, listQuestions } from "./api";
import type { Question } from "./api";

/** Ask again every second while something is running, and stop when nothing is. */
const POLL_MS = 1000;

/** While the server does not answer, try it this often, so the page comes back by itself. */
const DOWN_MS = 3000;

/** How long to wait before fetching again, or false for "no need to". */
export function nextFetch(error: Error | null, running: boolean): number | false {
  if (error instanceof ApiError && error.unreachable) return DOWN_MS;
  return running ? POLL_MS : false;
}

export const healthQuery = queryOptions({
  queryKey: ["health"],
  queryFn: getHealth,
  refetchInterval: (query) => nextFetch(query.state.error, false),
});

export const documentsQuery = queryOptions({
  queryKey: ["documents"],
  queryFn: listDocuments,
  refetchInterval: ({ state }) =>
    nextFetch(state.error, state.data?.some((doc) => doc.status === "indexing") ?? false),
});

export const documentQuery = (docId: string) =>
  queryOptions({
    queryKey: ["documents", docId],
    queryFn: () => getDocument(docId),
    refetchInterval: ({ state }) => nextFetch(state.error, state.data?.status === "indexing"),
  });

export const questionsQuery = (docId: string) =>
  queryOptions({
    queryKey: ["questions", docId],
    queryFn: () => listQuestions(docId),
    refetchInterval: ({ state }) => nextFetch(state.error, false),
  });

export function isRunning(question: Question): boolean {
  return question.status !== "done" && question.status !== "failed";
}

/**
 * Follows one unfinished question. Only that question is fetched each second, not the
 * whole list; when it finishes, the list is fetched once more so everything agrees.
 */
export function useLiveQuestion(question: Question): Question {
  const queryClient = useQueryClient();
  const running = isRunning(question);
  const { data } = useQuery({
    queryKey: ["question", question.id],
    queryFn: () => getQuestion(question.id),
    initialData: question,
    enabled: running,
    refetchInterval: running ? POLL_MS : false,
  });
  const justFinished = running && !isRunning(data);

  useEffect(() => {
    if (justFinished) {
      void queryClient.invalidateQueries({ queryKey: ["questions", question.doc_id] });
    }
  }, [justFinished, queryClient, question.doc_id]);

  return running ? data : question;
}
