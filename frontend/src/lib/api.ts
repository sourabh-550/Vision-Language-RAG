// Every call to the DocLens backend lives in this file, so no other file builds a URL.

export type DocStatus = "indexing" | "ready" | "failed";

export interface Doc {
  doc_id: string;
  filename: string;
  page_count: number;
  size_bytes: number;
  status: DocStatus;
  stage: "queued" | "rendering" | "embedding" | null;
  pages_done: number;
  error: string | null;
  created_at: string;
  question_count: number;
}

export type Verdict = "confirmed" | "partly" | "look" | "doubtful" | "not_found";

/** x0, y0, x1, y1 as shares of the page, 0..1 */
export type Box = [number, number, number, number];

export interface Citation {
  page: number;
  quote: string;
  status: "ok" | "not_on_page" | "wrong_row" | "wrong_period" | "by_eye";
  reason: string | null;
  boxes: Box[];
}

export interface Ranked {
  page: number;
  rank: number;
  first_rank: number;
  maxsim: number;
  cosine: number;
}

export interface Result {
  found: boolean;
  answer: string;
  note: string | null;
  verdict: Verdict;
  citations: Citation[];
  pages_sent: number[];
  ranking: Ranked[];
  model: string;
  seconds: number;
  wait_seconds: number;
  tokens: number;
  retried: boolean;
  cached: boolean;
}

export interface Question {
  id: string;
  doc_id: string;
  question: string;
  status: "queued" | "searching" | "waiting" | "reading" | "checking" | "done" | "failed";
  result: Result | null;
  error: string | null;
  created_at: string;
  finished_at: string | null;
  wait_seconds: number;
  ahead: number;
}

export interface Health {
  status: string;
  message: string;
  max_pages: number;
  max_mb: number;
}

/** The backend's built-in sample report; the app offers example questions for it. */
export const SAMPLE_FILENAME = "vision_rag_5_page_test_document.pdf";

/** Thrown for every failed call. `unreachable` means the server did not answer at all. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly unreachable = false,
  ) {
    super(message);
  }
}

// Empty means "the address this page came from": Vite then passes /api on to the backend
// (see vite.config.ts), so a demo needs only one public address.
const BASE_URL = import.meta.env.VITE_API_URL ?? "";

async function send<T>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method };
  if (body instanceof FormData) {
    init.body = body; // the browser sets the multipart header itself
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }

  let response: Response;
  try {
    response = await fetch(BASE_URL + path, init);
  } catch {
    throw new ApiError("DocLens can't reach its server.", true);
  }

  if (!response.ok) {
    // Errors arrive as { "detail": "message for the user" }.
    const problem = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = typeof problem?.detail === "string" ? problem.detail : null;
    throw new ApiError(detail ?? `The server answered with an error (${response.status}).`);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const getHealth = () => send<Health>("GET", "/api/health");

export const listDocuments = () => send<Doc[]>("GET", "/api/documents");

export function uploadDocument(file: File) {
  const form = new FormData();
  form.append("file", file);
  return send<Doc>("POST", "/api/documents", form);
}

export const addSampleDocument = () => send<Doc>("POST", "/api/documents/sample");

export const getDocument = (docId: string) => send<Doc>("GET", `/api/documents/${docId}`);

export const deleteDocument = (docId: string) => send<void>("DELETE", `/api/documents/${docId}`);

export const listQuestions = (docId: string) =>
  send<Question[]>("GET", `/api/documents/${docId}/questions`);

export const askQuestion = (docId: string, question: string) =>
  send<Question>("POST", `/api/documents/${docId}/questions`, { question });

export const getQuestion = (id: string) => send<Question>("GET", `/api/questions/${id}`);

/** Address of a page image; pass `width` for a small version. 404 until the page is rendered. */
export function pageImageUrl(docId: string, page: number, width?: number): string {
  const size = width ? `?width=${width}` : "";
  return `${BASE_URL}/api/documents/${docId}/pages/${page}${size}`;
}
