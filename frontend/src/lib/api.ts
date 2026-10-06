/**
 * DocLens service layer.
 *
 * Everything the UI needs to talk to a backend lives here. Today it returns
 * mock data with artificial latency; swapping to the FastAPI backend means
 * replacing the bodies of these functions with `fetch` calls — no component
 * changes required.
 *
 * Suggested real endpoints:
 *   POST /documents            -> uploadDocument
 *   GET  /documents/:id/status -> pollIndexingStatus
 *   POST /documents/:id/query  -> askQuestion
 */

export type PageBlock =
  | { kind: "heading"; text: string }
  | { kind: "paragraph"; text: string }
  | { kind: "metric"; label: string; value: string; delta?: string }
  | { kind: "row"; cells: string[]; head?: boolean };

/** Region on a page, expressed in percentages of page width/height. */
export interface Region {
  top: number;
  left: number;
  width: number;
  height: number;
}

export interface DocPage {
  number: number;
  title: string;
  blocks: PageBlock[];
}

export interface DocumentMeta {
  id: string;
  filename: string;
  title: string;
  pageCount: number;
  sizeLabel: string;
  indexedAt: string;
  pages: DocPage[];
}

export interface Citation {
  page: number;
  quote: string;
  region: Region;
  confidence: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  createdAt: string;
}

export interface IndexingStatus {
  stage: "reading" | "rendering" | "embedding" | "done";
  label: string;
  progress: number; // 0..100
  pagesIndexed: number;
  pageCount: number;
}

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

/* -------------------------------------------------------------------------- */
/* Mock document                                                              */
/* -------------------------------------------------------------------------- */

const PAGES: DocPage[] = [
  {
    number: 1,
    title: "Cover",
    blocks: [
      { kind: "heading", text: "Northwind Analytics" },
      { kind: "paragraph", text: "Annual Business Review — Fiscal Year 2025" },
      {
        kind: "paragraph",
        text: "Prepared by the Office of the Chief Financial Officer. Distribution limited to the board of directors and executive leadership team.",
      },
      { kind: "paragraph", text: "Issued 14 February 2026 · Document ref. NW-ABR-25" },
    ],
  },
  {
    number: 2,
    title: "Executive summary",
    blocks: [
      { kind: "heading", text: "Executive summary" },
      {
        kind: "paragraph",
        text: "Fiscal 2025 closed ahead of plan across every reporting segment. Total revenue reached $48.2M, an increase of 23% year over year, driven primarily by expansion within the enterprise tier and a full year of contribution from the Meridian acquisition.",
      },
      { kind: "metric", label: "Total revenue", value: "$48.2M", delta: "+23% YoY" },
      { kind: "metric", label: "Gross margin", value: "71.4%", delta: "+180 bps" },
      {
        kind: "paragraph",
        text: "Operating discipline held through the year: headcount grew 11% against 23% revenue growth, and the company reached free-cash-flow breakeven one quarter earlier than the board-approved plan.",
      },
    ],
  },
  {
    number: 3,
    title: "Revenue performance",
    blocks: [
      { kind: "heading", text: "Revenue performance" },
      {
        kind: "paragraph",
        text: "Segment reporting is presented below on a constant-currency basis. Enterprise remains the primary growth engine and now represents just over half of total revenue.",
      },
      { kind: "row", head: true, cells: ["Segment", "FY2024", "FY2025", "Change"] },
      { kind: "row", cells: ["Enterprise", "$18.9M", "$26.1M", "+38%"] },
      { kind: "row", cells: ["Mid-market", "$12.4M", "$14.7M", "+19%"] },
      { kind: "row", cells: ["Self-serve", "$7.9M", "$7.4M", "−6%"] },
      {
        kind: "paragraph",
        text: "Net revenue retention finished the year at 118%, with gross retention of 94%. The self-serve decline is deliberate: pricing changes introduced in Q2 moved 340 accounts up into the mid-market motion.",
      },
    ],
  },
  {
    number: 4,
    title: "Operating costs",
    blocks: [
      { kind: "heading", text: "Operating costs" },
      {
        kind: "paragraph",
        text: "Total operating expense grew to $31.6M from $27.2M. The largest single increase was cloud infrastructure, which rose 41% as inference workloads moved into production.",
      },
      { kind: "metric", label: "Cloud infrastructure", value: "$6.8M", delta: "+41% YoY" },
      { kind: "row", head: true, cells: ["Category", "FY2025", "% of revenue"] },
      { kind: "row", cells: ["Research & development", "$12.9M", "26.8%"] },
      { kind: "row", cells: ["Sales & marketing", "$11.9M", "24.7%"] },
      { kind: "row", cells: ["General & administrative", "$6.8M", "14.1%"] },
      {
        kind: "paragraph",
        text: "A committed-use agreement signed in November is expected to reduce unit compute cost by roughly 18% beginning in the first quarter of fiscal 2026.",
      },
    ],
  },
  {
    number: 5,
    title: "Outlook & risks",
    blocks: [
      { kind: "heading", text: "Outlook and principal risks" },
      {
        kind: "paragraph",
        text: "Management guides to revenue of $58M–$61M for fiscal 2026, representing growth of 20% to 27%. Guidance assumes no further acquisitions and stable foreign-exchange rates.",
      },
      {
        kind: "paragraph",
        text: "Principal risks: concentration among the top ten customers, which account for 29% of recurring revenue; pending renewal of two multi-year enterprise agreements in the second quarter; and continued volatility in compute pricing.",
      },
      { kind: "metric", label: "FY2026 guidance", value: "$58M–$61M", delta: "+20–27%" },
    ],
  },
];

export const MOCK_DOCUMENT: DocumentMeta = {
  id: "doc_nw_abr_25",
  filename: "northwind-annual-review-2025.pdf",
  title: "Northwind Analytics — Annual Business Review FY2025",
  pageCount: PAGES.length,
  sizeLabel: "2.4 MB",
  indexedAt: "just now",
  pages: PAGES,
};

export const SUGGESTED_QUESTIONS: string[] = [
  "What was total revenue and how much did it grow?",
  "Which segment grew fastest, and why did self-serve decline?",
  "How much is being spent on cloud infrastructure?",
  "What are the principal risks called out for next year?",
];

export const SEED_MESSAGES: ChatMessage[] = [
  {
    id: "m1",
    role: "user",
    content: "How did revenue perform this year across segments?",
    createdAt: "10:41",
  },
  {
    id: "m2",
    role: "assistant",
    content:
      "Total revenue reached $48.2M, up 23% year over year. Enterprise led the year at $26.1M (+38%) and now makes up just over half of revenue; mid-market grew 19% to $14.7M. Self-serve fell 6% to $7.4M, which the report attributes to a deliberate Q2 pricing change that moved 340 accounts into the mid-market motion.",
    citations: [
      {
        page: 3,
        quote:
          "Enterprise $18.9M → $26.1M (+38%) · Mid-market $12.4M → $14.7M (+19%) · Self-serve $7.9M → $7.4M (−6%)",
        region: { top: 34, left: 8, width: 84, height: 26 },
        confidence: 0.94,
      },
    ],
    createdAt: "10:41",
  },
];

/* -------------------------------------------------------------------------- */
/* Mock answers                                                               */
/* -------------------------------------------------------------------------- */

interface MockAnswer {
  match: RegExp;
  content: string;
  citations: Citation[];
}

const ANSWERS: MockAnswer[] = [
  {
    match: /revenue|grow|growth|total/i,
    content:
      "Total revenue for fiscal 2025 was $48.2M, an increase of 23% year over year. Gross margin improved 180 basis points to 71.4%, and the company reached free-cash-flow breakeven a quarter ahead of the board-approved plan.",
    citations: [
      {
        page: 2,
        quote:
          "Total revenue reached $48.2M, an increase of 23% year over year, driven primarily by expansion within the enterprise tier.",
        region: { top: 22, left: 8, width: 84, height: 22 },
        confidence: 0.96,
      },
    ],
  },
  {
    match: /segment|enterprise|self-?serve|mid-?market|retention/i,
    content:
      "Enterprise grew fastest at +38% ($18.9M → $26.1M) and is now the largest segment. Self-serve declined 6% to $7.4M, but the report frames this as intentional: pricing changes in Q2 moved 340 accounts up into the mid-market motion. Net revenue retention closed at 118%.",
    citations: [
      {
        page: 3,
        quote:
          "Net revenue retention finished the year at 118%, with gross retention of 94%. The self-serve decline is deliberate.",
        region: { top: 34, left: 8, width: 84, height: 34 },
        confidence: 0.93,
      },
    ],
  },
  {
    match: /cost|spend|cloud|infrastructure|expense|compute|r&d/i,
    content:
      "Operating expense rose to $31.6M from $27.2M. Cloud infrastructure was the largest single increase at $6.8M, up 41% as inference workloads moved into production. A committed-use agreement signed in November should cut unit compute cost by about 18% starting in Q1 FY2026.",
    citations: [
      {
        page: 4,
        quote:
          "Cloud infrastructure $6.8M (+41% YoY) — rose as inference workloads moved into production.",
        region: { top: 26, left: 8, width: 84, height: 24 },
        confidence: 0.91,
      },
    ],
  },
  {
    match: /risk|outlook|guidance|next year|2026|forecast/i,
    content:
      "Management guides to $58M–$61M for fiscal 2026 (20–27% growth), assuming no further acquisitions and stable FX. The principal risks named are customer concentration (top ten customers are 29% of recurring revenue), two multi-year enterprise renewals due in Q2, and continued compute-pricing volatility.",
    citations: [
      {
        page: 5,
        quote:
          "Principal risks: concentration among the top ten customers, which account for 29% of recurring revenue.",
        region: { top: 38, left: 8, width: 84, height: 22 },
        confidence: 0.89,
      },
    ],
  },
];

const FALLBACK: MockAnswer = {
  match: /.*/,
  content:
    "I couldn't find a passage in this document that answers that directly. The report covers revenue performance, operating costs, and the FY2026 outlook — try asking about one of those, and I'll cite the page it came from.",
  citations: [],
};

/* -------------------------------------------------------------------------- */
/* Public API                                                                 */
/* -------------------------------------------------------------------------- */

export async function uploadDocument(file?: File): Promise<DocumentMeta> {
  await wait(400);
  return file ? { ...MOCK_DOCUMENT, filename: file.name } : MOCK_DOCUMENT;
}

/** Emits indexing progress until complete. Replace with SSE/polling later. */
export async function trackIndexing(
  pageCount: number,
  onProgress: (status: IndexingStatus) => void,
): Promise<void> {
  const stages: Array<[IndexingStatus["stage"], string]> = [
    ["reading", "Reading document structure"],
    ["rendering", "Rendering page images"],
    ["embedding", "Building visual + text embeddings"],
  ];

  for (let s = 0; s < stages.length; s++) {
    for (let p = 1; p <= pageCount; p++) {
      await wait(115);
      const done = s * pageCount + p;
      onProgress({
        stage: stages[s]![0],
        label: stages[s]![1],
        progress: Math.round((done / (stages.length * pageCount)) * 100),
        pagesIndexed: p,
        pageCount,
      });
    }
  }

  await wait(250);
  onProgress({
    stage: "done",
    label: "Index ready",
    progress: 100,
    pagesIndexed: pageCount,
    pageCount,
  });
}

export async function askQuestion(question: string): Promise<ChatMessage> {
  await wait(900);
  const answer = ANSWERS.find((a) => a.match.test(question)) ?? FALLBACK;
  return {
    id: `m_${Math.random().toString(36).slice(2, 9)}`,
    role: "assistant",
    content: answer.content,
    citations: answer.citations,
    createdAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
  };
}
