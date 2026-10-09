# Evaluation questions

Hand-written test questions for comparing retrieval (clip-v2, v4 single, v4 + MaxSim) and answers.

## Files

| Path | In git | What it is |
|---|---|---|
| `questions.template.json` | yes | The format, with 3 example questions on the sample PDF |
| `questions.json` | yes | The real question set (start by copying the template) |
| `pdfs/` | **no** | Third-party PDFs (Infosys report, Attention paper). Download them from each `source_url`. |
| `results/` | yes | Retrieval comparison results, one `.json` + `.md` pair per run (see [Results](#results-results-committed) below). |

## Where the PDFs are found

Questions name a PDF by its bare file name (no folders). The loader looks in two folders, in this order:

1. `eval/pdfs/<name>`: third-party PDFs (gitignored)
2. `backend/data/<name>`: the committed sample `vision_rag_5_page_test_document.pdf`

A name found in neither folder is an error, and so is a name found in both, so a stale copy is never used.

## Format

```json
{
  "pdfs": {
    "attention_paper.pdf": {
      "source_url": "https://arxiv.org/pdf/1706.03762",
      "sha256": "<64 hex characters>"
    }
  },
  "questions": [
    {
      "id": "attn-01",
      "pdf": "attention_paper.pdf",
      "question": "...",
      "type": "chart",
      "expected_pages": [3],
      "expected_answer": "...",
      "note": "optional"
    }
  ]
}
```

**`pdfs`**: one entry per PDF, keyed by file name.

- `source_url`: where the file was downloaded from, or `null` for a PDF we made ourselves (the sample).
- `sha256`: the file's SHA-256 hash, which shows whether a re-downloaded file has changed. You don't have to compute it: leave it as `""`, run the check, and the error message prints the real hash to paste in.

**`questions`**: every field is required except `note`.

- `id`: unique; letters, digits, `-` and `_` only. Used in `questions.json`: `sample-01`, `infy-01`, `attn-01`.
- `pdf`: a file name listed under `pdfs`.
- `question`: written the way a user would ask it.
- `type`: what the answer is in:
  - `table`: a table cell or row.
  - `chart`: **any visual element**, such as bar/line/pie charts, diagrams, figures and attention maps. Use it for the Attention paper's architecture diagram and attention visualizations too.
  - `text`: running text (paragraphs, headings, captions).
  - `unanswerable`: the document does not contain the answer.
- `expected_pages`: page numbers starting at 1, as shown by a PDF viewer, e.g. `[2]` or `[4, 5]`. List every page that holds the answer. **Must be `[]` for `unanswerable`.**
- `expected_answer`: a short answer, e.g. `"1,450 crore"`. **Must be `""` for `unanswerable`.**
- `note` (optional): anything useful, e.g. where on the page the answer is.

## Check the file

Run from the repo root. This makes no API calls.

```powershell
python -m backend.app.eval_set                                   # checks eval/questions.json
python -m backend.app.eval_set eval/questions.template.json
```

It prints `OK` with counts per PDF and per type, or lists every problem at once:

- invalid JSON (with line and column)
- missing or unknown fields
- unknown PDF names; PDF files that are missing or found in both folders
- a hash that doesn't match the file
- a file that isn't a readable PDF or is over the 50-page limit
- page numbers out of range or repeated
- duplicate or badly formed ids
- an unknown `type`
- an unanswerable question with pages or answer text, or an answerable one without them

## Results (`results/`, committed)

`python -m backend.app.eval_retrieval` compares page retrieval on every question (Jina only, no Groq):

- **clip-v2**: the `jina-clip-v2` baseline, full-size pages, cosine.
- **v4 single**: Jina v4 single vectors, cosine (FAISS stage 1 only).
- **v4 + MaxSim**: the real pipeline (FAISS top 20, reranked by MaxSim).

Each run writes two files named by its UTC time:

| File | What it holds |
|---|---|
| `retrieval_<YYYYMMDD-HHMMSSZ>.json` | Everything, for the report: git commit, questions-file hash, PDFs (hash, doc_id, pages), models and settings, the summary tables, every question's full page ranking and scores per method, and the Jina tokens used. |
| `retrieval_<YYYYMMDD-HHMMSSZ>.md` | The same tables in Markdown, ready to paste. |

Metrics (answerable questions only), overall, per PDF and per question type:

- **hit@1 / hit@3**: share of questions where **any** expected page is in the top 1 / top 3.
- **MRR**: mean of 1 / (rank of the first expected page).
- **chance**: what a random page order would score, given each question's page count and number of expected pages. In a 5-page PDF, a one-page answer is in a random top 3 60% of the time, so always compare against this column.

Unanswerable questions have no correct page; the `.md` lists each method's top page and score for them, next to the scores on answerable questions.

A rerun costs 0 tokens (every embedding is cached). `--expect-cached --no-save` checks that and writes nothing.
