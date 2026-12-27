# Evaluation questions

Our own test questions (drafted with an AI assistant) for comparing retrieval (clip-v2, v4 single, v4 + MaxSim) and for scoring Groq's answers.

## Files

| Path | In git | What it is |
|---|---|---|
| `questions.template.json` | yes | The format, with 3 example questions on the sample PDF |
| `questions.json` | yes | The real question set (start by copying the template) |
| `questions_checks.json` | yes | 20 newer questions, used to test the app's own checks fairly (see [The app's checks](#the-apps-checks)). Written by an AI assistant; the team's review is pending. |
| `evidence_boxes.json` | yes | Where each correct answer is printed on its page. Marked by an AI assistant; the team's review is pending. |
| `kaggle/` | yes | The ViDoRe V3 notebook and the vectors it is checked against (see [ViDoRe V3 on Kaggle](#vidore-v3-on-kaggle)). |
| `pdfs/` | **no** | Third-party PDFs (Infosys report, Attention paper). Download them from each `source_url`. |
| `results/` | yes | Retrieval and answer results, one `.json` + `.md` pair per run (see [Results](#results-results-committed) below). |
| `runs/` | yes | Answer checkpoints: every raw Groq answer, so scoring can be rerun for free (see [Answer accuracy](#answer-accuracy-runs-and-results)). |
| `answer_judgments.json` | yes | The team's hand judgments of borderline answers and of unclear quotes (created when the first one is needed). |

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

## Answer accuracy (`runs/` and `results/`)

`python -m backend.app.eval_answers` sends every question through the real pipeline (v4 + MaxSim top 3 pages, then Groq) and scores the answers. It costs Groq tokens: about 6.5K per question, so the 22 questions use about 143K of Groq's 200K rolling daily limit. Check console.groq.com → Usage first.

```powershell
python -m backend.app.eval_answers --dry-run        # no Groq: what the scorer reads from each expected answer, the pages each question sends, the token estimate
python -m backend.app.eval_answers                  # ask every question without a saved answer, then score and save
python -m backend.app.eval_answers --ids infy-08,attn-03   # only these questions
python -m backend.app.eval_answers --rescore        # score the saved answers again: no API calls, no keys
```

Other options: `--checkpoint PATH`, `--judgments PATH`, `--results-dir DIR`, `--no-save`.

**Checkpoint** (`runs/answers_<model>.jsonl`, committed): the first line holds the run's settings (model, top 3 of 20, rerank, temperature, prompt and schema hashes). Each later line is one question, written as soon as its answer arrives:

- the search top 3 and the pages sent
- the checked answer
- every raw attempt, with its problems, Groq's error body for `json_validate_failed`, and `failed_generation` only if that body really contains it
- tokens, time, and the git commit

Resume rules:

- **A rerun skips saved questions.** A question is skipped when its id, question text and PDF hash still match, so a run stopped by the daily limit continues where it stopped.
- **One checkpoint holds one model.** A different model or other settings is refused; pass another `--checkpoint`.
- **Editing `expected_answer` or `expected_pages` never needs Groq.** Run `--rescore`.

**Scoring rule `answers-v1`.** Parts of `expected_answer` in parentheses are optional (context, or the same value another way). The rest is the core.

| Core | Correct | Borderline (a person decides) | Wrong |
|---|---|---|---|
| numbers | every core number is in the answer: exactly, after commas and scale words (`1,450 crore` = `1450`, `INR 7,775 Cr` = `INR 77,750 Mn`), or rounded with ≥ 3 significant digits (`18.37%` → `18.4%`) | rounded more coarsely (`24.9` → `25`); more precise than expected (`18.4%` → `18.37%`); `%` missing; the power of ten missing; more than 3 other numbers | a number missing; a different currency, scale word, unit or time unit |
| words (no numbers) | all core words present (`Mask` in `The Mask (opt.) step`) | some present | none present |
| unanswerable | `found: false` | | `found: true` |

- Labels are not numbers: `FY 2021`, `Q3FY26`, `Table 3`, `Figure 1`, `Exhibit 4`, `layer 5`.
- Integers in the expected answer count every digit (`1,800` has 4 significant digits), unless it says "about".
- An answerable question answered `found: false` is wrong.

**Judgments** (`answer_judgments.json`, both parts optional):

```json
{
  "answers": {"attn-01": {"answer": "25", "verdict": "correct", "note": "why"}},
  "quotes": [{"id": "attn-03", "page": 4, "quote": "Mask (opt.)", "verdict": "seen", "note": "label in Figure 2"}]
}
```

- **Answers:** `verdict` is `correct` or `wrong`. A judgment applies only while the saved answer text is exactly the same. A new answer makes it stale, and the question goes back to pending.
- **Quotes:** for unclear quotes (see below). They are keyed by question id, page and the exact quote text. `verdict` is:
  - `seen`: visible in a picture on that page;
  - `invented`: not on the page.

  The same rule applies: a judgment counts only while that exact quote is still cited on that page. Otherwise it is listed as stale and the quote stays unclear. A quote judgment for a quote that isn't unclear is listed as unused.
- While any answer is pending, accuracy is shown as a range (all pending wrong → all correct).
- While any answer is pending or any unclear quote is unjudged, the results say "not final". **The results to commit must be final.**

**Citation checks** (after the answer exists; `backend/app/quote_check.py` is the only code that reads the PDF text layer):

1. Is each cited page one of `expected_pages`?
2. Is each quote on the cited page? (rule `quotes-v2`) Both sides drop spaces, line breaks, commas, `%`, brackets and glyphs like `■` (₹). Every number in the quote must be a whole number on the page, so `450` is not found inside `1450`. The quote is then found when it is either:
   - **exact**: a part of the page text, or
   - **fuzzy**: ≥ 12 characters and ≥ 90% similar to some stretch of the page,

   **and**, where it matched, every number and **code word** of the quote is there unchanged and on its own. Code words are words with 2+ capitals (`PAT`, `PBT`, `EBITDA`, `USD`, `CC`) or letters and digits mixed (`Q3FY26`, `FY2020`).
   - "Unchanged" means the small differences fuzzy matching forgives may not fall inside them. `Adjusted PAT 11,028` against the page's `Adjusted PBT 11,028` is 94% similar, but the changed letter is inside `PAT`, so it is not found.
   - "On its own" means the page word doesn't go on with more letters or more digits. `Q3FY2` inside `Q3FY26`, `FY202` inside `FY2020` and `PAT` inside `compatible` are not found, while `INR 48,211` matches the page's `INR48,211`. A number must also be the same whole number there: `21%` matches `21.0%`.
   - Results scored before this rule (no `quote_rule.version` in the results file) used `quotes-v1`, which had no such check.

   Results:
   - **verified**: found on the text layer.
   - **invented**: not found, and the page has no embedded pictures.
   - **unclear (page has pictures)**: not found, but the page has at least one embedded picture of any size, so the quote may be inside it. It counts as neither verified nor invented until a person looks at the page and judges it `seen` or `invented`.
   - **no text layer**: the page has no text layer (a scan).

   Any picture counts, whatever its size: the Attention paper's page 4 diagram covers 1.7% of the page, the same as the Infosys logo, so no area threshold works. The report lists each unclear quote with its question id, page, quote, picture count and coverage.

   Summary counts:
   - **verified by text layer**;
   - **seen by eye**;
   - **invented**, split into automatic and judged;
   - unclear quotes not judged yet;
   - no text layer.

Each scored run writes `results/answers_<YYYYMMDD-HHMMSSZ>.json` and `.md`. They hold:

- commits and uncommitted files, both at answer time and at scoring time; the evaluation's own files don't count
- the model and settings, the rule versions, and the hashes of the question, checkpoint and judgment files
- accuracy overall, per type, per PDF and by the expected page's position among the pages sent
- a verdict table, a citation table and the unclear-quotes table
- a warning list of found answers whose text says the document doesn't have the information (for example "The document does not state…"); verdicts don't change
- retries and Groq tokens

Results are written only when every selected question has a saved answer.

## Keyword search on text (`results/text_baseline_*`)

`python -m backend.app.eval_text_baseline [--questions FILE] [--no-save]` compares DocLens's image search with BM25 keyword search on the PDF's text layer. No API calls.

This is a baseline for the report only. The app never searches text. "BM25, scanned copy" is the same document without a text layer: there is nothing to search, so it is scored as a random page order.

## Scan-like pages (`results/scans_*`)

`python -m backend.app.eval_scans [--no-save]` makes every page image look like an office scan and repeats the page search with all answerable questions from both question files. It uses Jina only (about 418,000 tokens the first time, then cached).

- The scan settings (tilt, blur, noise, light, JPEG quality) are in `SCAN` and in each results file. They were chosen before the first run.
- These are simulated scans. Real ones also have stains, folds, shadows and handwriting.
- Keyword search has nothing to search on a scan and is shown as chance. OCR followed by keyword search was not measured.
- Only the page search is measured, not the answers.

## Sharper pages (`results/dpi_*`)

`python -m backend.app.eval_dpi` renders the pages at 300 DPI instead of the app's 150 and repeats the page search (Jina only, about 418,000 tokens the first time, then cached). It does not measure the answers.

## Asking again after an invented quote (`results/retry_*`)

`python -m backend.app.eval_retry [--dry-run]` asks the model a second time for every saved answer whose quote is not on its page, with the same note the app would send, and compares both answers. The second answers are kept in `runs/retry_*.jsonl`. About 6,500 Groq tokens per question.

Result: 3 of 42 answers qualified, and each time the model repeated the same answer and quote. The app therefore keeps `ANSWER_RETRY=0`.

## The app's checks

`python -m backend.app.eval_checks [--no-save]` runs the app's checks on answers that are already saved, so it costs nothing. For each version of the checks it reports:

- **wrong answers warned about**: marked doubtful;
- **corrected to "not found"**: the model said "found", but its text says the document doesn't have it;
- **false alarms**: right answers marked doubtful or thrown away;
- **highlight covers the printed answer**: a highlight covers at least half of a place in `evidence_boxes.json`.

Which numbers are a fair test:

| | `questions.json` | `questions_checks.json` |
|---|---|---|
| `checks-v1` | no: written after seeing these errors | yes: fixed before these questions were asked |
| `checks-v2` | no | only chk-15 to chk-20, which had no answers when it was written |

To answer the newer questions (about 6.5K Groq tokens each; it continues where it stopped):

```powershell
python -m backend.app.eval_answers --questions eval/questions_checks.json --checkpoint eval/runs/checks_qwen-qwen3.8-27b.jsonl --no-save
```

## ViDoRe V3 on Kaggle

`kaggle/vidore_v3.ipynb` measures retrieval on a public benchmark: two ViDoRe V3 subsets, `computer_science` (1,360 pages) and `finance_en` (2,942 pages), English questions, BM25 against Jina v4 with one vector and with MaxSim. That is too many pages for the free Jina key, so it runs the open-weight model on Kaggle's free GPU.

**Status: `computer_science` finished on 27 December 2026. `finance_en` has not been run.** The results are in `results/vidore_v3_computer_science.json` and `.md`, unedited apart from the file names.

| 215 questions, 1,360 pages | nDCG@10 | nDCG@5 | Recall@5 | hit@3 | Published nDCG@10 |
|---|---|---|---|---|---|
| BM25 on OCR text | 0.634 | 0.612 | 0.540 | 0.893 | 0.647 |
| v4, one vector | 0.692 | 0.660 | 0.572 | 0.902 | - |
| v4 + MaxSim (DocLens) | **0.750** | **0.729** | **0.644** | **0.963** | 0.742 |

- DocLens minus BM25: 95% range +0.081 to +0.151. DocLens minus one vector: +0.036 to +0.081.
- BM25 reads the benchmark's `markdown` column, which its dataset card describes as "Extracted text from the Image using an OCR pipeline". So this compares page search with OCR first, but not the answers of a full OCR pipeline.
- The published numbers are from Table 9 of the ViDoRe V3 paper (arXiv:2601.08620, English queries). Its BM25 is a different program, and its Jina v4 row may not use our top-20 step, so small differences are expected.
- Only 10 questions are about charts, too few to conclude anything about them.

1. On Kaggle, create a notebook and import `vidore_v3.ipynb`. Turn on **GPU T4 x2** and **Internet**.
2. Upload `reference_vectors.npz` as a dataset and add it to the notebook.
3. Run the cells one by one, each only once, until step 5 prints the time left, then use *Save Version* → *Save & Run All (Commit)*: it runs in the background, while an open notebook is stopped when left idle. The notebook first embeds pages of our own sample and compares them with the vectors from the Jina API. If they aren't almost identical (cosine above 0.98) it stops, because its results would not describe our system.
4. Download `vidore_v3_results.json` and `.md` and put them in `eval/results/`.

Run one subset at a time (`SUBSETS` in the settings cell): the results are saved only at the end, so an error late in a long run loses everything. Rename the files after the subset, for example `vidore_v3_computer_science.json`, because every run uses the same names. On a T4 the first pages took about 6.3 seconds each: roughly 2.5 hours for `computer_science` and 5 for `finance_en`.

`python -m backend.scripts.make_kaggle_reference` rebuilds the reference vectors from the cache.
