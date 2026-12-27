# DocLens

Ask a question about a PDF and get an answer you can check: DocLens shows the place on the page the answer came from, and warns you when that evidence doesn't hold up.

![The reading screen of DocLens. The open answer, 120, is checked and marked in yellow in the table it came from. An earlier answer is marked doubtful.](docs/images/workspace.png)

DocLens reads documents the way a person does, by looking at the pages. It searches images of the pages and gives those images to a vision model, so tables, charts and scans need no text extraction and no OCR. This is a B.Tech final-year project and runs entirely on free API plans.

## How it works

```mermaid
flowchart LR
    subgraph prep ["Once per PDF"]
        pdf[/"PDF"/] --> pages["Page images, 150 DPI"] --> embed["Jina v4 page vectors"] --> index[("FAISS index and page vectors")]
    end
    subgraph find ["Find the pages (images only)"]
        question([Question]) --> qvec["Jina v4 question vector"] --> top20["FAISS: top 20 pages"] --> rerank["MaxSim rerank: top 3 pages"]
    end
    index --> top20
    rerank --> model["Vision model reads 3 page images"] --> found{"Answer found?"}
    found -->|No| notfound([Not in the document])
    subgraph check ["Check the answer (PDF text layer, only now)"]
        quote{"Quote on the page?"} -->|Yes| row{"Right row and period?"}
    end
    found -->|Yes| quote
    quote -->|No| doubt([Doubtful, with the reason])
    quote -->|Scan or picture| look([Check by eye])
    row -->|No| doubt
    row -->|Yes| good([Checked, highlighted on the page])
```

1. **Index.** Each page becomes an image, and Jina Embeddings v4 turns it into one summary vector and several hundred detail vectors.
2. **Search.** FAISS compares summary vectors to shortlist 20 pages. MaxSim then compares every word of the question with the detail vectors and keeps the best 3 pages.
3. **Answer.** A vision model on Groq (`qwen/qwen3.8-27b`) sees those 3 page images and must reply with an answer, a page number and an exact quote.
4. **Check.** Only after the answer exists does DocLens open the PDF's own text layer. It checks that the quote is on the page, that a label and its number are in the same table row, and that the year or quarter matches the question.

The text layer is never used for search and never shown to the model.

## Results so far

Measured on 22 questions about three PDFs: a 5-page sample, an Infosys research report and the "Attention Is All You Need" paper. 18 have an answer in the document and 4 do not. The questions were drafted with an AI assistant and their expected answers checked against the PDFs; a teammate's review is still to come.

**Finding the right page** (18 answerable questions)

| | clip-v2 | v4, one vector | v4 + MaxSim (DocLens) | Random order |
|---|---|---|---|---|
| Right page first | 9 of 18 | 11 of 18 | **15 of 18** | 17% |
| Right page in the top 3 | 15 of 18 | 16 of 18 | **18 of 18** | 46% |

**Answering:** 17 of 22 answers were right. The search had found the right page for every question that has one, so the errors came from the model's reading: three misread numbers, and two answers to questions the document does not answer. That is why the checks exist.

**Checking:** on 20 newer questions, asked after the first version of the checks was fixed, 14 answers were right and 6 wrong. That version warned about 5 of the 6 and raised no false alarm. Only checking that the quote exists would have caught 1. The current version warned about all 6, but it was improved after seeing 14 of these answers; on the 6 that came later it caught the only wrong one. All of these numbers are small.

**Against keyword search:** on these three PDFs, which all have a clean text layer, plain BM25 keyword search is as good as DocLens (16 of 18 right pages first, against 15). The image approach pays off when there is no text layer, and in a large collection (see the benchmark below):

**On scan-like pages** (33 answerable questions, including 15 newer ones; every page made grey, tilted, blurred and noisy)

| | DocLens, clean pages | DocLens, scan-like pages | Keyword search on a scan (no text, so chance) |
|---|---|---|---|
| Right page first | 28 of 33 | **29 of 33** | 16% |
| Right page in the top 3 | 33 of 33 | **33 of 33** | 44% |

These are simulated scans, only the page search was measured, and we did not compare against running OCR first.

**On a public benchmark:** [ViDoRe V3](https://huggingface.co/datasets/vidore/vidore_v3_computer_science), computer science part, English: 215 questions, each searched among 1,360 textbook pages.

| | Keyword search on OCR text | v4, one vector | v4 + MaxSim (DocLens) |
|---|---|---|---|
| nDCG@10 (the benchmark's main score) | 0.634 | 0.692 | **0.750** |
| A relevant page in the top 3 | 192 of 215 | 194 of 215 | **207 of 215** |

DocLens beats keyword search by 0.116 (95% range 0.081 to 0.151). The OCR text comes with the benchmark. The [paper](https://arxiv.org/abs/2601.08620) reports 0.647 for BM25 and 0.742 for Jina v4 on the same questions, so our numbers are in line. This ran on Kaggle with the model's open weights, whose vectors match the API's (cosine 0.9996 or higher). It measures only the page search, on one subject.

The full tables are in [eval/results](eval/results), and [eval/README.md](eval/README.md) explains how each number is measured.

## Run it

You need Python 3.11, Node.js (built and tested with version 24), and two free API keys: [Jina](https://jina.ai) and [Groq](https://console.groq.com).

```powershell
# from the project folder
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy backend\.env.example backend\.env      # then put your two keys in backend\.env
uvicorn backend.app.main:app --port 8000
```

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev                                 # opens on http://localhost:8080
```

Add a PDF (up to 50 pages and 50 MB), or start with the built-in sample. The free Groq plan allows about one question a minute and about 30 a day; the app shows the wait and remembers answers it already has. While reading a document, press `?` for the keyboard shortcuts.

There is also a command line:

```powershell
python -m backend.app.ask backend\data\vision_rag_5_page_test_document.pdf "How many employees work in South India?"
```

### Show it to someone else

A [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) gives the running app a temporary public address. Leave `VITE_API_URL` empty in `frontend/.env`, start both servers, then run:

```powershell
cloudflared tunnel --url http://localhost:8080
```

Anyone with the address can add and delete documents and use up your free API limits, so close the tunnel when the demo ends.

## Tests

```powershell
python -m pytest backend/tests -q           # makes no API calls
cd frontend
npm test
npm run typecheck
npm run lint
```

## Limits

- "Checked" means the quote is on the page, in one row, for the right period. It does not prove the answer is right.
- Quotes from scans and from pictures can't be checked automatically. DocLens says so and asks you to look.
- Your PDF stays on your computer, but page images go to Jina and Groq. Don't use it for confidential documents.
- Each question is about one document, and the model sees at most three pages of it.
- The app has no user accounts. It is meant to run on your own computer.

## What is where

| Folder | Contents |
|---|---|
| `backend/app` | The API, search, answering, checks and evaluation commands |
| `backend/tests` | Backend tests |
| `frontend/src` | The web app (React, TanStack Start, Tailwind CSS) |
| `eval` | Questions, saved answers, results and the Kaggle notebook |
| `docs` | Screenshot and [demo script](docs/demo.md) |
