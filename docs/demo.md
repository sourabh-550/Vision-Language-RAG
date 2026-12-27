# Demo script (about 4 minutes)

For whoever presents DocLens, live or in a recorded video.

## The day before

1. Ask questions 1 and 2 below once in the app. Their answers are then saved and appear at once in the demo.
2. Choose one new question for the live part and check its answer in the PDF. Don't ask it in the app yet.
3. Look at console.groq.com → Usage. Leave at least 20,000 of the 200,000 daily tokens free.
4. Record the whole demo once, as a backup for a slow network or a used-up limit.

## Before you start

- Start the backend and the frontend (see the [README](../README.md)) and open http://localhost:8080.
- Don't edit the settings, the model or the checks after the day before: saved answers are only used while these stay the same.
- Close other tabs and set the browser zoom so the page is readable from the back of the room.

## The demo

| Time | Do | Say |
|---|---|---|
| 0:00 | Show the top of the home page, where a real saved answer is replayed | "DocLens answers questions about a PDF from images of its pages, and then checks its own answer." |
| 0:20 | Drop in a short PDF (2 to 5 pages) and show the pages being read | "Each page becomes an image. There is no OCR." |
| 0:50 | Open the sample report. Ask **1. How many employees work in South India?** | "120. The strip is cut from the real page, and the label and the number are marked in the same row." |
| 1:30 | Click the strip, then press **f** to see the whole page | "It zooms in on the same evidence on the real page, so you can check it yourself." |
| 1:50 | Open "How the page was found" | "Each line is a page. FAISS makes the first ranking on the left, and MaxSim looks at the details and decides the final order on the right." |
| 2:15 | Ask **2. What was SmartRetail's revenue in FY 2022?** | "The model says 1600 and even gives a quote. But 1600 isn't on that page, so DocLens warns. The chart says 1,800." |
| 3:00 | Ask your new question | "This one is live. The free plan allows about one question a minute, and the app shows the wait." |
| 3:40 | Go back to the home page and click "Test results" | "Each dot is one question. The right page was among the three for all 33 questions that have an answer. On 20 newer questions 14 answers were right, and the first version of the checks warned about 5 of the 6 wrong ones without a false alarm." |

Question 2 is the most important moment: it shows why the checks exist.

## If something goes wrong

| What you see | What to do |
|---|---|
| "DocLens can't reach its server." | Start the backend; the page recovers by itself |
| A long wait on the live question | Keep talking about the checks, or show the backup video |
| The daily limit is used up | Use only the saved questions |
| The live answer is wrong | Say so and show what the checks said. The system is right about 3 times in 4 |

## Likely question: "Isn't this just keyword search?"

On clean PDFs, keyword search finds the right page equally well: 16 of 18, against 15 for DocLens. On a scan there is no text to search. We made our pages look like scans, and DocLens still had the right page in its top three for all 33 questions. (These were simulated scans, and we measured the page search, not the answers.) In a large collection images win: on the public benchmark ViDoRe V3 (215 questions, 1,360 textbook pages), DocLens scored 0.750 and keyword search on OCR text 0.634, and a relevant page was in the top three for 207 questions against 192. DocLens also reads charts and checks its answers.
