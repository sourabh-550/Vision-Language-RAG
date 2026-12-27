"""
probe_boxes.py
--------------
One-off probe: can the answer model point to a quote on a page image?

Quotes on scans and in pictures have no text layer, so locate.py can't place a
highlight there. Before building on boxes from the model, this measures them on
quotes whose true place is known (from the text layer, after the answers were
saved): the same quotes on the clean page and on its scan-like copy.

Decision rule, written before the first run: use the model's boxes only if at
least 80% of them, on clean and on scan-like pages separately, cover half of
the true place without being more than 10 times its size.

Only the page image and the model's own earlier quote are sent, never text from
the text layer. About 2,300 Groq tokens per call. Run from the repo root, after
`python -m backend.app.eval_scans` has made the scan-like pages:
    python -m backend.scripts.probe_boxes --dry-run
    python -m backend.scripts.probe_boxes
"""

import argparse
import json
import math
import sys
from pathlib import Path

from backend.app.answer import GroqPacer, estimate_input_tokens, groq_daily_limit_message, image_data_uri
from backend.app.config import print_utf8, require
from backend.app.doc_store import load_store
from backend.app.eval_answers import read_checkpoint
from backend.app.eval_checks import SETS, area, overlap
from backend.app.eval_retry import saved_reply
from backend.app.eval_scans import SCAN, SCANS_DIR
from backend.app.eval_set import PDF_DIRS, load_eval_set
from backend.app.ratelimit import RetryAfterTooLongError, request_with_retry
from backend.app.verify import OK, check_answer

PER_PDF = 3  # quotes per document, in question order
MIN_COVERED, MAX_TIMES_LARGER, NEEDED = 0.5, 10, 0.8
MAX_OUTPUT = 100
SCHEMA = {"name": "place", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["visible", "x0", "y0", "x1", "y1"],
    "properties": {"visible": {"type": "boolean"}, **{k: {"type": "integer"} for k in ("x0", "y0", "x1", "y1")}}}}


def tilted(box, degrees: float, width: int, height: int) -> tuple:
    """The box around *box* (shares of the page) after PIL turned the page image by *degrees*."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    points = []
    for x in (box[0], box[2]):
        for y in (box[1], box[3]):
            dx, dy = (x - 0.5) * width, (y - 0.5) * height
            points.append((0.5 + (c * dx + s * dy) / width, 0.5 + (c * dy - s * dx) / height))
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def find_quotes() -> list[dict]:
    """The first PER_PDF quotes per document that passed every check and have one highlight box."""
    found: dict[str, list[dict]] = {}
    for _, questions, checkpoint in SETS:
        eval_set, records = load_eval_set(questions, pdf_dirs=PDF_DIRS), read_checkpoint(checkpoint)[1]
        for q in eval_set.questions:
            record, rows = records.get(q.id), found.setdefault(q.pdf, [])
            if not record or record["status"] != "answered" or len(rows) == PER_PDF:
                continue
            checked = check_answer(q.question, saved_reply(record), eval_set.pdfs[q.pdf].path)
            good = [c for c in checked.citations if c.status == OK and len(c.boxes) == 1]
            if good:
                rows.append({"id": q.id, "doc_id": record["doc_id"], "page": good[0].page, "quote": good[0].quote, "box": good[0].boxes[0]})
    return [row for rows in found.values() for row in rows]


def ask_place(image: Path, quote: str, pacer: GroqPacer) -> tuple[dict, int]:
    """Ask where *quote* is on *image*; return the reply and the tokens used."""
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_data_uri(image)}},
        {"type": "text", "text": f'Find this text on the page: "{quote}". Return the box around it as whole numbers from 0 to 1000: '
                                 "x0 and x1 are left and right as shares of the page width, y0 and y1 are top and bottom as shares "
                                 "of the page height. If the text is not on the page, set visible to false and all numbers to 0."}]}]
    tokens = estimate_input_tokens(messages)
    payload = {"model": require("GROQ_VLM_MODEL"), "messages": messages, "temperature": 0, "max_completion_tokens": MAX_OUTPUT,
               "reasoning_effort": "none", "response_format": {"type": "json_schema", "json_schema": SCHEMA}}
    response = request_with_retry("POST", require("GROQ_API_URL").rstrip("/") + "/chat/completions",
                                  {"Authorization": f"Bearer {require('GROQ_API_KEY')}"}, payload, service="Groq",
                                  before_try=lambda: pacer.acquire(tokens, tokens + MAX_OUTPUT))
    used = response.json()["usage"]["total_tokens"]
    pacer.record(tokens, max(tokens, used))
    return json.loads(response.json()["choices"][0]["message"]["content"]), used


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the model's boxes against known places.")
    parser.add_argument("--dry-run", action="store_true", help="list the quotes, no Groq calls")
    args = parser.parse_args()
    print_utf8()
    quotes = find_quotes()
    print(f"{len(quotes)} quotes, {2 * len(quotes)} calls, about {2 * len(quotes) * 2300:,} Groq tokens")
    if args.dry_run:
        for q in quotes:
            print(f"  {q['id']} p{q['page']} {q['quote']!r} {[round(v, 3) for v in q['box']]}")
        return 0
    pacer, total = GroqPacer.from_config(), 0
    good = {"clean": 0, "scan": 0}
    for q in quotes:
        store = load_store(q["doc_id"])
        tilt = SCAN["tilt_degrees"] * (1 if q["page"] % 2 else -1)
        for kind in good:
            image = store.page_image(q["page"]) if kind == "clean" else SCANS_DIR / q["doc_id"] / f"page_{q['page']}.png"
            truth = q["box"] if kind == "clean" else tilted(q["box"], tilt, 1241, 1754)
            try:
                reply, used = ask_place(image, q["quote"], pacer)
            except RetryAfterTooLongError as e:
                print(groq_daily_limit_message(e.body, e.retry_after) or e, file=sys.stderr)
                return 1
            total += used
            box = tuple(reply[k] / 1000 for k in ("x0", "y0", "x1", "y1"))
            covered, times = overlap(box, truth) / area(truth), area(box) / area(truth)
            ok = covered >= MIN_COVERED and times <= MAX_TIMES_LARGER
            good[kind] += ok
            print(f"{q['id']} {kind:5} {'ok ' if ok else 'BAD'} covers {covered:4.0%}, {times:4.1f}x the size; "
                  f"true {[round(v, 3) for v in truth]} model {list(box)}")
    for kind, n in good.items():
        print(f"{kind}: {n} of {len(quotes)} usable")
    print(f"{total:,} tokens. Rule: at least {NEEDED:.0%} on both -> "
          f"{'USE the boxes' if all(n >= NEEDED * len(quotes) for n in good.values()) else 'do NOT use the boxes'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
