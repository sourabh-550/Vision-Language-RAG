"""
probe_groq.py
-------------
One-off probe for the Groq vision LLM (First real answer, task 5).

Makes a few real calls and prints what comes back, so the answer module can
be built on facts, not guesses:

  1. The model list: is GROQ_VLM_MODEL there and active?
  2. One page image + a question (call A): answer, usage, rate-limit headers.
  3. The same page shrunk to the Jina max-pixels fit (call B): same token
     cost? Does full size read small table text better?
  4. Thinking on (calls C1 "default", C2 "high") vs. off (call A): token usage.
  5. JSON mode with our answer shape, json_object (D) vs. strict json_schema (E).
  6. Real test: the top 3 search pages for the FY 2021 revenue question.
  7. Real test: the top 3 search pages for a question the document can't answer.

Calls are paced with Groq's own x-ratelimit-*-tokens headers to stay under
the free 8K tokens-per-minute limit, and a 429 waits for ``retry-after``.

Nothing is saved. The API key is never printed.

Run from the repo root:
    python -m backend.scripts.probe_groq
"""

import base64
import io
import json
import re
import sys
import time
from pathlib import Path

import requests
from PIL import Image

from backend.app.config import require
from backend.app.doc_store import index_pdf, load_store
from backend.app.embed_v4 import fit_max_pixels, stats
from backend.app.search import search

_BASE = Path(__file__).resolve().parent.parent

TIMEOUT_SEC = 60
MAX_TRIES = 5
MAX_WAIT_SEC = 120

# From Groq's vision docs (checked 2026-10-07): each image counts as 2048 input tokens.
IMAGE_TOKENS = 2048
# Free-plan TPM for this model, used only until the first response's headers arrive.
FREE_TPM = 8_000

MAX_TOKENS = 512  # normal calls: answers are short, and 3 images + 512 fits under 8K TPM
MAX_TOKENS_THINKING = 2048  # call C: thinking needs room, and it has only one image

SMALL_TEXT_PAGE = 2
SMALL_TEXT_QUESTION = (
    "What were the Operating Expenses in FY 2023 in the Key Financial Metrics table? "
    "Reply with the exact value only."
)
SMALL_TEXT_EXPECTED = "1120"  # digits only; the cell reads "1,120 Cr"

JSON_PAGE = 2
JSON_QUESTION = "What was the EBITDA margin in FY 2024?"

REAL_TESTS = [
    ("What was SmartRetail's revenue in FY 2021?", "found, answer has 1,450, cites page 2"),
    ("What is SmartRetail's market share in Europe?", "found: false"),
]

ANSWER_INSTRUCTIONS = (
    "You answer questions about document pages that are given to you as images. "
    "Each image comes right after a label 'Page N'. Use only what is visible in the images. "
    "Reply with a JSON object with exactly these fields: "
    '{"found": true or false, "answer": "short answer", '
    '"citations": [{"page": N, "quote": "exact text copied from that page"}]}. '
    "Use the page numbers from the labels. "
    'If the pages do not contain the answer, reply {"found": false, "answer": "", "citations": []}.'
)

ANSWER_SCHEMA = {
    "name": "page_answer",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "found": {"type": "boolean"},
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "page": {"type": "integer"},
                        "quote": {"type": "string"},
                    },
                    "required": ["page", "quote"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["found", "answer", "citations"],
        "additionalProperties": False,
    },
}


# --------------------------------------------------------------------------
# Pacing and HTTP
# --------------------------------------------------------------------------

def parse_duration(value: str | None) -> float | None:
    """Turn a Groq reset value like ``"7.66s"``, ``"2m59.5s"`` or ``"120ms"`` into seconds.

    Returns None if the value is missing or not in that form.
    """
    if not value:
        return None
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", value)
    if not parts or "".join(n + u for n, u in parts) != value.strip():
        return None
    scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * scale[u] for n, u in parts)


class TokenPacer:
    """Waits before a call when Groq's last headers say the token budget is too low."""

    def __init__(self) -> None:
        self.remaining: int | None = None  # x-ratelimit-remaining-tokens (per minute)
        self.reset_at: float = 0.0  # time.time() when the per-minute budget refills

    def wait_for(self, needed: int) -> None:
        """Sleep until about *needed* tokens should be available."""
        if self.remaining is None:
            return
        if self.remaining >= needed:
            return
        wait = max(0.0, self.reset_at - time.time()) + 1.0
        print(f"    [pacing] {self.remaining:,} tokens left this minute, call needs ~{needed:,}; waiting {wait:.1f}s")
        time.sleep(wait)
        self.remaining = None  # refilled; trust the next response's headers again

    def update(self, response: requests.Response) -> None:
        """Read the per-minute token headers from *response*."""
        remaining = response.headers.get("x-ratelimit-remaining-tokens")
        reset = parse_duration(response.headers.get("x-ratelimit-reset-tokens"))
        if remaining is not None and remaining.isdigit():
            self.remaining = int(remaining)
            self.reset_at = time.time() + (reset if reset is not None else 60.0)


pacer = TokenPacer()


def _retry_after_seconds(response: requests.Response) -> float | None:
    """Return the server's ``retry-after`` value in seconds, or None if absent/unreadable."""
    value = response.headers.get("retry-after")
    try:
        return max(float(value), 1.0) if value else None
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


def groq_request(method: str, path: str, payload: dict | None = None, needed_tokens: int = 0) -> requests.Response:
    """Send one request to Groq, pacing first and retrying when allowed.

    Args:
        method (str): "GET" or "POST".
        path (str): Endpoint after the base URL, e.g. "/chat/completions".
        payload (dict | None): JSON body for POST.
        needed_tokens (int): Estimated tokens the call will count against TPM.

    Returns:
        requests.Response: The final response. A 4xx other than 429 is
            returned as-is (not raised), because the probe wants to see it.

    Raises:
        RuntimeError: If every try failed with 429 / 5xx / a network error.
    """
    url = require("GROQ_API_URL").rstrip("/") + path
    headers = {"Authorization": f"Bearer {require('GROQ_API_KEY')}"}
    backoff = 2.0
    for attempt in range(1, MAX_TRIES + 1):
        pacer.wait_for(needed_tokens)
        try:
            response = requests.request(method, url, headers=headers, json=payload, timeout=TIMEOUT_SEC)
        except (requests.Timeout, requests.ConnectionError) as e:
            reason, wait = f"network error ({type(e).__name__})", backoff
        else:
            pacer.update(response)
            if response.status_code != 429 and response.status_code < 500:
                return response
            reason = f"HTTP {response.status_code}: {response.text[:600]}"
            retry_after = _retry_after_seconds(response)
            wait = retry_after or backoff
            if response.status_code == 429:
                print(f"    [429] retry-after header: {response.headers.get('retry-after')!r}", file=sys.stderr)
        if attempt == MAX_TRIES:
            raise RuntimeError(f"Groq request failed after {MAX_TRIES} tries: {reason}")
        wait = min(wait, MAX_WAIT_SEC)
        print(f"    [{reason}] waiting {wait:.0f}s before try {attempt + 1}/{MAX_TRIES}", file=sys.stderr)
        time.sleep(wait)
        backoff *= 2
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def png_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as PNG and return a ``data:image/png;base64,...`` URI."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def image_part(uri: str) -> dict:
    """Return one image item for a chat message's content list."""
    return {"type": "image_url", "image_url": {"url": uri}}


def estimate_tokens(messages: list[dict], max_tokens: int) -> int:
    """Rough TPM cost of a call: 2048 per image + text chars / 4 + the completion cap."""
    images, chars = 0, 0
    for message in messages:
        content = message["content"]
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for part in parts:
            if part["type"] == "image_url":
                images += 1
            else:
                chars += len(part["text"])
    return images * IMAGE_TOKENS + chars // 4 + max_tokens


def rate_headers(response: requests.Response) -> dict:
    """Return every rate-limit related header (x-ratelimit-*, retry-after)."""
    return {k: v for k, v in response.headers.items() if "ratelimit" in k.lower() or k.lower() == "retry-after"}


def chat(label: str, messages: list[dict], max_tokens: int = MAX_TOKENS, **extra) -> dict | None:
    """Make one chat call, print its outcome, and return the parsed body on HTTP 200.

    Prints the request size, status, answer text, reasoning length (if any),
    the full ``usage`` object and all rate-limit headers.
    """
    payload = {
        "model": require("GROQ_VLM_MODEL"),
        "messages": messages,
        "temperature": 0,
        "max_completion_tokens": max_tokens,
        **extra,
    }
    needed = estimate_tokens(messages, max_tokens)
    shown = {k: v for k, v in payload.items() if k not in ("messages", "response_format")}
    if "response_format" in extra:
        shown["response_format"] = extra["response_format"]["type"]
    print(f"\n--- {label}")
    print(f"    request: {shown}")
    print(f"    request size {len(json.dumps(payload)):,} bytes, estimated TPM cost ~{needed:,}")
    t0 = time.time()
    response = groq_request("POST", "/chat/completions", payload, needed)
    elapsed = time.time() - t0
    if response.status_code != 200:
        print(f"    HTTP {response.status_code} after {elapsed:.1f}s: {response.text[:500]}")
        return None
    body = response.json()
    choice = body["choices"][0]
    message = choice["message"]
    print(f"    HTTP 200 in {elapsed:.1f}s, finish_reason={choice.get('finish_reason')!r}")
    print(f"    message fields: {sorted(message)}")
    print(f"    content: {message.get('content')!r}")
    reasoning = message.get("reasoning")
    if reasoning:
        print(f"    reasoning: {len(reasoning):,} chars, starts {reasoning[:120]!r}")
    print(f"    usage: {body.get('usage')}")
    print(f"    rate-limit headers: {rate_headers(response)}")
    return body


def digits(text: str) -> str:
    """Return *text* with commas removed (so "1,450" and "1450" compare equal)."""
    return text.replace(",", "")


def check_shape(content: str | None) -> tuple[dict | None, list[str]]:
    """Parse *content* as JSON and check it against our answer shape.

    Returns:
        (parsed object or None, list of problems; empty list = valid).
    """
    try:
        obj = json.loads(content or "")
    except json.JSONDecodeError as e:
        return None, [f"not valid JSON ({e})"]
    problems = []
    if not isinstance(obj, dict):
        return None, ["top level is not an object"]
    if set(obj) != {"found", "answer", "citations"}:
        problems.append(f"fields are {sorted(obj)}, expected found/answer/citations")
    if not isinstance(obj.get("found"), bool):
        problems.append("found is not a bool")
    if not isinstance(obj.get("answer"), str):
        problems.append("answer is not a string")
    citations = obj.get("citations")
    if not isinstance(citations, list):
        problems.append("citations is not a list")
    else:
        for i, c in enumerate(citations):
            if not (isinstance(c, dict) and set(c) == {"page", "quote"}
                    and isinstance(c["page"], int) and not isinstance(c["page"], bool)
                    and isinstance(c["quote"], str)):
                problems.append(f"citations[{i}] is not {{page: int, quote: str}}: {c!r}")
    return obj, problems


def labelled_pages(pages: list[tuple[int, str]], question: str) -> list[dict]:
    """Build the system + user messages: 'Page N:' label before each image, then the question."""
    content: list[dict] = []
    for page, uri in pages:
        content.append({"type": "text", "text": f"Page {page}:"})
        content.append(image_part(uri))
    content.append({"type": "text", "text": f"Question: {question}"})
    return [
        {"role": "system", "content": ANSWER_INSTRUCTIONS},
        {"role": "user", "content": content},
    ]


def usage_of(body: dict | None, field: str) -> int | None:
    """Return usage[field] from a response body, or None if the call failed."""
    return body["usage"].get(field) if body else None


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------

def main() -> None:
    """Run every probe step in order and print a summary of what was settled."""
    model = require("GROQ_VLM_MODEL")
    require("GROQ_API_URL")
    require("GROQ_API_KEY")

    pdf_files = sorted((_BASE / "data").glob("*.pdf"))
    if not pdf_files:
        sys.exit(f"ERROR: No PDF found in {_BASE / 'data'}")
    doc_id = index_pdf(pdf_files[0])  # cached after earlier runs: 0 Jina tokens
    store = load_store(doc_id)

    print("=" * 72)
    print(f"Groq probe | model={model} | {pdf_files[0].name} | doc {doc_id} | {store.page_count} pages")
    print("=" * 72)
    t_start = time.time()
    found: dict[str, object] = {}

    # 1. model list
    print("\n[1] model list")
    response = groq_request("GET", "/models")
    print(f"    HTTP {response.status_code}, rate-limit headers: {rate_headers(response)}")
    if response.status_code != 200:
        sys.exit(f"    model list failed: {response.text[:300]}")
    models = response.json()["data"]
    print(f"    {len(models)} models: {sorted(m['id'] for m in models)}")
    entry = next((m for m in models if m["id"] == model), None)
    print(f"    {model}: {entry if entry else 'NOT LISTED'}")
    found["model listed / active"] = f"{bool(entry)} / {entry.get('active') if entry else '-'}"
    if not entry:
        sys.exit("    GROQ_VLM_MODEL is not in the model list; stopping.")

    # 2-4. one page: full size (A), resized (B), thinking on (C)
    page = Image.open(store.page_image(SMALL_TEXT_PAGE)).convert("RGB")
    full_size = page.size
    small_size = fit_max_pixels(*full_size)
    full_uri = png_data_uri(page)
    small_uri = png_data_uri(page.resize(small_size, Image.Resampling.BICUBIC))
    print(f"\n    page {SMALL_TEXT_PAGE}: full {full_size[0]}x{full_size[1]} ({len(full_uri):,} chars as data URI), "
          f"resized {small_size[0]}x{small_size[1]} ({len(small_uri):,} chars)")

    def one_page(uri: str) -> list[dict]:
        return [{"role": "user", "content": [{"type": "text", "text": SMALL_TEXT_QUESTION}, image_part(uri)]}]

    print("\n[2] one page image + small-text question, full size, thinking off (call A)")
    body_a = chat("A: full size, reasoning_effort=none", one_page(full_uri), reasoning_effort="none")
    found["accepts images"] = body_a is not None

    print("\n[3] same page resized to the max-pixels fit (call B)")
    body_b = chat(f"B: {small_size[0]}x{small_size[1]}, reasoning_effort=none", one_page(small_uri), reasoning_effort="none")

    print("\n[4] thinking on (calls C1, C2) vs. off (call A)")
    body_c = {}
    for name, effort in (("C1", "default"), ("C2", "high")):
        body_c[effort] = chat(f"{name}: full size, reasoning_effort={effort}, reasoning_format=parsed", one_page(full_uri),
                              max_tokens=MAX_TOKENS_THINKING, reasoning_effort=effort, reasoning_format="parsed")

    # 5. JSON mode on one labelled page
    print("\n[5] JSON mode with our answer shape (one labelled page)")
    json_messages = labelled_pages([(JSON_PAGE, png_data_uri(Image.open(store.page_image(JSON_PAGE)).convert("RGB")))],
                                   JSON_QUESTION)
    shapes: dict[str, list[str] | None] = {}
    for name, fmt in (("json_object", {"type": "json_object"}),
                      ("json_schema strict", {"type": "json_schema", "json_schema": ANSWER_SCHEMA})):
        body = chat(f"{'D' if name == 'json_object' else 'E'}: {name}", json_messages,
                    reasoning_effort="none", response_format=fmt)
        if body:
            obj, problems = check_shape(body["choices"][0]["message"].get("content"))
            shapes[name] = problems
            print(f"    shape check: {'OK' if not problems else problems}")
        else:
            shapes[name] = None
    if shapes.get("json_schema strict") == []:
        use_mode = "json_schema strict"
        use_format = {"type": "json_schema", "json_schema": ANSWER_SCHEMA}
    elif shapes.get("json_object") == []:
        use_mode = "json_object"
        use_format = {"type": "json_object"}
    else:
        sys.exit("    Neither JSON mode returned our shape; stopping before the real tests.")
    found["JSON mode used for tests"] = use_mode

    # Decide image size for the real tests from A vs. B.
    same_cost = body_a and body_b and usage_of(body_a, "prompt_tokens") == usage_of(body_b, "prompt_tokens")
    send_full = bool(same_cost) or body_b is None
    print(f"\n    real tests send pages at {'full size' if send_full else 'the max-pixels fit'}")

    # 6-7. real tests on the top 3 search pages
    real_results: list[str] = []
    for n, (question, expected) in enumerate(REAL_TESTS, start=6):
        print(f"\n[{n}] real test: {question!r} (expected: {expected})")
        results = search(doc_id, question)
        print("    search top 3: " + ", ".join(f"p{r.page} (MaxSim {r.maxsim:.3f})" for r in results))
        pages = []
        for r in results:
            img = Image.open(r.image).convert("RGB")
            if not send_full:
                img = img.resize(fit_max_pixels(*img.size), Image.Resampling.BICUBIC)
            pages.append((r.page, png_data_uri(img)))
        body = chat(f"real test {n}, {use_mode}", labelled_pages(pages, question),
                    reasoning_effort="none", response_format=use_format)
        if not body:
            real_results.append(f"[{n}] FAIL: call failed")
            continue
        obj, problems = check_shape(body["choices"][0]["message"].get("content"))
        if problems:
            real_results.append(f"[{n}] FAIL: bad shape {problems}")
            continue
        cited = sorted({c["page"] for c in obj["citations"]})
        if n == 6:
            checks = {
                "found": obj["found"] is True,
                "answer has 1,450": "1450" in digits(obj["answer"]),
                "cites page 2": 2 in cited,
            }
        else:
            checks = {"found is false": obj["found"] is False}
        verdict = "PASS" if all(checks.values()) else "FAIL"
        detail = ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items())
        real_results.append(f"[{n}] {verdict} ({detail}; cited pages {cited})")
        print(f"    -> {real_results[-1]}")

    # Summary
    def tok(body: dict | None, field: str) -> str:
        value = usage_of(body, field)
        return f"{value:,}" if value is not None else "failed"

    print("\n" + "=" * 72)
    print("SUMMARY")
    for key, value in found.items():
        print(f"  {key:<26}: {value}")
    print(f"\n  {'call':<34} {'prompt_tok':>10} {'completion_tok':>15} {'small text ok':>14}")
    for name, body in ((f"A full {full_size[0]}x{full_size[1]}, off", body_a),
                       (f"B {small_size[0]}x{small_size[1]}, off", body_b),
                       ("C1 full, reasoning=default", body_c["default"]),
                       ("C2 full, reasoning=high", body_c["high"])):
        content = (body["choices"][0]["message"].get("content") or "") if body else ""
        ok = ("yes" if SMALL_TEXT_EXPECTED in digits(content) else "NO") if body else "-"
        print(f"  {name:<34} {tok(body, 'prompt_tokens'):>10} {tok(body, 'completion_tokens'):>15} {ok:>14}")
    print(f"\n  JSON shape checks: { {k: ('OK' if v == [] else v) for k, v in shapes.items()} }")
    for line in real_results:
        print(f"  {line}")
    print(f"\n  Jina: {stats.api_calls} API calls, {stats.cache_hits} cache hits, {stats.tokens} tokens")
    print(f"  total time {time.time() - t_start:.0f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
