"""
answer.py
---------
Answer a question from the top search pages with a vision LLM (First real
answer, task 6).

  search() results -> top 3 page images, each labelled "Page N:"
                   -> vision LLM (Groq) -> strict JSON {found, answer, citations}
                   -> checked in code -> Answer

Facts this module relies on were measured by backend/scripts/probe_groq.py:
pages are sent at full 150 DPI size (image size does not change the token
cost), strict ``json_schema`` returns exactly our shape, ``reasoning_effort:
"none"`` turns thinking off, and a "Page N:" label before each image makes the
model cite the right page numbers.

Groq's free plan allows only ~7,000 input tokens per minute, counted as 2,048
per image plus the text, and sends no header for it. So calls are paced on our
own count: one 3-page question per minute.

Only the Groq provider exists. Gemini Flash (the planned backup) will be a
second ``AnswerProvider`` behind the same ``answer()`` call.
"""

import base64
import json
import logging
import math
import re
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import get_int, require
from .ratelimit import ApiError, RateLimiter, RetryAfterTooLongError, request_with_retry
from .search import SearchResult

log = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent

MAX_PAGES = 3  # Groq accepts at most 3 images per request
MAX_COMPLETION_TOKENS = 512  # answers are short; a 3-page call still fits Groq's 8K TPM
IMAGE_TOKENS = 2048  # how Groq counts each image against its input-tokens-per-minute limit
DAY_SEC = 24 * 60 * 60

DEFAULT_GROQ_RPM = 30
DEFAULT_GROQ_ITPM = 7_000
DEFAULT_GROQ_RPD = 1_000
DEFAULT_GROQ_TPD = 200_000

SYSTEM_PROMPT = (
    "You answer questions about document pages that are given to you as images. "
    "Each image comes right after a label 'Page N:'. "
    "Answer only from what is visible in these pages; never use outside knowledge. "
    "Keep the answer short. "
    "Cite every page you used, with the page number from its label, and for each citation "
    "quote a short piece of text (a few words, a number or a table cell) exactly as it appears on that page. "
    "If the pages do not contain the answer, reply with found: false, an empty answer and no citations."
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

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


class AnswerError(RuntimeError):
    """The model's reply was still invalid after the one retry."""


class DailyLimitError(RuntimeError):
    """The call would go over the provider's daily request or token limit."""


@dataclass
class Citation:
    page: int  # 1-based page number, always one of the pages sent
    quote: str  # short text the model says appears on that page


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "Usage") -> None:
        """Add another call's token counts to these."""
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


@dataclass
class Answer:
    """The checked answer to one question."""

    found: bool
    answer: str  # "" when found is False
    citations: list[Citation]
    pages_sent: list[int]  # in the order they were sent (best search match first)
    usage: Usage  # summed over all attempts
    seconds: float  # total wall time, including waits
    wait_seconds: float  # part of `seconds` spent waiting on pacing / rate limits
    attempts: int  # 1, or 2 if the first reply was invalid
    provider: str
    model: str


@dataclass
class ProviderReply:
    """What one provider call returned, before any checking."""

    content: str | None  # the model's raw JSON text
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    wait_seconds: float = 0.0
    rejected: str | None = None  # set when the provider itself rejected the output (no content)
    error_body: str | None = None  # the provider's raw error body when it rejected the output


# --------------------------------------------------------------------------
# Checking the reply
# --------------------------------------------------------------------------

def validate_reply(content: str | None, pages_sent: list[int]) -> tuple[dict | None, list[str]]:
    """Parse the model's JSON reply and check it against our rules.

    Rules: exactly the fields found (bool), answer (str) and citations (list of
    {page: int, quote: non-empty str}); every cited page is one of the pages
    sent; found: true needs a non-empty answer and at least one citation;
    found: false needs no citations.

    Args:
        content (str | None): The raw reply text.
        pages_sent (list[int]): Page numbers that were sent to the model.

    Returns:
        tuple: (parsed reply or None, list of problems). An empty list means valid.
    """
    try:
        obj = json.loads(content or "")
    except json.JSONDecodeError as e:
        return None, [f"reply is not valid JSON ({e})"]
    if not isinstance(obj, dict):
        return None, ["reply is not a JSON object"]
    if set(obj) != {"found", "answer", "citations"}:
        return None, [f"reply has fields {sorted(obj)}, expected exactly found, answer, citations"]

    problems = []
    found, answer, citations = obj["found"], obj["answer"], obj["citations"]
    if not isinstance(found, bool):
        problems.append("found is not true/false")
    if not isinstance(answer, str):
        problems.append("answer is not a string")
    if not isinstance(citations, list):
        return obj, problems + ["citations is not a list"]

    for i, c in enumerate(citations):
        if not (isinstance(c, dict) and set(c) == {"page", "quote"}):
            problems.append(f"citation {i + 1} does not have exactly the fields page and quote")
            continue
        page, quote = c["page"], c["quote"]
        if not isinstance(page, int) or isinstance(page, bool):
            problems.append(f"citation {i + 1} page is not a whole number")
        elif page not in pages_sent:
            problems.append(f"citation {i + 1} cites page {page}, which was not sent (sent: {pages_sent})")
        if not isinstance(quote, str) or not quote.strip():
            problems.append(f"citation {i + 1} has an empty quote")

    if found is True:
        if not isinstance(answer, str) or not answer.strip():
            problems.append("found is true but the answer is empty")
        if not citations:
            problems.append("found is true but there are no citations")
    elif found is False and citations:
        problems.append("found is false but there are citations")
    return obj, problems


def estimate_input_tokens(messages: list[dict]) -> int:
    """Groq's count of a request's input tokens: 2,048 per image + text characters / 4.

    The probe's 429 messages showed this is how the input-tokens-per-minute
    limit counts a request (6,304 for 3 images and a short question).
    """
    images, chars = 0, 0
    for message in messages:
        content = message["content"]
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for part in parts:
            if part["type"] == "image_url":
                images += 1
            else:
                chars += len(part["text"])
    return images * IMAGE_TOKENS + math.ceil(chars / 4)


# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------

class AnswerProvider(ABC):
    """One vision LLM behind ``answer()``. Each provider builds its own request,
    paces itself and makes the HTTP call; checking the reply is shared."""

    name: str = ""

    @property
    @abstractmethod
    def model(self) -> str:
        """The model ID this provider calls."""

    def expected_wait(self, question: str, page_count: int) -> float:
        """Seconds the next call would wait for a rate limit (0.0 when the provider doesn't pace itself)."""
        return 0.0

    @abstractmethod
    def generate(self, question: str, pages: list[tuple[int, Path]], retry_note: str | None = None) -> ProviderReply:
        """Ask the model *question* about *pages* ((page number, image path), in order).

        *retry_note*, when given, tells the model why its previous reply was rejected.
        """


class GroqPacer:
    """Keeps Groq calls under the free plan's per-minute and per-day limits.

    Per minute (rolling 60 s): requests and *input* tokens, waited out by sleeping.
    Per day (rolling 24 h): requests and total tokens. Waiting hours makes no
    sense, so going over raises ``DailyLimitError``. The daily count only lives
    in this process and misses earlier runs, so Groq's own daily-limit 429 is
    turned into ``DailyLimitError`` too (see ``groq_daily_limit_message``).
    """

    def __init__(
        self,
        rpm: int,
        itpm: int,
        rpd: int,
        tpd: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.minute = RateLimiter(rpm, itpm, clock=clock, sleep=sleep)
        self.day = RateLimiter(rpd, tpd, clock=clock, sleep=sleep, window_sec=DAY_SEC)

    @classmethod
    def from_config(cls) -> "GroqPacer":
        """Build a pacer from the GROQ_*_LIMIT settings (free-plan defaults)."""
        return cls(
            get_int("GROQ_RPM_LIMIT", DEFAULT_GROQ_RPM),
            get_int("GROQ_ITPM_LIMIT", DEFAULT_GROQ_ITPM),
            get_int("GROQ_RPD_LIMIT", DEFAULT_GROQ_RPD),
            get_int("GROQ_TPD_LIMIT", DEFAULT_GROQ_TPD),
        )

    def acquire(self, input_tokens: int, max_total_tokens: int) -> float:
        """Wait until a call fits; return the seconds waited.

        Args:
            input_tokens (int): The call's input cost (``estimate_input_tokens``).
            max_total_tokens (int): Input plus the completion cap, the most it can use today.

        Raises:
            DailyLimitError: If the call does not fit in the daily budget.
        """
        day_wait = self.day.wait_time(max_total_tokens)
        if day_wait > 0:
            raise DailyLimitError(
                f"Groq daily limit reached ({self.day.rpm} requests / {self.day.tpm:,} tokens per day); "
                f"the next call fits in about {day_wait / 3600:.1f} h."
            )
        return self.minute.acquire(input_tokens)

    def record(self, input_tokens: int, total_tokens: int) -> None:
        """Remember a finished call: its input cost per minute, its total tokens per day."""
        self.minute.record(input_tokens)
        self.day.record(total_tokens)


# Seen in a real 429 body (2026-10-08): "... on tokens per day (TPD): Limit 200000,
# Used 198157, Requested 6508. Please try again in 33m35.28s." The RPD wording
# is assumed to match; if it doesn't, the message falls back to retry-after only.
_DAILY_LIMIT = re.compile(r"(tokens|requests) per day \((?:TPD|RPD)\): Limit (\d+), Used (\d+), Requested (\d+)")


def groq_daily_limit_message(body: str, retry_after: float) -> str | None:
    """Return a short message if Groq's 429 *body* is about a daily limit (TPD or RPD), else None.

    Args:
        body (str): The 429 response body.
        retry_after (float): Groq's ``retry-after`` in seconds.
    """
    if "per day" not in body:
        return None
    minutes = math.ceil(retry_after / 60)
    match = _DAILY_LIMIT.search(body)
    if match is None:
        return f"Groq daily limit reached; try again in about {minutes} min."
    kind = match.group(1)
    limit, used, requested = (int(match.group(i)) for i in (2, 3, 4))
    return (f"Groq daily {kind[:-1]} limit reached ({used:,} of {limit:,} {kind} used in the last 24 h, "
            f"this call needs {requested:,}); try again in about {minutes} min.")


def image_data_uri(path: Path) -> str:
    """Return the image file as a ``data:image/...;base64,`` URI (bytes unchanged)."""
    mime = _MIME.get(path.suffix.lower())
    if mime is None:
        raise ValueError(f"Unsupported page image type: {path.name}")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_messages(question: str, pages: list[tuple[int, Path]], retry_note: str | None = None) -> list[dict]:
    """Build the Groq chat messages: the system prompt, then one user message with
    a "Page N:" label before each page image, then the question.

    Args:
        question (str): The user's question.
        pages (list[tuple[int, Path]]): (page number, image path), in the order to send.
        retry_note (str | None): Appended after the question on a retry.

    Returns:
        list[dict]: Messages in OpenAI chat format.
    """
    content: list[dict] = []
    for page, image in pages:
        content.append({"type": "text", "text": f"Page {page}:"})
        content.append({"type": "image_url", "image_url": {"url": image_data_uri(Path(image))}})
    content.append({"type": "text", "text": f"Question: {question}"})
    if retry_note:
        content.append({"type": "text", "text": retry_note})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


class GroqProvider(AnswerProvider):
    """Groq's OpenAI-compatible chat API with a vision model (GROQ_VLM_MODEL)."""

    name = "groq"

    def __init__(self, pacer: GroqPacer | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self._pacer = pacer
        self._sleep = sleep

    @property
    def model(self) -> str:
        return require("GROQ_VLM_MODEL")

    def _get_pacer(self) -> GroqPacer:
        if self._pacer is None:
            self._pacer = GroqPacer.from_config()
        return self._pacer

    def expected_wait(self, question: str, page_count: int) -> float:
        """Seconds until a question about *page_count* pages fits under Groq's per-minute limit."""
        tokens = page_count * IMAGE_TOKENS + math.ceil((len(SYSTEM_PROMPT) + len(question) + 40) / 4)
        return self._get_pacer().minute.wait_time(tokens)

    def generate(self, question: str, pages: list[tuple[int, Path]], retry_note: str | None = None) -> ProviderReply:
        """Make one paced Groq call and return the raw reply.

        The pacer is asked before every HTTP try, including retries after a
        429 or 5xx. A 400 ``json_validate_failed`` (the model's output broke the
        strict schema) is returned as a rejected reply (with Groq's raw error
        body in ``error_body``), so ``answer()`` can retry it like any other
        invalid reply. A daily-limit 429 raises ``DailyLimitError``.
        """
        url = require("GROQ_API_URL").rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {require('GROQ_API_KEY')}"}
        messages = build_messages(question, pages, retry_note)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "reasoning_effort": "none",
            "response_format": {"type": "json_schema", "json_schema": ANSWER_SCHEMA},
        }
        input_tokens = estimate_input_tokens(messages)
        pacer = self._get_pacer()
        waits: list[float] = []  # pacing and retry waits

        def pace() -> None:
            waits.append(pacer.acquire(input_tokens, input_tokens + MAX_COMPLETION_TOKENS))

        def sleep(seconds: float) -> None:
            waits.append(seconds)
            self._sleep(seconds)

        t0 = time.monotonic()
        try:
            response = request_with_retry("POST", url, headers, payload, service="Groq",
                                          sleep=sleep, before_try=pace)
        except RetryAfterTooLongError as e:
            message = groq_daily_limit_message(e.body, e.retry_after)
            if message:
                raise DailyLimitError(message) from e
            raise
        except ApiError as e:
            if e.status == 400 and "json_validate_failed" in e.body:
                # Keep what the model wrote: it is the only clue to why its JSON was refused.
                log.warning("Groq refused the model's output: %s", e.body[:2000])
                pacer.record(input_tokens, input_tokens)
                return ProviderReply(None, wait_seconds=sum(waits),
                                     rejected="the reply did not match the required JSON schema",
                                     error_body=e.body)
            raise
        body = response.json()
        raw_usage = body.get("usage", {})
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
        )
        pacer.record(input_tokens, max(input_tokens, usage.prompt_tokens) + usage.completion_tokens)
        choice = body["choices"][0]
        log.info("Groq %s: %d pages, ~%d input tokens counted, usage %d/%d, %.1fs",
                 self.model, len(pages), input_tokens, usage.prompt_tokens, usage.completion_tokens,
                 max(time.monotonic() - t0 - sum(waits), 0.0))
        return ProviderReply(
            content=choice["message"].get("content"),
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            wait_seconds=sum(waits),
        )


_default_provider: AnswerProvider | None = None


def get_provider() -> AnswerProvider:
    """Return the shared default provider (Groq), so its pacing is shared by every call."""
    global _default_provider
    if _default_provider is None:
        _default_provider = GroqProvider()
    return _default_provider


# --------------------------------------------------------------------------
# Answering
# --------------------------------------------------------------------------

def answer(question: str, results: list[SearchResult], provider: AnswerProvider | None = None,
           note: str | None = None) -> Answer:
    """Answer *question* from the best search pages, with page citations.

    Sends at most MAX_PAGES pages, in search order. The reply is checked with
    ``validate_reply``; an invalid reply is retried once with a note that names
    the problems. A not-found reply that still has an answer text is accepted
    with the text cleared (harmless, and a retry would cost a minute of pacing).

    Args:
        question (str): The user's question.
        results (list[SearchResult]): Pages from ``search()``, best first.
        provider (AnswerProvider | None): Which LLM to ask (default: Groq).
        note (str | None): Added after the question from the first try on; verify.py
            uses it to say that an earlier quote was not on its page.

    Returns:
        Answer: found, answer, citations, the pages sent, token usage and timing.

    Raises:
        ValueError: If the question is empty or there are no pages.
        AnswerError: If the reply is still invalid after the retry.
        DailyLimitError: If the provider's daily budget is used up.
    """
    if not question.strip():
        raise ValueError("Question is empty.")
    if not results:
        raise ValueError("No pages to answer from; search returned nothing.")
    provider = provider or get_provider()
    pages = [(r.page, Path(r.image)) for r in results[:MAX_PAGES]]
    pages_sent = [page for page, _ in pages]

    t0 = time.monotonic()
    usage, waited = Usage(), 0.0
    retry_note, problems, content = note, [], None
    for attempt in (1, 2):
        reply = provider.generate(question, pages, retry_note)
        usage.add(reply.usage)
        waited += reply.wait_seconds
        content = reply.content
        if reply.rejected:
            obj, problems = None, [reply.rejected]
        else:
            obj, problems = validate_reply(content, pages_sent)
            if reply.finish_reason == "length":
                problems.append(f"the reply was cut off at {MAX_COMPLETION_TOKENS} tokens")
        if not problems:
            break
        log.warning("Invalid reply (attempt %d/2): %s", attempt, "; ".join(problems))
        retry_note = (
            "Your previous reply was rejected because: " + "; ".join(problems) + ". "
            f"Reply again, following the rules. Only cite these pages: {pages_sent}."
        )
        if note:
            retry_note = f"{note} {retry_note}"
    else:
        raise AnswerError(
            f"{provider.name} gave an invalid reply twice: {'; '.join(problems)}. "
            f"Last reply: {(content or '')[:300]!r}"
        )

    answer_text = obj["answer"]
    if not obj["found"] and answer_text:
        log.warning("Reply has found: false but a non-empty answer (%r); clearing it.", answer_text[:100])
        answer_text = ""
    return Answer(
        found=obj["found"],
        answer=answer_text,
        citations=[Citation(c["page"], c["quote"]) for c in obj["citations"]],
        pages_sent=pages_sent,
        usage=usage,
        seconds=time.monotonic() - t0,
        wait_seconds=waited,
        attempts=attempt,
        provider=provider.name,
        model=provider.model,
    )


if __name__ == "__main__":
    # Smoke run: index the sample PDF (cached, 0 Jina tokens), then search and
    # answer the four questions from search.py. Expect about a minute per
    # question, because Groq's input-token limit allows one 3-page call a minute.
    from .doc_store import index_pdf
    from .embed_v4 import stats
    from .search import search

    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("backend.app.answer").setLevel(logging.INFO)
    logging.getLogger("backend.app.ratelimit").setLevel(logging.INFO)

    QUESTIONS = [
        ("What was SmartRetail's revenue in FY 2021?", 2),
        ("How many employees work in South India?", 3),
        ("What is the projected net profit for FY 2026?", 5),
        ("What is SmartRetail's market share in Europe?", None),  # not in the document
    ]

    pdf_files = sorted((_BASE / "data").glob("*.pdf"))
    if not pdf_files:
        sys.exit(f"ERROR: No PDF found in {_BASE / 'data'}")

    t_start = time.time()
    doc_id = index_pdf(pdf_files[0])
    print("=" * 72)
    print(f"Answer | {pdf_files[0].name} | doc {doc_id} | model {get_provider().model}")
    print("=" * 72)

    rows = []
    for question, expected_page in QUESTIONS:
        results = search(doc_id, question)
        print(f"\nQ: {question}")
        print("   search top 3: " + ", ".join(f"p{r.page} ({r.maxsim:.2f})" for r in results))
        a = answer(question, results)
        print(f"   pages sent  : {a.pages_sent}")
        print(f"   found       : {a.found}")
        print(f"   answer      : {a.answer!r}")
        for c in a.citations:
            print(f"   citation    : page {c.page}: {c.quote!r}")
        print(f"   tokens      : prompt {a.usage.prompt_tokens:,}, completion {a.usage.completion_tokens:,}, "
              f"total {a.usage.total_tokens:,}")
        print(f"   time        : {a.seconds:.1f}s ({a.wait_seconds:.1f}s waiting), attempts {a.attempts}")
        cited = sorted({c.page for c in a.citations})
        ok = (not a.found) if expected_page is None else (a.found and expected_page in cited)
        rows.append((question, "not found" if expected_page is None else f"page {expected_page}", a, cited, ok))

    print("\n" + "=" * 72)
    print("  ok   expected   found  cited      tokens  time    question")
    for question, expected, a, cited, ok in rows:
        print(f"  {'yes' if ok else 'NO ':<4} {expected:<10} {str(a.found):<6} {str(cited):<10} "
              f"{a.usage.total_tokens:>6,}  {a.seconds:5.1f}s  {question}")
    print(f"\n  {sum(r[4] for r in rows)}/{len(rows)} as expected | Groq tokens "
          f"{sum(r[2].usage.total_tokens for r in rows):,} | Jina: {stats.api_calls} API calls, "
          f"{stats.tokens} tokens | total time {time.time() - t_start:.0f}s")
    print("=" * 72)
