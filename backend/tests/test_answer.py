"""Unit tests for backend/app/answer.py. None of them call the API or need a key.

HTTP is replaced by a fake ``requests.request`` that hands out prepared
responses, and every wait goes through a fake clock, so nothing really sleeps.

Run from the repo root:
    python -m pytest backend/tests
"""

import base64
import json
from pathlib import Path

import pytest
from PIL import Image

from backend.app import ratelimit
from backend.app.answer import (
    IMAGE_TOKENS,
    MAX_COMPLETION_TOKENS,
    AnswerError,
    DailyLimitError,
    GroqPacer,
    GroqProvider,
    answer,
    build_messages,
    estimate_input_tokens,
    groq_daily_limit_message,
    validate_reply,
)
from backend.app.ratelimit import ApiError, RetryAfterTooLongError
from backend.app.search import SearchResult

QUESTION = "What was the revenue in FY 2021?"


class FakeClock:
    """A clock that only moves when something "sleeps"."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self._body


def groq_ok(content: str, prompt=5_540, completion=30, finish="stop") -> FakeResponse:
    """A 200 chat-completions response whose message content is *content*."""
    return FakeResponse(200, {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
    })


def reply(found=True, answer_text="1,450 Crore", citations=((2, "1450"),)) -> str:
    return json.dumps({"found": found, "answer": answer_text,
                       "citations": [{"page": p, "quote": q} for p, q in citations]})


VALID = reply()
NOT_FOUND = reply(False, "", ())


@pytest.fixture
def groq_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_URL", "https://groq.test/openai/v1/")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_VLM_MODEL", "test-vlm")


@pytest.fixture
def http(monkeypatch):
    """Queue of responses for the fake ``requests.request``; sent payloads are recorded in ``http.sent``."""

    class Http:
        def __init__(self):
            self.queue = []
            self.sent = []

        def __call__(self, method, url, headers=None, json=None, timeout=None):
            assert timeout is not None  # every call must have a timeout
            self.sent.append({"method": method, "url": url, "headers": headers, "payload": json})
            item = self.queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    fake = Http()
    monkeypatch.setattr(ratelimit.requests, "request", fake)
    return fake


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def provider(groq_env, clock):
    pacer = GroqPacer(rpm=30, itpm=7_000, rpd=1_000, tpd=200_000, clock=clock, sleep=clock.sleep)
    return GroqProvider(pacer=pacer, sleep=clock.sleep)


def make_page(tmp_path: Path, page: int) -> Path:
    path = tmp_path / f"page_{page}.png"
    Image.new("RGB", (20 + page, 28), "white").save(path)  # different sizes, so different bytes
    return path


def make_results(tmp_path: Path, pages: list[int]) -> list[SearchResult]:
    return [SearchResult(page=p, image=make_page(tmp_path, p), faiss_score=0.5, faiss_rank=i + 1,
                         maxsim=10.0 - i, maxsim_per_token=0.9) for i, p in enumerate(pages)]


def labels(payload: dict) -> list[str]:
    """The text items of the user message, in order."""
    return [part["text"] for part in payload["messages"][1]["content"] if part["type"] == "text"]


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------

def test_build_messages_labels_each_image_in_order(tmp_path):
    pages = [(5, make_page(tmp_path, 5)), (2, make_page(tmp_path, 2)), (3, make_page(tmp_path, 3))]
    messages = build_messages(QUESTION, pages)

    assert messages[0]["role"] == "system"
    content = messages[1]["content"]
    assert [part["type"] for part in content] == ["text", "image_url"] * 3 + ["text"]
    assert [content[i]["text"] for i in (0, 2, 4)] == ["Page 5:", "Page 2:", "Page 3:"]
    assert content[-1]["text"] == f"Question: {QUESTION}"
    # Each label is followed by its own page, sent byte-for-byte as a PNG data URI.
    for i, (_, path) in enumerate(pages):
        uri = content[2 * i + 1]["image_url"]["url"]
        assert uri == "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def test_build_messages_retry_note_comes_last(tmp_path):
    messages = build_messages(QUESTION, [(1, make_page(tmp_path, 1))], retry_note="Fix it.")
    assert messages[1]["content"][-1]["text"] == "Fix it."


def test_estimate_input_tokens_counts_2048_per_image():
    messages = [
        {"role": "system", "content": "x" * 40},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:..."}}] * 3
         + [{"type": "text", "text": "y" * 41}]},
    ]
    assert estimate_input_tokens(messages) == 3 * IMAGE_TOKENS + 21  # ceil(81 / 4)


def test_answer_sends_top_3_pages_in_search_order(tmp_path, http, provider):
    http.queue = [groq_ok(reply(citations=((2, "1450"),)))]
    result = answer(QUESTION, make_results(tmp_path, [7, 2, 5, 1]), provider)

    assert result.pages_sent == [7, 2, 5]
    sent = http.sent[0]
    assert sent["url"] == "https://groq.test/openai/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer test-key"
    payload = sent["payload"]
    assert labels(payload) == ["Page 7:", "Page 2:", "Page 5:", f"Question: {QUESTION}"]
    assert payload["model"] == "test-vlm"
    assert payload["temperature"] == 0
    assert payload["max_completion_tokens"] == MAX_COMPLETION_TOKENS
    assert payload["reasoning_effort"] == "none"
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True


def test_answer_result_fields(tmp_path, http, provider):
    http.queue = [groq_ok(VALID, prompt=5_540, completion=30)]
    result = answer(QUESTION, make_results(tmp_path, [1, 2, 5]), provider)
    assert result.found is True
    assert result.answer == "1,450 Crore"
    assert [(c.page, c.quote) for c in result.citations] == [(2, "1450")]
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (5_540, 30, 5_570)
    assert result.attempts == 1
    assert (result.provider, result.model) == ("groq", "test-vlm")


def test_answer_rejects_empty_question_and_no_pages(tmp_path, provider):
    with pytest.raises(ValueError):
        answer("  ", make_results(tmp_path, [1]), provider)
    with pytest.raises(ValueError):
        answer(QUESTION, [], provider)


# --------------------------------------------------------------------------
# Validation rules
# --------------------------------------------------------------------------

SENT = [1, 2, 5]


@pytest.mark.parametrize("content", [VALID, NOT_FOUND, reply(citations=((1, "a"), (5, "b")))])
def test_validate_accepts_valid_replies(content):
    obj, problems = validate_reply(content, SENT)
    assert problems == []
    assert obj == json.loads(content)


def test_validate_accepts_not_found_with_answer_text():
    # Harmless: answer() clears the text instead of spending a retry on it.
    _, problems = validate_reply(reply(False, "Not mentioned.", ()), SENT)
    assert problems == []


@pytest.mark.parametrize("content, expected", [
    (reply(citations=((3, "x"),)), "page 3, which was not sent"),
    (reply(citations=()), "found is true but there are no citations"),
    (reply(answer_text="  "), "found is true but the answer is empty"),
    (reply(False, "", ((2, "x"),)), "found is false but there are citations"),
    (reply(citations=((2, " "),)), "empty quote"),
    (reply(citations=((True, "x"),)), "page is not a whole number"),
    ('{"found": "yes", "answer": "a", "citations": [{"page": 2, "quote": "q"}]}', "found is not true/false"),
    ('{"found": true, "answer": "a"}', "expected exactly found, answer, citations"),
    ('{"found": true, "answer": "a", "citations": []', "not valid JSON"),
    (None, "not valid JSON"),
    ("[]", "not a JSON object"),
])
def test_validate_rejects(content, expected):
    _, problems = validate_reply(content, SENT)
    assert any(expected in p for p in problems), problems


# --------------------------------------------------------------------------
# Retry on invalid replies
# --------------------------------------------------------------------------

def test_retries_once_on_bad_json(tmp_path, http, provider):
    http.queue = [groq_ok('{"found": true, "answ', prompt=5_540, completion=10), groq_ok(VALID, prompt=5_600, completion=30)]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)

    assert result.attempts == 2
    assert result.found is True and result.answer == "1,450 Crore"
    assert result.usage.total_tokens == 5_550 + 5_630  # both attempts counted
    assert len(http.sent) == 2
    note = labels(http.sent[1]["payload"])[-1]
    assert "previous reply was rejected" in note and "not valid JSON" in note


def test_invalid_twice_raises_after_two_calls(tmp_path, http, provider):
    http.queue = [groq_ok("nope"), groq_ok(reply(citations=((9, "x"),))), groq_ok(VALID)]
    with pytest.raises(AnswerError, match="page 9, which was not sent"):
        answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert len(http.sent) == 2  # exactly one retry


def test_cited_page_not_sent_is_retried(tmp_path, http, provider):
    http.queue = [groq_ok(reply(citations=((4, "x"),))), groq_ok(VALID)]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert result.attempts == 2
    assert [c.page for c in result.citations] == [2]


def test_cut_off_reply_is_retried(tmp_path, http, provider):
    http.queue = [groq_ok('{"found": true, "answer": "lo', finish="length"), groq_ok(VALID)]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert result.attempts == 2
    assert "cut off" in labels(http.sent[1]["payload"])[-1]


def test_json_validate_failed_is_retried(tmp_path, http, provider):
    error = {"error": {"message": "Failed to generate JSON", "type": "invalid_request_error",
                       "code": "json_validate_failed"}}
    http.queue = [FakeResponse(400, error), groq_ok(VALID)]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert result.attempts == 2
    assert result.found is True


def test_json_validate_failed_keeps_the_error_body(tmp_path, http, provider):
    error = {"error": {"message": "Failed to generate JSON", "type": "invalid_request_error",
                       "code": "json_validate_failed"}}
    http.queue = [FakeResponse(400, error)]
    image = make_results(tmp_path, SENT)[0].image
    reply_ = provider.generate(QUESTION, [(2, image)])
    assert reply_.content is None and reply_.rejected
    assert json.loads(reply_.error_body) == error


def test_other_400_is_not_retried(tmp_path, http, provider):
    http.queue = [FakeResponse(400, {"error": {"message": "bad model", "code": "model_not_found"}}), groq_ok(VALID)]
    with pytest.raises(ApiError) as info:
        answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert info.value.status == 400
    assert len(http.sent) == 1


def test_not_found_with_answer_text_is_cleared_without_retry(tmp_path, http, provider):
    http.queue = [groq_ok(reply(False, "The pages do not say.", ()))]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert result.found is False
    assert result.answer == ""
    assert result.citations == []
    assert result.attempts == 1


# --------------------------------------------------------------------------
# Pacing (fake clock)
# --------------------------------------------------------------------------

THREE_PAGES = 3 * IMAGE_TOKENS + 160  # ~6,304, what Groq's 429 reported for 3 pages


def test_pacer_second_3_page_call_waits_for_the_window(clock):
    pacer = GroqPacer(rpm=30, itpm=7_000, rpd=1_000, tpd=200_000, clock=clock, sleep=clock.sleep)
    assert pacer.acquire(THREE_PAGES, THREE_PAGES + 512) == 0.0
    pacer.record(THREE_PAGES, 5_570)
    clock.now = 5.0
    # 6,304 + 6,304 > 7,000: wait until the first call is 60 s old.
    assert pacer.acquire(THREE_PAGES, THREE_PAGES + 512) == pytest.approx(55.0)
    assert clock.slept == [pytest.approx(55.0)]


def test_pacer_small_calls_share_the_minute(clock):
    pacer = GroqPacer(rpm=30, itpm=7_000, rpd=1_000, tpd=200_000, clock=clock, sleep=clock.sleep)
    pacer.record(IMAGE_TOKENS + 100, 2_000)
    pacer.record(IMAGE_TOKENS + 100, 2_000)
    # 4,296 used; a third 1-page call (2,148) still fits under 7,000.
    assert pacer.acquire(IMAGE_TOKENS + 100, 3_000) == 0.0


def test_pacer_request_limit(clock):
    pacer = GroqPacer(rpm=2, itpm=1_000_000, rpd=1_000, tpd=1_000_000, clock=clock, sleep=clock.sleep)
    pacer.record(10, 10)  # t = 0
    clock.now = 20.0
    pacer.record(10, 10)  # t = 20
    clock.now = 30.0
    assert pacer.minute.wait_time(10) == pytest.approx(30.0)


def test_pacer_daily_limit_raises_instead_of_waiting(clock):
    pacer = GroqPacer(rpm=30, itpm=7_000, rpd=1_000, tpd=10_000, clock=clock, sleep=clock.sleep)
    pacer.record(6_000, 9_000)
    clock.now = 3_600.0
    with pytest.raises(DailyLimitError, match="daily limit"):
        pacer.acquire(1_000, 1_512)
    assert clock.slept == []
    clock.now = 24 * 3_600.0  # the first call has left the 24 h window
    assert pacer.acquire(1_000, 1_512) == 0.0


def test_pacer_daily_request_limit(clock):
    pacer = GroqPacer(rpm=30, itpm=7_000, rpd=2, tpd=200_000, clock=clock, sleep=clock.sleep)
    pacer.record(100, 100)
    clock.now = 100.0
    pacer.record(100, 100)
    with pytest.raises(DailyLimitError):
        pacer.acquire(100, 612)


def test_two_questions_in_a_row_are_paced(tmp_path, http, provider, clock):
    results = make_results(tmp_path, SENT)
    http.queue = [groq_ok(VALID), groq_ok(NOT_FOUND)]
    first = answer(QUESTION, results, provider)
    second = answer("What is the market share in Europe?", results, provider)
    assert first.wait_seconds == 0.0
    assert second.wait_seconds == pytest.approx(60.0)  # fake clock never moved, so a full window
    assert second.found is False


# --------------------------------------------------------------------------
# 429 and 5xx
# --------------------------------------------------------------------------

def test_429_waits_for_retry_after(tmp_path, http, provider, clock):
    http.queue = [FakeResponse(429, {"error": {"message": "Rate limit reached"}}, {"retry-after": "10"}),
                  groq_ok(VALID)]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert clock.slept == [10.0]
    assert result.wait_seconds == pytest.approx(10.0)
    assert result.attempts == 1  # a 429 is an HTTP retry, not an invalid reply
    assert len(http.sent) == 2


def test_5xx_backs_off(tmp_path, http, provider, clock):
    http.queue = [FakeResponse(503, {}), FakeResponse(500, {}), groq_ok(VALID)]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert clock.slept == [2.0, 4.0]
    assert result.found is True


def test_pacer_is_asked_before_every_http_try(tmp_path, http, provider):
    pacer = provider._get_pacer()
    asked = []
    real_acquire = pacer.acquire
    pacer.acquire = lambda *args: asked.append(args) or real_acquire(*args)
    http.queue = [FakeResponse(429, {"error": {"message": "Rate limit reached"}}, {"retry-after": "10"}),
                  FakeResponse(503, {}), groq_ok(VALID)]
    answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert len(asked) == 3 == len(http.sent)
    assert len(pacer.minute._events) == 1  # only the successful try is recorded


def test_pacer_wait_before_a_retry_is_counted(tmp_path, http, provider, clock):
    # Something else used the minute's budget while we waited for retry-after.
    pacer = provider._get_pacer()

    def sleep(seconds):
        clock.sleep(seconds)
        if not pacer.minute._events:
            pacer.record(6_500, 6_500)  # at t = 10

    provider._sleep = sleep
    http.queue = [FakeResponse(429, {"error": {"message": "Rate limit reached"}}, {"retry-after": "10"}),
                  groq_ok(VALID)]
    result = answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert clock.slept == [10.0, pytest.approx(60.0)]  # retry-after, then the pacer until t = 70
    assert result.wait_seconds == pytest.approx(70.0)


TPD_BODY = json.dumps({"error": {
    "message": "Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_test` service tier "
               "`on_demand` on tokens per day (TPD): Limit 200000, Used 198157, Requested 6508. "
               "Please try again in 33m35.28s.",
    "type": "tokens", "code": "rate_limit_exceeded"}})


def test_daily_limit_429_raises_daily_limit_error_without_waiting(tmp_path, http, provider, clock):
    http.queue = [FakeResponse(429, None, {"retry-after": "2016"}), groq_ok(VALID)]
    http.queue[0].text = TPD_BODY
    with pytest.raises(DailyLimitError) as info:
        answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert str(info.value) == ("Groq daily token limit reached (198,157 of 200,000 tokens used in the last 24 h, "
                               "this call needs 6,508); try again in about 34 min.")
    assert clock.slept == []
    assert len(http.sent) == 1


def test_other_long_429_stays_an_api_error(tmp_path, http, provider, clock):
    body = {"error": {"message": "Rate limit reached ... on tokens per minute (TPM): Limit 8000"}}
    http.queue = [FakeResponse(429, body, {"retry-after": "300"}), groq_ok(VALID)]
    with pytest.raises(RetryAfterTooLongError) as info:
        answer(QUESTION, make_results(tmp_path, SENT), provider)
    assert not isinstance(info.value, DailyLimitError)
    assert info.value.retry_after == 300.0
    assert clock.slept == []


@pytest.mark.parametrize("body, retry_after, expected", [
    (TPD_BODY, 2016, "Groq daily token limit reached (198,157 of 200,000 tokens used in the last 24 h, "
                     "this call needs 6,508); try again in about 34 min."),
    ("... on requests per day (RPD): Limit 1000, Used 1000, Requested 1. ...", 600,
     "Groq daily request limit reached (1,000 of 1,000 requests used in the last 24 h, "
     "this call needs 1); try again in about 10 min."),
    ("Rate limit reached ... per day, wording changed", 61, "Groq daily limit reached; try again in about 2 min."),
    ("Rate limit reached ... on tokens per minute (TPM): Limit 8000", 300, None),
])
def test_groq_daily_limit_message(body, retry_after, expected):
    assert groq_daily_limit_message(body, retry_after) == expected
