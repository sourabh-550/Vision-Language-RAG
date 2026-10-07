"""Unit tests for backend/app/ratelimit.py (shared by Jina and Groq). No API calls.

The RateLimiter's per-minute math is tested in test_embed_v4.py; these tests
cover the custom window and the HTTP retry loop with a fake ``requests.request``.

Run from the repo root:
    python -m pytest backend/tests
"""

import pytest
import requests

from backend.app import ratelimit
from backend.app.ratelimit import (
    MAX_TRIES,
    ApiError,
    RateLimiter,
    RetriesExhaustedError,
    RetryAfterTooLongError,
    request_with_retry,
)


class FakeResponse:
    def __init__(self, status, headers=None, text=""):
        self.status_code = status
        self.headers = headers or {}
        self.text = text


@pytest.fixture
def http(monkeypatch):
    queue = []

    def fake(method, url, headers=None, json=None, timeout=None):
        assert timeout == ratelimit.TIMEOUT_SEC
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(ratelimit.requests, "request", fake)
    return queue


def call(slept):
    return request_with_retry("POST", "https://api.test/x", {}, {"a": 1}, service="Test", sleep=slept.append)


def test_200_returns_response(http):
    ok = FakeResponse(200)
    http.append(ok)
    assert call([]) is ok


def test_429_honors_retry_after(http):
    slept = []
    http.extend([FakeResponse(429, {"retry-after": "10"}), FakeResponse(200)])
    call(slept)
    assert slept == [10.0]


def test_429_logs_body_and_raw_retry_after(http, caplog):
    slept = []
    body = '{"error": {"message": "Rate limit reached ... (ITPM): Limit 7000"}}'
    http.extend([FakeResponse(429, {"retry-after": "30"}, body), FakeResponse(200)])
    with caplog.at_level("WARNING", logger="backend.app.ratelimit"):
        call(slept)
    assert slept == [30.0]
    assert f"Test 429: retry-after 30, body: {body}" in caplog.messages


def test_retry_after_longer_than_the_cap_raises_without_waiting(http, caplog):
    slept = []
    body = '{"error": {"message": "Rate limit reached ... tokens per day (TPD): Limit 200000"}}'
    http.extend([FakeResponse(429, {"retry-after": "2016"}, body), FakeResponse(200)])
    with caplog.at_level("WARNING", logger="backend.app.ratelimit"):
        with pytest.raises(RetryAfterTooLongError) as info:
            call(slept)
    assert slept == []
    assert len(http) == 1  # the 200 was never requested
    assert (info.value.status, info.value.body, info.value.retry_after) == (429, body, 2016.0)
    assert isinstance(info.value, ApiError)
    assert f"Test 429: retry-after 2016, body: {body}" in caplog.messages  # still logged


def test_retry_after_equal_to_the_cap_is_waited(http):
    slept = []
    http.extend([FakeResponse(429, {"retry-after": str(ratelimit.MAX_WAIT_SEC)}), FakeResponse(200)])
    call(slept)
    assert slept == [float(ratelimit.MAX_WAIT_SEC)]


def test_before_try_runs_before_every_try(http):
    events = []
    http.extend([FakeResponse(429, {"retry-after": "5"}), FakeResponse(503), FakeResponse(200)])
    request_with_retry("POST", "https://api.test/x", {}, {}, service="Test",
                       sleep=lambda s: events.append(f"sleep {s:g}"), before_try=lambda: events.append("pace"))
    assert events == ["pace", "sleep 5", "pace", "sleep 4", "pace"]


def test_429_without_retry_after_backs_off(http):
    slept = []
    http.extend([FakeResponse(429), FakeResponse(429), FakeResponse(200)])
    call(slept)
    assert slept == [2.0, 4.0]


def test_network_error_is_retried(http):
    slept = []
    http.extend([requests.ConnectionError("down"), FakeResponse(200)])
    call(slept)
    assert slept == [2.0]


def test_gives_up_after_max_tries(http):
    slept = []
    http.extend([FakeResponse(503)] * MAX_TRIES)
    with pytest.raises(RetriesExhaustedError, match=f"Test request failed after {MAX_TRIES} tries: HTTP 503"):
        call(slept)
    assert slept == [2.0, 4.0, 8.0, 16.0]


def test_other_4xx_raises_api_error_without_retry(http):
    http.extend([FakeResponse(401, text='{"error": "bad key"}'), FakeResponse(200)])
    with pytest.raises(ApiError, match=r"Test API rejected the request \(HTTP 401\)") as info:
        call([])
    assert info.value.status == 401
    assert "bad key" in info.value.body
    assert len(http) == 1  # the 200 was never requested


def test_limiter_custom_window():
    now = [0.0]
    limiter = RateLimiter(rpm=1_000, tpm=100, clock=lambda: now[0], window_sec=3_600)
    limiter.record(80)
    now[0] = 600.0
    assert limiter.wait_time(50) == pytest.approx(3_000.0)  # until t = 3,600
    now[0] = 3_600.0
    assert limiter.wait_time(50) == 0.0
