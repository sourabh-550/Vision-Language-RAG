"""
ratelimit.py
------------
Pacing and retries shared by every external API client (Jina, Groq).

  * ``RateLimiter`` keeps calls under a request limit and a token limit over a
    rolling window (60 s by default; Groq's daily limits use a 24 h window).
  * ``request_with_retry`` sends one HTTP request with a timeout, and retries
    429, 5xx and network errors, waiting for ``retry-after`` when the server
    sends it and otherwise backing off 2, 4, 8... seconds.

This code was moved here unchanged from embed_v4.py (First real answer, task
6) so the answer module can use it too.
"""

import logging
import threading
import time
from collections import deque
from typing import Callable

import requests

log = logging.getLogger(__name__)

TIMEOUT_SEC = 60
MAX_TRIES = 5
MAX_WAIT_SEC = 120

WINDOW_SEC = 60.0


class ApiError(RuntimeError):
    """An API refused a request with a 4xx status that retrying will not fix."""

    def __init__(self, message: str, status: int, body: str) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class RetryAfterTooLongError(ApiError):
    """The server asked us to wait longer than MAX_WAIT_SEC (e.g. a daily limit), so we gave up at once."""

    def __init__(self, message: str, status: int, body: str, retry_after: float) -> None:
        super().__init__(message, status, body)
        self.retry_after = retry_after  # seconds, as the server sent it


class RetriesExhaustedError(RuntimeError):
    """Every try failed with a 429, a 5xx or a network error."""


# --------------------------------------------------------------------------
# Pacing
# --------------------------------------------------------------------------

class RateLimiter:
    """Keeps requests and tokens within limits over a rolling window.

    ``clock`` and ``sleep`` can be replaced in tests, so the waiting logic can
    be checked without real waiting.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window_sec: float = WINDOW_SEC,
    ) -> None:
        self.rpm = rpm  # requests allowed per window
        self.tpm = tpm  # tokens allowed per window
        self.window_sec = window_sec
        self._clock = clock
        self._sleep = sleep
        self._events: deque[tuple[float, int]] = deque()  # (time, tokens), oldest first
        self._lock = threading.Lock()  # the API server indexes and answers in different threads

    def _prune(self, now: float) -> None:
        """Drop calls older than the window."""
        while self._events and now - self._events[0][0] >= self.window_sec:
            self._events.popleft()

    def wait_time(self, tokens: int) -> float:
        """Return how many seconds to wait before a call costing *tokens* fits.

        A call bigger than the whole token budget only waits for an empty window.
        """
        now = self._clock()
        with self._lock:
            self._prune(now)
            events = list(self._events)
        tokens = min(tokens, self.tpm)
        count = len(events)
        used = sum(t for _, t in events)
        if count + 1 <= self.rpm and used + tokens <= self.tpm:
            return 0.0
        # Walk forward through the oldest calls until enough of them have expired.
        for event_time, event_tokens in events:
            count -= 1
            used -= event_tokens
            if count + 1 <= self.rpm and used + tokens <= self.tpm:
                return event_time + self.window_sec - now
        return 0.0  # unreachable: an empty window always fits

    def acquire(self, tokens: int) -> float:
        """Sleep until a call costing *tokens* fits within the limits.

        Returns:
            float: Total seconds slept (0.0 if the call fitted straight away).
        """
        waited = 0.0
        while (wait := self.wait_time(tokens)) > 0:
            log.info("Pacing: waiting %.1fs to stay under %d RPM / %d TPM", wait, self.rpm, self.tpm)
            self._sleep(wait)
            waited += wait
        return waited

    def record(self, tokens: int) -> None:
        """Remember a finished call and the tokens it actually used."""
        with self._lock:
            self._events.append((self._clock(), tokens))


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def retry_after_seconds(response: requests.Response) -> float | None:
    """Return the server's ``retry-after`` value in seconds, or None if absent/unreadable."""
    value = response.headers.get("retry-after")
    try:
        return max(float(value), 1.0) if value else None
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


def request_with_retry(
    method: str,
    url: str,
    headers: dict,
    payload: dict | None,
    service: str,
    sleep: Callable[[float], None] = time.sleep,
    before_try: Callable[[], object] | None = None,
) -> requests.Response:
    """Send one request and return its 200 response, retrying when that can help.

    Retries 429, 5xx and network errors up to MAX_TRIES times, waiting for
    ``retry-after`` when the server sends it and otherwise backing off
    2, 4, 8... seconds (capped at MAX_WAIT_SEC). A ``retry-after`` longer than
    MAX_WAIT_SEC (a daily limit, say) is not waited out: the call fails at once.

    Args:
        method (str): "GET" or "POST".
        url (str): Full URL.
        headers (dict): Request headers (including the API key).
        payload (dict | None): JSON body, or None.
        service (str): Name used in errors and logs, e.g. "Jina" or "Groq".
        sleep: Function used to wait; replaced in tests.
        before_try: Called before every try, retries included (e.g. a pacer's acquire).

    Returns:
        requests.Response: The HTTP 200 response.

    Raises:
        ApiError: On any other 4xx (the status and body are kept on the error).
        RetryAfterTooLongError: When the server asks for a wait longer than MAX_WAIT_SEC.
        RetriesExhaustedError: When every try failed.
    """
    backoff = 2.0
    for attempt in range(1, MAX_TRIES + 1):
        if before_try is not None:
            before_try()
        try:
            response = requests.request(method, url, headers=headers, json=payload, timeout=TIMEOUT_SEC)
        except (requests.Timeout, requests.ConnectionError) as e:
            reason, wait = f"network error ({type(e).__name__})", backoff
        else:
            if response.status_code == 200:
                return response
            if response.status_code != 429 and response.status_code < 500:
                raise ApiError(
                    f"{service} API rejected the request (HTTP {response.status_code}): {response.text[:500]}",
                    response.status_code,
                    response.text,
                )
            reason = f"HTTP {response.status_code}"
            server_wait = retry_after_seconds(response)
            if response.status_code == 429:
                # The body names the limit that was hit; log it with the raw retry-after (before the cap).
                log.warning("%s 429: retry-after %s, body: %s",
                            service, response.headers.get("retry-after", "not sent"), response.text)
            if server_wait is not None and server_wait > MAX_WAIT_SEC:
                raise RetryAfterTooLongError(
                    f"{service} asked us to wait {server_wait:.0f}s (HTTP {response.status_code}), "
                    f"longer than the {MAX_WAIT_SEC}s we wait: {response.text[:500]}",
                    response.status_code,
                    response.text,
                    server_wait,
                )
            wait = server_wait or backoff
        if attempt == MAX_TRIES:
            raise RetriesExhaustedError(f"{service} request failed after {MAX_TRIES} tries: {reason}")
        wait = min(wait, MAX_WAIT_SEC)
        log.warning("%s %s; waiting %.0fs before try %d/%d", service, reason, wait, attempt + 1, MAX_TRIES)
        sleep(wait)
        backoff *= 2
    raise AssertionError("unreachable")
