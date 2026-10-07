"""Unit tests for backend/app/embed_v4.py. None of them call the API or need a key.

Run from the repo root:
    python -m pytest backend/tests
"""

import math

import numpy as np
import pytest

from backend.app.embed_v4 import (
    MAX_PIXELS,
    PATCH,
    WINDOW_SEC,
    RateLimiter,
    cache_key,
    cache_load,
    cache_save,
    fit_max_pixels,
    l2_normalize,
)


# --------------------------------------------------------------------------
# Resize math
# --------------------------------------------------------------------------

def test_fit_max_pixels_sample_page():
    # 150 DPI A4 page; the probe measured 644x896 at 7,360 tokens.
    assert fit_max_pixels(1241, 1754) == (644, 896)


@pytest.mark.parametrize("size", [(1241, 1754), (1754, 1241), (2480, 3508), (8000, 100), (1000, 1000)])
def test_fit_max_pixels_rules(size):
    w, h = size
    new_w, new_h = fit_max_pixels(w, h)
    scale = math.sqrt(MAX_PIXELS / (w * h))
    assert new_w * new_h <= MAX_PIXELS
    assert new_w % PATCH == 0 and new_h % PATCH == 0
    # Each side is the scaled side rounded down by less than one 28-px step,
    # so the aspect ratio is kept.
    assert w * scale - PATCH < new_w <= w * scale
    assert h * scale - PATCH < new_h <= h * scale


# (768, 784) is exactly MAX_PIXELS, so it is still within the limit.
@pytest.mark.parametrize("size", [(620, 877), (64, 90), (768, 784)])
def test_fit_max_pixels_small_images_unchanged(size):
    assert fit_max_pixels(*size) == size


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------

def test_l2_normalize_single_vector():
    out = l2_normalize(np.array([3.0, 4.0]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [0.6, 0.8], rtol=1e-6)


def test_l2_normalize_each_multi_row():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(5, 128)) * np.array([[0.5], [1.0], [2.0], [10.0], [0.99]])
    out = l2_normalize(rows)
    assert out.shape == (5, 128)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-6)
    # Same direction as before: cosine of each row with its original is 1.
    cos = np.sum(out * rows, axis=1) / np.linalg.norm(rows, axis=1)
    np.testing.assert_allclose(cos, 1.0, rtol=1e-6)


def test_l2_normalize_zero_vector_raises():
    with pytest.raises(ValueError):
        l2_normalize(np.array([[1.0, 0.0], [0.0, 0.0]]))


# --------------------------------------------------------------------------
# Cache keys
# --------------------------------------------------------------------------

BASE_ARGS = dict(model="jina-embeddings-v4", task="retrieval.passage", mode="single", kind="image", data=b"\x89PNG page bytes")


def test_cache_key_same_input_same_key():
    assert cache_key(**BASE_ARGS) == cache_key(**BASE_ARGS)
    assert len(cache_key(**BASE_ARGS)) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"model": "jina-clip-v2"},
        {"task": "retrieval.query"},
        {"mode": "multi"},
        {"kind": "text"},
        {"data": b"\x89PNG page byteS"},  # one byte different
    ],
)
def test_cache_key_any_change_gives_new_key(change):
    assert cache_key(**{**BASE_ARGS, **change}) != cache_key(**BASE_ARGS)


def test_cache_key_fields_do_not_run_together():
    a = cache_key("ab", "c", "single", "text", b"x")
    b = cache_key("a", "bc", "single", "text", b"x")
    assert a != b


# --------------------------------------------------------------------------
# Cache round trip
# --------------------------------------------------------------------------

def test_cache_round_trip_single(tmp_path):
    vec = l2_normalize(np.random.default_rng(1).normal(size=2048))
    cache_save("k_single", vec, cache_dir=tmp_path)
    assert np.load(tmp_path / "k_single.npy").dtype == np.float32
    loaded = cache_load("k_single", cache_dir=tmp_path)
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, vec, rtol=1e-6)


def test_cache_round_trip_multi_is_float16_on_disk(tmp_path):
    multi = l2_normalize(np.random.default_rng(2).normal(size=(747, 128)))
    cache_save("k_multi", multi, cache_dir=tmp_path)
    assert np.load(tmp_path / "k_multi.npy").dtype == np.float16
    loaded = cache_load("k_multi", cache_dir=tmp_path)
    assert loaded.dtype == np.float32 and loaded.shape == (747, 128)
    np.testing.assert_allclose(loaded, multi, atol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(loaded, axis=1), 1.0, rtol=1e-5)
    assert not list(tmp_path.glob("*.tmp"))  # temp file was renamed away


def test_cache_load_miss_returns_none(tmp_path):
    assert cache_load("not_there", cache_dir=tmp_path) is None


# --------------------------------------------------------------------------
# Rate limiter (fake clock, no real waiting)
# --------------------------------------------------------------------------

class FakeClock:
    """A clock that only moves when the limiter "sleeps"."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def make_limiter(rpm, tpm):
    clock = FakeClock()
    return RateLimiter(rpm, tpm, clock=clock, sleep=clock.sleep), clock


def test_limiter_no_wait_under_limits():
    limiter, _ = make_limiter(rpm=100, tpm=100_000)
    for _ in range(5):
        limiter.record(7_360)
    assert limiter.wait_time(7_360) == 0.0


def test_limiter_waits_for_token_budget():
    limiter, clock = make_limiter(rpm=100, tpm=20_000)
    limiter.record(8_000)  # t = 0
    clock.now = 10.0
    limiter.record(8_000)  # t = 10
    clock.now = 20.0
    # 16,000 used + 8,000 > 20,000: wait until the t=0 call leaves the window.
    assert limiter.wait_time(8_000) == pytest.approx(WINDOW_SEC - 20.0)
    limiter.acquire(8_000)
    assert clock.slept == [pytest.approx(40.0)]
    assert limiter.wait_time(8_000) == 0.0


def test_limiter_waits_for_request_budget():
    limiter, clock = make_limiter(rpm=2, tpm=1_000_000)
    limiter.record(1)  # t = 0
    clock.now = 5.0
    limiter.record(1)  # t = 5
    clock.now = 10.0
    assert limiter.wait_time(1) == pytest.approx(50.0)


def three_calls_of_4000_tokens():
    """Limiter with a 10,000 TPM budget and 4,000-token calls at t = 0, 1, 2; clock now at t = 3."""
    limiter, clock = make_limiter(rpm=100, tpm=10_000)
    for t in (0.0, 1.0, 2.0):
        clock.now = t
        limiter.record(4_000)
    clock.now = 3.0
    return limiter


def test_limiter_waits_until_two_old_calls_expire():
    limiter = three_calls_of_4000_tokens()
    # 12,000 used; a 6,000-token call fits once the t=0 and t=1 calls expire
    # (4,000 + 6,000 = 10,000), i.e. at t = 61.
    assert limiter.wait_time(6_000) == pytest.approx(1.0 + WINDOW_SEC - 3.0)  # 58 s


def test_limiter_waits_until_all_three_old_calls_expire():
    limiter = three_calls_of_4000_tokens()
    # A 9,000-token call still does not fit with one 4,000-token call left
    # (4,000 + 9,000 = 13,000), so it waits for the t=2 call too, i.e. t = 62.
    assert limiter.wait_time(9_000) == pytest.approx(2.0 + WINDOW_SEC - 3.0)  # 59 s


def test_limiter_oversized_call_waits_only_for_empty_window():
    limiter, _ = make_limiter(rpm=100, tpm=10_000)
    assert limiter.wait_time(50_000) == 0.0
