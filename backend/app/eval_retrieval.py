"""
eval_retrieval.py
-----------------
Retrieval comparison on the hand-written questions (First real answer, task 8,
part 2a). No Groq calls: this measures only which pages each method finds.

Three methods rank every PDF page for every question:
  clip-v2     jina-clip-v2 cosine (baseline, clip_store.py)
  v4-single   Jina v4 single-vector cosine (FAISS stage 1 only)
  v4-maxsim   Jina v4 FAISS top 20, reranked by MaxSim (the real pipeline)

Metrics, over answerable questions (a hit = ANY expected page in the top k):
  hit@1, hit@3  share of questions with a hit in the top 1 / top 3
  MRR           mean of 1 / (rank of the first expected page), 0 if absent
  chance        the same three numbers expected from a random page order,
                given each question's page count and number of expected pages
They are reported overall, per PDF and per question type. Unanswerable
questions only get their top page and score per method recorded.

Each run writes eval/results/retrieval_<UTC stamp>.json (everything, for the
report) and a .md file with the same tables.

Run from the repo root:
    python -m backend.app.eval_retrieval                  # run and save results
    python -m backend.app.eval_retrieval --expect-cached --no-save   # rerun check: 0 API calls
"""

import argparse
import json
import logging
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .ask import check_settings
from .clip_store import index_clip, rank_clip
from .config import MissingConfigError, print_utf8, require
from .doc_store import RENDER_DPI, file_sha256, index_pdf, load_store
from .embed_images import CLIP_IMAGE_MAX_SIDE, TASK_QUERY as CLIP_TASK_QUERY, clip_stats, embed_text
from .embed_v4 import MAX_PIXELS, TASK_PAGE, TASK_QUERY, embed_query, stats
from .eval_set import DEFAULT_QUESTIONS, EVAL_DIR, PDF_DIRS, QUESTION_TYPES, EvalSetError, load_eval_set
from .search import DEFAULT_CANDIDATES, check_model, rank

log = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = EVAL_DIR / "results"

METHODS = ("clip-v2", "v4-single", "v4-maxsim")
METHOD_LABELS = {"clip-v2": "clip-v2", "v4-single": "v4 single", "v4-maxsim": "v4 + MaxSim"}
KS = (1, 3)
METRICS = ("hit@1", "hit@3", "mrr")
JINA_SETTINGS = ("JINA_API_KEY", "JINA_EMBED_URL", "JINA_EMBED_MODEL", "JINA_CLIP_MODEL")
HIT_RULE = "a hit means ANY expected page is in the top k"


# --------------------------------------------------------------------------
# Metrics (pure functions)
# --------------------------------------------------------------------------

def _check_expected(expected) -> set[int]:
    """Return the expected pages as a set, refusing an empty list (unanswerable questions have no rank)."""
    pages = set(expected)
    if not pages:
        raise ValueError("Rank metrics need at least one expected page.")
    return pages


def first_hit_rank(ranking: list[int], expected) -> int | None:
    """Return the 1-based rank of the first expected page in *ranking*, or None if none appears.

    Raises:
        ValueError: If *expected* is empty.
    """
    pages = _check_expected(expected)
    for rank_no, page in enumerate(ranking, start=1):
        if page in pages:
            return rank_no
    return None


def hit_at_k(ranking: list[int], expected, k: int) -> bool:
    """Return True if any expected page is among the first *k* pages of *ranking*.

    Raises:
        ValueError: If k < 1 or *expected* is empty.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")
    found = first_hit_rank(ranking, expected)
    return found is not None and found <= k


def reciprocal_rank(ranking: list[int], expected) -> float:
    """Return 1 / (rank of the first expected page), or 0.0 if no expected page is ranked.

    Raises:
        ValueError: If *expected* is empty.
    """
    found = first_hit_rank(ranking, expected)
    return 0.0 if found is None else 1.0 / found


def _check_counts(n_pages: int, n_expected: int) -> None:
    if not 1 <= n_expected <= n_pages:
        raise ValueError(f"Need 1 <= expected pages <= pages, got {n_expected} of {n_pages}.")


def chance_hit_at_k(n_pages: int, n_expected: int, k: int) -> float:
    """Return the chance that a random page order puts an expected page in its top *k*.

    It is 1 minus the chance that all k top pages are wrong:
    1 - C(n - m, k) / C(n, k), for n pages of which m are expected.

    Raises:
        ValueError: If k < 1 or not 1 <= n_expected <= n_pages.
    """
    _check_counts(n_pages, n_expected)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")
    k = min(k, n_pages)
    return 1.0 - math.comb(n_pages - n_expected, k) / math.comb(n_pages, k)


def chance_mrr(n_pages: int, n_expected: int) -> float:
    """Return the expected reciprocal rank of the first expected page in a random page order.

    The first expected page is at rank r with probability
    C(n - r, m - 1) / C(n, m), so the result is the sum of that times 1 / r.

    Raises:
        ValueError: If not 1 <= n_expected <= n_pages.
    """
    _check_counts(n_pages, n_expected)
    total = math.comb(n_pages, n_expected)
    return sum(math.comb(n_pages - r, n_expected - 1) / total / r for r in range(1, n_pages - n_expected + 2))


def score_ranking(ranking: list[int], expected) -> dict:
    """Return one method's metrics for one answerable question.

    Returns:
        dict: ``first_hit_rank`` (int or None), ``hit@1``, ``hit@3`` (bools)
            and ``rr`` (reciprocal rank).
    """
    result = {"first_hit_rank": first_hit_rank(ranking, expected)}
    for k in KS:
        result[f"hit@{k}"] = hit_at_k(ranking, expected, k)
    result["rr"] = reciprocal_rank(ranking, expected)
    return result


def chance_scores(n_pages: int, n_expected: int) -> dict:
    """Return the chance-level ``hit@1``, ``hit@3`` and ``mrr`` for one question."""
    result = {f"hit@{k}": chance_hit_at_k(n_pages, n_expected, k) for k in KS}
    result["mrr"] = chance_mrr(n_pages, n_expected)
    return result


def summarize(records: list[dict], key: str | None = None, order: list[str] | None = None) -> dict:
    """Average the answerable questions' metrics, overall or per group.

    Args:
        records (list[dict]): Question records as built by ``run``; each
            answerable one has ``methods[m]`` with hit@1 / hit@3 / rr and a
            ``chance`` dict. Unanswerable records (``expected_pages`` empty)
            are skipped.
        key (str | None): Group by this record field (e.g. ``"pdf"`` or
            ``"type"``); None puts everything in one group, ``"all"``.
        order (list[str] | None): Group order in the result; groups not in it
            come after, sorted. Groups with no answerable question are left out.

    Returns:
        dict: group -> ``{"n": count, "methods": {method: {"hit@1", "hit@3",
            "mrr"}}, "chance": {"hit@1", "hit@3", "mrr"}}``, every value a mean
            between 0 and 1.
    """
    groups: dict[str, list[dict]] = {}
    for record in records:
        if record["expected_pages"]:
            groups.setdefault("all" if key is None else record[key], []).append(record)
    names = [g for g in (order or []) if g in groups] + sorted(g for g in groups if g not in (order or []))

    summary = {}
    for name in names:
        rows = groups[name]
        methods = {}
        for method in rows[0]["methods"]:
            scored = [r["methods"][method] for r in rows]
            methods[method] = {
                **{f"hit@{k}": statistics.fmean(s[f"hit@{k}"] for s in scored) for k in KS},
                "mrr": statistics.fmean(s["rr"] for s in scored),
            }
        chance = {m: statistics.fmean(r["chance"][m] for r in rows) for m in METRICS}
        summary[name] = {"n": len(rows), "methods": methods, "chance": chance}
    return summary


# --------------------------------------------------------------------------
# Run (API calls, cached)
# --------------------------------------------------------------------------

def _usage(before: tuple[int, int, int], after: tuple[int, int, int]) -> dict:
    return {"api_calls": after[0] - before[0], "cache_hits": after[1] - before[1], "tokens": after[2] - before[2]}


def _snapshot(s) -> tuple[int, int, int]:
    return s.api_calls, s.cache_hits, s.tokens


def porcelain_paths(output: str) -> list[str]:
    """Return the changed or untracked paths in ``git status --porcelain=v1 -z`` *output*, sorted.

    Each entry is "XY path"; a rename or copy (R / C in XY) is followed by an
    extra entry with the old path, which is skipped. Paths are repo-relative
    with "/" separators. Gitignored files never appear.
    """
    entries = output.split("\0")
    paths, i = set(), 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        paths.add(entry[3:])
        if "R" in entry[:2] or "C" in entry[:2]:
            i += 1  # skip the old path
    return sorted(paths)


def is_ignored(path: str, ignore: tuple[str, ...]) -> bool:
    """True if *path* is one of *ignore*, or inside one of its folders (entries ending in "/")."""
    return any(path == rule or (rule.endswith("/") and path.startswith(rule)) for rule in ignore)


def git_info(ignore: tuple[str, ...] = ()) -> dict:
    """Return the current commit and the uncommitted changes (read-only git calls).

    The tree is dirty when ``git status`` lists any changed, staged or
    untracked file that is not gitignored, except paths in *ignore* (for
    example files the evaluation itself writes).

    Returns:
        dict: ``commit`` (short hash), ``dirty`` (bool) and ``dirty_paths``
            (the files that made it dirty); None values if git is unavailable.
    """
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout

    commit = git("rev-parse", "--short", "HEAD")
    status = git("status", "--porcelain=v1", "-z", "--untracked-files=all")
    if status is None:
        return {"commit": commit and commit.strip(), "dirty": None, "dirty_paths": None}
    paths = [p for p in porcelain_paths(status) if not is_ignored(p, ignore)]
    return {"commit": commit and commit.strip(), "dirty": bool(paths), "dirty_paths": paths}


def settings(clip_model: str, v4_model: str) -> dict:
    """Return the run's settings, as recorded in the results file."""
    return {
        "render_dpi": RENDER_DPI,
        "hit_rule": HIT_RULE,
        "ks": list(KS),
        "chance": "expected value for a random page order, averaged over the group's questions",
        "methods": {
            "clip-v2": {
                "model": clip_model,
                "page_image": "full size" if CLIP_IMAGE_MAX_SIDE is None else f"longer side shrunk to {CLIP_IMAGE_MAX_SIDE} px",
                "page_task": None,
                "query_task": CLIP_TASK_QUERY,
                "score": "cosine (IndexFlatIP on L2-normalized 1024-dim vectors)",
                "pages_ranked": "all",
            },
            "v4-single": {
                "model": v4_model,
                "page_image": f"resized to fit {MAX_PIXELS:,} pixels",
                "page_task": TASK_PAGE,
                "query_task": TASK_QUERY,
                "score": "cosine (IndexFlatIP on L2-normalized 2048-dim vectors)",
                "pages_ranked": f"top {DEFAULT_CANDIDATES}",
            },
            "v4-maxsim": {
                "model": v4_model,
                "page_image": f"resized to fit {MAX_PIXELS:,} pixels",
                "page_task": TASK_PAGE,
                "query_task": TASK_QUERY,
                "score": f"MaxSim on 128-dim multi-vectors, reranking the FAISS top {DEFAULT_CANDIDATES}",
                "pages_ranked": f"top {DEFAULT_CANDIDATES}",
            },
        },
    }


def run(questions_path: Path) -> dict:
    """Index every PDF, rank every question with the three methods, and return the full result.

    Raises:
        EvalSetError: If the question file has problems.
        MissingConfigError: If a Jina setting is missing.
    """
    eval_set = load_eval_set(questions_path, pdf_dirs=PDF_DIRS)
    check_settings(JINA_SETTINGS)
    clip_model, v4_model = require("JINA_CLIP_MODEL"), require("JINA_EMBED_MODEL")
    t_start = time.monotonic()

    # 1. Index: v4 (index_pdf) first, because clip-v2 reuses its page images.
    pdfs, stores, clip_stores, indexing = {}, {}, {}, {}
    for name, pdf in eval_set.pdfs.items():
        v4_before = _snapshot(stats)
        doc_id = index_pdf(pdf.path)
        v4_after, clip_before = _snapshot(stats), _snapshot(clip_stats)
        stores[name] = load_store(doc_id)
        check_model(stores[name], v4_model)
        clip_stores[name] = index_clip(doc_id)
        indexing[name] = {"v4": _usage(v4_before, v4_after), "clip-v2": _usage(clip_before, _snapshot(clip_stats))}
        pdfs[name] = {"sha256": pdf.sha256, "doc_id": doc_id, "page_count": pdf.page_count, "source_url": pdf.source_url}
        log.info("Indexed %s (%s, %d pages): v4 %s tokens, clip-v2 %s tokens", name, doc_id, pdf.page_count,
                 f"{indexing[name]['v4']['tokens']:,}", f"{indexing[name]['clip-v2']['tokens']:,}")

    # 2. Rank every question with every method.
    v4_before, clip_before = _snapshot(stats), _snapshot(clip_stats)
    records = []
    for q in eval_set.questions:
        store = stores[q.pdf]
        v4_query = embed_query(q.question)
        single = rank(store, v4_query, DEFAULT_CANDIDATES, rerank=False)
        reranked = rank(store, v4_query, DEFAULT_CANDIDATES, rerank=True)
        clip = rank_clip(clip_stores[q.pdf], embed_text(q.question))

        methods = {
            "clip-v2": {"ranking": [p for p, _ in clip], "scores": [round(s, 6) for _, s in clip]},
            "v4-single": {"ranking": [r.page for r in single], "scores": [round(r.faiss_score, 6) for r in single]},
            "v4-maxsim": {"ranking": [r.page for r in reranked], "scores": [round(r.maxsim, 6) for r in reranked],
                          "per_token": [round(r.maxsim_per_token, 6) for r in reranked]},
        }
        record = {"id": q.id, "pdf": q.pdf, "type": q.type, "question": q.question,
                  "expected_pages": list(q.expected_pages), "page_count": store.page_count, "methods": methods}
        if q.expected_pages:
            for method in METHODS:
                methods[method].update(score_ranking(methods[method]["ranking"], q.expected_pages))
            record["chance"] = chance_scores(store.page_count, len(q.expected_pages))
        records.append(record)
    questions_usage = {"v4": _usage(v4_before, _snapshot(stats)), "clip-v2": _usage(clip_before, _snapshot(clip_stats))}

    pdf_order = list(eval_set.pdfs)
    type_order = [t for t in QUESTION_TYPES if t != "unanswerable"]
    return {
        "kind": "retrieval",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "questions_file": Path(questions_path).resolve().relative_to(_REPO).as_posix()
        if Path(questions_path).resolve().is_relative_to(_REPO) else str(questions_path),
        "questions_sha256": file_sha256(questions_path),
        "counts": {"questions": len(records), "answerable": sum(1 for r in records if r["expected_pages"]),
                   "unanswerable": sum(1 for r in records if not r["expected_pages"])},
        "pdfs": pdfs,
        "settings": settings(clip_model, v4_model),
        "methods": list(METHODS),
        "summary": {
            "overall": summarize(records),
            "by_pdf": summarize(records, "pdf", pdf_order),
            "by_type": summarize(records, "type", type_order),
        },
        "questions": records,
        "jina_usage": {
            "indexing": indexing,
            "questions": questions_usage,
            "total": {"v4": _usage((0, 0, 0), _snapshot(stats)), "clip-v2": _usage((0, 0, 0), _snapshot(clip_stats))},
        },
        "seconds": round(time.monotonic() - t_start, 1),
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _summary_table(summary: dict, group_label: str) -> list[str]:
    head = [METHOD_LABELS[m] for m in METHODS]
    lines = [f"| {group_label} | n | metric | " + " | ".join(head) + " | chance |",
             "|---|---|---|" + "---|" * (len(head) + 1)]
    for name, group in summary.items():
        n = group["n"]
        for metric in METRICS:
            cells = []
            for method in METHODS:
                value = group["methods"][method][metric]
                cells.append(f"{value:.3f}" if metric == "mrr" else f"{_pct(value)} ({round(value * n)}/{n})")
            chance = group["chance"][metric]
            cells.append(f"{chance:.3f}" if metric == "mrr" else _pct(chance))
            label = metric.upper() if metric == "mrr" else metric
            lines.append(f"| {name} | {n} | {label} | " + " | ".join(cells) + " |")
    return lines


def _top_score(method: str, entry: dict) -> float:
    """The comparable top score: cosine for clip-v2 and v4 single, MaxSim per query token for v4 + MaxSim."""
    return entry["per_token"][0] if method == "v4-maxsim" else entry["scores"][0]


def to_markdown(result: dict) -> str:
    """Return the results as Markdown tables (the .md file and the printed report)."""
    s = result["settings"]["methods"]
    git = result["git"]
    counts = result["counts"]
    out = [
        f"# Retrieval comparison, {result['created_utc']}",
        "",
        f"- Commit `{git['commit']}`{' (with uncommitted changes)' if git['dirty'] else ''}; "
        f"questions `{result['questions_file']}` (sha256 `{result['questions_sha256'][:12]}…`): "
        f"{counts['questions']} questions, {counts['answerable']} answerable, {counts['unanswerable']} unanswerable.",
        f"- clip-v2: `{s['clip-v2']['model']}`, pages {s['clip-v2']['page_image']}, query task `{s['clip-v2']['query_task']}`, all pages ranked.",
        f"- v4: `{s['v4-single']['model']}`, pages {s['v4-single']['page_image']}; "
        f"v4 + MaxSim reranks the FAISS {s['v4-single']['pages_ranked']}.",
        f"- Pages rendered at {result['settings']['render_dpi']} DPI. {HIT_RULE.capitalize()}. "
        "MRR uses 1 / rank of the first expected page (0 if absent). "
        "Chance = expected value for a random page order.",
        "",
        "## Overall", "", *_summary_table(result["summary"]["overall"], "group"), "",
        "## Per PDF", "", *_summary_table(result["summary"]["by_pdf"], "PDF"), "",
        "## Per question type", "", *_summary_table(result["summary"]["by_type"], "type"), "",
        "## Per question (answerable)", "",
        "Top 3 pages per method, then the rank of the first expected page (– = not ranked).", "",
        "| id | type | pages | expected | " + " | ".join(f"{METHOD_LABELS[m]} top 3" for m in METHODS)
        + " | first-hit rank (" + " / ".join(METHOD_LABELS[m] for m in METHODS) + ") |",
        "|---|---|---|---|" + "---|" * (len(METHODS) + 1),
    ]
    for r in result["questions"]:
        if not r["expected_pages"]:
            continue
        tops = [", ".join(str(p) for p in r["methods"][m]["ranking"][:3]) for m in METHODS]
        ranks = " / ".join(str(r["methods"][m]["first_hit_rank"] or "–") for m in METHODS)
        out.append(f"| {r['id']} | {r['type']} | {r['page_count']} | {', '.join(map(str, r['expected_pages']))} | "
                   + " | ".join(tops) + f" | {ranks} |")

    out += ["", "## Unanswerable questions: top page and score", "",
            "Scores: cosine for clip-v2 and v4 single, MaxSim per query token for v4 + MaxSim.", "",
            "| id | PDF | " + " | ".join(METHOD_LABELS[m] for m in METHODS) + " |",
            "|---|---|" + "---|" * len(METHODS)]
    for r in result["questions"]:
        if r["expected_pages"]:
            continue
        cells = [f"p{r['methods'][m]['ranking'][0]}: {_top_score(m, r['methods'][m]):.4f}" for m in METHODS]
        out.append(f"| {r['id']} | {r['pdf']} | " + " | ".join(cells) + " |")
    answerable = [r for r in result["questions"] if r["expected_pages"]]
    if answerable:
        cells = []
        for m in METHODS:
            tops = [_top_score(m, r["methods"][m]) for r in answerable]
            cells.append(f"{min(tops):.4f} / {statistics.median(tops):.4f} / {max(tops):.4f}")
        out.append("| *answerable, for comparison (min / median / max)* | | " + " | ".join(cells) + " |")

    usage = result["jina_usage"]
    out += ["", "## Jina usage (this run)", "", "| step | v4 calls | v4 tokens | clip-v2 calls | clip-v2 tokens | cache hits |",
            "|---|---|---|---|---|---|"]
    steps = [(f"index {name}", u) for name, u in usage["indexing"].items()] + [("questions", usage["questions"]),
                                                                               ("total", usage["total"])]
    for label, u in steps:
        hits = u["v4"]["cache_hits"] + u["clip-v2"]["cache_hits"]
        out.append(f"| {label} | {u['v4']['api_calls']} | {u['v4']['tokens']:,} | {u['clip-v2']['api_calls']} | "
                   f"{u['clip-v2']['tokens']:,} | {hits} |")
    out.append("")
    return "\n".join(out)


def save(result: dict, results_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    """Write ``retrieval_<UTC stamp>.json`` and ``.md`` into *results_dir*; return both paths."""
    stamp = datetime.fromisoformat(result["created_utc"]).strftime("%Y%m%d-%H%M%SZ")
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"retrieval_{stamp}.json"
    md_path = results_dir / f"retrieval_{stamp}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(to_markdown(result), encoding="utf-8", newline="\n")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    """Run the comparison, print the tables, and save the results (exit 0), or print the problem (exit 1)."""
    parser = argparse.ArgumentParser(description="Compare clip-v2, v4 single and v4 + MaxSim retrieval.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="question file (default: eval/questions.json)")
    parser.add_argument("--expect-cached", action="store_true", help="exit 1 if any embedding API call was made")
    parser.add_argument("--no-save", action="store_true", help="print the tables but write no results files")
    args = parser.parse_args(argv)
    print_utf8()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    try:
        result = run(Path(args.questions))
    except (FileNotFoundError, EvalSetError, MissingConfigError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(to_markdown(result))
    if not args.no_save:
        json_path, md_path = save(result)
        print(f"Saved {json_path.relative_to(_REPO).as_posix()} and {md_path.name}", file=sys.stderr)
    calls = stats.api_calls + clip_stats.api_calls
    if args.expect_cached and calls:
        print(f"FAIL: expected 0 API calls (all cache hits), but made {calls}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
