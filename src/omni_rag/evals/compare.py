"""Compare finished eval runs on the same eval set, case by case.

Runs are compared pairwise over the cases where both have a value: a paired
bootstrap of the per-case differences. A difference whose 95% interval includes
zero is reported as "no measurable change", whatever its sign.

A comparison is only as good as its pairs. When a metric is defined for a case
in one run and not in the other (the answer failed, the judge failed, one run
refused), the cases that remain are not the same sample for both runs, and a
run could gain simply by failing where the other struggled. Such a metric is
labelled "not_comparable" and its dropped pairs are counted, with the reason on
each side. `failure_rate`, `faithfulness_strict` and `correctness_strict` are
defined for every case a run stored, so they are the ones to read then.
"""

import re
from collections import Counter
from typing import Any
from uuid import UUID

from omni_rag.evals.runner import (
    JUDGED_METRICS,
    _scores,
    case_values,
    is_generation_metric,
    is_retrieval_metric,
    missing_reason,
)
from omni_rag.evals.stats import paired_bootstrap_diff

# For these a smaller number is the better one.
LOWER_IS_BETTER = frozenset({"latency_ms", "cost_usd", "wrongly_refused", "failure_rate"})
MIN_PAIRS = 2  # one case cannot show a difference between runs
NOT_COMPARABLE = "not_comparable"
_HIT = re.compile(r"hit@\d+")


def label(metric: str, mean_diff: float, measurable: bool) -> str:
    if not measurable or mean_diff == 0:
        return "no measurable change"
    improved = mean_diff < 0 if metric in LOWER_IS_BETTER else mean_diff > 0
    return "better" if improved else "worse"


def values_by_case(rows: list[Any]) -> dict[UUID, dict[str, float]]:
    return {row["case_id"]: case_values(row) for row in rows}


def paired_differences(
    baseline: dict[UUID, dict[str, float]],
    other: dict[UUID, dict[str, float]],
    *,
    baseline_rows: dict[UUID, Any] | None = None,
    other_rows: dict[UUID, Any] | None = None,
    unlabelled: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Per metric measured by both runs: mean of (other - baseline) over the
    cases where both have a value, its interval, a label that knows which
    direction is better, and `pairs`: how many were used and how many dropped.

    A metric with a dropped pair (a value on one side only) is labelled
    "not_comparable". `unlabelled` maps metric names to a reason they must not
    be labelled at all (the runs used different judges, thresholds or corpora).
    The rows, when given, supply the reason a value is missing on each side.
    Returns {"metrics": {...}, "skipped_metrics": [...]}: the latter are metrics
    only one of the two runs measured.
    """
    cases = list(dict.fromkeys([*baseline, *other]))
    in_baseline = {m for v in baseline.values() for m in v}
    in_other = {m for v in other.values() for m in v}
    skipped = [
        {"metric": m, "missing_in": "other" if m in in_baseline else "baseline"}
        for m in sorted(in_baseline ^ in_other)
    ]
    out: dict[str, dict[str, Any]] = {}
    for metric in sorted(in_baseline & in_other):
        pairs: list[tuple[float, float]] = []
        only_baseline = only_other = 0
        reasons: dict[str, Counter[str]] = {"baseline": Counter(), "other": Counter()}
        for case in cases:
            a, b = baseline.get(case, {}).get(metric), other.get(case, {}).get(metric)
            if a is not None and b is not None:
                pairs.append((a, b))
            elif a is not None or b is not None:
                side, rows = ("other", other_rows) if b is None else ("baseline", baseline_rows)
                only_baseline += b is None
                only_other += a is None
                row = rows.get(case) if rows is not None else None
                reasons[side][missing_reason(row, metric) if row is not None else "not_run"] += 1
        dropped = only_baseline + only_other
        entry: dict[str, Any] = {
            "n": len(pairs),
            "pairs": {
                "used": len(pairs),
                "dropped": dropped,
                "baseline_only": only_baseline,
                "other_only": only_other,
                # why the side without a value has none
                "reasons": {side: dict(counts) for side, counts in reasons.items()},
            },
        }
        if len(pairs) < MIN_PAIRS:
            entry["label"] = "too few cases to compare"
        else:
            diff = paired_bootstrap_diff([a for a, _ in pairs], [b for _, b in pairs])
            entry |= {"mean_diff": diff.mean_diff, "low": diff.low, "high": diff.high}
            entry["label"] = label(metric, diff.mean_diff, diff.measurable)
        if unlabelled and metric in unlabelled:
            entry["label"] = NOT_COMPARABLE
            entry["reason"] = unlabelled[metric]
        elif dropped:
            entry["label"] = NOT_COMPARABLE
            entry["reason"] = (
                f"{dropped} cases have a value in only one of the two runs, so the"
                " remaining pairs are not the same sample for both"
            )
        out[metric] = entry
    return {"metrics": out, "skipped_metrics": skipped}


def mismatches(baseline: dict[str, Any], other: dict[str, Any]) -> list[dict[str, str]]:
    """Ways two finished runs on the same eval set did not measure the same
    thing. Each entry names what differs and which metrics it spoils."""
    found = []
    corpus_a = (baseline.get("summary") or {}).get("corpus") or {}
    corpus_b = (other.get("summary") or {}).get("corpus") or {}
    # Documents only: configs are meant to differ in how they chunk and embed them.
    documents = corpus_a.get("documents_hash")
    if documents is None or documents != corpus_b.get("documents_hash"):
        found.append(
            {"what": "corpus", "detail": "the runs answered from different sets of documents"}
        )
    params_a, params_b = baseline.get("params") or {}, other.get("params") or {}
    if params_a.get("match_threshold") != params_b.get("match_threshold"):
        found.append(
            {
                "what": "match_threshold",
                "detail": (
                    "the runs counted evidence hits with different thresholds"
                    f" ({params_a.get('match_threshold')} and {params_b.get('match_threshold')})"
                ),
            }
        )
    if params_a.get("judge") != params_b.get("judge"):
        found.append({"what": "judge", "detail": "the runs were judged by different judge models"})
    return found


def unlabelled_metrics(found: list[dict[str, str]], metrics: set[str]) -> dict[str, str]:
    """Which metrics must not be labelled given the mismatches, and why.

    A different judge spoils the judged metrics; a different match threshold
    spoils the retrieval metrics; a different corpus spoils both (other answers
    from other chunks)."""
    what = {m["what"] for m in found}
    out: dict[str, str] = {}
    for metric in metrics:
        if is_retrieval_metric(metric) and what & {"corpus", "match_threshold"}:
            out[metric] = "the runs differ in " + " and ".join(
                sorted(what & {"corpus", "match_threshold"})
            )
        elif is_generation_metric(metric) and what & {"corpus", "judge"}:
            out[metric] = "the runs differ in " + " and ".join(sorted(what & {"corpus", "judge"}))
    return out


def verdicts(row: Any) -> dict[str, bool]:
    """Pass/fail per metric for one stored result: the judge's verdicts, and each
    hit@k as "the gold evidence was among the top k"."""
    scores = _scores(row)
    out: dict[str, bool] = {}
    if row["error"] is None:
        out = {m: bool(v) for m, v in scores.get("passed", {}).items() if m in JUDGED_METRICS}
    for name, value in scores.get("metrics", {}).items():
        if _HIT.fullmatch(name):
            out[name] = value >= 1.0
    return out


def default_flip_metrics(a_rows: list[Any], b_rows: list[Any]) -> list[str]:
    """Faithfulness, correctness and hit@k for the largest k both runs measured
    (a k larger than a config's context is never measured)."""

    def hits(rows: list[Any]) -> set[str]:
        return {m for r in rows for m in verdicts(r) if _HIT.fullmatch(m)}

    common = hits(a_rows) & hits(b_rows)
    out = list(JUDGED_METRICS)
    if common:
        out.append(max(common, key=lambda name: int(name.split("@")[1])))
    return out


def flipped_cases(
    a_rows: list[Any], b_rows: list[Any], metrics: list[str]
) -> list[tuple[UUID, dict[str, dict[str, bool | None]]]]:
    """Cases where a metric passed in one run and failed in the other, with the
    verdict on each side. `None` on a side means that run could not answer the
    case at all: a pass that became a failed answer is a regression too, and is
    listed (under the metric, and under "answered"). Cases missing from either
    run cannot flip."""
    b_by_case = {row["case_id"]: row for row in b_rows}
    out = []
    for a_row in a_rows:
        b_row = b_by_case.get(a_row["case_id"])
        if b_row is None:
            continue
        va, vb = verdicts(a_row), verdicts(b_row)
        failed_a, failed_b = a_row["error"] is not None, b_row["error"] is not None
        flips: dict[str, dict[str, bool | None]] = {}
        for m in metrics:
            if m in va and m in vb:
                if va[m] != vb[m]:
                    flips[m] = {"a": va[m], "b": vb[m]}
            elif va.get(m) is True and failed_b and m not in vb:
                flips[m] = {"a": True, "b": None}
            elif vb.get(m) is True and failed_a and m not in va:
                flips[m] = {"a": None, "b": True}
        if failed_a != failed_b:
            flips["answered"] = {"a": not failed_a, "b": not failed_b}
        if flips:
            out.append((a_row["case_id"], flips))
    return out


def flip_direction(flips: dict[str, dict[str, bool | None]]) -> tuple[bool, bool]:
    """(improved, regressed) for one case: b passes where a did not, and the reverse."""
    improved = any(v["b"] is True and v["a"] is not True for v in flips.values())
    regressed = any(v["a"] is True and v["b"] is not True for v in flips.values())
    return improved, regressed
