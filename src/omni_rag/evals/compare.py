"""Compare finished eval runs on the same eval set, case by case.

Runs are compared pairwise over the cases both of them scored: a paired
bootstrap of the per-case differences. A difference whose 95% interval includes
zero is reported as "no measurable change", whatever its sign.
"""

import json
import re
from typing import Any
from uuid import UUID

from omni_rag.evals.runner import JUDGED_METRICS, case_values
from omni_rag.evals.stats import paired_bootstrap_diff

# For these a smaller number is the better one.
LOWER_IS_BETTER = frozenset({"latency_ms", "cost_usd", "wrongly_refused"})
MIN_PAIRS = 2  # one case cannot show a difference between runs
_HIT = re.compile(r"hit@\d+")


def label(metric: str, mean_diff: float, measurable: bool) -> str:
    if not measurable or mean_diff == 0:
        return "no measurable change"
    improved = mean_diff < 0 if metric in LOWER_IS_BETTER else mean_diff > 0
    return "better" if improved else "worse"


def paired_differences(
    baseline: dict[UUID, dict[str, float]], other: dict[UUID, dict[str, float]]
) -> dict[str, dict[str, Any]]:
    """Per metric: mean of (other - baseline) over shared cases, its interval,
    the number of cases, and a label that knows which direction is better."""
    out: dict[str, dict[str, Any]] = {}
    shared = [c for c in baseline if c in other]
    metrics = sorted(
        {m for c in shared for m in baseline[c]} & {m for c in shared for m in other[c]}
    )
    for metric in metrics:
        pairs = [
            (baseline[c][metric], other[c][metric])
            for c in shared
            if metric in baseline[c] and metric in other[c]
        ]
        if len(pairs) < MIN_PAIRS:
            out[metric] = {"n": len(pairs), "label": "too few cases to compare"}
            continue
        diff = paired_bootstrap_diff([a for a, _ in pairs], [b for _, b in pairs])
        out[metric] = {
            "mean_diff": diff.mean_diff,
            "low": diff.low,
            "high": diff.high,
            "n": diff.n,
            "label": label(metric, diff.mean_diff, diff.measurable),
        }
    return out


def values_by_case(rows: list[Any]) -> dict[UUID, dict[str, float]]:
    return {row["case_id"]: case_values(row) for row in rows}


def _scores(row: Any) -> dict[str, Any]:
    scores = row["scores_json"]
    return dict(json.loads(scores)) if isinstance(scores, str) else dict(scores)


def verdicts(row: Any) -> dict[str, bool]:
    """Pass/fail per metric for one stored result: the judge's verdicts, and each
    hit@k as "the gold evidence was among the top k"."""
    if row["error"] is not None:
        return {}
    scores = _scores(row)
    out = {m: bool(v) for m, v in scores.get("passed", {}).items() if m in JUDGED_METRICS}
    for name, value in scores.get("metrics", {}).items():
        if _HIT.fullmatch(name):
            out[name] = value >= 1.0
    return out


def default_flip_metrics(a_rows: list[Any], b_rows: list[Any]) -> list[str]:
    """Faithfulness, correctness and hit@k for the largest k both runs measured."""

    def hits(rows: list[Any]) -> set[str]:
        return {m for r in rows for m in verdicts(r) if _HIT.fullmatch(m)}

    common = hits(a_rows) & hits(b_rows)
    out = list(JUDGED_METRICS)
    if common:
        out.append(max(common, key=lambda name: int(name.split("@")[1])))
    return out


def flipped_cases(
    a_rows: list[Any], b_rows: list[Any], metrics: list[str]
) -> list[tuple[UUID, dict[str, dict[str, bool]]]]:
    """Cases where a metric passed in one run and failed in the other, with the
    verdict on each side. Cases missing from either run cannot flip."""
    b_by_case = {row["case_id"]: row for row in b_rows}
    out = []
    for a_row in a_rows:
        b_row = b_by_case.get(a_row["case_id"])
        if b_row is None:
            continue
        va, vb = verdicts(a_row), verdicts(b_row)
        flips = {
            m: {"a": va[m], "b": vb[m]} for m in metrics if m in va and m in vb and va[m] != vb[m]
        }
        if flips:
            out.append((a_row["case_id"], flips))
    return out
