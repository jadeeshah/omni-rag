"""Statistics for comparing eval runs: bootstrap intervals and judge agreement.

With a few hundred cases, a difference of a few points between two configs is
often noise. Every aggregate metric therefore carries a percentile bootstrap
interval, and two runs over the same cases are compared with a paired
bootstrap, which resamples whole cases so each case's two scores stay together.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_BATCH = 256  # resamples drawn at a time, to bound memory on large runs


@dataclass(frozen=True)
class CI:
    mean: float
    low: float
    high: float
    n: int


@dataclass(frozen=True)
class PairedDiff:
    mean_diff: float
    low: float
    high: float
    n: int
    measurable: bool  # the interval excludes 0


@dataclass(frozen=True)
class Agreement:
    n: int
    raw: float
    kappa: float | None
    judge_pass_rate: float
    human_pass_rate: float
    confusion: dict[str, int]


def _as_array(values: Sequence[float], what: str) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{what} must be a flat sequence of numbers")
    if not np.isfinite(arr).all():
        raise ValueError(f"{what} contains a value that is not a finite number")
    return arr


def _check(n_resamples: int, confidence: float) -> None:
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")


def _resampled_means(arr: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = arr.shape[0]
    means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, _BATCH):
        size = min(_BATCH, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start : start + size] = arr[idx].mean(axis=1)
    return means


def _interval(arr: np.ndarray, n_resamples: int, confidence: float, seed: int) -> CI:
    n = int(arr.shape[0])
    if n == 0:
        return CI(mean=0.0, low=0.0, high=0.0, n=0)
    mean = float(arr.mean())
    if n == 1:
        return CI(mean=mean, low=mean, high=mean, n=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(_resampled_means(arr, n_resamples, seed), [tail, 1.0 - tail])
    return CI(mean=mean, low=float(low), high=float(high), n=n)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> CI:
    """Mean of `values` with a percentile bootstrap interval. Same inputs and
    seed give the same interval.

    No values: mean, low and high are 0.0 and `n` is 0, so check `n` before
    reading the numbers. One value: low and high equal that value, because one
    case says nothing about spread; do not read it as a tight interval.
    """
    _check(n_resamples, confidence)
    return _interval(_as_array(values, "values"), n_resamples, confidence, seed)


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedDiff:
    """Mean of `b - a` over the same cases in the same order, with its interval.

    `measurable` is true when the interval excludes 0. With fewer than two
    cases it is always false: there is nothing to resample.
    """
    _check(n_resamples, confidence)
    arr_a, arr_b = _as_array(a, "a"), _as_array(b, "b")
    if arr_a.shape != arr_b.shape:
        raise ValueError("a and b must hold the same cases: their lengths differ")
    ci = _interval(arr_b - arr_a, n_resamples, confidence, seed)
    measurable = ci.n >= 2 and (ci.low > 0.0 or ci.high < 0.0)
    return PairedDiff(mean_diff=ci.mean, low=ci.low, high=ci.high, n=ci.n, measurable=measurable)


def agreement(human: Sequence[bool], judge: Sequence[bool]) -> Agreement:
    """How well a judge's pass/fail verdicts match hand labels on the same answers.

    `raw` is the share of answers both label the same way. `kappa` is Cohen's
    kappa, which discounts the agreement expected by chance; it is None when
    undefined (no answers, or both sides gave every answer the same label, so
    chance agreement is already total).
    """
    if len(human) != len(judge):
        raise ValueError("human and judge labels must cover the same answers")
    n = len(human)
    confusion = {
        "both_pass": 0,
        "both_fail": 0,
        "human_pass_judge_fail": 0,
        "human_fail_judge_pass": 0,
    }
    for h, j in zip(human, judge, strict=True):
        if h and j:
            confusion["both_pass"] += 1
        elif not h and not j:
            confusion["both_fail"] += 1
        elif h:
            confusion["human_pass_judge_fail"] += 1
        else:
            confusion["human_fail_judge_pass"] += 1
    if n == 0:
        return Agreement(0, 0.0, None, 0.0, 0.0, confusion)
    raw = (confusion["both_pass"] + confusion["both_fail"]) / n
    human_rate = (confusion["both_pass"] + confusion["human_pass_judge_fail"]) / n
    judge_rate = (confusion["both_pass"] + confusion["human_fail_judge_pass"]) / n
    chance = human_rate * judge_rate + (1.0 - human_rate) * (1.0 - judge_rate)
    kappa = None if math.isclose(chance, 1.0) else (raw - chance) / (1.0 - chance)
    return Agreement(n, raw, kappa, judge_rate, human_rate, confusion)
