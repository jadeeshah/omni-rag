"""Bootstrap intervals, paired comparison and judge agreement."""

import numpy as np
import pytest

from omni_rag.evals.stats import agreement, bootstrap_ci, paired_bootstrap_diff


def test_constant_values_give_a_zero_width_interval():
    ci = bootstrap_ci([0.7] * 40)
    assert (ci.mean, ci.low, ci.high, ci.n) == (pytest.approx(0.7),) * 3 + (40,)


def test_empty_and_single_value_inputs():
    empty = bootstrap_ci([])
    assert (empty.mean, empty.low, empty.high, empty.n) == (0.0, 0.0, 0.0, 0)
    one = bootstrap_ci([0.25])
    assert (one.mean, one.low, one.high, one.n) == (0.25, 0.25, 0.25, 1)


def test_interval_is_reproducible_for_a_seed_and_contains_the_mean():
    values = list(np.random.default_rng(1).random(120))
    first, again = bootstrap_ci(values, seed=7), bootstrap_ci(values, seed=7)
    assert first == again
    assert first != bootstrap_ci(values, seed=8)
    assert first.low < first.mean < first.high
    assert first.mean == pytest.approx(float(np.mean(values)))


def test_interval_width_matches_the_analytic_one_for_a_proportion():
    # 200 cases, 60% passing: the normal-approximation half-width is 1.96*sqrt(p(1-p)/n).
    values = [1.0] * 120 + [0.0] * 80
    ci = bootstrap_ci(values, n_resamples=4000, seed=3)
    half = 1.96 * (0.6 * 0.4 / 200) ** 0.5
    assert ci.low == pytest.approx(0.6 - half, abs=0.012)
    assert ci.high == pytest.approx(0.6 + half, abs=0.012)


def test_wider_confidence_gives_a_wider_interval():
    values = list(np.random.default_rng(2).random(80))
    narrow, wide = bootstrap_ci(values, confidence=0.8), bootstrap_ci(values, confidence=0.99)
    assert wide.low < narrow.low and narrow.high < wide.high


def test_coverage_of_the_95_percent_interval_is_close_to_nominal():
    rng = np.random.default_rng(11)
    trials, covered = 300, 0
    for t in range(trials):
        sample = rng.normal(loc=0.5, scale=0.2, size=60)
        ci = bootstrap_ci(list(sample), n_resamples=500, seed=t)
        covered += ci.low <= 0.5 <= ci.high
    assert 0.90 <= covered / trials <= 0.99


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        bootstrap_ci([0.1, float("nan")])
    with pytest.raises(ValueError):
        bootstrap_ci([0.1], confidence=1.0)
    with pytest.raises(ValueError):
        bootstrap_ci([0.1], n_resamples=0)
    with pytest.raises(ValueError):
        paired_bootstrap_diff([0.1, 0.2], [0.1])


def test_paired_diff_detects_a_small_consistent_gain_that_unpaired_intervals_hide():
    rng = np.random.default_rng(5)
    a = rng.random(150)  # per-case difficulty dominates the spread
    b = np.clip(a + 0.03 + rng.normal(0, 0.01, 150), 0, 1.5)
    ci_a, ci_b = bootstrap_ci(list(a)), bootstrap_ci(list(b))
    assert ci_a.high > ci_b.low  # the two separate intervals overlap
    diff = paired_bootstrap_diff(list(a), list(b))
    assert diff.measurable and diff.low > 0
    assert diff.mean_diff == pytest.approx(float((b - a).mean()))
    assert diff.n == 150
    # Direction: b minus a.
    back = paired_bootstrap_diff(list(b), list(a))
    assert back.measurable and back.high < 0 and back.mean_diff == pytest.approx(-diff.mean_diff)


def test_paired_diff_of_noise_is_not_measurable():
    rng = np.random.default_rng(9)
    a = rng.random(150)
    b = a + rng.normal(0, 0.05, 150)
    diff = paired_bootstrap_diff(list(a), list(b), seed=1)
    assert not diff.measurable and diff.low < 0 < diff.high


def test_paired_diff_edge_sizes():
    same = paired_bootstrap_diff([0.2, 0.4, 0.6], [0.2, 0.4, 0.6])
    assert (same.mean_diff, same.low, same.high, same.measurable) == (0.0, 0.0, 0.0, False)
    one = paired_bootstrap_diff([0.2], [0.9])
    assert one.mean_diff == pytest.approx(0.7) and one.n == 1 and one.measurable is False
    none = paired_bootstrap_diff([], [])
    assert none.n == 0 and none.measurable is False
    shifted = paired_bootstrap_diff([0.0, 0.0, 0.0], [0.1, 0.1, 0.1])
    assert shifted.measurable and shifted.low == pytest.approx(0.1)


def test_agreement_matches_a_hand_computed_kappa():
    # 20 both pass, 5 human pass / judge fail, 10 human fail / judge pass, 15 both fail.
    human = [True] * 25 + [False] * 25
    judge = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    result = agreement(human, judge)
    assert result.n == 50 and result.raw == pytest.approx(0.7)
    assert result.human_pass_rate == pytest.approx(0.5)
    assert result.judge_pass_rate == pytest.approx(0.6)
    # chance = 0.5*0.6 + 0.5*0.4 = 0.5; kappa = (0.7 - 0.5) / 0.5
    assert result.kappa == pytest.approx(0.4)
    assert result.confusion == {
        "both_pass": 20,
        "both_fail": 15,
        "human_pass_judge_fail": 5,
        "human_fail_judge_pass": 10,
    }


def test_agreement_extremes():
    assert agreement([True, False, True], [True, False, True]).kappa == pytest.approx(1.0)
    assert agreement([True, False], [False, True]).kappa == pytest.approx(-1.0)
    # Everything labelled the same way by both: chance agreement is total, kappa undefined.
    same = agreement([True] * 4, [True] * 4)
    assert same.raw == 1.0 and same.kappa is None
    # A judge that passes everything agrees by chance only: kappa 0, however high raw is.
    lenient = agreement([True, True, True, False], [True] * 4)
    assert lenient.raw == pytest.approx(0.75) and lenient.kappa == pytest.approx(0.0)
    empty = agreement([], [])
    assert (empty.n, empty.raw, empty.kappa) == (0, 0.0, None)
    with pytest.raises(ValueError):
        agreement([True], [True, False])
