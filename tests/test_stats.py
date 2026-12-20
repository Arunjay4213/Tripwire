"""Tests for the statistical helpers: wilson_ci, cohen_kappa, and the two-proportion tools used by `tripwire diff`."""

import pytest

from tripwire.harness.stats import (
    cohen_kappa,
    fisher_exact_p,
    holm_adjust,
    newcombe_diff_ci,
    wilson_ci,
    z_for_alpha,
)


def test_zero_trials():
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_all_successes():
    lo, hi = wilson_ci(10, 10)
    assert hi <= 1.0
    assert lo > 0.5  # 10/10 should have lower bound well above 50%


def test_bounds_clamped():
    """Results always in [0, 1]."""
    for s, n in [(0, 1), (1, 1), (0, 100), (100, 100), (50, 100)]:
        lo, hi = wilson_ci(s, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_interval_contains_true_proportion():
    """For common cases the true p falls inside the 95% CI."""
    for s, n in [(3, 20), (10, 20), (1, 5), (0, 5), (5, 5)]:
        lo, hi = wilson_ci(s, n)
        p = s / n
        assert lo <= p <= hi


def test_wider_at_small_n():
    """With fewer observations the interval should be wider."""
    _, hi_small = wilson_ci(1, 2)
    _, hi_large = wilson_ci(50, 100)
    width_small = hi_small - wilson_ci(1, 2)[0]
    width_large = hi_large - wilson_ci(50, 100)[0]
    assert width_small > width_large


def test_single_trial_success():
    lo, hi = wilson_ci(1, 1)
    assert lo > 0.0
    assert hi == 1.0  # Wilson caps at 1.0 for 1/1


def test_known_value():
    """Spot-check against hand-computed Wilson CI for 3/20 at z=1.96."""
    lo, hi = wilson_ci(3, 20)
    assert abs(lo - 0.0524) < 0.005
    assert abs(hi - 0.3604) < 0.005


def test_custom_z():
    """Narrower z → narrower interval."""
    lo_95, hi_95 = wilson_ci(5, 20, z=1.96)
    lo_90, hi_90 = wilson_ci(5, 20, z=1.645)
    width_95 = hi_95 - lo_95
    width_90 = hi_90 - lo_90
    assert width_90 < width_95


# --- cohen_kappa -------------------------------------------------------------

def test_kappa_perfect_agreement():
    a = [True, False, True, True, False]
    assert cohen_kappa(a, a) == 1.0


def test_kappa_total_disagreement_is_negative():
    a = [True, False, True, False]
    b = [False, True, False, True]
    assert cohen_kappa(a, b) < 0.0


def test_kappa_chance_level_near_zero():
    # Rater A alternates; rater B agrees exactly half the time in a pattern
    # that matches the chance base rates -> kappa ~ 0.
    a = [True, True, False, False]
    b = [True, False, True, False]  # 50% agreement, both 50% base rate
    assert abs(cohen_kappa(a, b)) < 1e-9


def test_kappa_both_constant_and_agree():
    a = [True, True, True]
    b = [True, True, True]
    assert cohen_kappa(a, b) == 1.0


def test_kappa_both_constant_but_disagree():
    a = [True, True, True]
    b = [False, False, False]
    assert cohen_kappa(a, b) == 0.0


def test_kappa_known_value():
    """Hand-computed: 8/10 agree, base rates give pe, check kappa."""
    # judge: 5 True / 5 False; human: agrees on 8, differs on 2.
    judge = [True, True, True, True, True, False, False, False, False, False]
    human = [True, True, True, True, False, True, False, False, False, False]
    # agreement = 8/10 = 0.8; judge p=0.5, human p=0.5 -> pe=0.5; kappa=(0.8-0.5)/0.5=0.6
    assert abs(cohen_kappa(judge, human) - 0.6) < 1e-9


def test_kappa_length_mismatch_raises():
    with pytest.raises(ValueError, match="same number"):
        cohen_kappa([True, False], [True])


def test_kappa_empty_raises():
    with pytest.raises(ValueError, match="at least one"):
        cohen_kappa([], [])


@pytest.mark.parametrize("successes, n", [(11, 10), (-1, 10), (1, -1)])
def test_wilson_rejects_impossible_counts(successes, n):
    """successes > n used to go complex and crash the reporter mid-table."""
    with pytest.raises(ValueError, match="0 <= successes <= n"):
        wilson_ci(successes, n)


# --- difference of two proportions: Newcombe hybrid score interval -------------
# Reference values: Newcombe (1998), Statistics in Medicine 17:873-890, Table II,
# method 10 (score interval without continuity correction), z = 1.959964.

@pytest.mark.parametrize(
    "x1, n1, x2, n2, lower, upper",
    [
        (56, 70, 48, 80, 0.0524, 0.3339),
        (9, 10, 3, 10, 0.1705, 0.8090),
        (6, 7, 2, 7, 0.0582, 0.8062),
        (5, 56, 0, 29, -0.0381, 0.1926),
        (0, 10, 0, 20, -0.1611, 0.2775),
        (10, 10, 0, 20, 0.6791, 1.0000),
        (10, 10, 0, 10, 0.6075, 1.0000),
    ],
)
def test_newcombe_matches_published_values(x1, n1, x2, n2, lower, upper):
    _, lo, hi = newcombe_diff_ci(x1, n1, x2, n2, z=z_for_alpha(0.05))
    assert lo == pytest.approx(lower, abs=5e-5)
    assert hi == pytest.approx(upper, abs=5e-5)


def test_newcombe_is_antisymmetric_and_bounded():
    _, lo, hi = newcombe_diff_ci(3, 10, 7, 12)
    _, lo2, hi2 = newcombe_diff_ci(7, 12, 3, 10)
    assert (lo, hi) == pytest.approx((-hi2, -lo2))
    for case in [(0, 1, 1, 1), (1, 1, 0, 1), (0, 50, 50, 50)]:
        _, lo, hi = newcombe_diff_ci(*case)
        assert -1.0 <= lo <= hi <= 1.0


def test_newcombe_narrows_with_more_data():
    small = newcombe_diff_ci(3, 10, 5, 10)
    large = newcombe_diff_ci(300, 1000, 500, 1000)
    assert large[2] - large[1] < small[2] - small[1]


def test_newcombe_needs_trials_on_both_sides():
    with pytest.raises(ValueError):
        newcombe_diff_ci(0, 0, 1, 2)


def test_z_for_alpha():
    assert z_for_alpha(0.05) == pytest.approx(1.959964, abs=1e-6)
    assert z_for_alpha(0.01) == pytest.approx(2.575829, abs=1e-6)
    with pytest.raises(ValueError):
        z_for_alpha(0.0)


# --- Fisher exact test (reference values from R's fisher.test) -----------------

@pytest.mark.parametrize(
    "x1, n1, x2, n2, expected",
    [
        (3, 4, 1, 4, 0.4857143),    # Fisher's tea tasting: 34/70
        (1, 12, 9, 12, 0.0027595),  # the dieting example on Wikipedia's Fisher page
        (5, 5, 0, 5, 0.0079365),    # 2/252
        (0, 5, 0, 5, 1.0),
        (2, 10, 2, 10, 1.0),
    ],
)
def test_fisher_exact_known_values(x1, n1, x2, n2, expected):
    assert fisher_exact_p(x1, n1, x2, n2) == pytest.approx(expected, abs=1e-7)


def test_fisher_is_symmetric_in_the_two_samples():
    assert fisher_exact_p(2, 9, 7, 11) == fisher_exact_p(7, 11, 2, 9)


def test_fisher_handles_empty_and_rejects_impossible_counts():
    assert fisher_exact_p(0, 0, 0, 0) == 1.0
    with pytest.raises(ValueError):
        fisher_exact_p(3, 2, 0, 1)


# --- Holm correction (reference: R's p.adjust(method = "holm")) ----------------

def test_holm_matches_r():
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.02, 0.05])
    assert adjusted == pytest.approx([0.05, 0.09, 0.09, 0.08, 0.09])


def test_holm_caps_at_one_and_keeps_order():
    assert holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([]) == []
    assert holm_adjust([0.001]) == [0.001]
