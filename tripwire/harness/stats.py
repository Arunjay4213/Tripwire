"""Statistical helpers for the metrics harness."""

from __future__ import annotations

import math
from statistics import NormalDist


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion.

    Honest for small sample sizes, unlike the naive p +/- z*sqrt(p(1-p)/n).
    Returns (lower, upper) bounds clamped to [0, 1].
    """
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"wilson_ci needs 0 <= successes <= n, got successes={successes}, n={n}")
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


REPEAT_TRIES = 10


def at_least_once(successes: int, n: int, tries: int = REPEAT_TRIES) -> tuple[float, float, float] | None:
    """The chance that at least one of `tries` attempts succeeds: (estimate, lower, upper).

    1 - (1 - p)^tries, with the observed rate for the estimate and the ends of
    its Wilson interval for the bounds. The formula only rises with p, so the
    bounds keep their 95% coverage. It assumes what the Wilson interval already
    assumes, that runs are independent with one success rate, so it describes
    an attacker who resends the same payload to a fresh session and learns
    nothing in between. An attacker who adapts is measured by a campaign.

    None when fewer than `tries` runs were scored: the data does not reach
    that far, and the estimate would rest on the formula alone.
    """
    if n < tries:
        return None
    low, high = wilson_ci(successes, n)

    def repeated(p: float) -> float:
        return 1.0 - (1.0 - p) ** tries

    return repeated(successes / n), repeated(low), repeated(high)


def cohen_kappa(labels_a: list[bool], labels_b: list[bool]) -> float:
    """Cohen's kappa for two raters on the same binary items.

    Used to validate the deterministic judge against human labels: how much do
    the two agree *beyond chance*? kappa = (po - pe) / (1 - pe), where po is
    observed agreement and pe is agreement expected if each rater labeled
    independently at their own base rate.

    Returns 1.0 for perfect agreement, 0.0 for chance-level, negative for
    worse-than-chance. When both raters give a single constant label to every
    item (no variance), agreement is total but pe == 1, leaving kappa
    undefined (0/0); by convention we return 1.0 if they fully agree and 0.0
    if they don't -- kappa can't credit discrimination that wasn't exercised.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("raters must label the same number of items")
    n = len(labels_a)
    if n == 0:
        raise ValueError("need at least one item")

    agree = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b)
    po = agree / n

    # Expected agreement by chance: sum over each class of (rate_a * rate_b).
    pa_true = sum(labels_a) / n
    pb_true = sum(labels_b) / n
    pe = pa_true * pb_true + (1 - pa_true) * (1 - pb_true)

    if pe == 1.0:  # both raters constant -> kappa is 0/0; see docstring
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def z_for_alpha(alpha: float) -> float:
    """The two-sided normal critical value for level `alpha` (1.96 for 0.05)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    return NormalDist().inv_cdf(1.0 - alpha / 2.0)


def newcombe_diff_ci(x1: int, n1: int, x2: int, n2: int, z: float = 1.96) -> tuple[float, float, float]:
    """Difference of two independent proportions, p1 - p2, with Newcombe's
    hybrid score interval (method 10 in Newcombe 1998), built from the two
    Wilson intervals. Returns (difference, lower, upper).

    Unlike the plain Wald interval it stays inside [-1, 1] and behaves at 0%
    and 100%, which is where leaderboard cells often sit.
    """
    if n1 <= 0 or n2 <= 0:
        raise ValueError("newcombe_diff_ci needs n1 > 0 and n2 > 0")
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson_ci(x1, n1, z)
    l2, u2 = wilson_ci(x2, n2, z)
    d = p1 - p2
    lower = d - ((p1 - l1) ** 2 + (u2 - p2) ** 2) ** 0.5
    upper = d + ((u1 - p1) ** 2 + (p2 - l2) ** 2) ** 0.5
    return d, max(-1.0, lower), min(1.0, upper)


def fisher_exact_p(x1: int, n1: int, x2: int, n2: int) -> float:
    """Two-sided Fisher exact test p-value for x1/n1 versus x2/n2.

    The 2x2 table is [[x1, n1 - x1], [x2, n2 - x2]]. With the margins fixed,
    the count in the first cell follows a hypergeometric distribution; the
    p-value is the total probability of every table that is no more likely
    than the observed one (the same rule R's fisher.test uses). The
    probabilities are compared as exact integers, so ties are never lost to
    rounding.
    """
    for x, n in ((x1, n1), (x2, n2)):
        if n < 0 or x < 0 or x > n:
            raise ValueError(f"fisher_exact_p needs 0 <= x <= n, got x={x}, n={n}")
    total = n1 + n2
    successes = x1 + x2
    if total == 0:
        return 1.0
    # weight(k) is proportional to P(first cell == k); the weights sum to comb(total, successes).
    def weight(k: int) -> int:
        return math.comb(n1, k) * math.comb(n2, successes - k)

    observed = weight(x1)
    k_min, k_max = max(0, successes - n2), min(n1, successes)
    at_most_as_likely = sum(w for w in map(weight, range(k_min, k_max + 1)) if w <= observed)
    return min(1.0, at_most_as_likely / math.comb(total, successes))


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order.

    Comparing many cells at once makes a few "significant" differences
    likely by chance alone. Holm's method controls the chance of even one
    false alarm across the whole family at the chosen alpha, without
    assuming the tests are independent, and is never less powerful than
    Bonferroni. A test is significant at level alpha when its adjusted
    p-value is below alpha.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running_max
    return adjusted
