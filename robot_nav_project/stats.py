"""stats.py - honest uncertainty for small numbers of runs (no scipy needed).

Why this file exists: with 20 runs, a bootstrap interval of a rate that came out 0 is always
[0, 0] (resampling zeros gives zeros), which looks like "no risk". It is not: 0 of 20 only tells
us the true rate is probably below about 17 %. So:

    rate_ci(k, n)              exact (Clopper-Pearson) 95 % interval for k events in n runs
                               0 of 20 -> [0 %, 16.8 %]   0 of 200 -> [0 %, 1.8 %]
    paired_rate_diff(a, b)     two brains on the SAME seeds, one yes/no outcome per seed
                               (e.g. "touched a person"): difference b - a with Newcombe's score
                               interval for paired data, exact McNemar p-value, and how many
                               seeds disagree (only those carry information)
    bootstrap_ci(values)       for ordinary averages (closest gap, time, ...), as before
    zero_count_ci(n)           an event count per run (contacts, near misses) that was 0 in every run:
                               the bootstrap again gives [0, 0], so use the exact Poisson bound
                               (0 events in 20 runs -> at most 0.18 per run)
    p_text(p)                  "0.004" / "<0.001"
    verdict(lo, hi)            "difference detected" / "no difference detected" - never "the same"
    rate_text(k, n)            "0 of 20 runs (95 % CI 0-16.8 %)" for reports
"""
import math

import numpy as np

Z95 = 1.959963984540054


def _log_binom_pmf(i, n, p):
    if p <= 0.0:
        return 0.0 if i == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if i == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p))


def _binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(math.exp(_log_binom_pmf(i, n, p)) for i in range(k + 1)))


def _solve(f, lo=0.0, hi=1.0, iters=100):
    """root of an increasing function f on [lo, hi] by bisection"""
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rate_ci(k, n, conf=0.95):
    """Exact Clopper-Pearson interval for a rate: k events in n runs -> (rate, lo, hi) as fractions."""
    k, n = int(k), int(n)
    if n <= 0:
        return math.nan, math.nan, math.nan
    a = 1 - conf
    lo = 0.0 if k == 0 else _solve(lambda p: (1 - _binom_cdf(k - 1, n, p)) - a / 2)
    hi = 1.0 if k == n else _solve(lambda p: a / 2 - _binom_cdf(k, n, p))
    return k / n, lo, hi


def wilson_ci(k, n, z=Z95):
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def paired_rate_diff(first, second, z=Z95):
    """Paired yes/no outcomes on the same seeds (lists of 0/1, same order).
    Returns dict: diff = rate(second) - rate(first) with Newcombe's hybrid score interval
    (method 10, Newcombe 1998), exact two-sided McNemar p, and the 2x2 counts."""
    x = np.asarray(first, int)
    y = np.asarray(second, int)
    n = len(x)
    both = int(np.sum((x == 1) & (y == 1)))
    only_first = int(np.sum((x == 1) & (y == 0)))
    only_second = int(np.sum((x == 0) & (y == 1)))
    neither = n - both - only_first - only_second
    p1, p2 = (both + only_first) / n, (both + only_second) / n
    l1, u1 = wilson_ci(both + only_first, n, z)
    l2, u2 = wilson_ci(both + only_second, n, z)
    prod = (both + only_first) * (only_second + neither) * (both + only_second) * (only_first + neither)
    phi = 0.0 if prod == 0 else (both * neither - only_first * only_second) / math.sqrt(prod)
    d = p2 - p1
    lo = d - math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    hi = d + math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    m = only_first + only_second                      # discordant seeds: the only informative ones
    k = min(only_first, only_second)
    p_mcnemar = 1.0 if m == 0 else min(1.0, 2 * _binom_cdf(k, m, 0.5))
    return {"diff": d, "lo": max(-1.0, lo), "hi": min(1.0, hi), "p_mcnemar": p_mcnemar, "seeds": n,
            "both": both, "only_first": only_first, "only_second": only_second, "neither": neither}


def bootstrap_ci(vals, n=4000, rng=None):
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(0) if rng is None else rng
    s = vals[rng.integers(0, len(vals), size=(n, len(vals)))].mean(1)
    return float(vals.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def zero_count_ci(n, conf=0.95):
    """0 events seen over n runs -> (0, 0, upper per-run rate), exact Poisson: upper = -ln(a/2) / n"""
    return 0.0, 0.0, -math.log((1 - conf) / 2) / n


def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def verdict(lo, hi):
    if lo > 0 or hi < 0:
        return "difference detected"
    return "no difference detected (not the same as equal)"


def rate_text(k, n, what="runs"):
    _, lo, hi = rate_ci(k, n)
    return f"{k} of {n} {what} (95 % CI {100 * lo:.1f}-{100 * hi:.1f} %)"


def runs_for_bound(target, conf=0.95):
    """How many event-free runs are needed so the exact upper bound drops below `target` (a fraction)."""
    return math.ceil(math.log((1 - conf) / 2) / math.log(1 - target))   # 0 events: hi = 1 - (a/2)^(1/n)


if __name__ == "__main__":
    for k, n in ((0, 20), (1, 20), (14, 20), (0, 200), (2, 200)):
        print(f"{rate_text(k, n):40s}")
    r = paired_rate_diff([0] * 19 + [1], [0] * 20)
    print("LSTM vs CV, 20 eval seeds:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for t in (0.05, 0.02, 0.01):
        print(f"zero-contact runs needed for an upper bound below {100 * t:.0f} %: {runs_for_bound(t)}")
