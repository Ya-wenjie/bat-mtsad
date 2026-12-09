"""Exact independent-binomial power of the one-sided Fisher test."""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, binom, hypergeom

ALPHA, DELTA_MIN, POWER = 0.05, 0.05, 0.80


def pi_plan(k, n):
    return 1.0 if k == n else float(beta.ppf(1 - ALPHA, k + 1, n - k))


@lru_cache(maxsize=256)
def rejection_thresholds(m, n, alpha=ALPHA):
    """Smallest X rejecting for each K. Monotonic in X for fixed K."""
    k = np.arange(n + 1)
    lo = np.zeros_like(k)
    hi = np.full_like(k, m + 1)
    while np.any(hi > lo):
        mid = (lo + hi) // 2
        active = hi > lo
        reject = hypergeom.sf(mid[active] - 1, m + n, mid[active] + k[active], m) <= alpha
        hi[active] = np.where(reject, mid[active], hi[active])
        lo[active] = np.where(reject, lo[active], mid[active] + 1)
    return lo


def fisher_power(m, n, pi, p):
    k = np.arange(n + 1)
    x_min = rejection_thresholds(m, n)
    return float(binom.pmf(k, n, pi) @ binom.sf(x_min - 1, m, p))


def power_bounds(n, pi, p):
    """Return limiting Fisher power and a finite-m upper bound from the NP test."""
    # At infinite m, Fisher's conditional tail tends to Pr[Bin(n,p) <= K].
    # Comparing H0=(p,p) with H1=(p,pi) gives a randomized upper bound
    # at every m, because the labelled counts have identical laws.
    k = np.arange(n + 1)
    critical = int(k[binom.cdf(k, n, p) <= ALPHA].max(initial=-1))
    limit = float(binom.cdf(critical, n, pi))
    fraction = (ALPHA - binom.cdf(critical, n, p)) / binom.pmf(critical + 1, n, p)
    upper = limit + float(fraction * binom.pmf(critical + 1, n, pi))
    return limit, upper


def planning_result(m, n, pi):
    p = pi + DELTA_MIN
    if p > 1:
        return None, None, None, "infeasible"
    observed = fisher_power(m, n, pi, p)
    limit, bound = power_bounds(n, pi, p)
    if bound < POWER:
        return None, limit, observed, "unattainable"
    # Fisher power can wobble with discrete rejection boundaries. Scan in order.
    for candidate in range(1, 20001):
        if fisher_power(candidate, n, pi, p) >= POWER:
            return candidate, limit, observed, "attainable"
    return None, limit, observed, "not reached through 20000"


def detection_floor(m, n, pi):
    """Smallest detector-exclusive probability yielding target power at fixed m,n."""
    if fisher_power(m, n, pi, 1.0) < POWER:
        return np.nan
    return brentq(lambda p: fisher_power(m, n, pi, p) - POWER, pi, 1.0)
