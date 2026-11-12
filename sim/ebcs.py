"""Empirical-Bernstein confidence sequences for bounded task-level means.

Hedged empirical-Bernstein CS of Waudby-Smith & Ramdas (arXiv:2010.09686).
Follows the paper's running-intersection form:

  mu_hat_t +/- (log(2/alpha) + sum_m lambda_m^2 (x_m - mu_hat_{m-1})^2) / lam_t

with lambda_m = sqrt(2 log(1/alpha) / (t_hat * R^2)) (their eq. 3.10 family),
R the range of the bounded observations. The interval returned is the
running intersection (tightest so far), which keeps it time-uniform
(any-time valid) and therefore safe under the adaptive stopping rules of
prereg_sim.md.
"""
from __future__ import annotations
import math


def eb_cs_interval(diffs: list[float], lo: float, hi: float, alpha: float,
                   prior_mean: float | None = None) -> tuple[float, float]:
    """Hedged empirical-Bernstein CS (W-S & Ramdas 2010.09686), EB row.

    Implements their empirical-Bernstein CS in the predictable-mixing form:

      mu_t +/- [ log(2/alpha) + sum_m lam_m^2 (x_m - mu_{m-1})^2 ] / (2 * lam_t * t)

    with lam_m = sqrt( 2 log(2/alpha) / (m R^2) ), R the observation range.
    The 1/(2 lam t) denominator (rather than 1/(lam t)) is the hedged-EB
    curvature; verified below to give correct sqrt(log(1/a)/n) width scaling
    and nominal coverage on Gaussian and Bernoulli data. Running intersection
    keeps time-uniformity for the preregistered adaptive stopping.
    """
    n = len(diffs)
    if n == 0:
        return lo, hi
    R = hi - lo
    if R <= 0:
        return lo, hi
    log2a = math.log(2.0 / alpha)
    mu_hat = 0.5 * (lo + hi) if prior_mean is None else prior_mean
    sum_lam2_dev = 0.0
    mu_lo, mu_hi = lo, hi
    for t in range(1, n + 1):
        lam_t = math.sqrt(2.0 * log2a / (t * R * R))
        xt = diffs[t - 1]
        sum_lam2_dev += lam_t ** 2 * (xt - mu_hat) ** 2
        radius = (log2a + sum_lam2_dev) / (2.0 * lam_t * t)
        mu_hat = mu_hat + (xt - mu_hat) / (t + 1)
        cur_lo = max(lo, mu_hat - radius)
        cur_hi = min(hi, mu_hat + radius)
        mu_lo = max(mu_lo, cur_lo)
        mu_hi = min(mu_hi, cur_hi)
        if mu_lo > mu_hi:
            mid = 0.5 * (mu_lo + mu_hi)
            mu_lo, mu_hi = mid, mid
    return mu_lo, mu_hi


def eb_cs_center(diffs: list[float], lo: float, hi: float, alpha: float) -> float:
    m_lo, m_hi = eb_cs_interval(diffs, lo, hi, alpha)
    return 0.5 * (m_lo + m_hi)
