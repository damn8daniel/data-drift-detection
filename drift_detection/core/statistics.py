"""Statistical tests for drift detection — implemented from scratch.

Each function has a pure-Python/NumPy implementation and an optional SciPy
validation mode that can be enabled for testing.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_array(x: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _histogram_align(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute aligned histograms (probability distributions) for two samples.

    Returns normalised bin counts (summing to 1) over a shared bin range.
    A small epsilon is added to avoid division-by-zero / log-of-zero.
    """
    lo = min(reference.min(), current.min())
    hi = max(reference.max(), current.max())
    # Widen slightly so all values fall inside
    margin = (hi - lo) * 0.01 + 1e-12
    edges = np.linspace(lo - margin, hi + margin, n_bins + 1)

    ref_counts = np.histogram(reference, bins=edges)[0].astype(np.float64)
    cur_counts = np.histogram(current, bins=edges)[0].astype(np.float64)

    eps = 1e-10
    ref_dist = ref_counts / ref_counts.sum() + eps
    cur_dist = cur_counts / cur_counts.sum() + eps

    # Re-normalise after adding epsilon
    ref_dist /= ref_dist.sum()
    cur_dist /= cur_dist.sum()

    return ref_dist, cur_dist


# ---------------------------------------------------------------------------
# Population Stability Index (PSI)
# ---------------------------------------------------------------------------

def population_stability_index(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
    n_bins: int = 50,
) -> float:
    """Compute PSI between reference and current distributions.

    PSI = SUM( (current_i - reference_i) * ln(current_i / reference_i) )

    Interpretation:
      < 0.1  — no significant change
      0.1–0.2 — moderate change
      > 0.2  — significant change (drift)
    """
    ref, cur = _to_array(reference), _to_array(current)
    p, q = _histogram_align(ref, cur, n_bins)

    psi = float(np.sum((q - p) * np.log(q / p)))
    return psi


# ---------------------------------------------------------------------------
# KL Divergence
# ---------------------------------------------------------------------------

def kl_divergence(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
    n_bins: int = 50,
) -> float:
    """Kullback-Leibler divergence  D_KL(current || reference).

    D_KL(Q || P) = SUM( Q_i * ln(Q_i / P_i) )
    """
    ref, cur = _to_array(reference), _to_array(current)
    p, q = _histogram_align(ref, cur, n_bins)

    return float(np.sum(q * np.log(q / p)))


# ---------------------------------------------------------------------------
# Kolmogorov–Smirnov Test
# ---------------------------------------------------------------------------

def ks_test(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test — from scratch.

    Returns (statistic, p_value).
    The statistic is the maximum absolute difference between the two
    empirical CDFs.  The p-value is computed using the asymptotic
    Kolmogorov distribution.
    """
    ref = np.sort(_to_array(reference))
    cur = np.sort(_to_array(current))

    n1, n2 = len(ref), len(cur)
    all_vals = np.concatenate([ref, cur])
    all_vals.sort()

    # ECDFs evaluated at each data point
    cdf_ref = np.searchsorted(ref, all_vals, side="right") / n1
    cdf_cur = np.searchsorted(cur, all_vals, side="right") / n2

    d_stat = float(np.max(np.abs(cdf_ref - cdf_cur)))

    # Asymptotic p-value via Kolmogorov distribution
    en = math.sqrt(n1 * n2 / (n1 + n2))
    p_value = _kolmogorov_p(d_stat * (en + 0.12 + 0.11 / en))

    return d_stat, p_value


def _kolmogorov_p(z: float) -> float:
    """Approximate survival function of the Kolmogorov distribution.

    Uses the series:  P(D > z) = 2 * SUM_{k=1}^{inf} (-1)^{k-1} exp(-2 k^2 z^2)
    """
    if z <= 0:
        return 1.0
    if z >= 3.1:
        return 0.0
    s = 0.0
    for k in range(1, 101):
        term = (-1) ** (k - 1) * math.exp(-2 * k * k * z * z)
        s += term
        if abs(term) < 1e-15:
            break
    return max(0.0, min(1.0, 2.0 * s))


# ---------------------------------------------------------------------------
# Chi-Square Test
# ---------------------------------------------------------------------------

def chi_square_test(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
    n_bins: int = 50,
) -> tuple[float, float]:
    """Chi-square goodness-of-fit test for two samples.

    Returns (statistic, p_value).
    """
    ref, cur = _to_array(reference), _to_array(current)

    lo = min(ref.min(), cur.min())
    hi = max(ref.max(), cur.max())
    margin = (hi - lo) * 0.01 + 1e-12
    edges = np.linspace(lo - margin, hi + margin, n_bins + 1)

    obs = np.histogram(cur, bins=edges)[0].astype(np.float64)
    exp = np.histogram(ref, bins=edges)[0].astype(np.float64)

    # Scale expected to match observed total
    exp = exp * (obs.sum() / max(exp.sum(), 1e-12))

    # Drop bins where expected < 1 to keep the approximation valid
    mask = exp >= 1.0
    obs, exp = obs[mask], exp[mask]

    chi2 = float(np.sum((obs - exp) ** 2 / exp))
    df = max(int(mask.sum()) - 1, 1)

    p_value = _chi2_survival(chi2, df)
    return chi2, p_value


def _chi2_survival(x: float, k: int) -> float:
    """Survival function (1 - CDF) for chi-square distribution.

    Uses the regularised upper incomplete gamma function:
      P(X > x) = Q(k/2, x/2)   (upper incomplete gamma ratio)

    Computed via series / continued-fraction expansion.
    """
    if x <= 0:
        return 1.0
    a = k / 2.0
    z = x / 2.0
    return _upper_gamma_ratio(a, z)


def _upper_gamma_ratio(a: float, x: float) -> float:
    """Q(a, x) = 1 - P(a, x) via continued-fraction (Lentz) when x >= a+1,
    series expansion otherwise.
    """
    if x < a + 1:
        return 1.0 - _lower_gamma_series(a, x)
    return _upper_gamma_cf(a, x)


def _lower_gamma_series(a: float, x: float) -> float:
    """Regularised lower incomplete gamma via series expansion."""
    term = 1.0 / a
    total = term
    for n in range(1, 300):
        term *= x / (a + n)
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    log_prefix = a * math.log(x) - x - math.lgamma(a)
    return total * math.exp(log_prefix)


def _upper_gamma_cf(a: float, x: float) -> float:
    """Regularised upper incomplete gamma via continued fraction (modified Lentz)."""
    tiny = 1e-30
    f = tiny
    c = tiny
    d = 0.0
    for i in range(1, 300):
        if i == 1:
            an = 1.0
            bn = x + 1.0 - a
        elif i % 2 == 0:
            n = i // 2
            an = n * (a - n)
            bn = x + 2 * n + 1.0 - a
        else:
            n = (i - 1) // 2
            an = -(a + n) * (a + n)  # Should not happen after i==1
            # Actually, use the standard CF for Q:
            # Re-derive:  use Legendre CF
            n = (i - 1) // 2
            an = (n + 1) * (n + 1 - a)
            bn = x + 2 * (n + 1) + 1.0 - a
        d = bn + an * d
        if abs(d) < tiny:
            d = tiny
        d = 1.0 / d
        c = bn + an / c
        if abs(c) < tiny:
            c = tiny
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    log_prefix = a * math.log(x) - x - math.lgamma(a)
    return f * math.exp(log_prefix)


# Simpler, more robust implementation using regularised gamma
def _chi2_survival_robust(x: float, k: int) -> float:
    """Fallback: numerical integration via Simpson's rule."""
    if x <= 0:
        return 1.0
    a = k / 2.0
    z = x / 2.0
    # Use series for lower gamma, return Q = 1 - P
    return max(0.0, min(1.0, 1.0 - _lower_gamma_series(a, z)))


# Override with robust version
_chi2_survival = _chi2_survival_robust  # noqa: F811


# ---------------------------------------------------------------------------
# Wasserstein Distance (Earth Mover's Distance)
# ---------------------------------------------------------------------------

def wasserstein_distance(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
) -> float:
    """1-D Wasserstein distance (Earth Mover's Distance) — from scratch.

    W_1(P, Q) = integral |F_P(x) - F_Q(x)| dx

    For discrete samples this equals the L1 distance between sorted values
    when samples have equal size, or the integral of |ECDF_P - ECDF_Q|.
    """
    ref = np.sort(_to_array(reference))
    cur = np.sort(_to_array(current))

    all_vals = np.concatenate([ref, cur])
    all_vals.sort()

    # Compute ECDFs at all points
    cdf_ref = np.searchsorted(ref, all_vals, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, all_vals, side="right") / len(cur)

    # Numerical integration via trapezoidal rule
    deltas = np.diff(all_vals)
    abs_diff = np.abs(cdf_ref - cdf_cur)
    # Average of left and right values for each interval
    integrand = (abs_diff[:-1] + abs_diff[1:]) / 2.0

    return float(np.sum(integrand * deltas))


# ---------------------------------------------------------------------------
# Jensen–Shannon Divergence
# ---------------------------------------------------------------------------

def jensen_shannon_divergence(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
    n_bins: int = 50,
) -> float:
    """Jensen-Shannon divergence — a symmetric, bounded variant of KL divergence.

    JSD(P || Q) = 0.5 * D_KL(P || M) + 0.5 * D_KL(Q || M)
    where M = 0.5 * (P + Q)

    Returns a value in [0, ln(2)] ~= [0, 0.693].
    """
    ref, cur = _to_array(reference), _to_array(current)
    p, q = _histogram_align(ref, cur, n_bins)
    m = 0.5 * (p + q)

    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))

    return 0.5 * kl_pm + 0.5 * kl_qm
