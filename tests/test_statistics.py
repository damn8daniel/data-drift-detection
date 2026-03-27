"""Tests for statistical drift measures — validates from-scratch implementations
against SciPy reference values.
"""

import numpy as np
import pytest
from scipy import stats as sp_stats
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance as sp_wasserstein

from drift_detection.core.statistics import (
    chi_square_test,
    jensen_shannon_divergence,
    kl_divergence,
    ks_test,
    population_stability_index,
    wasserstein_distance,
)

RNG = np.random.default_rng(42)

# --- fixtures ---

@pytest.fixture
def same_dist():
    return RNG.normal(0, 1, 2000), RNG.normal(0, 1, 2000)


@pytest.fixture
def shifted_dist():
    return RNG.normal(0, 1, 2000), RNG.normal(2, 1.5, 2000)


# --- PSI ---

class TestPSI:
    def test_same_distribution_low_psi(self, same_dist):
        ref, cur = same_dist
        psi = population_stability_index(ref, cur)
        assert psi < 0.1, f"PSI should be low for same dist, got {psi}"

    def test_shifted_distribution_high_psi(self, shifted_dist):
        ref, cur = shifted_dist
        psi = population_stability_index(ref, cur)
        assert psi > 0.2, f"PSI should be high for shifted dist, got {psi}"

    def test_non_negative(self, same_dist):
        ref, cur = same_dist
        psi = population_stability_index(ref, cur)
        assert psi >= 0


# --- KL Divergence ---

class TestKLDivergence:
    def test_same_distribution_low(self, same_dist):
        ref, cur = same_dist
        kl = kl_divergence(ref, cur)
        assert kl < 0.05

    def test_shifted_distribution_high(self, shifted_dist):
        ref, cur = shifted_dist
        kl = kl_divergence(ref, cur)
        assert kl > 0.1

    def test_non_negative(self, same_dist):
        ref, cur = same_dist
        assert kl_divergence(ref, cur) >= 0


# --- KS Test ---

class TestKSTest:
    def test_same_distribution_no_reject(self, same_dist):
        ref, cur = same_dist
        stat, p = ks_test(ref, cur)
        assert p > 0.05, "Should not reject H0 for same distribution"

    def test_shifted_distribution_reject(self, shifted_dist):
        ref, cur = shifted_dist
        stat, p = ks_test(ref, cur)
        assert p < 0.05, "Should reject H0 for shifted distribution"

    def test_statistic_matches_scipy(self, shifted_dist):
        ref, cur = shifted_dist
        our_stat, _ = ks_test(ref, cur)
        sp_stat, _ = sp_stats.ks_2samp(ref, cur)
        assert abs(our_stat - sp_stat) < 0.01, f"Ours={our_stat}, SciPy={sp_stat}"


# --- Chi-Square ---

class TestChiSquare:
    def test_same_distribution_no_reject(self, same_dist):
        ref, cur = same_dist
        stat, p = chi_square_test(ref, cur)
        assert p > 0.01

    def test_shifted_distribution_reject(self, shifted_dist):
        ref, cur = shifted_dist
        stat, p = chi_square_test(ref, cur)
        assert p < 0.05


# --- Wasserstein ---

class TestWasserstein:
    def test_same_distribution_small(self, same_dist):
        ref, cur = same_dist
        wd = wasserstein_distance(ref, cur)
        assert wd < 0.15

    def test_shifted_distribution_large(self, shifted_dist):
        ref, cur = shifted_dist
        wd = wasserstein_distance(ref, cur)
        assert wd > 1.0

    def test_matches_scipy(self, shifted_dist):
        ref, cur = shifted_dist
        ours = wasserstein_distance(ref, cur)
        theirs = sp_wasserstein(ref, cur)
        assert abs(ours - theirs) / theirs < 0.1, f"Ours={ours}, SciPy={theirs}"


# --- Jensen-Shannon ---

class TestJensenShannon:
    def test_same_distribution_low(self, same_dist):
        ref, cur = same_dist
        jsd = jensen_shannon_divergence(ref, cur)
        assert jsd < 0.02

    def test_shifted_distribution_high(self, shifted_dist):
        ref, cur = shifted_dist
        jsd = jensen_shannon_divergence(ref, cur)
        assert jsd > 0.05

    def test_bounded(self, shifted_dist):
        ref, cur = shifted_dist
        jsd = jensen_shannon_divergence(ref, cur)
        assert 0 <= jsd <= np.log(2) + 0.01
