"""
Tests for gevtools. Run from the repo root:  python -m pytest tests/ -v

Each test is a case where we know the right answer.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gevtools.bootstrap import _percentile_with_inf, bootstrap_gev  # noqa: E402
from gevtools.core import (aic, aicc, gev_fit_lmom, gev_fit_mle, gumbel_fit_mle,  # noqa: E402
                           lr_test_gev_vs_gumbel, return_level, return_period, sample_lmoments)


def sample(xi, n=5000, mu=60.0, sigma=15.0, seed=0):
    # scipy uses c = -xi
    return stats.genextreme(-xi, loc=mu, scale=sigma).rvs(n, random_state=seed)


@pytest.mark.parametrize("xi", [0.2, 0.0, -0.15])
def test_mle_recovers_parameters_and_sign(xi):
    f = gev_fit_mle(sample(xi))
    assert f["mu"] == pytest.approx(60, abs=1.0)
    assert f["sigma"] == pytest.approx(15, abs=1.0)
    assert f["xi"] == pytest.approx(xi, abs=0.04)   # sign must match Coles convention


@pytest.mark.parametrize("xi", [0.2, 0.0, -0.15])
def test_lmoments_recover_parameters(xi):
    mu, sigma, xi_hat = gev_fit_lmom(sample(xi))
    assert mu == pytest.approx(60, abs=1.0)
    assert sigma == pytest.approx(15, abs=1.0)
    assert xi_hat == pytest.approx(xi, abs=0.04)


def test_lmoments_of_uniform():
    # Uniform(0,1): lambda1 = 0.5, lambda2 = 1/6, tau3 = 0
    x = np.linspace(0, 1, 100001)
    l1, l2, t3 = sample_lmoments(x)
    assert (l1, l2, t3) == pytest.approx((0.5, 1 / 6, 0.0), abs=1e-4)


def test_return_level_matches_coles_formula():
    # Coles (2001) eq. 3.10: z_T = mu - sigma/xi * (1 - y^(-xi)), y = -log(1 - 1/T)
    mu, sigma, xi, T = 60.0, 15.0, 0.15, 100
    y = -np.log(1 - 1 / T)
    assert float(return_level(T, mu, sigma, xi)) == pytest.approx(mu - sigma / xi * (1 - y ** (-xi)))


def test_return_level_xi0_is_gumbel():
    T = np.array([10, 50, 100])
    expected = stats.gumbel_r(loc=60, scale=15).ppf(1 - 1 / T)
    assert np.allclose(return_level(T, 60, 15, 0.0), expected)


def test_return_period_inverts_return_level():
    for T in [5, 50, 200]:
        z = float(return_level(T, 60, 15, 0.1))
        assert return_period(z, 60, 15, 0.1) == pytest.approx(T, rel=1e-6)


def test_heavier_tail_gives_higher_100yr_level():
    assert return_level(100, 60, 15, 0.2) > return_level(100, 60, 15, 0.0) > return_level(100, 60, 15, -0.2)


def test_return_period_infinite_above_bounded_tail():
    # xi < 0: upper end point = mu - sigma/xi = 60 + 15/0.2 = 135
    assert np.isinf(return_period(200, 60, 15, -0.2))


def test_return_level_rejects_T_le_1():
    with pytest.raises(ValueError):
        return_level(1, 60, 15, 0.1)


def test_aic_and_aicc():
    assert aic(-100, 3) == pytest.approx(206)
    assert aicc(-100, 3, 75) == pytest.approx(206 + 24 / 71)


def test_lr_test_detects_heavy_tail_but_not_gumbel():
    x_heavy = sample(0.3, n=300, seed=1)
    _, p_heavy = lr_test_gev_vs_gumbel(gev_fit_mle(x_heavy)["loglik"], gumbel_fit_mle(x_heavy)["loglik"])
    assert p_heavy < 0.01
    x_gum = stats.gumbel_r(loc=60, scale=15).rvs(300, random_state=2)
    D, p_gum = lr_test_gev_vs_gumbel(gev_fit_mle(x_gum)["loglik"], gumbel_fit_mle(x_gum)["loglik"])
    assert D >= 0 and p_gum > 0.01


def test_bootstrap_interval_contains_truth_and_is_reproducible():
    x = sample(0.1, n=75, seed=3)
    true_100 = float(return_level(100, 60, 15, 0.1))
    a = bootstrap_gev(x, [10, 100], B=300, seed=7)
    b = bootstrap_gev(x, [10, 100], B=300, seed=7)
    lo, hi = a["ci"][100]
    assert lo < true_100 < hi
    assert a["ci"] == b["ci"]                                       # same seed, same answer
    assert (a["ci"][100][1] - a["ci"][100][0]) > (a["ci"][10][1] - a["ci"][10][0])  # wider at 100 yr


def test_percentile_with_inf_no_nan():
    v = np.array([10.0, 20.0, 30.0, np.inf, np.inf])
    assert _percentile_with_inf(v, 2.5) == 10.0
    assert np.isinf(_percentile_with_inf(v, 97.5))
