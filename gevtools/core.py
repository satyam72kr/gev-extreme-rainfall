"""
GEV fitting and return levels.

Sign convention (IMPORTANT):
    Everything in this module uses the Coles (2001) convention, shape = xi:
        xi > 0 heavy (Frechet-type) tail, xi = 0 Gumbel, xi < 0 bounded (Weibull-type).
    scipy.stats.genextreme uses c = -xi. Conversion happens only inside this module.

References:
    Coles, S. (2001). An Introduction to Statistical Modeling of Extreme Values. Springer.
        GEV distribution (Ch. 3), return level eq. 3.10.
    Hosking, J. R. M., Wallis, J. R. and Wood, E. F. (1985). Estimation of the generalized
        extreme-value distribution by the method of probability-weighted moments.
        Technometrics 27(3), 251-261.
"""

import math

import numpy as np
from scipy import stats
from scipy.special import gamma as gamma_fn


def _clean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        raise ValueError(f"Need at least 10 values, got {x.size}")
    return x


# --------------------------------------------------------------------------
# L-moments
# --------------------------------------------------------------------------
def sample_lmoments(x):
    """First two L-moments and L-skewness from unbiased probability-weighted moments."""
    x = np.sort(_clean(x))
    n = x.size
    j = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    l1 = b0
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2


def gev_fit_lmom(x):
    """
    GEV parameters from L-moments (Hosking et al., 1985).
    Hosking's shape k equals -xi. Returns (mu, sigma, xi).
    """
    l1, l2, t3 = sample_lmoments(x)
    c = 2.0 / (3.0 + t3) - math.log(2) / math.log(3)
    k = 7.8590 * c + 2.9554 * c ** 2          # Hosking et al. (1985) approximation
    sigma = l2 * k / ((1 - 2.0 ** (-k)) * gamma_fn(1 + k))
    mu = l1 - sigma * (1 - gamma_fn(1 + k)) / k
    return float(mu), float(sigma), float(-k)


# --------------------------------------------------------------------------
# Maximum likelihood
# --------------------------------------------------------------------------
def gev_fit_mle(x):
    """
    GEV by maximum likelihood (scipy), started from the L-moment estimates.
    Returns dict with mu, sigma, xi, loglik, n.
    """
    x = _clean(x)
    mu0, s0, xi0 = gev_fit_lmom(x)
    c, loc, scale = stats.genextreme.fit(x, -xi0, loc=mu0, scale=s0)
    ll = float(np.sum(stats.genextreme.logpdf(x, c, loc=loc, scale=scale)))
    if not np.isfinite(ll):
        raise RuntimeError("GEV MLE did not converge to a finite likelihood")
    return {"mu": float(loc), "sigma": float(scale), "xi": float(-c), "loglik": ll, "n": int(x.size)}


def gev_dist(mu, sigma, xi):
    """Frozen scipy distribution for (mu, sigma, xi) in Coles convention."""
    return stats.genextreme(-xi, loc=mu, scale=sigma)


def gev_loglik(x, mu, sigma, xi):
    return float(np.sum(gev_dist(mu, sigma, xi).logpdf(_clean(x))))


# --------------------------------------------------------------------------
# Gumbel (GEV with xi = 0) and model comparison
# --------------------------------------------------------------------------
def gumbel_fit_mle(x):
    """Gumbel by maximum likelihood. Returns dict with mu, sigma, xi=0, loglik, n."""
    x = _clean(x)
    loc, scale = stats.gumbel_r.fit(x)
    ll = float(np.sum(stats.gumbel_r.logpdf(x, loc=loc, scale=scale)))
    return {"mu": float(loc), "sigma": float(scale), "xi": 0.0, "loglik": ll, "n": int(x.size)}


def aic(loglik, k):
    """Akaike (1974): AIC = 2k - 2 logL. Lower is better."""
    return 2 * k - 2 * loglik


def aicc(loglik, k, n):
    """Small-sample corrected AIC (Hurvich and Tsai, 1989)."""
    return aic(loglik, k) + 2 * k * (k + 1) / (n - k - 1)


def lr_test_gev_vs_gumbel(loglik_gev, loglik_gumbel):
    """
    Deviance D = 2 (logL_GEV - logL_Gumbel), compared with chi-square (1 df)
    (Coles 2001, Sections 2.6.6 and 3.3). Returns (D, p_value).
    """
    D = max(0.0, 2 * (loglik_gev - loglik_gumbel))
    return float(D), float(stats.chi2.sf(D, df=1))


# --------------------------------------------------------------------------
# Return levels and periods
# --------------------------------------------------------------------------
def return_level(T, mu, sigma, xi):
    """
    Value exceeded on average once every T years: quantile at 1 - 1/T (Coles 2001, eq. 3.10).
    T can be a number or an array (years, > 1).
    """
    T = np.asarray(T, dtype=float)
    if np.any(T <= 1):
        raise ValueError("Return period must be > 1 year")
    return gev_dist(mu, sigma, xi).ppf(1 - 1 / T)


def return_period(value, mu, sigma, xi):
    """T = 1 / P(annual max > value). Infinite if value is above a bounded upper tail."""
    p_exceed = gev_dist(mu, sigma, xi).sf(value)
    return np.inf if p_exceed <= 0 else float(1 / p_exceed)
