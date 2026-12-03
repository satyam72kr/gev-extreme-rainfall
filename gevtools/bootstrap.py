"""
Non-parametric bootstrap for GEV return levels.

Resample the annual maxima with replacement, refit GEV by MLE, repeat B times.
95% percentile intervals.

References:
    Efron, B. (1979). Bootstrap methods: another look at the jackknife.
        Annals of Statistics 7(1), 1-26.
    Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap.
        Chapman & Hall (percentile intervals: Ch. 13).
"""

import numpy as np

from .core import gev_fit_mle, return_level, return_period


def bootstrap_gev(x, T_list, B=2000, seed=42, value_for_period=None, conf=0.95):
    """
    Returns dict:
      samples : (n_ok, len(T_list)) array of bootstrap return levels
      xi      : bootstrap shape estimates
      ci      : {T: (low, high)} percentile interval
      period_samples / period_ci : return period of `value_for_period` (if given)
      n_ok, n_failed
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    n = x.size
    levels, xis, periods = [], [], []
    failed = 0
    for _ in range(B):
        xb = rng.choice(x, size=n, replace=True)
        try:
            f = gev_fit_mle(xb)
        except Exception:
            failed += 1
            continue
        levels.append(return_level(T_list, f["mu"], f["sigma"], f["xi"]))
        xis.append(f["xi"])
        if value_for_period is not None:
            periods.append(return_period(value_for_period, f["mu"], f["sigma"], f["xi"]))
    levels = np.array(levels)
    a = (1 - conf) / 2
    out = {
        "samples": levels,
        "xi": np.array(xis),
        "ci": {T: (float(np.percentile(levels[:, i], 100 * a)),
                   float(np.percentile(levels[:, i], 100 * (1 - a))))
               for i, T in enumerate(T_list)},
        "n_ok": int(len(levels)),
        "n_failed": int(failed),
    }
    if value_for_period is not None:
        pr = np.array(periods)
        out["period_samples"] = pr
        out["period_ci"] = (_percentile_with_inf(pr, 100 * a), _percentile_with_inf(pr, 100 * (1 - a)))
    return out


def _percentile_with_inf(values, q):
    """
    Percentile that allows +inf values (return period is infinite when the value lies above
    a bounded GEV upper tail). Uses the 'lower' rule so no inf - inf arithmetic happens.
    """
    v = np.sort(np.asarray(values, dtype=float))
    return float(np.percentile(v, q, method="lower" if q < 50 else "higher"))
