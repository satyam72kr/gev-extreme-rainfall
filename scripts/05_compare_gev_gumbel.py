"""
Step 5: Gumbel fit and GEV vs Gumbel comparison.

  1. Gumbel by MLE (GEV with xi = 0)
  2. Likelihood-ratio test: D = 2 (logL_GEV - logL_Gumbel) vs chi-square(1)
     (Coles 2001, Sections 2.6.6 and 3.3)
  3. AIC = 2k - 2 logL (Akaike 1974), plus AICc (Hurvich and Tsai 1989). Lower is better.
  4. Goodness of fit: Kolmogorov-Smirnov and Anderson-Darling (Stephens 1974).
     Parameters are estimated from the same data, so p-values come from a Monte Carlo
     procedure that re-fits each simulated sample (scipy.stats.goodness_of_fit),
     not from the standard tables.
  5. Gumbel vs GEV return levels (10, 50, 100 years) to show what the tail choice changes.

Usage:
    python scripts/05_compare_gev_gumbel.py --am data_processed/15021_annual_maxima.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gevtools.core import (aic, aicc, gev_fit_lmom, gev_fit_mle, gumbel_fit_mle,  # noqa: E402
                           lr_test_gev_vs_gumbel, return_level, return_period)

T_LIST = [10, 50, 100]


def gof(x, model, fit, n_mc, seed):
    """Monte Carlo KS and AD p-values with parameters re-estimated in every simulation."""
    out = {}
    for statname in ["ks", "ad"]:
        if model == "GEV":
            res = stats.goodness_of_fit(
                stats.genextreme, x, statistic=statname, n_mc_samples=n_mc, random_state=seed,
                guessed_params={"c": -fit["xi"], "loc": fit["mu"], "scale": fit["sigma"]})
        else:
            res = stats.goodness_of_fit(
                stats.gumbel_r, x, statistic=statname, n_mc_samples=n_mc, random_state=seed,
                guessed_params={"loc": fit["mu"], "scale": fit["sigma"]})
        out[statname.upper()] = {"statistic": float(res.statistic), "p_value": float(res.pvalue)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--am", type=Path, required=True)
    p.add_argument("--n-mc", type=int, default=999, help="Monte Carlo samples for KS/AD")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    args = p.parse_args()
    stem = args.am.stem.replace("_annual_maxima", "")
    am = pd.read_csv(args.am, index_col="year")

    results = {}
    for name in ["imd", "era5"]:
        x = am[f"{name}_max_mm"].dropna().values
        n = len(x)
        fits = {"GEV": gev_fit_mle(x), "Gumbel": gumbel_fit_mle(x)}
        k = {"GEV": 3, "Gumbel": 2}
        D, p_lr = lr_test_gev_vs_gumbel(fits["GEV"]["loglik"], fits["Gumbel"]["loglik"])

        res = {"n_years": n, "LR_test": {"D": D, "p_value": p_lr}}
        print(f"\n===== {name.upper()} ({n} annual maxima) =====")
        print(f"{'model':8s} {'mu':>7s} {'sigma':>7s} {'xi':>7s} {'logL':>9s} "
              f"{'AIC':>8s} {'AICc':>8s}")
        for m in ["GEV", "Gumbel"]:
            f = fits[m]
            f["AIC"] = aic(f["loglik"], k[m])
            f["AICc"] = aicc(f["loglik"], k[m], n)
            print(f"{m:8s} {f['mu']:7.2f} {f['sigma']:7.2f} {f['xi']:7.3f} {f['loglik']:9.2f} "
                  f"{f['AIC']:8.2f} {f['AICc']:8.2f}")
        dAIC = fits["Gumbel"]["AIC"] - fits["GEV"]["AIC"]
        better = "GEV" if dAIC > 0 else "Gumbel"
        print(f"AIC difference (Gumbel - GEV) = {dAIC:+.2f} -> lower AIC: {better}")
        print(f"Likelihood-ratio test: D = {D:.2f}, p = {p_lr:.4f} -> "
              + ("xi significantly different from 0 (GEV preferred)" if p_lr < 0.05
                 else "xi not significantly different from 0 at 5%"))

        print(f"Goodness of fit (Monte Carlo, {args.n_mc} samples, parameters re-fitted):")
        for m in ["GEV", "Gumbel"]:
            g = gof(x, m, fits[m], args.n_mc, args.seed)
            fits[m]["GOF"] = g
            print(f"  {m:7s} KS D = {g['KS']['statistic']:.3f} (p = {g['KS']['p_value']:.3f})   "
                  f"AD A2 = {g['AD']['statistic']:.3f} (p = {g['AD']['p_value']:.3f})")

        print("Return levels (mm/day):")
        print(f"  {'T':>5s} {'GEV':>8s} {'Gumbel':>8s} {'diff':>8s}")
        for m in ["GEV", "Gumbel"]:
            f = fits[m]
            f["return_levels"] = {str(T): float(return_level(T, f["mu"], f["sigma"], f["xi"]))
                                  for T in T_LIST}
        for T in T_LIST:
            a, b = fits["GEV"]["return_levels"][str(T)], fits["Gumbel"]["return_levels"][str(T)]
            print(f"  {T:5d} {a:8.1f} {b:8.1f} {a - b:+8.1f}")
        if 2018 in am.index:
            v = float(am.loc[2018, f"{name}_max_mm"])
            for m in ["GEV", "Gumbel"]:
                f = fits[m]
                f["return_period_2018"] = return_period(v, f["mu"], f["sigma"], f["xi"])
            print(f"2018 ({v:.1f} mm) return period: GEV {fits['GEV']['return_period_2018']:.0f} yr, "
                  f"Gumbel {fits['Gumbel']['return_period_2018']:.0f} yr")
        res["fits"] = fits
        results[name] = res

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{stem}_gev_vs_gumbel.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
