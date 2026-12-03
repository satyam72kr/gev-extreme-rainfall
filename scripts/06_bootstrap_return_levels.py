"""
Step 6: GEV return levels (10, 50, 100 years) with 95% bootstrap intervals,
and the return period of the 2018 annual maximum.

Non-parametric bootstrap, B = 2000 resamples, MLE refit each time, percentile intervals
(Efron 1979; Efron and Tibshirani 1993).

Sensitivity check for the IMD trend found in Step 2: run again with --start-year 1986.

Figure: return level curves (IMD and ERA5 side by side) with 95% bootstrap bands,
observed annual maxima at empirical return periods i/(n+1) (Coles 2001, 3.3.3),
2018 highlighted.

Usage:
    python scripts/06_bootstrap_return_levels.py --am data_processed/15021_annual_maxima.csv
    python scripts/06_bootstrap_return_levels.py --am data_processed/15021_annual_maxima.csv --start-year 1986
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gevtools.bootstrap import bootstrap_gev  # noqa: E402
from gevtools.core import gev_fit_mle, return_level, return_period  # noqa: E402

T_LIST = [10, 50, 100]
T_CURVE = np.logspace(np.log10(1.05), np.log10(200), 60)
COLORS = {"imd": "#d9822b", "era5": "#2a6fb0"}
LABELS = {"imd": "IMD", "era5": "ERA5"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--am", type=Path, required=True)
    p.add_argument("--start-year", type=int, default=None)
    p.add_argument("--end-year", type=int, default=None)
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()
    stem = args.am.stem.replace("_annual_maxima", "")

    am = pd.read_csv(args.am, index_col="year")
    if args.start_year:
        am = am[am.index >= args.start_year]
    if args.end_year:
        am = am[am.index <= args.end_year]
    period_tag = f"{am.index.min()}_{am.index.max()}"
    print(f"Period: {am.index.min()}-{am.index.max()} ({len(am)} years), B = {args.B}")

    results, curves = {"period": period_tag, "B": args.B}, {}
    for name in ["imd", "era5"]:
        x = am[f"{name}_max_mm"].dropna().values
        fit = gev_fit_mle(x)
        v2018 = float(am.loc[2018, f"{name}_max_mm"]) if 2018 in am.index else None
        t0 = time.time()
        bs = bootstrap_gev(x, T_LIST + list(T_CURVE), B=args.B, seed=args.seed,
                           value_for_period=v2018)
        nT = len(T_LIST)
        point = {T: float(return_level(T, fit["mu"], fit["sigma"], fit["xi"])) for T in T_LIST}

        print(f"\n===== {LABELS[name]} ({len(x)} years) =====")
        print(f"GEV (MLE): mu {fit['mu']:.2f}, sigma {fit['sigma']:.2f}, xi {fit['xi']:.3f}")
        xi_lo, xi_hi = np.percentile(bs["xi"], [2.5, 97.5])
        print(f"xi 95% bootstrap interval: {xi_lo:.3f} to {xi_hi:.3f} "
              f"({100 * np.mean(bs['xi'] > 0):.0f}% of resamples have xi > 0)")
        print(f"Bootstrap: {bs['n_ok']} fits OK, {bs['n_failed']} failed, {time.time() - t0:.0f} s")
        print(f"  {'T':>4s} {'level':>8s} {'95% CI':>18s} {'CI width':>9s}")
        res = {"n_years": len(x), "gev_mle": fit,
               "xi_ci95": [float(xi_lo), float(xi_hi)], "return_levels": {}}
        for T in T_LIST:
            lo, hi = bs["ci"][T]
            res["return_levels"][str(T)] = {"estimate": point[T], "ci95": [lo, hi]}
            print(f"  {T:4d} {point[T]:8.1f}   {lo:7.1f} to {hi:6.1f} {hi - lo:9.1f}")
        if v2018 is not None:
            rp = return_period(v2018, fit["mu"], fit["sigma"], fit["xi"])
            lo, hi = bs["period_ci"]
            res["2018"] = {"value_mm": v2018, "return_period": rp, "ci95": [lo, hi]}
            hi_txt = f"{hi:.0f}" if np.isfinite(hi) else "inf"
            print(f"2018 ({v2018:.1f} mm): return period {rp:.0f} years, 95% CI {lo:.0f} to {hi_txt} years")
        results[name] = res

        lv = bs["samples"][:, nT:]
        curves[name] = {"x": x, "years": am[f"{name}_max_mm"].dropna().index.values,
                        "est": return_level(T_CURVE, fit["mu"], fit["sigma"], fit["xi"]),
                        "lo": np.percentile(lv, 2.5, axis=0), "hi": np.percentile(lv, 97.5, axis=0)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{stem}_return_levels_{period_tag}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nSaved: {out}")

    # ---- Figure: return level curves with bootstrap bands ----
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, name in zip(axes, ["imd", "era5"]):
        c = curves[name]
        col = COLORS[name]
        ax.fill_between(T_CURVE, c["lo"], c["hi"], color=col, alpha=0.2, linewidth=0,
                        label="95% bootstrap interval")
        ax.plot(T_CURVE, c["est"], color=col, linewidth=2, label="GEV (MLE)")
        order = np.argsort(c["x"])
        xs, ys = c["x"][order], c["years"][order]
        T_emp = 1 / (1 - np.arange(1, len(xs) + 1) / (len(xs) + 1))
        ax.scatter(T_emp, xs, s=14, color="#333333", zorder=3, label="observed annual max")
        hl = ys == 2018
        if hl.any():
            ax.scatter(T_emp[hl], xs[hl], s=70, facecolors="none", edgecolors="#c0392b",
                       linewidths=2, zorder=4, label="2018")
        for T in T_LIST:
            ax.axvline(T, color="#9aa3ad", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("Return period (years, log scale)")
        ax.set_title(f"{LABELS[name]}, {am.index.min()}-{am.index.max()}", loc="left")
        ax.grid(True, color="#9aa3ad", alpha=0.3, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("1-day catchment rainfall (mm/day)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"GEV return levels, catchment {stem}", x=0.02, ha="left")
    fig.tight_layout()
    png = args.fig_dir / f"{stem}_return_levels_{period_tag}.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"Figure: {png}")


if __name__ == "__main__":
    main()
