"""
Step 4: GEV diagnostic plots (Coles 2001, Section 3.3.3).

For each dataset (IMD, ERA5) one 2x2 figure:
    (a) Probability plot : fitted F(x_(i)) vs empirical i/(n+1)
    (b) Quantile plot    : fitted quantile at i/(n+1) vs observed x_(i)
    (c) Return level plot: fitted curve vs observed maxima at empirical return periods
    (d) Density plot     : histogram vs fitted GEV density

Empirical plotting position i/(n+1) as in Coles (2001), Section 3.3.3.
2018 is highlighted. Parameters are the MLE values saved by Step 3.

Usage:
    python scripts/04_diagnostic_plots.py --am data_processed/15021_annual_maxima.csv \
        --fit outputs/results/15021_gev_fit.json
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gevtools.core import gev_dist, return_level  # noqa: E402

PT, LINE, HL = "#2a6fb0", "#222222", "#c0392b"


def style(ax):
    ax.grid(True, color="#9aa3ad", alpha=0.3, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def diagnostics(x_by_year: pd.Series, mu, sigma, xi, title, out_png, highlight=2018):
    years = x_by_year.index.values
    x = x_by_year.values
    order = np.argsort(x)
    xs, ys = x[order], years[order]
    n = len(xs)
    p_emp = np.arange(1, n + 1) / (n + 1)
    dist = gev_dist(mu, sigma, xi)
    hl = ys == highlight

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    # (a) Probability plot
    ax = axes[0, 0]
    ax.scatter(p_emp, dist.cdf(xs), s=16, color=PT)
    ax.scatter(p_emp[hl], dist.cdf(xs)[hl], s=50, facecolors="none", edgecolors=HL, linewidths=1.8)
    ax.plot([0, 1], [0, 1], color=LINE, linewidth=1)
    ax.set_xlabel("Empirical probability i/(n+1)")
    ax.set_ylabel("Fitted GEV probability")
    ax.set_title("(a) Probability plot", loc="left")
    style(ax)

    # (b) Quantile plot
    ax = axes[0, 1]
    q_fit = dist.ppf(p_emp)
    ax.scatter(q_fit, xs, s=16, color=PT)
    ax.scatter(q_fit[hl], xs[hl], s=50, facecolors="none", edgecolors=HL, linewidths=1.8)
    lim = [min(q_fit.min(), xs.min()) * 0.95, max(q_fit.max(), xs.max()) * 1.05]
    ax.plot(lim, lim, color=LINE, linewidth=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Fitted GEV quantile (mm/day)")
    ax.set_ylabel("Observed annual max (mm/day)")
    ax.set_title("(b) Quantile plot", loc="left")
    style(ax)

    # (c) Return level plot
    ax = axes[1, 0]
    T_curve = np.logspace(np.log10(1.01), np.log10(500), 200)
    ax.plot(T_curve, return_level(T_curve, mu, sigma, xi), color=LINE, linewidth=1.6,
            label="fitted GEV")
    T_emp = 1 / (1 - p_emp)
    ax.scatter(T_emp, xs, s=16, color=PT, label="observed (empirical T)")
    ax.scatter(T_emp[hl], xs[hl], s=50, facecolors="none", edgecolors=HL, linewidths=1.8,
               label=str(highlight))
    for T in [10, 50, 100]:
        ax.axvline(T, color="#9aa3ad", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Return period (years, log scale)")
    ax.set_ylabel("Return level (mm/day)")
    ax.set_title("(c) Return level plot", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)

    # (d) Density plot
    ax = axes[1, 1]
    ax.hist(x, bins=15, density=True, color=PT, alpha=0.35, edgecolor="white")
    xx = np.linspace(x.min() * 0.8, x.max() * 1.1, 300)
    ax.plot(xx, dist.pdf(xx), color=LINE, linewidth=1.6)
    ax.set_xlabel("Annual max daily rainfall (mm/day)")
    ax.set_ylabel("Density")
    ax.set_title("(d) Density plot", loc="left")
    style(ax)

    fig.suptitle(f"{title}: GEV (MLE) mu={mu:.1f}, sigma={sigma:.1f}, xi={xi:.3f}   "
                 f"(red circle = {highlight})", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--am", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()
    stem = args.am.stem.replace("_annual_maxima", "")
    am = pd.read_csv(args.am, index_col="year")
    with open(args.fit) as f:
        fit = json.load(f)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    for name, label in [("imd", "IMD"), ("era5", "ERA5")]:
        pr = fit[name]["MLE"]
        out = args.fig_dir / f"{stem}_gev_diagnostics_{name}.png"
        diagnostics(am[f"{name}_max_mm"].dropna(), pr["mu"], pr["sigma"], pr["xi"],
                    f"{label}, catchment {stem}", out)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
