"""
Step 2: Annual maxima (block maxima) of daily catchment rainfall, and IMD vs ERA5 check.

Block maxima: from each calendar year keep only the wettest day.
    Coles, S. (2001). An Introduction to Statistical Modeling of Extreme Values, Springer, Ch. 3.
    Jenkinson, A. F. (1955). QJRMS 81, 158-171.

Stationarity check (no trend in annual maxima) with the Mann-Kendall test:
    Mann, H. B. (1945). Econometrica 13, 245-259.
    Kendall, M. G. (1975). Rank Correlation Methods. Griffin.
    (Mann-Kendall S statistic is Kendall's tau between year and value, so we use
     scipy.stats.kendalltau. With no tied years this gives the same p-value.)

IMD day D = 24 h ending on the morning of day D, so it matches ERA5 day D-1
(found in Step 1 from the lagged correlation). When we compare event dates
we therefore allow a difference of up to 1 day.

Usage:
    python scripts/02_annual_maxima.py --daily data_processed/15021_daily_rainfall.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

IMD_C, ERA_C = "#d9822b", "#2a6fb0"


def annual_max(s: pd.Series, min_days: int = 360) -> pd.DataFrame:
    """Wettest day per calendar year. Years with fewer than min_days valid days are flagged."""
    g = s.groupby(s.index.year)
    return pd.DataFrame({"max_mm": g.max(), "date": g.idxmax(), "n_days": g.count()})


def style(ax):
    ax.grid(True, color="#9aa3ad", alpha=0.3, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--daily", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("data_processed"))
    p.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = p.parse_args()
    stem = args.daily.stem.replace("_daily_rainfall", "")

    pd.options.display.float_format = "{:.1f}".format
    df = pd.read_csv(args.daily, index_col="date", parse_dates=True)
    imd = annual_max(df["imd_mm"]).add_prefix("imd_")
    era = annual_max(df["era5_mm"]).add_prefix("era5_")
    am = imd.join(era)
    am.index.name = "year"

    short = am[(am["imd_n_days"] < 360) | (am["era5_n_days"] < 360)]
    if len(short):
        print("Warning: years with < 360 valid days:\n", short.to_string())

    # Same event? (|date difference| <= 1 day)
    am["date_diff_days"] = (am["imd_date"] - am["era5_date"]).dt.days
    am["same_event"] = am["date_diff_days"].abs() <= 1

    cols = ["imd_max_mm", "imd_date", "era5_max_mm", "era5_date", "date_diff_days", "same_event"]
    print(f"Annual maxima of daily catchment rainfall, gauge {stem} ({len(am)} years)\n")
    print(am[cols].to_string())

    for name in ["imd", "era5"]:
        top = am.sort_values(f"{name}_max_mm", ascending=False).head(10)
        print(f"\nTop 10 years, {name.upper()}:")
        print(top[[f"{name}_max_mm", f"{name}_date"]].to_string())
        if 2018 in am.index:
            rank = int(am[f"{name}_max_mm"].rank(ascending=False)[2018])
            print(f"  2018 rank: {rank} of {len(am)}")

    print("\nSummary:")
    for name in ["imd", "era5"]:
        x = am[f"{name}_max_mm"]
        print(f"  {name.upper():4s}: mean {x.mean():.1f}, median {x.median():.1f}, "
              f"min {x.min():.1f}, max {x.max():.1f} mm/day")
    r = am["imd_max_mm"].corr(am["era5_max_mm"])
    print(f"  Correlation IMD vs ERA5 annual maxima: {r:.2f}")
    print(f"  Same event in both (dates within 1 day): "
          f"{int(am['same_event'].sum())} of {len(am)} years")

    print("\nMann-Kendall trend test (H0: no trend):")
    for name in ["imd", "era5"]:
        tau, pval = stats.kendalltau(am.index.values, am[f"{name}_max_mm"].values)
        verdict = "significant trend at 5%" if pval < 0.05 else "no significant trend at 5%"
        print(f"  {name.upper():4s}: Kendall tau {tau:+.3f}, p = {pval:.3f} -> {verdict}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{stem}_annual_maxima.csv"
    am.to_csv(out)
    print(f"\nSaved: {out}")

    # ---- Figure 1: annual maxima over time ----
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(am.index, am["imd_max_mm"], color=IMD_C, linewidth=1.8, marker="o",
            markersize=4, label="IMD")
    ax.plot(am.index, am["era5_max_mm"], color=ERA_C, linewidth=1.8, marker="s",
            markersize=4, label="ERA5")
    if 2018 in am.index:
        ax.annotate("2018", (2018, max(am.loc[2018, "imd_max_mm"], am.loc[2018, "era5_max_mm"])),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.set_ylabel("Annual max daily rainfall (mm/day)")
    ax.set_title(f"Annual maximum 1-day catchment rainfall, gauge {stem}", loc="left")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{stem}_annual_maxima.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: IMD vs ERA5 scatter ----
    fig, ax = plt.subplots(figsize=(5, 5))
    lim = max(am["imd_max_mm"].max(), am["era5_max_mm"].max()) * 1.08
    same, diff = am[am["same_event"]], am[~am["same_event"]]
    ax.scatter(same["imd_max_mm"], same["era5_max_mm"], s=30, color=ERA_C,
               label="same event (within 1 day)")
    ax.scatter(diff["imd_max_mm"], diff["era5_max_mm"], s=30, facecolors="white",
               edgecolors=ERA_C, label="different events")
    ax.plot([0, lim], [0, lim], color="#9aa3ad", linewidth=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("IMD annual max (mm/day)")
    ax.set_ylabel("ERA5 annual max (mm/day)")
    ax.set_title(f"IMD vs ERA5 annual maxima (r = {r:.2f})", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"{stem}_imd_vs_era5_maxima.png", dpi=150)
    plt.close(fig)
    print(f"Figures saved in {args.fig_dir}/")


if __name__ == "__main__":
    main()
