"""
Step 3: Fit GEV to annual maxima (IMD primary, ERA5 comparison).

Method:
    Main: maximum likelihood (needed later for AIC, Akaike 1974, and the
          likelihood-ratio test of GEV vs Gumbel, Coles 2001).
    Check: L-moments (Hosking et al., 1985). If MLE and L-moments differ a lot,
           the MLE is not trustworthy.

Shape xi is reported in the Coles (2001) convention (scipy's c = -xi).

Point estimates only. Uncertainty (bootstrap intervals) comes in a later step.

Usage:
    python scripts/03_fit_gev.py --am data_processed/15021_annual_maxima.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gevtools.core import gev_fit_lmom, gev_fit_mle, return_level, return_period  # noqa: E402

T_LIST = [10, 50, 100]


def describe_xi(xi):
    if abs(xi) < 0.05:
        return "close to 0: Gumbel-like (light tail)"
    return "heavy upper tail (Frechet type)" if xi > 0 else "bounded upper tail (Weibull type)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--am", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/results"))
    args = p.parse_args()
    stem = args.am.stem.replace("_annual_maxima", "")

    am = pd.read_csv(args.am, index_col="year")
    results = {}
    for name in ["imd", "era5"]:
        x = am[f"{name}_max_mm"]
        mle = gev_fit_mle(x)
        mu_l, s_l, xi_l = gev_fit_lmom(x)
        res = {
            "n_years": mle["n"],
            "MLE": {k: mle[k] for k in ["mu", "sigma", "xi", "loglik"]},
            "Lmom": {"mu": mu_l, "sigma": s_l, "xi": xi_l},
        }
        for m in ["MLE", "Lmom"]:
            pr = res[m]
            res[m]["return_levels"] = {
                str(T): float(return_level(T, pr["mu"], pr["sigma"], pr["xi"])) for T in T_LIST}
        if 2018 in am.index:
            v = float(am.loc[2018, f"{name}_max_mm"])
            res["2018"] = {"value_mm": v,
                           "return_period_MLE": return_period(v, **{k: res["MLE"][k] for k in ["mu", "sigma", "xi"]}),
                           "return_period_Lmom": return_period(v, mu_l, s_l, xi_l)}
        results[name] = res

        print(f"\n===== {name.upper()} ({mle['n']} annual maxima) =====")
        print(f"{'':6s} {'mu':>8s} {'sigma':>8s} {'xi':>8s}")
        for m in ["MLE", "Lmom"]:
            pr = res[m]
            print(f"{m:6s} {pr['mu']:8.2f} {pr['sigma']:8.2f} {pr['xi']:8.3f}")
        print(f"Shape (MLE): xi = {mle['xi']:.3f} -> {describe_xi(mle['xi'])}")
        print("Return levels (mm/day):")
        print(f"  {'T (years)':>10s} {'MLE':>8s} {'Lmom':>8s}")
        for T in T_LIST:
            print(f"  {T:10d} {res['MLE']['return_levels'][str(T)]:8.1f} "
                  f"{res['Lmom']['return_levels'][str(T)]:8.1f}")
        if "2018" in res:
            r = res["2018"]
            print(f"2018 annual max {r['value_mm']:.1f} mm -> return period "
                  f"{r['return_period_MLE']:.0f} years (MLE), {r['return_period_Lmom']:.0f} years (Lmom)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{stem}_gev_fit.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out}")
    print("Note: point estimates only. Bootstrap intervals come in a later step.")


if __name__ == "__main__":
    main()
