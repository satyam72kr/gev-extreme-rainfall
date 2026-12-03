# Extreme Rainfall Return-Period Analysis with GEV (Periyar catchment, Kerala)

How rare was the 1-day rainfall behind the August 2018 Kerala flood? This project fits Generalized Extreme Value (GEV) distributions to 75 years (1951–2025) of annual-maximum catchment rainfall from IMD gridded observations and the ERA5 reanalysis, estimates 10, 50 and 100-year return levels with bootstrap confidence intervals, and compares GEV with the simpler Gumbel distribution.

Author: Satyam Kumar, M.Tech Climate Science and Technology, IIT Bhubaneswar

---

## 1. Problem

Flood design, insurance pricing and disaster planning need to know how large a rare rainfall event can be, for example the amount exceeded on average once every 100 years. Such events are rarer than the length of most records, so they must be estimated by fitting a probability distribution to the observed extremes and extrapolating. Extreme value theory says that maxima of large blocks of data (here, one year of daily rainfall) follow the GEV distribution (Coles, 2001; Jenkinson, 1955).

**Questions**
1. What are the 10, 50 and 100-year 1-day rainfall levels for the Periyar catchment, and how uncertain are they?
2. Is the extra shape parameter of the GEV needed, or is the Gumbel distribution enough?
3. What was the return period of the August 2018 rainfall?

## 2. Catchment and data

| Item | Details |
|---|---|
| Catchment | Periyar at Neeleswaram, Kerala, CAMELS-IND gauge `15021`, 4,234 km² (CWC area; 4,150 km² GHI polygon), mean elevation 930 m |
| Why this catchment | Largest of the three CAMELS-IND Periyar gauges on the main river; CWC and GHI areas within 2%; the region of the August 2018 floods |
| Observations | IMD gridded daily rainfall, 0.25° (Pai et al., 2014), 1951–2025 |
| Reanalysis | ERA5 hourly total precipitation, 0.25° (Hersbach et al., 2020), aggregated to daily, 1951–2025 |
| Boundary | CAMELS-IND catchment shapefile (Mangukiya et al., 2025) |

Raw IMD and ERA5 data are not included. The processed daily catchment series and the annual maxima are in `data_processed/`. They contain modified Copernicus Climate Change Service information (ERA5) and data derived from IMD gridded rainfall.

## 3. Method

### 3.1 Pipeline

| Script | Step |
|---|---|
| `01_catchment_rainfall.py` | Area-weighted daily catchment rainfall from IMD and ERA5 |
| `02_annual_maxima.py` | Annual maxima, IMD vs ERA5 check, Mann-Kendall trend test |
| `03_fit_gev.py` | GEV fit by maximum likelihood, cross-checked with L-moments |
| `04_diagnostic_plots.py` | Probability, quantile, return level and density plots |
| `05_compare_gev_gumbel.py` | Gumbel fit, likelihood-ratio test, AIC/AICc, Monte Carlo KS and Anderson-Darling tests |
| `06_bootstrap_return_levels.py` | Return levels with 95% bootstrap intervals, 2018 return period, sensitivity to period |

Functions are in `gevtools/` (`core.py`: fitting, return levels, model comparison; `bootstrap.py`). Tests are in `tests/`.

### 3.2 Choices and references

| Step | Choice | Reference / reason |
|---|---|---|
| Spatial averaging | Area-weighted mean of the 14 grid cells that intersect the catchment (overlap areas in equal-area EPSG:6933) | Floods respond to rain over the whole catchment, not a single grid point |
| ERA5 daily total | Sum of hourly `tp` from 01 UTC to 00 UTC next day, × 1000 | ECMWF rule for hourly accumulated precipitation (ECMWF Confluence, "Conversion table for accumulated variables") |
| IMD day label | IMD day D compared with ERA5 day D−1 | Found from the data: daily correlation 0.67 with this 1-day shift vs 0.60 without (IMD totals end on the morning of day D) |
| Extremes | Annual maximum of 1-day rainfall, calendar year | Block maxima approach (Coles, 2001, Ch. 3). Kerala's dry season falls at the year boundary, so no event is split |
| Stationarity check | Mann-Kendall trend test on annual maxima | Mann (1945); Kendall (1975) |
| Fitting | Maximum likelihood (MLE), cross-checked with L-moments | MLE gives the likelihood needed for AIC and the likelihood-ratio test; L-moments (Hosking et al., 1985) check MLE stability |
| Sign convention | Shape ξ as in Coles (2001); SciPy's `c = −ξ` is converted in `gevtools/core.py` | ξ > 0 heavy tail, ξ = 0 Gumbel, ξ < 0 bounded tail |
| Diagnostics | Probability, quantile, return level and density plots, plotting position i/(n+1) | Coles (2001), Section 3.3.3 |
| GEV vs Gumbel | Likelihood-ratio test (deviance vs χ² with 1 df) | Coles (2001) |
| | AIC and small-sample AICc | Akaike (1974); Hurvich and Tsai (1989) |
| | Kolmogorov-Smirnov and Anderson-Darling tests with Monte Carlo p-values (parameters re-fitted for each of 999 simulated samples, `scipy.stats.goodness_of_fit`) | Stephens (1974). Standard tables are too lenient when parameters are estimated from the same data |
| Uncertainty | Non-parametric bootstrap, 2,000 resamples, 95% percentile intervals | Efron (1979); Efron and Tibshirani (1993) |
| Final model | GEV for both datasets | See 4.3 |

## 4. Results

### 4.1 Daily rainfall and annual maxima

| | IMD | ERA5 |
|---|---|---|
| Mean annual rainfall (1951–2025) | 2,004 mm | 2,768 mm |
| Mean annual maximum (1-day) | 66.1 mm | 74.4 mm |
| Largest annual maximum | 159.3 mm (9 Aug 2019) | 193.1 mm (12 May 1972) |
| August 2018 annual maximum (rank) | 146.2 mm (2nd of 75) | 148.3 mm (2nd of 75) |
| Mann-Kendall trend | τ = +0.26, **p = 0.001 (significant increase)** | τ = +0.07, p = 0.35 (no significant trend) |

- Daily rainfall correlation between IMD and ERA5 is 0.67, but the **annual maxima correlate only at 0.29**, and the two datasets pick the same storm (within 1 day) in only **20 of 75 years**.
- Several large ERA5 maxima occur before 1979 (for example 193 mm in 1972, when IMD shows 68 mm for the same storm). ERA5 assimilated far fewer observations in 1950–1978 (Bell et al., 2021).
- Both datasets agree on August 2018: the same storm, about 147 mm/day averaged over the catchment, the 2nd largest in 75 years.
- **IMD is used as the primary dataset** because it is built from rain-gauge observations (Pai et al., 2014), while ERA5 precipitation is a model forecast field (Hersbach et al., 2020). ERA5 is analysed in parallel for comparison.

### 4.2 GEV parameters (MLE, 1951–2025)

| | μ (mm/day) | σ (mm/day) | ξ | ξ 95% bootstrap CI |
|---|---|---|---|---|
| IMD | 53.5 | 16.2 | **0.176** | 0.004 to 0.438 (98% of resamples ξ > 0) |
| ERA5 | 62.3 | 19.2 | 0.056 | −0.191 to 0.222 (69% of resamples ξ > 0) |

L-moment estimates are close to MLE (IMD ξ = 0.164, ERA5 ξ = 0.031; 100-year levels within 3 mm), so the MLE fits are stable. Diagnostic plots (`outputs/figures/15021_gev_diagnostics_*.png`) show a good fit for both datasets, except the 1972 ERA5 value, which lies well above the fitted quantile.

### 4.3 GEV vs Gumbel

| | IMD GEV | IMD Gumbel | ERA5 GEV | ERA5 Gumbel |
|---|---|---|---|---|
| log-likelihood | −334.80 | −336.76 | −342.19 | −342.43 |
| AIC | **675.60** | 677.52 | 690.39 | **688.87** |
| AICc | **675.94** | 677.68 | 690.73 | **689.03** |
| Likelihood-ratio test | D = 3.92, **p = 0.048** | | D = 0.48, p = 0.49 | |
| KS p (Monte Carlo) | 0.599 | **0.049** | 0.676 | 0.789 |
| Anderson-Darling p (Monte Carlo) | 0.427 | **0.041** | 0.537 | 0.805 |
| 100-year level (mm/day) | 168.1 | 135.9 | 163.0 | 153.0 |
| 2018 return period (years) | 53 | 180 | 55 | 79 |

- **IMD:** all four criteria favour GEV, but each only narrowly (AIC difference 1.9, LR p = 0.048, Gumbel rejected by KS and AD at p ≈ 0.04–0.05). The data moderately favour a heavy upper tail. Using Gumbel would lower the 100-year level by 32 mm (19%) and make 2018 look more than three times rarer.
- **ERA5:** GEV and Gumbel cannot be distinguished. Gumbel has slightly lower AIC.
- **Final model: GEV for both datasets.** For the primary dataset (IMD) it is preferred. For ERA5, not rejecting ξ = 0 does not show that ξ = 0; fixing ξ = 0 would hide the tail uncertainty and narrow the intervals artificially. Using one model also keeps the IMD vs ERA5 comparison like-for-like.

### 4.4 Return levels with 95% bootstrap intervals (GEV, 1951–2025)

| Return period | IMD (mm/day) | ERA5 (mm/day) |
|---|---|---|
| 10 years | 98.1 (85.8–110.7) | 108.3 (95.5–120.2) |
| 50 years | 144.2 (115.4–195.0) | 146.0 (114.8–177.7) |
| **100 years** | **168.1 (127.7–252.8)** | **163.0 (120.9–209.5)** |

![Return levels](outputs/figures/15021_return_levels_1951_2025.png)

- Interval width grows from about 25 mm at 10 years to 125 mm (IMD) at 100 years: the 100-year level is an extrapolation beyond 75 years of data.
- Intervals are asymmetric (IMD 100-year: −40 mm / +85 mm), typical of a heavy upper tail.
- Despite disagreeing on which years were extreme, IMD and ERA5 give similar 50 and 100-year levels.

### 4.5 August 2018

| | Annual max | Return period (GEV) | 95% bootstrap CI |
|---|---|---|---|
| IMD | 146.2 mm/day | **53 years** | 23 to 267 years |
| ERA5 | 148.3 mm/day | **55 years** | 23 to about 24,000 years |

The 1-day catchment-average rainfall of August 2018 was roughly a 1-in-50-year event, plausibly anywhere from 1-in-25 to 1-in-250 years (IMD). The very large ERA5 upper limit reflects how poorly its tail is constrained, not a meaningful estimate.

### 4.6 Sensitivity to the period (IMD trend)

| | IMD 1951–2025 | IMD 1986–2025 | ERA5 1951–2025 | ERA5 1986–2025 |
|---|---|---|---|---|
| ξ | 0.176 | 0.223 | 0.056 | −0.031 |
| 100-year level (mm/day) | 168.1 (127.7–252.8) | 206.8 (132.4–473.5) | 163.0 (120.9–209.5) | 148.9 (114.4–204.2) |
| 2018 return period (years) | 53 (23–267) | 26 (12–327) | 55 (23–23,920) | 97 (25–inf) |

Fitting only the last 40 years raises the IMD 100-year level by about 40 mm and halves the 2018 return period, consistent with the significant upward trend in IMD annual maxima. ERA5 shows the opposite. The 40-year intervals are very wide.

## 5. Limitations

1. **Short record for 100-year levels.** 75 annual maxima give a 100-year interval width of 125 mm (IMD, 128–253 mm/day). With 40 years the width exceeds 340 mm.
2. **Non-stationarity.** IMD annual maxima show a significant upward trend (Mann-Kendall p = 0.001). A stationary GEV fitted to 1951–2025 may underestimate present-day risk; the 1986–2025 fit gives higher levels. The trend may be real or partly due to changes in the rain-gauge network. A non-stationary GEV (location varying with time, Coles 2001, Ch. 6) was not fitted.
3. **IMD and ERA5 disagree.** Mean annual rainfall differs by 38%, annual maxima correlate at only 0.29, and some large pre-1979 ERA5 maxima (e.g. 1972) are not seen in IMD.
4. **1-day rainfall is not the flood.** The 2018 flood came from several days of heavy rain on saturated soil, plus reservoir releases. A 1-day annual maximum does not capture multi-day accumulation; a 3-day analysis would be a natural extension.
5. **Catchment averages are lower than point values.** Return levels refer to rainfall averaged over 4,150 km², which is smaller than station or grid-point extremes.
6. **Borderline model choice for IMD.** Evidence for GEV over Gumbel is moderate (p ≈ 0.04–0.05, AIC difference 1.9).
7. **Day definition.** IMD days end on the morning of the labelled date while ERA5 days are UTC; this matters for event-level comparison, not for annual maxima.

## 6. Reproduce

```bash
pip install -r requirements.txt
python -m pytest tests/ -v        # 17 tests

# Step 1 needs raw IMD, ERA5 and CAMELS-IND (paths are examples)
python scripts/01_catchment_rainfall.py \
    --shapefile /path/to/camels_ind/shapefiles_catchment/merged/all_catchments.shp \
    --gauge 15021 --imd /path/to/IMD_Rainfall_1951_2025.nc \
    --era5-glob "/path/to/ERA5_precip/*.nc"

# Steps 2 to 6 run from the included data_processed/ files
python scripts/02_annual_maxima.py --daily data_processed/15021_daily_rainfall.csv
python scripts/03_fit_gev.py --am data_processed/15021_annual_maxima.csv
python scripts/04_diagnostic_plots.py --am data_processed/15021_annual_maxima.csv \
    --fit outputs/results/15021_gev_fit.json
python scripts/05_compare_gev_gumbel.py --am data_processed/15021_annual_maxima.csv
python scripts/06_bootstrap_return_levels.py --am data_processed/15021_annual_maxima.csv
python scripts/06_bootstrap_return_levels.py --am data_processed/15021_annual_maxima.csv --start-year 1986
```

All random steps use a fixed seed (42), so results are reproducible.

## 7. Repository structure

```
gevtools/          core.py (GEV/Gumbel fits, return levels, AIC, LR test), bootstrap.py
scripts/           01 to 06, one script per step
tests/             17 unit tests
data_processed/    daily catchment rainfall, annual maxima, grid-cell weights
outputs/results/   JSON results for each step
outputs/figures/   annual maxima, IMD vs ERA5, diagnostics, return level plots
```

## 8. References

- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716–723.
- Bell, B., Hersbach, H., Simmons, A., et al. (2021). The ERA5 global reanalysis: Preliminary extension to 1950. *Quarterly Journal of the Royal Meteorological Society*. doi:10.1002/qj.4174
- Burnham, K. P. and Anderson, D. R. (2002). *Model Selection and Multimodel Inference* (2nd ed.). Springer.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1–26.
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999–2049.
- Hosking, J. R. M., Wallis, J. R. and Wood, E. F. (1985). Estimation of the generalized extreme-value distribution by the method of probability-weighted moments. *Technometrics*, 27(3), 251–261.
- Hurvich, C. M. and Tsai, C.-L. (1989). Regression and time series model selection in small samples. *Biometrika*, 76(2), 297–307.
- Jenkinson, A. F. (1955). The frequency distribution of the annual maximum (or minimum) values of meteorological elements. *Quarterly Journal of the Royal Meteorological Society*, 81, 158–171.
- Kendall, M. G. (1975). *Rank Correlation Methods*. Griffin, London.
- Mangukiya, N. K., Kumar, K. B., Dey, P., Sharma, S., Bejagam, V., Mujumdar, P. P. and Sharma, A. (2025). CAMELS-IND: hydrometeorological time series and catchment attributes for 228 catchments in Peninsular India. *Earth System Science Data*, 17, 461–491. doi:10.5194/essd-17-461-2025
- Mann, H. B. (1945). Nonparametric tests against trend. *Econometrica*, 13, 245–259.
- Pai, D. S., et al. (2014). Development of a new high spatial resolution (0.25° × 0.25°) long period (1901-2010) daily gridded rainfall data set over India and its comparison with existing data sets over the region. *Mausam*, 65(1), 1–18.
- Stephens, M. A. (1974). EDF statistics for goodness of fit and some comparisons. *Journal of the American Statistical Association*, 69(347), 730–737.
