"""
Step 1: Daily catchment-average rainfall from IMD and ERA5.

For one CAMELS-IND catchment (default 15021, Periyar at Neeleswaram):
  1. Read the catchment polygon from the CAMELS-IND shapefile
  2. Find the 0.25 deg grid cells that touch it and give each a weight
     = (area of cell inside catchment) / (total), areas in equal-area EPSG:6933
  3. IMD (daily, mm/day): weighted average per day.
     Cells that are NaN in IMD (sea) are dropped and the weights re-normalised.
  4. ERA5 (hourly tp, metres): weighted average per hour, then daily total
     = sum from 01 UTC to 00 UTC next day x 1000 (ECMWF rule for hourly tp).
     Days without all 24 hours are NaN.
  5. Save CSV: date, imd_mm, era5_mm

Data:
  IMD gridded rainfall: Pai et al. (2014), Mausam 65(1), 1-18
  ERA5: Hersbach et al. (2020), QJRMS 146, 1999-2049
  Catchment boundary: CAMELS-IND (Mangukiya et al., 2025, ESSD 17, 461-491)

Usage:
    python scripts/01_catchment_rainfall.py \
        --shapefile /home/spt/satyam/25CL06010/data/camels_ind/shapefiles_catchment/merged/all_catchments.shp \
        --gauge 15021 \
        --imd /home/spt/satyam/25CL06010/data/imd_data/IMD_Rainfall_1951_2025.nc \
        --era5-glob "/home/spt/satyam/25CL06010/data/era5/ERA5_precip/*.nc"
"""

import argparse
import glob
from pathlib import Path

import dask
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

RES = 0.25


def catchment_polygon(shapefile, gauge):
    g = gpd.read_file(shapefile)
    g = g.to_crs(4326) if g.crs is not None and g.crs.to_epsg() != 4326 else g
    sel = g[g["gauge_id"].astype(int) == gauge]
    if len(sel) != 1:
        raise ValueError(f"Gauge {gauge}: found {len(sel)} polygons, expected 1")
    return sel.geometry.iloc[0]


def cell_weights(poly, lats, lons):
    """One row per grid cell touching the polygon, with its overlap area and weight."""
    rows = [{"lat": la, "lon": lo,
             "geometry": box(lo - RES / 2, la - RES / 2, lo + RES / 2, la + RES / 2)}
            for la in lats for lo in lons]
    cells = gpd.GeoDataFrame(rows, crs=4326)
    poly_eq = gpd.GeoSeries([poly], crs=4326).to_crs(6933).iloc[0]
    cells["overlap_km2"] = cells.to_crs(6933).intersection(poly_eq).area / 1e6
    cells = cells[cells["overlap_km2"] > 0].copy()
    cells["weight"] = cells["overlap_km2"] / cells["overlap_km2"].sum()
    return cells.drop(columns="geometry").reset_index(drop=True)


def weighted_mean(da, cells, lat_name, lon_name):
    """Weighted average over the given cells. Cells that are all-NaN are dropped first."""
    pts = da.sel({lat_name: xr.DataArray(cells["lat"].values, dims="cell"),
                  lon_name: xr.DataArray(cells["lon"].values, dims="cell")},
                 method="nearest")
    w = xr.DataArray(cells["weight"].values, dims="cell")
    valid = pts.notnull()
    # re-normalise weights each time step over cells that have data
    return ((pts.fillna(0) * w).sum("cell") / (valid * w).sum("cell")).where(valid.any("cell"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapefile", type=Path, required=True)
    p.add_argument("--gauge", type=int, default=15021)
    p.add_argument("--imd", type=Path, required=True)
    p.add_argument("--era5-glob", required=True)
    p.add_argument("--start", default="1951-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--out-dir", type=Path, default=Path("data_processed"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    dask.config.set(scheduler="threads", num_workers=args.workers)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    poly = catchment_polygon(args.shapefile, args.gauge)
    minx, miny, maxx, maxy = poly.bounds
    area = gpd.GeoSeries([poly], crs=4326).to_crs(6933).area.iloc[0] / 1e6
    print(f"Gauge {args.gauge}: polygon area {area:.0f} km2, "
          f"bounds lon {minx:.2f}-{maxx:.2f}, lat {miny:.2f}-{maxy:.2f}")

    # ---------------- IMD (lat runs SOUTH -> NORTH) ----------------
    imd = xr.open_dataset(args.imd)["rainfall"]
    imd = imd.sel(lat=slice(miny - RES, maxy + RES), lon=slice(minx - RES, maxx + RES),
                  time=slice(args.start, args.end))
    cells_imd = cell_weights(poly, imd["lat"].values, imd["lon"].values)
    # cells that are sea in IMD (NaN on every day) are listed so we can see them
    land = imd.notnull().any("time").load()
    cells_imd["imd_has_data"] = [bool(land.sel(lat=r.lat, lon=r.lon)) for r in cells_imd.itertuples()]
    print(f"\nIMD: {len(cells_imd)} cells touch the catchment "
          f"({(~cells_imd['imd_has_data']).sum()} have no IMD data)")
    print(cells_imd.round(3).to_string(index=False))
    imd_daily = weighted_mean(imd, cells_imd, "lat", "lon").load().to_series()
    imd_daily.index = imd_daily.index.normalize()

    # ---------------- ERA5 (latitude runs NORTH -> SOUTH, hourly) ----------------
    files = sorted(glob.glob(args.era5_glob))
    if not files:
        raise FileNotFoundError(args.era5_glob)
    era = xr.open_mfdataset(files, combine="by_coords")
    era = era.drop_vars(["number", "expver"], errors="ignore")["tp"]
    t0 = pd.Timestamp(args.start) + pd.Timedelta(hours=1)
    t1 = pd.Timestamp(args.end) + pd.Timedelta(days=1)
    era = era.sel(latitude=slice(maxy + RES, miny - RES),
                  longitude=slice(minx - RES, maxx + RES), valid_time=slice(t0, t1))
    cells_era = cell_weights(poly, era["latitude"].values, era["longitude"].values)
    print(f"\nERA5: {len(cells_era)} cells touch the catchment")
    print("Reading ERA5 (this takes a few minutes)...")
    hourly = weighted_mean(era, cells_era, "latitude", "longitude").compute().to_series()
    n_neg = int((hourly < 0).sum())
    hourly = hourly.clip(lower=0)
    hourly.index = hourly.index - pd.Timedelta(hours=1)   # 01..00 UTC -> 00..23 = day D
    era_daily = hourly.resample("D").sum(min_count=24) * 1000.0
    era_daily[hourly.resample("D").count() < 24] = np.nan

    # ---------------- Save and check ----------------
    df = pd.DataFrame({"imd_mm": imd_daily, "era5_mm": era_daily}).loc[args.start:args.end]
    df.index.name = "date"
    out = args.out_dir / f"{args.gauge}_daily_rainfall.csv"
    df.round(3).to_csv(out)
    cells_imd.to_csv(args.out_dir / f"{args.gauge}_imd_weights.csv", index=False)
    cells_era.to_csv(args.out_dir / f"{args.gauge}_era5_weights.csv", index=False)

    print(f"\nSaved: {out}")
    print(f"  Days: {len(df)} ({df.index[0].date()} to {df.index[-1].date()})")
    print(f"  NaN days: IMD {df['imd_mm'].isna().sum()}, ERA5 {df['era5_mm'].isna().sum()}")
    print(f"  ERA5 negative hourly values set to 0: {n_neg}")
    ann = df.resample("YS").sum(min_count=360)
    print(f"  Mean annual rainfall: IMD {ann['imd_mm'].mean():.0f} mm, "
          f"ERA5 {ann['era5_mm'].mean():.0f} mm")
    both = df.dropna()
    print(f"  Daily correlation IMD vs ERA5 (same calendar day): "
          f"{both['imd_mm'].corr(both['era5_mm']):.2f}")
    print(f"  Daily correlation with ERA5 shifted by +1 day: "
          f"{both['imd_mm'].corr(df['era5_mm'].shift(1).reindex(both.index)):.2f}")
    print(f"  Daily correlation with ERA5 shifted by -1 day: "
          f"{both['imd_mm'].corr(df['era5_mm'].shift(-1).reindex(both.index)):.2f}")
    print("\n  August 2018 (14-17 Aug):")
    print(df.loc["2018-08-13":"2018-08-18"].round(1).to_string())


if __name__ == "__main__":
    main()
