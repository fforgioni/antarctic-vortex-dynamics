# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:40:30 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Build climatology, anomalies, and high/low regime composites of isentropic PV.

This script:
- reads a table containing yearly wave and vortex metrics,
- computes detrended annual indices,
- defines HIGH and LOW regimes based on A1 or A2,
- loads isentropic PV fields,
- builds climatology and regime composites,
- computes anomalies relative to climatology,
- generates quick-look polar plots.

Expected input
--------------
1) Excel file containing at least:
   - date
   - A1, A2, Lat-Eq, Aspect, Center-Lat

2) NetCDF files containing:
   - pv_mod_theta
   - coordinates: valid_time/time, theta_level, latitude, longitude

Output
------
- Composite fields in memory
- Quick-look figures for:
  - HIGH composite
  - LOW composite
  - HIGH-LOW difference
  - anomalies relative to climatology
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from scipy.signal import detrend

# =============================================================================
# CONFIGURATION
# =============================================================================
EXCEL_PATH = Path("results/tables/comparison_850.xlsx")

NC_FILES = [
    Path("data/processed/pv_isentropic/djf_pv_isentropic.nc"),
    Path("data/processed/pv_isentropic/mam_pv_isentropic.nc"),
    Path("data/processed/pv_isentropic/jja_pv_isentropic.nc"),
    Path("data/processed/pv_isentropic/son_pv_isentropic.nc"),
]

OUT_DIR = Path("results/figures/pv_regimes")
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEAR0, YEAR1 = 1991, 2020
SEASON_MONTHS = [5, 6, 7, 8, 9, 10]  # MJJASO
THETA = 850
PVU_THRESHOLD = 37.0

# Regime settings
WAVE_FOR_REGIME = "A2"   # choose "A1" or "A2"
LOW_Q = 0.20
HIGH_Q = 0.80

VARS = ["A1", "A2", "Lat-Eq", "Aspect", "Center-Lat"]

# =============================================================================
# HELPERS
# =============================================================================
def read_and_prepare_excel(excel_path: Path) -> pd.DataFrame:
    """
    Read the Excel file and prepare seasonal annual means with detrended variables.
    """
    df = pd.read_excel(excel_path)
    df.columns = [c.strip() for c in df.columns]

    if "date" not in df.columns:
        raise ValueError("Column 'date' was not found in the Excel file.")

    df["date"] = pd.to_datetime(df["date"])

    if "Mes" not in df.columns:
        df["Mes"] = df["date"].dt.month
    if "year" not in df.columns:
        df["year"] = df["date"].dt.year

    df_season = df[df["Mes"].isin(SEASON_MONTHS)].copy()
    df_season = df_season[
        (df_season["year"] >= YEAR0) & (df_season["year"] <= YEAR1)
    ].copy()

    missing = [var for var in VARS if var not in df_season.columns]
    if missing:
        raise ValueError(f"Missing required columns in Excel: {missing}")

    counts = df_season.groupby("year").size().rename("n_days").reset_index()
    df_year = df_season.groupby("year")[VARS].mean(numeric_only=True).reset_index()
    df_year = df_year.merge(counts, on="year", how="left")

    for col in VARS:
        y = df_year[col].values.astype(float)
        mask = np.isfinite(y)
        y_dt = np.full_like(y, np.nan, dtype=float)
        y_dt[mask] = detrend(y[mask])
        df_year[f"{col}_dt"] = y_dt

    return df_year


def get_regime_years(df_year: pd.DataFrame, wave_for_regime: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return LOW and HIGH years based on a detrended wave index.
    """
    wave_col = f"{wave_for_regime}_dt"
    if wave_col not in df_year.columns:
        raise ValueError(f"Column '{wave_col}' was not found in the annual dataframe.")

    q_low = df_year[wave_col].quantile(LOW_Q)
    q_high = df_year[wave_col].quantile(HIGH_Q)

    years_low = df_year.loc[df_year[wave_col] <= q_low, "year"].values
    years_high = df_year.loc[df_year[wave_col] >= q_high, "year"].values

    return years_low, years_high


def open_pv_dataset(nc_files: list[Path]) -> xr.Dataset:
    """
    Open and merge PV files, sort by time, and remove duplicate timestamps.
    """
    ds = xr.open_mfdataset(
        [str(path) for path in nc_files],
        combine="nested",
        concat_dim="valid_time",
        parallel=False,
    ).sortby("valid_time")

    time_vals = ds["valid_time"].values
    keep = np.concatenate(([True], time_vals[1:] != time_vals[:-1]))
    ds = ds.isel(valid_time=keep)

    return ds


def select_pv_mjjaso(ds: xr.Dataset, theta: int) -> xr.DataArray:
    """
    Select one isentropic level and filter the MJJASO season over the target period.
    """
    pv_theta = ds["pv_mod_theta"].sel(theta_level=theta)

    pv_mjjaso = pv_theta.sel(
        valid_time=(
            (pv_theta["valid_time"].dt.year >= YEAR0)
            & (pv_theta["valid_time"].dt.year <= YEAR1)
            & (pv_theta["valid_time"].dt.month.isin(SEASON_MONTHS))
        )
    )

    return pv_mjjaso


def compute_composites(
    pv_mjjaso: xr.DataArray,
    years_low: np.ndarray,
    years_high: np.ndarray,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Compute climatology, high composite, low composite, anomalies, and difference.
    """
    pv_high = pv_mjjaso.sel(valid_time=pv_mjjaso["valid_time"].dt.year.isin(years_high))
    pv_low = pv_mjjaso.sel(valid_time=pv_mjjaso["valid_time"].dt.year.isin(years_low))

    comp_high = pv_high.mean("valid_time").compute()
    comp_low = pv_low.mean("valid_time").compute()
    clim = pv_mjjaso.mean("valid_time").compute()

    anom_high = comp_high - clim
    anom_low = comp_low - clim
    diff = comp_high - comp_low

    return clim, comp_high, comp_low, anom_high, anom_low, diff


def plot_three_panel_map(
    field1: xr.DataArray,
    field2: xr.DataArray,
    field3: xr.DataArray,
    title1: str,
    title2: str,
    title3: str,
    output_file: Path,
    contour_field1: xr.DataArray | None = None,
    contour_field2: xr.DataArray | None = None,
    contour_value: float | None = None,
) -> None:
    """
    Plot three South Polar Stereo panels.
    """
    proj = ccrs.SouthPolarStereo()
    pc = ccrs.PlateCarree()

    fig = plt.figure(figsize=(16, 5))

    ax1 = plt.subplot(1, 3, 1, projection=proj)
    field1.plot(ax=ax1, transform=pc, robust=True)
    if contour_field1 is not None and contour_value is not None:
        ax1.contour(
            contour_field1.longitude,
            contour_field1.latitude,
            contour_field1,
            levels=[contour_value],
            colors="k",
            linewidths=1.5,
            transform=pc,
        )
    ax1.coastlines()
    ax1.set_title(title1)

    ax2 = plt.subplot(1, 3, 2, projection=proj)
    field2.plot(ax=ax2, transform=pc, robust=True)
    if contour_field2 is not None and contour_value is not None:
        ax2.contour(
            contour_field2.longitude,
            contour_field2.latitude,
            contour_field2,
            levels=[contour_value],
            colors="k",
            linewidths=1.5,
            transform=pc,
        )
    ax2.coastlines()
    ax2.set_title(title2)

    ax3 = plt.subplot(1, 3, 3, projection=proj)
    field3.plot(ax=ax3, transform=pc, robust=True)
    if contour_field1 is not None and contour_value is not None:
        ax3.contour(
            contour_field1.longitude,
            contour_field1.latitude,
            contour_field1,
            levels=[contour_value],
            colors="k",
            linewidths=1.2,
            transform=pc,
        )
    if contour_field2 is not None and contour_value is not None:
        ax3.contour(
            contour_field2.longitude,
            contour_field2.latitude,
            contour_field2,
            levels=[contour_value],
            colors="k",
            linewidths=1.2,
            linestyles="--",
            transform=pc,
        )
    ax3.coastlines()
    ax3.set_title(title3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    """
    Main workflow for PV composites by A1/A2 regime.
    """
    df_year = read_and_prepare_excel(EXCEL_PATH)

    print("\nYears available in annual index:", df_year.shape[0])
    print(df_year.head())

    years_low, years_high = get_regime_years(df_year, WAVE_FOR_REGIME)

    print(f"\nRegimes based on {WAVE_FOR_REGIME}_dt:")
    print("LOW years :", years_low)
    print("HIGH years:", years_high)

    ds = open_pv_dataset(NC_FILES)

    print("\nCombined PV dataset:")
    print(ds)
    print("valid_time monotonic?", bool(ds.indexes["valid_time"].is_monotonic_increasing))
    print("n_times:", ds.sizes["valid_time"])

    pv_mjjaso = select_pv_mjjaso(ds, THETA)

    print(f"\nSelected PV ({THETA} K, MJJASO, {YEAR0}-{YEAR1}):")
    print(pv_mjjaso)

    clim, comp_high, comp_low, anom_high, anom_low, diff = compute_composites(
        pv_mjjaso, years_low, years_high
    )

    # Composite fields with contour overlays
    plot_three_panel_map(
        field1=comp_high,
        field2=comp_low,
        field3=diff,
        title1=f"PV {THETA} K MJJASO – {WAVE_FOR_REGIME} HIGH",
        title2=f"PV {THETA} K MJJASO – {WAVE_FOR_REGIME} LOW",
        title3="DIFF (HIGH - LOW)",
        output_file=OUT_DIR / f"pv_composite_{WAVE_FOR_REGIME}_high_low.png",
        contour_field1=comp_high,
        contour_field2=comp_low,
        contour_value=PVU_THRESHOLD,
    )

    # Anomaly fields
    plot_three_panel_map(
        field1=anom_high,
        field2=anom_low,
        field3=diff,
        title1=f"ANOM ({WAVE_FOR_REGIME} HIGH - CLIM)",
        title2=f"ANOM ({WAVE_FOR_REGIME} LOW - CLIM)",
        title3=f"DIFF ({WAVE_FOR_REGIME} HIGH - {WAVE_FOR_REGIME} LOW)",
        output_file=OUT_DIR / f"pv_anomalies_{WAVE_FOR_REGIME}_high_low.png",
        contour_field1=None,
        contour_field2=None,
        contour_value=None,
    )

    print("\nDone.")
    print(f"Figures saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()