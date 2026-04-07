# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:55:42 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Plot EP flux anomaly composites for the A1 high-minus-low regime.

This script:
- opens daily EP anomaly fields,
- reads high_A1 and low_A1 dates from an Excel file,
- builds high and low composites,
- computes the difference (high - low),
- plots EP flux divergence as shaded contours,
- overlays EP flux vectors (Fphi, Fp).

Expected input
--------------
1) NetCDF file containing:
   - Fphi
   - Fp
   - divF
   - coordinates: time, plev, lat

2) Excel file containing sheets:
   - high_A1
   - low_A1
   with a column named 'date'

Output
------
PNG figure with the EP flux composite difference for A1.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURATION
# =============================================================================
ANOMALY_FILE = Path("data/processed/ep/EP_daily_anomalies_1991_2024.nc")
REGIME_DATES_FILE = Path("results/tables/regime_dates.xlsx")
OUTPUT_FIG = Path("results/figures/ep/ep_diff_highA1_lowA1.png")
OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)

HIGH_SHEET = "high_A1"
LOW_SHEET = "low_A1"

DIVF_LEVELS = np.arange(-500, 525, 50)
DIVF_CONTOURS = np.arange(-500, 501, 100)

SKIP_LAT = 10
SKIP_PLEV = 1


def main() -> None:
    """
    Main workflow for plotting EP flux anomaly composites for the A1 regime.
    """
    ds = xr.open_dataset(ANOMALY_FILE)

    print(ds)

    # Ensure consistent dimension order
    for var in ds.data_vars:
        if set(ds[var].dims) == {"time", "plev", "lat"}:
            ds[var] = ds[var].transpose("time", "plev", "lat")

    # Read regime dates
    high_a1 = pd.read_excel(REGIME_DATES_FILE, sheet_name=HIGH_SHEET)
    low_a1 = pd.read_excel(REGIME_DATES_FILE, sheet_name=LOW_SHEET)

    high_dates = pd.to_datetime(high_a1["date"]).dt.normalize()
    low_dates = pd.to_datetime(low_a1["date"]).dt.normalize()

    print(f"Number of high_A1 dates: {len(high_dates)}")
    print(f"Number of low_A1 dates : {len(low_dates)}")

    # Normalize dataset time in case timestamps include hours
    time_norm = pd.to_datetime(ds["time"].values).normalize()

    mask_high = np.isin(time_norm, high_dates.values)
    mask_low = np.isin(time_norm, low_dates.values)

    print(f"Matched dates in dataset for high_A1: {mask_high.sum()}")
    print(f"Matched dates in dataset for low_A1 : {mask_low.sum()}")

    # Build composites
    ds_high = ds.isel(time=mask_high)
    ds_low = ds.isel(time=mask_low)

    if ds_high.sizes["time"] == 0:
        raise ValueError("No high_A1 dates were found in the dataset.")
    if ds_low.sizes["time"] == 0:
        raise ValueError("No low_A1 dates were found in the dataset.")

    comp_high = ds_high.mean(dim="time")
    comp_low = ds_low.mean(dim="time")

    diff = comp_high - comp_low

    print(diff)

    # Variables for plotting
    lat = diff["lat"].values
    plev = diff["plev"].values

    z = diff["divF"].values
    u = diff["Fphi"].values
    v = diff["Fp"].values

    # Vector subsampling
    lat_q = lat[::SKIP_LAT]
    plev_q = plev[::SKIP_PLEV]
    uq = u[::SKIP_PLEV, ::SKIP_LAT]
    vq = v[::SKIP_PLEV, ::SKIP_LAT]

    lat_grid, plev_grid = np.meshgrid(lat_q, plev_q)

    # Figure
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=300)

    cf = ax.contourf(
        lat,
        plev,
        z,
        levels=DIVF_LEVELS,
        cmap="RdBu_r",
        extend="both",
    )

    cs = ax.contour(
        lat,
        plev,
        z,
        levels=DIVF_CONTOURS,
        colors="k",
        linewidths=0.9,
        linestyles="--",
    )
    ax.clabel(cs, fmt="%d", fontsize=8)

    q = ax.quiver(
        lat_grid,
        plev_grid,
        uq,
        vq,
        color="k",
        scale=None,
    )

    # Axis formatting
    ax.set_yscale("log")
    ax.invert_yaxis()

    pressure_ticks = [1, 5, 10, 50, 100, 200, 300, 500, 700, 850, 1000]
    ax.set_yticks(pressure_ticks)
    ax.set_yticklabels([str(p) for p in pressure_ticks])

    ax.set_xlim(lat.min(), lat.max())
    ax.set_xlabel("Latitude", fontsize=14)
    ax.set_ylabel("Pressure level (hPa)", fontsize=14)
    ax.tick_params(axis="both", labelsize=14)

    ax.grid(True, linestyle="--", alpha=0.35)

    cbar = plt.colorbar(cf, ax=ax, pad=0.05)
    cbar.set_label("m s$^{-2}$", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    # Quiver key
    ref_mag = np.nanmax(np.sqrt(uq**2 + vq**2)) * 0.2
    ax.quiverkey(
        q,
        X=0.82,
        Y=-0.08,
        U=ref_mag,
        label="Magnitude (scaled)",
        labelpos="E",
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Figure saved to: {OUTPUT_FIG}")


if __name__ == "__main__":
    main()