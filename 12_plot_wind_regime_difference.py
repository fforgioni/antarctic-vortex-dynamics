# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:50:54 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Plot PV composites for high/low wave regimes and their difference.

This script:
- reads a time series of wave/vortex diagnostics,
- computes detrended annual means,
- selects high/low regimes based on percentiles,
- computes PV composites,
- plots three panels:
    (a) HIGH
    (b) LOW
    (c) HIGH - LOW

Expected input
--------------
- Excel file with time series (A1, A2, etc.)
- NetCDF files with pv_mod_theta

Output
------
PNG figure with PV composites.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.signal import detrend
from matplotlib.patches import Rectangle
import cmocean

# =============================================================================
# CONFIGURATION
# =============================================================================
EXCEL_PATH = Path("results/tables/series_ready.xlsx")

NC_FILES = [
    Path("data/processed/pv_isentropic/djf.nc"),
    Path("data/processed/pv_isentropic/mam.nc"),
    Path("data/processed/pv_isentropic/jja.nc"),
    Path("data/processed/pv_isentropic/son.nc"),
]

OUT_FIG = Path("results/figures/pv_regimes.png")
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

YEAR0, YEAR1 = 1991, 2024
SEASON_MONTHS = [5, 6, 7, 8, 9, 10]
THETA = 850

WAVE_FOR_REGIME = "A2"
LOW_Q, HIGH_Q = 0.20, 0.80

VARS = ["A1", "A2", "Lat-Eq", "Aspect", "Center-Lat"]
PVU_THR = 37.0


# =============================================================================
# FUNCTIONS
# =============================================================================
def format_map(ax, lat_max):
    ax.set_extent([-180, 180, -90, lat_max], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=1.0)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)


def add_circle(ax):
    theta = np.linspace(0, 2 * np.pi, 400)
    center = np.array([0.5, 0.5])
    radius = 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)


def add_frame(ax):
    rect = Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                     fill=False, edgecolor="black", linewidth=1.0)
    ax.add_patch(rect)


# =============================================================================
# 1) READ SERIES + DETREND
# =============================================================================
df = pd.read_excel(EXCEL_PATH)
df["date"] = pd.to_datetime(df["date"])

df["Mes"] = df["date"].dt.month
df["year"] = df["date"].dt.year

df = df[df["Mes"].isin(SEASON_MONTHS)]
df = df[(df["year"] >= YEAR0) & (df["year"] <= YEAR1)]

df_year = df.groupby("year")[VARS].mean().reset_index()

for col in VARS:
    y = df_year[col].values.astype(float)
    mask = np.isfinite(y)
    y_dt = np.full_like(y, np.nan)
    y_dt[mask] = detrend(y[mask])
    df_year[col + "_dt"] = y_dt

# =============================================================================
# 2) REGIMES
# =============================================================================
wave_col = f"{WAVE_FOR_REGIME}_dt"

q_low = df_year[wave_col].quantile(LOW_Q)
q_high = df_year[wave_col].quantile(HIGH_Q)

years_low = df_year[df_year[wave_col] <= q_low]["year"].values
years_high = df_year[df_year[wave_col] >= q_high]["year"].values

print("LOW:", years_low)
print("HIGH:", years_high)

# =============================================================================
# 3) PV DATA
# =============================================================================
ds = xr.open_mfdataset(NC_FILES, combine="nested", concat_dim="valid_time")

pv = ds["pv_mod_theta"].sel(theta_level=THETA)

pv = pv.sel(
    valid_time=(
        (pv["valid_time"].dt.year >= YEAR0) &
        (pv["valid_time"].dt.year <= YEAR1) &
        (pv["valid_time"].dt.month.isin(SEASON_MONTHS))
    )
)

pv_high = pv.sel(valid_time=pv["valid_time"].dt.year.isin(years_high))
pv_low = pv.sel(valid_time=pv["valid_time"].dt.year.isin(years_low))

comp_high = pv_high.mean("valid_time")
comp_low = pv_low.mean("valid_time")
diff = comp_high - comp_low

lat_max = float(comp_high.latitude.max())

# =============================================================================
# 4) PLOT
# =============================================================================
proj = ccrs.SouthPolarStereo()
pc = ccrs.PlateCarree()

fig, axes = plt.subplots(1, 3, figsize=(18, 6),
                         subplot_kw={"projection": proj})

titles = ["(a) HIGH", "(b) LOW", "(c) HIGH - LOW"]
fields = [comp_high, comp_low, diff]
cmaps = [cmocean.cm.haline, cmocean.cm.haline, "RdBu_r"]
levels = [
    np.linspace(10, 40, 18),
    np.linspace(10, 40, 18),
    np.linspace(-5, 5, 21)
]

for ax, field, title, cmap, lev in zip(axes, fields, titles, cmaps, levels):
    format_map(ax, lat_max)
    add_circle(ax)
    add_frame(ax)

    im = ax.contourf(field.longitude, field.latitude, field,
                     levels=lev, cmap=cmap, transform=pc)

    if title != "(c) HIGH - LOW":
        ax.contour(field.longitude, field.latitude, field,
                   levels=[PVU_THR], colors="black", transform=pc)

    ax.set_title(title, fontsize=14, fontweight="bold")

plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", OUT_FIG)