# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:53:02 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Plot geopotential height anomaly difference between high and low regimes.

This script:
- loads high/low subsets of geopotential anomalies,
- computes mean composites,
- calculates the difference (high - low),
- plots the result using a diverging colormap centered at zero.

Expected input
--------------
Two NetCDF files containing:
- z_anomalia
- coordinates: time, lat, lon (and optionally plev)

Output
------
PNG figure with the mass field difference.
"""

from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm

# =============================================================================
# CONFIGURATION
# =============================================================================
HIGH_FILE = Path("data/processed/regimes/z_anom_high_A2.nc")
LOW_FILE = Path("data/processed/regimes/z_anom_low_A2.nc")

OUT_DIR = Path("results/figures/mass_field")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUT_DIR / "z_anom_A2_diff_map.png"

VAR_NAME = "z_anomalia"

VMIN = -300
VMAX = 800
LEVELS = np.arange(VMIN, VMAX + 1, 50)

CMAP = "RdBu_r"
EXTEND = "both"

# Center colormap at zero (IMPORTANT)
NORM = TwoSlopeNorm(vmin=VMIN, vcenter=0, vmax=VMAX)


# =============================================================================
# FUNCTIONS
# =============================================================================
def detect_lat_lon(da):
    lat = next((x for x in ["lat", "latitude", "y"] if x in da.coords), None)
    lon = next((x for x in ["lon", "longitude", "x"] if x in da.coords), None)

    if lat is None or lon is None:
        raise ValueError("Lat/Lon not found")

    return lat, lon


def crop_sh(da, lat_name):
    lat_vals = da[lat_name].values

    if lat_vals[0] > lat_vals[-1]:
        da = da.sel({lat_name: slice(lat_vals[0], lat_vals[-1])})
    else:
        da = da.sel({lat_name: slice(lat_vals[-1], lat_vals[0])})

    return da, float(lat_vals.max())


def format_map(ax, lat_max):
    ax.set_extent([-180, 180, -90, lat_max], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)


def add_circle(ax):
    theta = np.linspace(0, 2*np.pi, 400)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * 0.5 + 0.5)
    ax.set_boundary(circle, transform=ax.transAxes)


# =============================================================================
# MAIN
# =============================================================================
ds_high = xr.open_dataset(HIGH_FILE)
ds_low = xr.open_dataset(LOW_FILE)

da_high = ds_high[VAR_NAME]
da_low = ds_low[VAR_NAME]

comp_high = da_high.mean("time")
comp_low = da_low.mean("time")
diff = comp_high - comp_low

# remove vertical dim if needed
if "plev" in diff.dims and diff.sizes["plev"] == 1:
    diff = diff.isel(plev=0)

lat_name, lon_name = detect_lat_lon(diff)
diff, lat_max = crop_sh(diff, lat_name)

lon = diff[lon_name]
lat = diff[lat_name]

# =============================================================================
# PLOT
# =============================================================================
fig = plt.figure(figsize=(8.5, 6))
ax = plt.axes(projection=ccrs.SouthPolarStereo())

cf = ax.contourf(
    lon,
    lat,
    diff,
    levels=LEVELS,
    cmap=CMAP,
    norm=NORM,
    extend=EXTEND,
    transform=ccrs.PlateCarree()
)

format_map(ax, lat_max)
add_circle(ax)

cbar = plt.colorbar(
    cf,
    ax=ax,
    orientation="vertical",
    pad=0.05,
    ticks=np.arange(-300, 801, 100)
)

cbar.set_label("m", fontsize=16)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.show()

ds_high.close()
ds_low.close()

print("Saved:", OUTPUT_FILE)