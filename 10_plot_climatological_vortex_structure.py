# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:47:56 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Plot climatological Antarctic vortex structure as a two-panel figure.

Panel (a)
---------
South polar map of mean MJJASO isentropic PV with the vortex edge contour.

Panel (b)
---------
Stacked equivalent ellipses representing the vertical structure of the vortex.

Expected input
--------------
1) Excel file containing sheets with:
   - Lat-from-pole
   - Aspect-ratio
   and a column named 'Mes'

2) NetCDF files containing:
   - pv_mod_theta
   - coordinates including time/valid_time, theta_level, latitude, longitude

Output
------
PNG figure combining the polar PV map and the stacked ellipses.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cartopy.crs as ccrs
from matplotlib.patches import Rectangle
import cmocean

# =============================================================================
# GLOBAL STYLE
# =============================================================================
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["font.family"] = "sans-serif"

# =============================================================================
# CONFIGURATION
# =============================================================================
EXCEL_FILE = Path("results/tables/plot_3.xlsx")

NC_FILES = [
    Path("data/processed/pv_isentropic/djf_pv_isentropic.nc"),
    Path("data/processed/pv_isentropic/mam_pv_isentropic.nc"),
    Path("data/processed/pv_isentropic/jja_pv_isentropic.nc"),
    Path("data/processed/pv_isentropic/son_pv_isentropic.nc"),
]

OUT_FIG = Path("results/figures/figure_1_climatological_vortex_structure.png")
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

YEAR0, YEAR1 = 1991, 2020
SEASON_MONTHS = [5, 6, 7, 8, 9, 10]   # MJJASO
THETA_MAP = 850
PVU_THRESHOLD = 37.0

SHEET_LAT = "Lat-from-pole"
SHEET_AR = "Aspect-ratio"


# =============================================================================
# HELPERS
# =============================================================================
def guess_coord(da: xr.DataArray | xr.Dataset, candidates: list[str]) -> str:
    """
    Return the first matching coordinate/dimension name from a list of candidates.
    """
    for name in candidates:
        if name in da.coords or name in da.dims:
            return name
    raise ValueError(f"None of these coordinates/dimensions were found: {candidates}")


def format_polar_map(ax, lat_max_plot: float) -> None:
    """
    Apply a simple South Polar map format.
    """
    ax.set_extent([-180, 180, -90, lat_max_plot], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.7)


def add_circular_boundary(ax) -> None:
    """
    Clip the axis to a circular boundary for polar plotting.
    """
    theta = np.linspace(0, 2 * np.pi, 400)
    center = np.array([0.5, 0.5])
    radius = 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)


def add_panel_frame(ax, lw: float = 1.0) -> None:
    """
    Add a rectangular frame around the panel.
    """
    rect = Rectangle(
        (0, 0),
        1,
        1,
        transform=ax.transAxes,
        fill=False,
        edgecolor="black",
        linewidth=lw,
        zorder=1000,
        clip_on=False,
    )
    ax.add_patch(rect)


def draw_ellipse(ax, x0: float, y0: float, a: float, b: float, **kwargs) -> None:
    """
    Draw an ellipse centered at (x0, y0).

    Parameters
    ----------
    x0, y0 : float
        Ellipse center.
    a : float
        Horizontal semi-axis.
    b : float
        Vertical semi-axis.
    """
    t = np.linspace(0, 2 * np.pi, 300)
    x = x0 + a * np.cos(t)
    y = y0 + b * np.sin(t)
    ax.plot(x, y, **kwargs)


def read_vertical_structure(excel_file: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read MJJASO mean vortex latitude-from-pole and aspect ratio profiles from Excel.
    """
    df_lat = pd.read_excel(excel_file, sheet_name=SHEET_LAT)
    df_lat.columns = [str(c).strip() for c in df_lat.columns]

    df_ar = pd.read_excel(excel_file, sheet_name=SHEET_AR)
    df_ar.columns = [str(c).strip() for c in df_ar.columns]

    if "Mes" not in df_lat.columns or "Mes" not in df_ar.columns:
        raise ValueError(
            "Sheets 'Lat-from-pole' and 'Aspect-ratio' must contain a 'Mes' column."
        )

    df_lat = df_lat[df_lat["Mes"].isin(SEASON_MONTHS)].copy()
    df_ar = df_ar[df_ar["Mes"].isin(SEASON_MONTHS)].copy()

    mean_lat = df_lat.drop(columns=["Mes"]).mean(axis=0, numeric_only=True)
    mean_ar = df_ar.drop(columns=["Mes"]).mean(axis=0, numeric_only=True)

    levels = np.array(mean_lat.index, dtype=float)
    delta_phi = mean_lat.values.astype(float)
    aspect = mean_ar.values.astype(float)

    order = np.argsort(levels)
    levels = levels[order]
    delta_phi = delta_phi[order]
    aspect = aspect[order]

    delta_phi[delta_phi <= 0] = np.nan
    aspect[aspect <= 0] = np.nan

    return levels, delta_phi, aspect


def compute_pv_climatology(nc_files: list[Path]) -> tuple[xr.DataArray, str, str]:
    """
    Open isentropic PV files and compute mean MJJASO climatology at the target level.
    """
    ds = xr.open_mfdataset(
        [str(path) for path in nc_files],
        combine="nested",
        concat_dim="valid_time",
        parallel=False,
    ).sortby("valid_time")

    time_name = guess_coord(ds, ["valid_time", "time"])
    tvals = ds[time_name].values
    keep = np.concatenate(([True], tvals[1:] != tvals[:-1]))
    ds = ds.isel({time_name: keep})

    varname = "pv_mod_theta"
    if varname not in ds:
        raise ValueError(f"Variable '{varname}' was not found in the dataset.")

    theta_name = guess_coord(ds[varname], ["theta_level", "level", "theta"])
    lat_name = guess_coord(ds[varname], ["latitude", "lat"])
    lon_name = guess_coord(ds[varname], ["longitude", "lon"])

    pv = ds[varname].sel({theta_name: THETA_MAP})
    time = pv[time_name]

    pv_mjjaso = pv.sel(
        {
            time_name: (
                (time.dt.year >= YEAR0)
                & (time.dt.year <= YEAR1)
                & (time.dt.month.isin(SEASON_MONTHS))
            )
        }
    )

    pv_mean = pv_mjjaso.mean(time_name).compute()
    return pv_mean, lat_name, lon_name


def main() -> None:
    """
    Main workflow for plotting the climatological vortex structure figure.
    """
    # -------------------------------------------------------------------------
    # 1) Read vertical structure for panel (b)
    # -------------------------------------------------------------------------
    levels, delta_phi, aspect = read_vertical_structure(EXCEL_FILE)

    # Ellipse scaling for visualization
    b_raw = delta_phi.copy()
    b_scale = 1.5 / np.nanmax(b_raw)
    b = b_raw * b_scale
    a = aspect * b

    vertical_scale = 35.0
    b_vert = b * vertical_scale

    # -------------------------------------------------------------------------
    # 2) Read PV climatology for panel (a)
    # -------------------------------------------------------------------------
    pv_mean, lat_name, lon_name = compute_pv_climatology(NC_FILES)
    lat_max_plot = float(pv_mean[lat_name].max())

    # -------------------------------------------------------------------------
    # 3) Figure
    # -------------------------------------------------------------------------
    proj = ccrs.SouthPolarStereo()
    pc = ccrs.PlateCarree()

    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.15, 0.05, 0.90],
        wspace=0.10,
    )

    # -------------------------------------------------------------------------
    # Panel (a): polar PV map
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0], projection=proj)
    format_polar_map(ax1, lat_max_plot)
    add_circular_boundary(ax1)
    add_panel_frame(ax1, lw=1.0)

    pv_levels = np.linspace(10, 40, 16)

    im = ax1.contourf(
        pv_mean[lon_name],
        pv_mean[lat_name],
        pv_mean,
        levels=pv_levels,
        cmap=cmocean.cm.haline,
        extend="max",
        transform=pc,
    )

    ax1.contour(
        pv_mean[lon_name],
        pv_mean[lat_name],
        pv_mean,
        levels=[PVU_THRESHOLD],
        colors="black",
        linewidths=2.2,
        transform=pc,
    )

    ax1.text(
        0.03,
        0.93,
        "(a)",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
    )

    cbar = fig.colorbar(
        im,
        ax=ax1,
        orientation="horizontal",
        pad=0.08,
        fraction=0.035,
        aspect=28,
    )
    cbar.set_label("PVU", fontsize=13)
    cbar.set_ticks([10, 14, 18, 22, 26, 30, 34, 38])
    cbar.ax.tick_params(labelsize=11, width=1.0, length=4)

    # -------------------------------------------------------------------------
    # Panel (b): stacked equivalent ellipses
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 2])

    ax2.axvline(0, color="0.5", lw=1.2, ls="--", zorder=0)

    for lev, a_i, b_i in zip(levels, a, b_vert):
        if np.isnan(a_i) or np.isnan(b_i):
            continue

        draw_ellipse(
            ax2,
            x0=0.0,
            y0=lev,
            a=a_i,
            b=b_i,
            color="black",
            lw=2.0,
        )
        ax2.plot(0, lev, "o", ms=5.5, color="black")

    y_margin = np.nanmax(b_vert) * 1.15
    ax2.set_ylim(levels.min() - y_margin, levels.max() + y_margin)

    ax2.set_yticks(levels)
    ax2.set_yticklabels([f"{int(x)}" for x in levels], fontsize=11)
    ax2.set_ylabel(r"$\theta$ (K)", fontsize=13)

    amax = np.nanmax(a)
    x_margin = amax * 1.15
    ax2.set_xlim(-x_margin, x_margin)

    ax2.set_xticks([])
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", length=0)

    ax2.text(
        0.03,
        0.91,
        "(b)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
    )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Figure saved to: {OUT_FIG}")


if __name__ == "__main__":
    main()