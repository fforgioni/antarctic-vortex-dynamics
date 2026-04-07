# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:34:35 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Detect Antarctic polar vortex geometry from isentropic PV fields using
fixed PV contours and ellipse-based diagnostics.

This script:
- opens yearly isentropic PV files,
- selects one target isentropic level,
- detects vortex contours using fixed PV thresholds,
- fits ellipse-like geometric diagnostics following a WR99-style approach,
- exports time series of vortex geometry to CSV files.

Expected input
--------------
NetCDF files containing:
- pv_mod_theta : Lait-modified PV on isentropic levels
- coordinates: time, theta_level, latitude, longitude

Output
------
CSV files with vortex diagnostics for:
- winter window (WIN)
- summer window (SUM)

for each tested PV contour around the reference edge value.
"""

from pathlib import Path
from typing import List
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from skimage import measure
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = Path("data/processed/pv_isentropic")
OUT_DIR = Path("results/vortex_geometry")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GLOB_PATTERN = "*-isentropic*.nc"
YEAR_ONLY = 2024
LEVEL_ONLY = 850

VAR_NAME = "pv_mod_theta"
LAT_NAME = "latitude"
LON_NAME = "longitude"
LEV_NAME = "theta_level"
TIME_NAME = "time"

# Fixed PV values by isentropic level
PV_EDGE_VALUES = {
    440: 29,
    500: 35,
    600: 39,
    850: 37,
    1100: 30,
    1300: 27,
}

# Speed / contour settings
FAST_MODE = True
SUBSAMPLE = 2
MIN_CONTOUR_POINTS = 90
FALLBACK_STEPS_FAST = (-0.15, 0.15)
FALLBACK_STEPS_SLOW = (-0.10, -0.20, -0.30, 0.10, 0.20, 0.30)

# Southern Hemisphere stereographic projection
STEREO_SOUTH = "+proj=stere +lat_0=-90 +lat_ts=-70 +lon_0=0 +R=6371000"
TO_XY = Transformer.from_crs("EPSG:4326", STEREO_SOUTH, always_xy=True)
TO_LL = Transformer.from_crs(STEREO_SOUTH, "EPSG:4326", always_xy=True)

# NetCDF decode / chunking
TIME_CHUNK = 120


# =============================================================================
# GEOMETRIC UTILITIES
# =============================================================================
def point_in_polygon(x0: float, y0: float, xv: np.ndarray, yv: np.ndarray) -> bool:
    """
    Return True if point (x0, y0) lies inside a polygon defined by xv/yv.
    """
    inside = False
    n = len(xv)

    for i in range(n):
        x1, y1 = xv[i], yv[i]
        x2, y2 = xv[(i + 1) % n], yv[(i + 1) % n]

        cond = ((y1 > y0) != (y2 > y0)) and (
            x0 < (x2 - x1) * (y0 - y1) / max(y2 - y1, 1e-12) + x1
        )
        if cond:
            inside = not inside

    return inside


def to_2d(array: np.ndarray) -> np.ndarray | None:
    """
    Squeeze an array and return a 2D field if possible.
    """
    array = np.asarray(array)
    array = np.squeeze(array)

    if array.ndim == 2:
        return array
    if array.ndim > 2:
        return array.reshape(array.shape[-2], array.shape[-1])

    return None


def spherical_polygon_area(lon_deg: np.ndarray, lat_deg: np.ndarray, radius: float = 6371000) -> float:
    """
    Approximate spherical polygon area in m² from lon/lat vertices.
    """
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    n = len(lon)

    if n < 3:
        return 0.0

    total = 0.0
    for i in range(n):
        phi1 = lat[i]
        phi2 = lat[(i + 1) % n]
        lam1 = lon[i]
        lam2 = lon[(i + 1) % n]
        total += (lam2 - lam1) * (2 + np.sin(phi1) + np.sin(phi2))

    return abs(total) * (radius**2) / 2.0


def area_to_equivalent_lat(area_m2: float, radius: float = 6371000) -> float:
    """
    Convert area poleward of a contour into equivalent latitude.
    """
    phi = np.arcsin(1 - area_m2 / (2 * np.pi * radius**2))
    return np.degrees(phi)


def ellipse_msd_error(
    x_real: np.ndarray,
    y_real: np.ndarray,
    cx: float,
    cy: float,
    a: float,
    b: float,
    vx: float,
    vy: float,
) -> float:
    """
    Mean squared distance between contour points and fitted ellipse.
    """
    major = np.array([vx, vy])
    minor = np.array([-vy, vx])
    errors = []

    for xr0, yr0 in zip(x_real, y_real):
        dx = xr0 - cx
        dy = yr0 - cy

        p_major = dx * major[0] + dy * major[1]
        p_minor = dx * minor[0] + dy * minor[1]

        theta = np.arctan2(p_minor / b, p_major / a)
        xe = a * np.cos(theta)
        ye = b * np.sin(theta)

        err2 = (p_major - xe) ** 2 + (p_minor - ye) ** 2
        errors.append(err2)

    return float(np.mean(errors))


# =============================================================================
# XARRAY UTILITIES
# =============================================================================
def ensure_pandas_time(obj: xr.Dataset | xr.DataArray, time_name: str = TIME_NAME):
    """
    Convert CFTimeIndex to pandas-compatible datetime index when needed.
    """
    if time_name not in obj.coords:
        return obj

    try:
        idx = obj.indexes[time_name]
    except Exception:
        idx = obj.coords[time_name].to_index()

    from xarray.coding.cftimeindex import CFTimeIndex

    if isinstance(idx, CFTimeIndex):
        new_time = idx.to_datetimeindex(time_unit="ns")
    else:
        new_time = pd.DatetimeIndex(idx)

    return obj.assign_coords({time_name: new_time})


def normalize_for_concat(ds: xr.Dataset) -> xr.Dataset:
    """
    Standardize coordinate names/types before concatenation.
    """
    if "valid_time" in ds.coords and TIME_NAME not in ds.coords:
        ds = ds.rename({"valid_time": TIME_NAME})

    if LON_NAME in ds.coords and (ds[LON_NAME] > 180).any():
        lon_wrapped = ((ds[LON_NAME] + 180) % 360) - 180
        ds = ds.assign_coords({LON_NAME: lon_wrapped}).sortby(LON_NAME)

    if VAR_NAME in ds:
        ds[VAR_NAME] = ds[VAR_NAME].astype("float32")

    return ds


def open_many_lazy(paths: List[str]) -> xr.Dataset:
    """
    Open multiple NetCDF files lazily with harmonized coordinates.
    """
    return xr.open_mfdataset(
        paths,
        combine="by_coords",
        preprocess=normalize_for_concat,
        parallel=True,
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        chunks={TIME_NAME: TIME_CHUNK, LAT_NAME: -1, LON_NAME: -1},
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
    )


# =============================================================================
# ELLIPSE FITTING FROM PV FIELD
# =============================================================================
def ellipse_from_field(
    field_2d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    isovalue: float,
    fallback_steps: tuple[float, ...],
) -> dict | None:
    """
    Detect the main closed contour and compute ellipse-based diagnostics.
    """
    def _fit(contour: np.ndarray) -> dict | None:
        y_idx = contour[:, 0]
        x_idx = np.clip(contour[:, 1], 0, len(lons) - 1)

        lat_vals = np.interp(y_idx, np.arange(len(lats)), lats)
        lon_vals = np.interp(x_idx, np.arange(len(lons)), lons)

        x, y = TO_XY.transform(lon_vals, lat_vals)

        cx, cy = np.mean(x), np.mean(y)
        cov = np.cov(np.column_stack([x, y]), rowvar=False)
        evals, evecs = np.linalg.eigh(cov)

        a = np.sqrt(max(evals[1], 0.0))
        b = np.sqrt(max(evals[0], 0.0))

        vx, vy = evecs[0, 1], evecs[1, 1]
        orientation_deg = np.degrees(np.arctan2(vy, vx))

        center_lon, center_lat = TO_LL.transform(cx, cy)

        aspect_ratio = a / b if b != 0 else np.nan
        dphi_c = 90.0 - abs(center_lat)

        area_sph = spherical_polygon_area(lon_vals, lat_vals)
        phi_e = area_to_equivalent_lat(area_sph)

        msd = ellipse_msd_error(x, y, cx, cy, a, b, vx, vy)

        # Require contour to enclose the South Pole in projected coordinates
        if not point_in_polygon(0.0, 0.0, x, y):
            return None

        return {
            "center_lat": center_lat,
            "center_lon": center_lon,
            "orientation_deg": orientation_deg,
            "a": a,
            "b": b,
            "d": aspect_ratio,
            "phi_E": phi_e,
            "Dphi_C": dphi_c,
            "msd": msd,
            "area_m2": np.pi * a * b,
            "num_points": len(contour),
            "xv": x,
            "yv": y,
        }

    test_values = [isovalue] + [isovalue + step for step in fallback_steps]

    for iso in test_values:
        contours = sorted(measure.find_contours(field_2d, iso), key=len, reverse=True)

        for contour in contours:
            if len(contour) >= MIN_CONTOUR_POINTS:
                out = _fit(contour)
                if out is not None:
                    out["isovalue_used"] = float(iso)
                    return out

    return None


# =============================================================================
# PROCESSING
# =============================================================================
def process_window(
    field: xr.DataArray,
    lats: np.ndarray,
    lons: np.ndarray,
    pv_values: list[float],
    year: int,
    level: int,
    out_dir: Path,
    mode: str,
    tmin: str,
    tmax: str,
    fallback_steps: tuple[float, ...],
) -> None:
    """
    Process one seasonal window and save one CSV per PV contour.
    """
    sub = field.sel({TIME_NAME: slice(tmin, tmax)})
    if sub.sizes.get(TIME_NAME, 0) == 0:
        print(f"(no data in {mode})")
        return

    times = pd.to_datetime(sub[TIME_NAME].values)
    rows_by_iso = {pv_val: [] for pv_val in pv_values}

    print(f"\nProcessing {mode} {year} ({len(times)} time steps)...")
    for t in tqdm(times, desc=f"{mode} {year}"):
        raw = sub.sel({TIME_NAME: t}).values
        field_2d = to_2d(raw)

        if field_2d is None or np.isnan(field_2d).all():
            continue

        if np.isnan(field_2d).any():
            mean_val = np.nanmean(field_2d)
            field_2d = np.nan_to_num(field_2d, nan=mean_val)

        for pv_val in pv_values:
            fit = ellipse_from_field(field_2d, lats, lons, pv_val, fallback_steps)
            if fit is None:
                continue

            rows_by_iso[pv_val].append(
                {
                    "time": pd.Timestamp(t),
                    "level": int(level),
                    "pv_iso": float(pv_val),
                    "center_lat": fit["center_lat"],
                    "center_lon": fit["center_lon"],
                    "aspect_ratio": fit["d"],
                    "orientation_deg": fit["orientation_deg"],
                    "phi_E": fit["phi_E"],
                    "Dphi_C": fit["Dphi_C"],
                    "msd": fit["msd"],
                    "area_m2": fit["area_m2"],
                    "encloses_pole": True,
                    "isovalue_used": fit["isovalue_used"],
                }
            )

    for pv_val, rows in rows_by_iso.items():
        if not rows:
            continue

        df = pd.DataFrame(rows).sort_values("time")
        fname = out_dir / f"vortex_geometry_WR99_{mode}_{year}_{level}K_pv{int(pv_val)}.csv"
        df.to_csv(fname, index=False)
        print(f"  -> saved {fname.name} ({len(df)} rows)")


def main() -> None:
    """
    Main workflow for vortex detection and geometric diagnostics.
    """
    all_files = sorted(BASE_DIR.glob(GLOB_PATTERN))
    targets = [
        str(path)
        for path in all_files
        if (str(YEAR_ONLY) in path.name) or (str(YEAR_ONLY + 1) in path.name)
    ]

    if not targets:
        raise SystemExit(f"No files found for year {YEAR_ONLY}")

    ds = open_many_lazy(targets)
    ds = ensure_pandas_time(ds, TIME_NAME).sortby(TIME_NAME)

    # Drop duplicate timestamps if present
    tvals = ds[TIME_NAME].values
    _, unique_idx = np.unique(tvals, return_index=True)
    ds = ds.isel({TIME_NAME: np.sort(unique_idx)})

    ds = ds.sel({LEV_NAME: LEVEL_ONLY}).squeeze(drop=True)

    lats_full = ds[LAT_NAME].values
    lons_full = ds[LON_NAME].values

    step = max(int(SUBSAMPLE), 1) if FAST_MODE else 1
    lats = lats_full[::step]
    lons = lons_full[::step]

    field = ds[VAR_NAME].isel(
        {
            LAT_NAME: slice(None, None, step),
            LON_NAME: slice(None, None, step),
        }
    )

    pv_iso = PV_EDGE_VALUES.get(LEVEL_ONLY)
    if pv_iso is None:
        raise SystemExit(f"No fixed PV edge value is defined for level {LEVEL_ONLY}")

    pv_offsets = [-2, -1, 1, 2]
    pv_list = [pv_iso + offset for offset in pv_offsets]

    fallback_steps = FALLBACK_STEPS_FAST if FAST_MODE else FALLBACK_STEPS_SLOW

    process_window(
        field=field,
        lats=lats,
        lons=lons,
        pv_values=pv_list,
        year=YEAR_ONLY,
        level=LEVEL_ONLY,
        out_dir=OUT_DIR,
        mode="WIN",
        tmin=f"{YEAR_ONLY}-03-01",
        tmax=f"{YEAR_ONLY}-09-30",
        fallback_steps=fallback_steps,
    )

    process_window(
        field=field,
        lats=lats,
        lons=lons,
        pv_values=pv_list,
        year=YEAR_ONLY,
        level=LEVEL_ONLY,
        out_dir=OUT_DIR,
        mode="SUM",
        tmin=f"{YEAR_ONLY}-10-01",
        tmax=f"{YEAR_ONLY + 1}-03-31",
        fallback_steps=fallback_steps,
    )


if __name__ == "__main__":
    main()