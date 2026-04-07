# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 23:27:04 2025

@author: ferfo
"""
# -*- coding: utf-8 -*-
"""
Interpolate Lait-modified potential vorticity from pressure levels to selected
isentropic levels for all matching monthly NetCDF files.

Expected input
--------------
Two sets of NetCDF files:
- PV files on pressure levels containing:
    - pv_mod : Lait-modified potential vorticity (PVU)
- Temperature files containing:
    - t : temperature (K)
    - pressure_level coordinate

Output
------
One NetCDF file per matched month, containing:
- pv_mod_theta : Lait-modified PV interpolated to selected isentropic levels
"""

import os
import re
from pathlib import Path

import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid BLAS oversubscription

# =============================================================================
# CONFIGURATION
# =============================================================================
PV_DIR = Path("data/processed/pv_pressure")
T_DIR = Path("data/processed/daily")
OUT_DIR = Path("data/processed/pv_isentropic")

# Detect YYYYMM anywhere in the filename
YM_RE = re.compile(r"(?<!\d)(\d{4})(0[1-9]|1[0-2])(?!\d)")

# Target isentropic levels (K)
ISENTROPIC_LEVELS = np.array([440, 500, 600, 850, 1100, 1300], dtype=np.float32)

# NetCDF engine
NETCDF_ENGINE = "h5netcdf"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
R = 287.05
CP = 1004.0
KAPPA = R / CP
P0 = 100000.0  # Pa


def _interp_many_fast(
    pv_vals: np.ndarray,
    theta_vals: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """
    Interpolate pv(theta) to multiple target isentropic levels.

    Supports monotonically increasing or decreasing theta profiles, with a
    fallback for non-monotonic cases.

    Parameters
    ----------
    pv_vals : np.ndarray
        1D array of PV values along pressure levels.
    theta_vals : np.ndarray
        1D array of theta values along pressure levels.
    targets : np.ndarray
        1D array of target isentropic levels.

    Returns
    -------
    np.ndarray
        Interpolated PV values at the requested isentropic levels.
    """
    out = np.full(targets.shape, np.nan, dtype=np.float32)

    valid = np.isfinite(pv_vals) & np.isfinite(theta_vals)
    if valid.sum() < 2:
        return out

    theta = theta_vals[valid].astype(np.float32, copy=False)
    pv = pv_vals[valid].astype(np.float32, copy=False)

    dtheta = np.diff(theta)

    # Monotonically increasing theta
    if np.all(dtheta > 0):
        idx = np.searchsorted(theta, targets, side="left")
        idx = np.clip(idx, 1, theta.size - 1)

        x0, x1 = theta[idx - 1], theta[idx]
        y0, y1 = pv[idx - 1], pv[idx]

        w = (targets - x0) / (x1 - x0)
        out = (y0 + w * (y1 - y0)).astype(np.float32)
        out[(targets < theta[0]) | (targets > theta[-1])] = np.nan
        return out

    # Monotonically decreasing theta
    if np.all(dtheta < 0):
        theta_rev = theta[::-1]
        pv_rev = pv[::-1]

        idx = np.searchsorted(theta_rev, targets, side="left")
        idx = np.clip(idx, 1, theta_rev.size - 1)

        x0, x1 = theta_rev[idx - 1], theta_rev[idx]
        y0, y1 = pv_rev[idx - 1], pv_rev[idx]

        w = (targets - x0) / (x1 - x0)
        out = (y0 + w * (y1 - y0)).astype(np.float32)
        out[(targets < theta_rev[0]) | (targets > theta_rev[-1])] = np.nan
        return out

    # Fallback: sort by theta and collapse duplicates
    order = np.argsort(theta)
    theta = theta[order]
    pv = pv[order]

    theta_unique, inv_idx = np.unique(theta, return_inverse=True)
    if theta_unique.size < 2:
        return out

    pv_acc = np.zeros_like(theta_unique, dtype=np.float64)
    count = np.zeros_like(theta_unique, dtype=np.int32)
    np.add.at(pv_acc, inv_idx, pv)
    np.add.at(count, inv_idx, 1)

    pv_unique = pv_acc / np.maximum(count, 1)

    idx = np.searchsorted(theta_unique, targets, side="left")
    idx = np.clip(idx, 1, theta_unique.size - 1)

    x0, x1 = theta_unique[idx - 1], theta_unique[idx]
    y0, y1 = pv_unique[idx - 1], pv_unique[idx]

    w = (targets - x0) / (x1 - x0)
    out = (y0 + w * (y1 - y0)).astype(np.float32)
    out[(targets < theta_unique[0]) | (targets > theta_unique[-1])] = np.nan

    return out


def interp_month(pv_path: Path, t_path: Path, out_path: Path) -> None:
    """
    Interpolate one monthly PV file from pressure levels to isentropic levels.

    Parameters
    ----------
    pv_path : Path
        Input PV file on pressure levels.
    t_path : Path
        Input temperature file used to compute theta.
    out_path : Path
        Output NetCDF file path.
    """
    print(f"\n>>> Month: {pv_path.name} | {t_path.name}")

    # Open without chunks and sort pressure levels ascending
    ds_pv = xr.open_dataset(pv_path)
    ds_t = xr.open_dataset(t_path)

    if "valid_time" in ds_pv.dims or "valid_time" in ds_pv.coords:
        ds_pv = ds_pv.rename({"valid_time": "time"})
    if "valid_time" in ds_t.dims or "valid_time" in ds_t.coords:
        ds_t = ds_t.rename({"valid_time": "time"})

    ds_pv = ds_pv.sortby("pressure_level")
    ds_t = ds_t.sortby("pressure_level")

    pv = ds_pv["pv_mod"].astype("float32")   # PVU on pressure levels
    t = ds_t["t"].astype("float32")          # K
    p_pa = (ds_t["pressure_level"] * 100.0).astype("float32")  # Pa

    # Potential temperature
    theta = (t * (P0 / p_pa) ** KAPPA).astype("float32")

    # Align data and rechunk
    pv, theta = xr.align(pv, theta, join="exact")
    pv = pv.chunk({"time": 10, "pressure_level": -1, "latitude": 60, "longitude": 90})
    theta = theta.chunk({"time": 10, "pressure_level": -1, "latitude": 60, "longitude": 90})

    # Target theta levels as DataArray
    theta_targets = xr.DataArray(
        ISENTROPIC_LEVELS,
        dims=("theta_level",),
        coords={"theta_level": ISENTROPIC_LEVELS},
        name="theta_level",
        attrs={"units": "K"},
    )

    # Interpolate all target levels in one apply_ufunc call
    pv_iso = xr.apply_ufunc(
        _interp_many_fast,
        pv,
        theta,
        theta_targets,
        input_core_dims=[["pressure_level"], ["pressure_level"], ["theta_level"]],
        output_core_dims=[["theta_level"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.float32],
    ).transpose("time", "theta_level", "latitude", "longitude")

    pv_iso.name = "pv_mod_theta"
    pv_iso.attrs.update(
        {
            "description": "Lait-modified PV interpolated to isentropic levels",
            "units": "PVU",
        }
    )
    pv_iso["theta_level"].attrs["units"] = "K"

    encoding = {
        "pv_mod_theta": {
            "zlib": True,
            "complevel": 2,
            "dtype": "float32",
            "chunksizes": (
                min(pv_iso.sizes.get("time", 31), 31),
                pv_iso.sizes.get("theta_level", len(ISENTROPIC_LEVELS)),
                min(pv_iso.sizes.get("latitude", 60), 60),
                min(pv_iso.sizes.get("longitude", 90), 90),
            ),
            "_FillValue": np.float32(np.nan),
        }
    }

    with ProgressBar():
        pv_iso.to_netcdf(out_path, encoding=encoding, engine=NETCDF_ENGINE)

    print(f"  -> written: {out_path.name}")


def index_by_month(folder: Path) -> dict[str, Path]:
    """
    Return a dictionary mapping YYYYMM strings to matching NetCDF file paths.

    If multiple files contain the same YYYYMM in the filename, the last one
    found is kept.

    Parameters
    ----------
    folder : Path
        Directory containing NetCDF files.

    Returns
    -------
    dict[str, Path]
        Dictionary of monthly file matches.
    """
    out = {}
    for file_path in folder.glob("*.nc"):
        match = YM_RE.search(file_path.name)
        if match:
            yyyymm = match.group(1) + match.group(2)
            out[yyyymm] = file_path
    return out


def main() -> None:
    """
    Match PV and temperature files by month and interpolate PV to isentropic levels.
    """
    pv_index = index_by_month(PV_DIR)
    t_index = index_by_month(T_DIR)

    if not pv_index or not t_index:
        print("No monthly NetCDF files with YYYYMM were found in PV_DIR or T_DIR.")
        print("PV_DIR:", PV_DIR, "->", len(pv_index), "match(es)")
        print("T_DIR :", T_DIR, "->", len(t_index), "match(es)")
        return

    common_months = sorted(set(pv_index).intersection(t_index))

    if not common_months:
        print("No common months were found between PV and temperature files.")
        print("PV months:", sorted(pv_index.keys())[:10], "...")
        print("T months :", sorted(t_index.keys())[:10], "...")
        return

    print(f"Found {len(common_months)} month(s) with matching inputs. Output: {OUT_DIR}")

    for yyyymm in common_months:
        pv_path = pv_index[yyyymm]
        t_path = t_index[yyyymm]
        out_path = OUT_DIR / f"{pv_path.stem}_isentropic.nc"

        if out_path.exists():
            print(f"  - {out_path.name} already exists. Skipping.")
            continue

        try:
            interp_month(pv_path, t_path, out_path)
        except Exception as exc:
            print(f"  ! Error in {yyyymm}: {exc}")


if __name__ == "__main__":
    main()