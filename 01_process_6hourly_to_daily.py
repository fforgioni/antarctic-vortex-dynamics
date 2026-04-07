# -*- coding: utf-8 -*-
"""
Created on Mon Aug 18 22:24:42 2025

@author: ferfo
"""

# -*- coding: utf-8 -*-
"""
Convert 6-hourly atmospheric fields to daily means and save monthly NetCDF files.

Features
--------
- Opens datasets without chunks and rechunks afterward
- Detects strict 6-hourly cadence and uses coarsen(time=4) when applicable
- Falls back to daily resampling when needed
- Writes compressed monthly NetCDF outputs
"""

from pathlib import Path

import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

# =============================================================================
# CONFIGURATION
# =============================================================================
IN_DIR = Path("data/raw")
OUT_DIR = Path("data/processed/daily")
PATTERN = "*.nc"

# Recommended chunks (adjust to your RAM and dataset size)
CHUNKS_TARGET = {
    "time": 62,
    "pressure_level": 8,
    "latitude": 80,
    "longitude": 360,
}

# Output compression
COMPRESSION = {"zlib": True, "complevel": 2}

# NetCDF engine ("h5netcdf" is often faster on Windows)
NETCDF_ENGINE = "h5netcdf"

OUT_DIR.mkdir(parents=True, exist_ok=True)


def has_all_nan(
    ds: xr.Dataset,
    dim: tuple[str, ...] = ("time", "pressure_level", "latitude", "longitude"),
) -> bool:
    """
    Return True if all numeric variables in the dataset are entirely NaN.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    dim : tuple[str, ...]
        Dimensions over which NaN checks are attempted.

    Returns
    -------
    bool
        True if all variables are fully NaN, False otherwise.
    """
    for var_name in ds.data_vars:
        try:
            if not bool(ds[var_name].isnull().all(dim=dim).all()):
                return False
        except Exception:
            if not bool(ds[var_name].isnull().all()):
                return False
    return True


def is_strict_6hourly(time_index) -> bool:
    """
    Return True if the time coordinate has a strict 6-hour interval.

    Parameters
    ----------
    time_index : pandas.Index or similar
        Time index extracted from an xarray dataset.

    Returns
    -------
    bool
        True if all consecutive steps are exactly 6 hours.
    """
    if time_index.size < 8:
        return False

    diffs = np.diff(time_index.values).astype("timedelta64[h]").astype(int)
    unique_diffs = np.unique(diffs)
    return unique_diffs.size == 1 and unique_diffs[0] == 6


def to_daymean_and_write_monthly(fin: Path) -> None:
    """
    Convert one input NetCDF file to daily means and save monthly outputs.

    Parameters
    ----------
    fin : Path
        Input NetCDF file path.
    """
    print(f"\n>>> Processing: {fin.name}")

    # 1) Open without chunks and preprocess
    ds = xr.open_dataset(fin)

    # Remove string/object variables (e.g., expver)
    drop_vars = [v for v in ds.variables if ds[v].dtype.kind in ("S", "U", "O")]
    if drop_vars:
        ds = ds.drop_vars(drop_vars)

    # Rename time coordinate if needed
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})

    # Keep numeric data variables only
    numeric_vars = [v for v in ds.data_vars if ds[v].dtype.kind in ("f", "i")]
    if not numeric_vars:
        print("  ! No numeric variables found. Skipping file.")
        return
    ds = ds[numeric_vars]

    if has_all_nan(ds):
        print("  ! Input file is entirely NaN. Check the source data.")
        return

    # 2) Rechunk after renaming/preprocessing
    ds = ds.chunk(CHUNKS_TARGET)

    # 3) Daily mean: use coarsen for strict 6-hourly data, otherwise resample
    if "time" not in ds.dims:
        print("  ! No 'time' dimension found. Skipping file.")
        return

    if is_strict_6hourly(ds.indexes["time"]):
        # Drops trailing remainder if the number of time steps is not divisible by 4
        ds_day = ds.coarsen(time=4, boundary="trim").mean()
    else:
        ds_day = ds.resample(time="1D").mean(skipna=True)

    if has_all_nan(ds_day, dim=("pressure_level", "latitude", "longitude")):
        print("  ! Daily-mean result is entirely NaN. Check the time coordinate.")
        return

    # 4) Split by year-month without using .to_period()
    years = ds_day.time.dt.year.values.astype(int)
    months = ds_day.time.dt.month.values.astype(int)
    unique_months = sorted(set(zip(years, months)))

    for year, month in unique_months:
        selection = ds_day.sel(
            time=(
                (ds_day.time.dt.year == year)
                & (ds_day.time.dt.month == month)
            )
        )

        if selection.time.size == 0:
            continue

        # Materialize to reduce risk of writing empty files
        with ProgressBar():
            selection = selection.load()

        if has_all_nan(selection, dim=("pressure_level", "latitude", "longitude")):
            print(f"  ! {year}-{month:02d} is entirely NaN. Skipping.")
            continue

        yyyymm = f"{year}{month:02d}"
        fout = OUT_DIR / f"{fin.stem}_daymean_{yyyymm}.nc"
        encoding = {var_name: COMPRESSION for var_name in selection.data_vars}

        with ProgressBar():
            selection.to_netcdf(
                fout,
                encoding=encoding,
                engine=NETCDF_ENGINE,
            )

        print(f"  -> written: {fout.name}")


def main() -> None:
    """
    Process all matching NetCDF files in the input directory.
    """
    files = sorted(IN_DIR.glob(PATTERN))

    if not files:
        print(f"No files matching '{PATTERN}' were found in {IN_DIR}")
        return

    for file_path in files:
        to_daymean_and_write_monthly(file_path)


if __name__ == "__main__":
    main()