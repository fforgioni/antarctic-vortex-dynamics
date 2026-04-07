# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 21:44:42 2025

@author: ferfo
"""

# -*- coding: utf-8 -*-
"""
Compute Lait-modified potential vorticity (PV) on pressure levels for all
NetCDF files in an input directory.

Expected input
--------------
Monthly or daily NetCDF files containing:
- t  : temperature (K)
- vo : relative vorticity (s^-1)

Output
------
One NetCDF file per input, containing:
- pv_mod : Lait-modified potential vorticity (PVU)
"""

from pathlib import Path

import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

# =============================================================================
# CONFIGURATION
# =============================================================================
IN_DIR = Path("data/processed/daily")
OUT_DIR = Path("data/processed/pv_pressure")
PATTERN = "*.nc"

# Chunk layout after opening
# Keeping pressure_level in a single chunk helps vertical derivatives
CHUNKS_TARGET = {
    "time": 62,
    "pressure_level": -1,
    "latitude": 80,
    "longitude": 360,
}

# NetCDF engine ("h5netcdf" is often faster on Windows)
NETCDF_ENGINE = "h5netcdf"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
G = 9.80665
R = 287.05
CP = 1004.0
KAPPA = R / CP
THETA0 = 420.0
OMEGA = 7.2921e-5
P0 = 1.0e5  # Pa


def compute_pv_lait(fin: Path, fout: Path) -> None:
    """
    Compute Lait-modified PV from one input file and save the result.

    Parameters
    ----------
    fin : Path
        Input NetCDF file containing temperature and relative vorticity.
    fout : Path
        Output NetCDF file path.
    """
    print(f"\n>>> Processing: {fin.name}")

    # 1) Open without chunks to avoid warnings related to stored chunk structure
    ds = xr.open_dataset(fin)

    # 2) Rename time coordinate if needed
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})

    # 3) Ensure pressure levels exist and are ordered ascending (hPa)
    if "pressure_level" not in ds.coords:
        raise ValueError("Coordinate 'pressure_level' was not found in the input file.")
    ds = ds.sortby("pressure_level")

    # 4) Check required variables
    if not all(var in ds.data_vars for var in ("t", "vo")):
        print("  ! Missing required variables 't' and/or 'vo'. Skipping file.")
        return

    t = ds["t"].astype("float32")    # K
    vo = ds["vo"].astype("float32")  # s^-1

    # Pressure in Pa
    p_pa = (ds["pressure_level"] * 100.0).astype("float32")

    # 5) Rechunk after coordinates and variables are prepared
    ds = ds.chunk(CHUNKS_TARGET)
    t = t.chunk(CHUNKS_TARGET)
    vo = vo.chunk(CHUNKS_TARGET)

    # 6) Potential temperature: theta = T * (p0/p)^kappa
    theta = (t * (P0 / p_pa) ** KAPPA).astype("float32")

    # 7) Vertical derivative d(theta)/dp in Pa
    # differentiate("pressure_level") returns derivative per hPa,
    # so we divide by 100 to convert to per Pa
    dtheta_dhpa = theta.differentiate("pressure_level")
    dtheta_dp = (dtheta_dhpa / 100.0).astype("float32")  # K Pa^-1

    # 8) Coriolis parameter f(phi) with lazy broadcasting
    lat = ds["latitude"]
    f = xr.apply_ufunc(
        lambda y: 2.0 * OMEGA * np.sin(np.deg2rad(y)),
        lat,
        dask="allowed",
        output_dtypes=[np.float32],
    ).broadcast_like(vo).astype("float32")

    # 9) Lait-modified PV in PVU
    pv_mod = G * (vo + f) * dtheta_dp * (theta / THETA0) ** (-4.5)
    pv_mod = (pv_mod * 1e6).astype("float32")

    pv_mod.name = "pv_mod"
    pv_mod.attrs.update(
        {
            "units": "PVU",
            "long_name": "Lait-modified potential vorticity",
            "formula": "PV_mod = g*(vo+f)*dtheta/dp*(theta/theta0)^(-9/2)",
            "theta0": f"{THETA0} K",
            "source_file": fin.name,
        }
    )

    ds_out = xr.Dataset(
        {"pv_mod": pv_mod},
        coords={
            "time": ds["time"],
            "pressure_level": ds["pressure_level"],
            "latitude": ds["latitude"],
            "longitude": ds["longitude"],
        },
        attrs={
            "description": "Lait-modified potential vorticity (PVU) computed from daily temperature and relative vorticity"
        },
    )

    # 10) Output compression and chunking
    encoding = {
        "pv_mod": {
            "zlib": True,
            "complevel": 2,
            "dtype": "float32",
            "chunksizes": (
                min(ds_out.sizes.get("time", 31), 31),
                ds_out.sizes.get("pressure_level", ds_out.sizes["pressure_level"]),
                min(ds_out.sizes.get("latitude", 80), 80),
                min(ds_out.sizes.get("longitude", 360), 360),
            ),
            "_FillValue": np.float32(np.nan),
        }
    }

    # 11) Write output
    with ProgressBar():
        ds_out.to_netcdf(fout, encoding=encoding, engine=NETCDF_ENGINE)

    print(f"  -> written: {fout.name}")


def main() -> None:
    """
    Process all matching input files and compute Lait-modified PV.
    """
    files = sorted(IN_DIR.glob(PATTERN))

    if not files:
        print(f"No files matching '{PATTERN}' were found in {IN_DIR}")
        return

    print(f"Found {len(files)} file(s). Output directory: {OUT_DIR}")

    for fin in files:
        fout = OUT_DIR / f"{fin.stem}_pv_mod_lait.nc"

        if fout.exists():
            print(f"  - {fout.name} already exists. Skipping.")
            continue

        try:
            compute_pv_lait(fin, fout)
        except Exception as exc:
            print(f"  ! Error while processing {fin.name}: {exc}")


if __name__ == "__main__":
    main()