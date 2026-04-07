# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:37:45 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Compute zonal wave-1 (A1) and wave-2 (A2) amplitudes from geopotential height.

This script:
- opens a geopotential dataset,
- selects the 10 hPa level,
- computes the latitude-weighted zonal-mean anomaly over a Southern Hemisphere band,
- applies Fourier decomposition along longitude,
- exports daily or sub-daily A1 and A2 amplitudes to CSV.

Expected input
--------------
NetCDF file containing:
- z : geopotential (m2 s-2) or geopotential height-related field
- coordinates: time/valid_time, pressure_level, latitude, longitude

Output
------
CSV file containing:
- date
- A1
- A2
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_FILE = Path("data/raw/geopotential_10hpa.nc")
OUTPUT_CSV = Path("results/tables/wave_amplitudes_A1_A2.csv")
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

VAR_NAME = "z"
TIME_NAME = "valid_time"
LEVEL_NAME = "pressure_level"
LAT_NAME = "latitude"
LON_NAME = "longitude"

TARGET_LEVEL = 10  # hPa
LAT_BAND = (-75, -55)  # Southern Hemisphere band
USE_METERS = True
G = 9.80665


def standardize_time_name(ds: xr.Dataset) -> xr.Dataset:
    """
    Rename valid_time to time if needed.
    """
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    return ds


def main() -> None:
    """
    Compute A1 and A2 amplitudes from geopotential height.
    """
    ds = xr.open_dataset(INPUT_FILE)
    ds = standardize_time_name(ds)

    time_name = "time" if "time" in ds.coords else TIME_NAME

    da = ds[VAR_NAME]

    # Select 10 hPa and drop the pressure dimension
    da = da.sel({LEVEL_NAME: TARGET_LEVEL}, drop=True)

    # Ensure consistent dimension order
    da = da.transpose(time_name, LAT_NAME, LON_NAME)

    # Convert geopotential to meters if requested
    if USE_METERS:
        da = da / G

    # Sort longitude
    da = da.sortby(LON_NAME)

    # Select target latitude band
    lat_min, lat_max = min(LAT_BAND), max(LAT_BAND)
    da_band = da.where(
        (da[LAT_NAME] >= lat_min) & (da[LAT_NAME] <= lat_max),
        drop=True,
    )

    # Latitude-weighted mean using cos(lat)
    weights = np.cos(np.deg2rad(da_band[LAT_NAME]))
    z_lon = da_band.weighted(weights).mean(dim=LAT_NAME)

    # Remove zonal mean
    z_prime = z_lon - z_lon.mean(dim=LON_NAME)

    # Fourier transform along longitude
    n_lon = z_prime.sizes[LON_NAME]
    fft_coeffs = np.fft.rfft(z_prime.values, axis=1)

    a1 = 2.0 * np.abs(fft_coeffs[:, 1]) / n_lon
    a2 = 2.0 * np.abs(fft_coeffs[:, 2]) / n_lon

    times = pd.to_datetime(z_prime[time_name].values)

    df = pd.DataFrame(
        {
            "date": times,
            "A1": a1,
            "A2": a2,
        }
    )

    df.to_csv(OUTPUT_CSV, index=False)

    print(f"OK -> {OUTPUT_CSV}")
    print(df.head())


if __name__ == "__main__":
    main()