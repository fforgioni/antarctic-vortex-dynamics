# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:43:55 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Compute daily climatology and anomalies of Eliassen-Palm (EP) flux diagnostics.

This script:
- opens a merged EP flux dataset,
- ensures a consistent dimension order,
- optionally removes February 29,
- computes daily climatology by day of year,
- computes anomalies relative to that climatology,
- writes climatology and anomaly datasets to NetCDF files.

Expected input
--------------
NetCDF file containing EP diagnostics, typically:
- Fphi
- Fp
- divF

Coordinates should include:
- time
- plev
- lat

Output
------
Two NetCDF files:
- daily climatology
- daily anomalies
"""

from pathlib import Path

import xarray as xr

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_FILE = Path("data/processed/ep/EP_1991_2024_merged.nc")
CLIMATOLOGY_FILE = Path("data/processed/ep/EP_daily_climatology_1991_2024.nc")
ANOMALY_FILE = Path("data/processed/ep/EP_daily_anomalies_1991_2024.nc")

NETCDF_ENGINE = "netcdf4"

CLIMATOLOGY_FILE.parent.mkdir(parents=True, exist_ok=True)
ANOMALY_FILE.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    """
    Main workflow for computing daily climatology and anomalies of EP diagnostics.
    """
    ds = xr.open_dataset(INPUT_FILE)

    print("Original dataset:")
    print(ds)

    # Reorder dimensions if needed
    for var in ds.data_vars:
        if set(ds[var].dims) == {"time", "plev", "lat"}:
            ds[var] = ds[var].transpose("time", "plev", "lat")

    print("\nReordered dataset:")
    print(ds)

    # Remove February 29 to avoid leap-year inconsistencies
    is_feb29 = (ds["time"].dt.month == 2) & (ds["time"].dt.day == 29)
    ds = ds.sel(time=~is_feb29)

    print("\nDataset without February 29:")
    print(ds)

    # Daily climatology by day of year
    climatology = ds.groupby("time.dayofyear").mean(dim="time")

    print("\nDaily climatology:")
    print(climatology)

    # Daily anomalies
    anomalies = ds.groupby("time.dayofyear") - climatology

    print("\nDaily anomalies:")
    print(anomalies)

    # Useful attributes
    climatology.attrs["description"] = (
        "Daily climatology computed by day of year from 1991-2024"
    )
    anomalies.attrs["description"] = (
        "Daily anomalies relative to the 1991-2024 daily climatology"
    )

    for var in climatology.data_vars:
        climatology[var].attrs["long_name"] = f"Daily climatology of {var}"

    for var in anomalies.data_vars:
        anomalies[var].attrs["long_name"] = f"Daily anomaly of {var}"

    # Compression
    encoding_climatology = {
        var: {"zlib": True, "complevel": 4, "dtype": "float32"}
        for var in climatology.data_vars
    }

    encoding_anomalies = {
        var: {"zlib": True, "complevel": 4, "dtype": "float32"}
        for var in anomalies.data_vars
    }

    # Save output
    climatology.to_netcdf(
        CLIMATOLOGY_FILE,
        format="NETCDF4",
        engine=NETCDF_ENGINE,
        encoding=encoding_climatology,
    )

    anomalies.to_netcdf(
        ANOMALY_FILE,
        format="NETCDF4",
        engine=NETCDF_ENGINE,
        encoding=encoding_anomalies,
    )

    print("\nDone.")
    print(f"Climatology saved to: {CLIMATOLOGY_FILE}")
    print(f"Anomalies saved to:   {ANOMALY_FILE}")


if __name__ == "__main__":
    main()