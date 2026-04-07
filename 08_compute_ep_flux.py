# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:43:17 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Compute Eliassen-Palm (EP) flux components and their divergence from
temperature and wind fields on pressure levels.

This script:
- opens temperature, zonal wind, and meridional wind datasets,
- standardizes coordinates,
- computes potential temperature,
- derives zonal means and eddy components,
- calculates EP flux components (Fphi, Fp),
- computes EP flux divergence,
- writes the result to a NetCDF file.

Expected input
--------------
Three NetCDF files containing:
- temperature: t or T
- zonal wind: u
- meridional wind: v

Coordinates should include:
- time or valid_time
- pressure_level
- latitude
- longitude

Output
------
NetCDF file containing:
- Fphi
- Fp
- divF
"""

from pathlib import Path

import numpy as np
import xarray as xr

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_DIR = Path("data/raw/ep")
OUT_DIR = Path("data/processed/ep")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEMPERATURE_FILE = DATA_DIR / "t-1992.nc"
U_WIND_FILE = DATA_DIR / "u-1992.nc"
V_WIND_FILE = DATA_DIR / "v-1992.nc"

OUTPUT_FILE = OUT_DIR / "epflux_1992_MAM.nc"
NETCDF_ENGINE = "h5netcdf"

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================
EARTH_RADIUS = 6.371e6
OMEGA = 7.292e-5
RD = 287.0
CP = 1004.0
P0 = 100000.0
KAPPA = RD / CP


def open_clean(fp: Path) -> xr.Dataset:
    """
    Open a dataset, rename valid_time if necessary, and drop string/object variables.
    """
    ds = xr.open_dataset(fp)

    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})

    drop_vars = [var for var in ds.variables if ds[var].dtype.kind in ("S", "U", "O")]
    if drop_vars:
        ds = ds.drop_vars(drop_vars)

    return ds


def main() -> None:
    """
    Main workflow for computing EP flux and its divergence.
    """
    ds_t = open_clean(TEMPERATURE_FILE)
    ds_u = open_clean(U_WIND_FILE)
    ds_v = open_clean(V_WIND_FILE)

    # Align time coordinates to the wind dataset
    ds_t = ds_t.assign_coords(time=ds_v.time.values)
    ds_u = ds_u.assign_coords(time=ds_v.time.values)

    # Merge datasets
    ds = xr.merge([ds_t, ds_u, ds_v], compat="override", join="exact")

    # Rename coordinates to a common convention
    rename_dict = {}
    if "latitude" in ds.coords:
        rename_dict["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename_dict["longitude"] = "lon"
    if "pressure_level" in ds.coords:
        rename_dict["pressure_level"] = "plev"

    if rename_dict:
        ds = ds.rename(rename_dict)

    for coord in ["time", "plev", "lat", "lon"]:
        if coord not in ds.coords:
            raise KeyError(f"Required coordinate '{coord}' was not found.")

    ds = ds.sortby("plev")
    ds = ds.sortby("lat")

    # Select variables
    temperature = ds["t"] if "t" in ds.data_vars else ds["T"]
    u = ds["u"]
    v = ds["v"]

    # Latitude and pressure coordinates
    phi = xr.DataArray(
        np.deg2rad(ds["lat"].values),
        dims="lat",
        coords={"lat": ds["lat"]},
    )

    p_pa = xr.DataArray(
        ds["plev"].values * 100.0,
        dims="plev",
        coords={"plev": ds["plev"]},
    )

    cosphi = xr.DataArray(np.cos(phi), dims="lat", coords={"lat": ds["lat"]})
    coriolis = xr.DataArray(2 * OMEGA * np.sin(phi), dims="lat", coords={"lat": ds["lat"]})

    # Potential temperature
    theta = temperature * (P0 / p_pa) ** KAPPA

    # Zonal means
    ubar = u.mean("lon")
    vbar = v.mean("lon")
    thetabar = theta.mean("lon")

    # Eddy components
    up = u - ubar
    vp = v - vbar
    thetap = theta - thetabar

    # Eddy fluxes
    uv = (up * vp).mean("lon")
    vtheta = (vp * thetap).mean("lon")

    # Vertical derivative d(theta)/dp in Pa
    thetabar = thetabar.assign_coords(p_pa=p_pa)
    dthetadp = thetabar.differentiate("p_pa")

    # EP flux components
    fphi = -EARTH_RADIUS * cosphi * uv
    fp = EARTH_RADIUS * cosphi * coriolis * vtheta / dthetadp

    fphi = fphi.transpose("time", "plev", "lat")
    fp = fp.transpose("time", "plev", "lat")

    fphi = fphi.assign_coords(phi=phi)
    fp = fp.assign_coords(p_pa=p_pa)

    # Divergence of EP flux
    dfphi_dphi = fphi.differentiate("phi")
    dfp_dp = fp.differentiate("p_pa")

    divf = (1 / (EARTH_RADIUS * cosphi)) * dfphi_dphi + dfp_dp

    out = xr.Dataset(
        {
            "Fphi": fphi,
            "Fp": fp,
            "divF": divf,
        }
    )

    out["Fphi"].attrs["units"] = "m3 s-2"
    out["Fp"].attrs["units"] = "Pa m2 s-2"
    out["divF"].attrs["units"] = "m s-2"

    encoding = {
        var: {"zlib": True, "complevel": 5, "shuffle": True, "dtype": "float32"}
        for var in out.data_vars
    }

    out.to_netcdf(OUTPUT_FILE, encoding=encoding, engine=NETCDF_ENGINE)

    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()