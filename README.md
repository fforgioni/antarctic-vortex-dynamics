Antarctic Polar Vortex Dynamics and Wave–Mean Flow Interaction

This repository contains the code used to analyze the relationship between planetary wave activity (wave-1 and wave-2) and the geometry of the Antarctic polar vortex, including its displacement, deformation, and dynamical evolution.

The workflow combines:

isentropic potential vorticity diagnostics,
zonal wave decomposition,
Eliassen–Palm (EP) flux analysis,
and statistical relationships between wave activity and vortex structure.

Overview

The study investigates how:

Wave-1 (A1) is associated with vortex displacement
Wave-2 (A2) is associated with vortex deformation (aspect ratio)

and how these processes are dynamically linked through:

EP flux convergence,
momentum deposition,
and changes in the polar night jet.

Repository Structure
scripts/

# --- Diagnostics ---
05_compute_wave_amplitudes_A1_A2.py
06_detrend_vortex_and_wave_series.py
07_build_pv_regime_composites.py
08_compute_ep_flux.py
09_compute_ep_climatology_and_anomalies.py

# --- Figures ---
10_plot_climatological_vortex_structure.py
11_plot_pv_regime_composites.py
12_plot_wind_regime_difference.py
13_plot_mass_field_regime_difference.py
14_plot_vertical_vortex_structure.py
15_plot_ep_composites_A1.py
16_plot_scatter_and_statistics.py

Methodology
1. Wave Diagnostics
Fourier decomposition of geopotential height at 10 hPa
Extraction of:
A1 (zonal wave-1 amplitude)
A2 (zonal wave-2 amplitude)
2. Vortex Geometry

Derived from isentropic PV fields:

Equivalent latitude (φₑ)
Centroid latitude (φc)
Aspect ratio (d)
3. EP Flux Diagnostics

Computed following standard formulation:

Horizontal component: Fφ
Vertical component: Fp
Divergence: ∇·F
4. Regime Analysis
High/low regimes defined using percentiles (e.g., P80/P20)
Composites:
PV
Wind anomalies
Geopotential anomalies
EP flux
5. Statistical Analysis
Pearson correlation
Block bootstrap (confidence intervals)
Partial correlations
Multiple linear regression

Figures Produced

The repository reproduces the main figures of the study:

Climatological vortex structure
Vertical structure of vortex geometry
PV composites (high vs low regimes)
Wind anomaly fields
Mass (geopotential) anomalies
EP flux composites
Scatter relationships and statistical diagnostics

Requirements

Python ≥ 3.9

Recommended packages:

xarray
numpy
pandas
matplotlib
cartopy
scipy
statsmodels
cmocean
dask
h5netcdf

How to Run

Example workflow:

# 1. Compute wave amplitudes
python scripts/05_compute_wave_amplitudes_A1_A2.py

# 2. Detrend time series
python scripts/06_detrend_vortex_and_wave_series.py

# 3. Build composites
python scripts/07_build_pv_regime_composites.py

# 4. Compute EP flux
python scripts/08_compute_ep_flux.py

# 5. Compute climatology/anomalies
python scripts/09_compute_ep_climatology_and_anomalies.py

# 6. Generate figures
python scripts/10_plot_climatological_vortex_structure.py
...
python scripts/16_plot_scatter_and_statistics.py
Data Availability

Due to file size limitations, raw datasets (ERA5 fields, intermediate NetCDF files) are not included in this repository.

To reproduce the analysis, users should obtain:

ERA5 reanalysis data (temperature, winds, geopotential)
or equivalent datasets

Reproducibility
All scripts are modular and sequential
Outputs from each step are used as inputs for the next
Random processes (bootstrap) use fixed seeds
Author

Fernando Forgioni
Atmospheric scientist working on:

Southern Hemisphere dynamics
Polar vortex variability
Climate variability and extremes

License

This repository is released under the MIT License.


This work builds upon established methodologies in:

stratospheric dynamics
planetary wave theory
EP flux diagnostics

Final note

This repository is designed to be:

fully reproducible
scientifically transparent
directly linked to a peer-reviewed publication
