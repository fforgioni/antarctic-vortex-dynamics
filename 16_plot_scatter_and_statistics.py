# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:56:29 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Compute statistical relationships between wave activity and vortex geometry.

This script:
- reads detrended time series,
- computes scatter plots,
- calculates:
    - Pearson correlations (with block bootstrap CI),
    - partial correlations,
    - multiple linear regression,
- exports a summary table.

Expected input
--------------
Excel file containing:
- A1_dt, A2_dt
- Lat-Eq_dt, Center-Lat_dt, Aspect_dt
- date, nivel

Output
------
- scatter figure
- Excel table with all statistics
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress
import statsmodels.api as sm

# =============================================================================
# CONFIG
# =============================================================================
INPUT_FILE = Path("results/tables/series_detrended.xlsx")

OUT_DIR = Path("results/statistics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIG_FILE = OUT_DIR / "scatter_relationships.png"
TABLE_FILE = OUT_DIR / "statistical_results.xlsx"

LEVEL = 850
N_BOOT = 5000
BLOCK_SIZE = 12
SEED = 42
DPI = 300

# =============================================================================
# HELPERS
# =============================================================================
def clean_xy(df, cols):
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    return sub.values.T, sub


def block_bootstrap_indices(n, block, rng):
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)

    idx = []
    for s in starts:
        idx.extend((np.arange(s, s + block) % n))

    return np.array(idx[:n])


def bootstrap_r(x, y):
    rng = np.random.default_rng(SEED)
    r_obs, _ = pearsonr(x, y)

    r_boot = []
    for _ in range(N_BOOT):
        idx = block_bootstrap_indices(len(x), BLOCK_SIZE, rng)
        xb, yb = x[idx], y[idx]

        if np.std(xb) == 0 or np.std(yb) == 0:
            continue

        r_boot.append(pearsonr(xb, yb)[0])

    r_boot = np.array(r_boot)
    ci = np.percentile(r_boot, [2.5, 97.5]) if len(r_boot) > 0 else [np.nan, np.nan]

    return r_obs, ci[0], ci[1]


def partial_corr(x, y, z):
    rx = x - np.polyfit(z, x, 1)[0]*z
    ry = y - np.polyfit(z, y, 1)[0]*z
    return pearsonr(rx, ry)[0]


def regline(ax, x, y):
    m, b, *_ = linregress(x, y)
    xx = np.linspace(np.min(x), np.max(x), 200)
    ax.plot(xx, m*xx + b, lw=1.8)


# =============================================================================
# MAIN
# =============================================================================
df = pd.read_excel(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])
df = df[df["nivel"] == LEVEL].sort_values("date")

pairs = [
    ("A1_dt", "Lat-Eq_dt"),
    ("A1_dt", "Center-Lat_dt"),
    ("A2_dt", "Aspect_dt")
]

# =============================================================================
# SCATTER
# =============================================================================
fig, axs = plt.subplots(1, 3, figsize=(15, 5))

for ax, (xcol, ycol) in zip(axs, pairs):
    (x, y), _ = clean_xy(df, [xcol, ycol])

    ax.scatter(x, y, s=8, alpha=0.3)
    regline(ax, x, y)

    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)

plt.tight_layout()
plt.savefig(FIG_FILE, dpi=DPI)
plt.show()

# =============================================================================
# RESULTS TABLE
# =============================================================================
results = []

for xcol, ycol in pairs:
    (x, y), _ = clean_xy(df, [xcol, ycol])
    r, ci_l, ci_h = bootstrap_r(x, y)

    results.append({
        "type": "simple",
        "x": xcol,
        "y": ycol,
        "r": r,
        "ci_low": ci_l,
        "ci_high": ci_h,
        "n": len(x)
    })

# multiple regression
targets = ["Lat-Eq_dt", "Center-Lat_dt", "Aspect_dt"]

for target in targets:
    sub = df[["A1_dt", "A2_dt", target]].dropna()

    X = sm.add_constant(sub[["A1_dt", "A2_dt"]])
    y = sub[target]

    model = sm.OLS(y, X).fit()

    results.append({
        "type": "multiple",
        "target": target,
        "coef_A1": model.params["A1_dt"],
        "coef_A2": model.params["A2_dt"],
        "R2": model.rsquared
    })

pd.DataFrame(results).to_excel(TABLE_FILE, index=False)

print("Saved:")
print(FIG_FILE)
print(TABLE_FILE)