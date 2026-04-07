# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:40:54 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Remove linear trends from wave and vortex diagnostic time series stored in Excel.

This script:
- reads a table containing wave and vortex metrics,
- checks required columns,
- removes linear trends separately for each level,
- preserves NaN values,
- recenters detrended series around zero mean,
- exports the result to a new Excel file.

Expected input
--------------
Excel file containing at least:
- date
- A1
- A2
- Lat-Eq
- Center-Lat
- Aspect

Optional:
- nivel

Output
------
Excel file containing original columns plus:
- A1_dt
- A2_dt
- Lat-Eq_dt
- Center-Lat_dt
- Aspect_dt
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_FILE = Path("results/tables/comparison_850.xlsx")
OUTPUT_FILE = Path("results/tables/comparison_850_detrended.xlsx")
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

VARIABLES_TO_DETREND = [
    "A1",
    "A2",
    "Lat-Eq",
    "Center-Lat",
    "Aspect",
]


def detrend_series_with_nan(series: pd.Series | np.ndarray) -> np.ndarray:
    """
    Remove the linear trend from a series while preserving NaN values.

    Parameters
    ----------
    series : pandas.Series or np.ndarray
        Input series.

    Returns
    -------
    np.ndarray
        Detrended series with the same shape as input.
    """
    arr = np.asarray(series, dtype=float)
    mask = np.isfinite(arr)

    output = np.full(arr.shape, np.nan, dtype=float)

    if mask.sum() < 2:
        return output

    output[mask] = detrend(arr[mask], type="linear")
    return output


def main() -> None:
    """
    Main workflow for detrending wave and vortex time series.
    """
    df = pd.read_excel(INPUT_FILE)

    print("\nColumns found:")
    print(df.columns.tolist())

    required_columns = ["date"] + VARIABLES_TO_DETREND
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Convert date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Convert variables to numeric
    for var in VARIABLES_TO_DETREND:
        df[var] = pd.to_numeric(df[var], errors="coerce")

    # Use provided level column if available; otherwise create a dummy one
    if "nivel" not in df.columns:
        df["nivel"] = 0

    # Sort by level and date
    df = df.sort_values(["nivel", "date"]).reset_index(drop=True)

    # Create detrended columns
    for var in VARIABLES_TO_DETREND:
        df[f"{var}_dt"] = np.nan

    # Detrend separately for each level
    for nivel, sub in df.groupby("nivel"):
        idx = sub.index

        print(f"\n{'=' * 60}")
        print(f"Level {nivel}")
        print(f"Number of rows: {len(sub)}")

        for var in VARIABLES_TO_DETREND:
            original = sub[var].values
            detrended = detrend_series_with_nan(original)

            df.loc[idx, f"{var}_dt"] = detrended

            if np.isfinite(original).sum() > 0 and np.isfinite(detrended).sum() > 0:
                print(f"\n{var}")
                print(f"  original min/max: {np.nanmin(original):.4f} / {np.nanmax(original):.4f}")
                print(f"  detrend  min/max: {np.nanmin(detrended):.4f} / {np.nanmax(detrended):.4f}")
            else:
                print(f"\n{var}")
                print("  Not enough valid data for detrending.")

    # Recenter detrended series around zero mean for each level
    for var in VARIABLES_TO_DETREND:
        df[f"{var}_dt"] = df.groupby("nivel")[f"{var}_dt"].transform(
            lambda x: x - np.nanmean(x) if np.isfinite(x).sum() > 0 else x
        )

    # Quick check
    review_columns = ["date", "nivel"]
    for var in VARIABLES_TO_DETREND:
        review_columns.extend([var, f"{var}_dt"])

    print("\nFirst rows with detrended values:")
    print(df[review_columns].head(10))

    print("\nSummary statistics for original variables:")
    print(df[VARIABLES_TO_DETREND].describe())

    print("\nSummary statistics for detrended variables:")
    print(df[[f"{var}_dt" for var in VARIABLES_TO_DETREND]].describe())

    # Save output
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="datos_detrended", index=False)

    print("\nDone.")
    print(f"File saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()