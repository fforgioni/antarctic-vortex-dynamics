# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 22:54:23 2026

@author: fer
"""

# -*- coding: utf-8 -*-
"""
Plot the climatological vertical structure of the Antarctic polar vortex.

This figure includes:
(a) Edge equivalent latitude
(b) Vortex centroid latitude
(c) Aspect ratio

Expected input
--------------
Excel file containing sheets:
- Lat-equivalente
- Center-Lat
- Aspect-ratio

Each sheet must include a column named 'Mes'.

Output
------
PNG figure with three vertical profile panels.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURATION
# =============================================================================
EXCEL_FILE = Path("results/tables/plot_3.xlsx")
OUT_FIG = Path("results/figures/figure_2_vertical_vortex_structure.png")
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

SEASON_MONTHS = [5, 6, 7, 8, 9, 10]   # MJJASO

SHEET_EQ = "Lat-equivalente"
SHEET_CLAT = "Center-Lat"
SHEET_AR = "Aspect-ratio"

# =============================================================================
# GLOBAL STYLE
# =============================================================================
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "figure.titlesize": 18,
    }
)

# =============================================================================
# HELPERS
# =============================================================================
def read_mean_profile(excel_file: Path, sheet_name: str, months: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Read one sheet from the Excel file and compute the mean vertical profile
    over the selected months.
    """
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    df.columns = [str(col).strip() for col in df.columns]

    if "Mes" not in df.columns:
        raise ValueError(f"Sheet '{sheet_name}' must contain a 'Mes' column.")

    df = df[df["Mes"].isin(months)].copy()
    profile = df.drop(columns=["Mes"]).mean(axis=0, numeric_only=True)

    levels = np.array(profile.index, dtype=float)
    values = profile.values.astype(float)

    order = np.argsort(levels)
    return levels[order], values[order]


def main() -> None:
    """
    Main workflow for plotting the climatological vertical vortex structure.
    """
    levels_eq, lat_eq = read_mean_profile(EXCEL_FILE, SHEET_EQ, SEASON_MONTHS)
    levels_cl, center_lat = read_mean_profile(EXCEL_FILE, SHEET_CLAT, SEASON_MONTHS)
    levels_ar, aspect = read_mean_profile(EXCEL_FILE, SHEET_AR, SEASON_MONTHS)

    if not (
        np.array_equal(levels_eq, levels_cl)
        and np.array_equal(levels_eq, levels_ar)
    ):
        raise ValueError("Theta levels do not match among the Excel sheets.")

    levels = levels_eq

    # =========================================================================
    # FIGURE
    # =========================================================================
    fig, axs = plt.subplots(1, 3, figsize=(12, 6.2), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.12, top=0.95, wspace=0.18)

    color_eq = "#1f77b4"
    color_cl = "#8b0000"
    color_ar = "#2e8b57"

    # -------------------------------------------------------------------------
    # (a) Edge equivalent latitude
    # -------------------------------------------------------------------------
    axs[0].plot(lat_eq, levels, "-o", color=color_eq, lw=2.2, ms=8)
    axs[0].axvline(np.mean(lat_eq), color="gray", ls="--", lw=1.0)

    axs[0].set_xlabel(r"$\phi_E$ (°)")
    axs[0].set_ylabel(r"$\theta$ (K)")
    axs[0].set_yticks(levels)
    axs[0].set_yticklabels([f"{int(level)}" for level in levels])
    axs[0].grid(True, linestyle=":", alpha=0.30)

    axs[0].text(
        -0.15,
        0.96,
        "(a)",
        transform=axs[0].transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
    )

    # -------------------------------------------------------------------------
    # (b) Vortex centroid latitude
    # -------------------------------------------------------------------------
    axs[1].plot(center_lat, levels, "-o", color=color_cl, lw=2.2, ms=8)
    axs[1].axvline(np.mean(center_lat), color="gray", ls="--", lw=1.0)

    axs[1].set_xlabel(r"$\phi_c$ (°)")
    axs[1].grid(True, linestyle=":", alpha=0.30)

    axs[1].text(
        -0.15,
        0.96,
        "(b)",
        transform=axs[1].transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
    )

    # -------------------------------------------------------------------------
    # (c) Aspect ratio
    # -------------------------------------------------------------------------
    axs[2].plot(aspect, levels, "-o", color=color_ar, lw=2.2, ms=8)
    axs[2].axvline(np.mean(aspect), color="gray", ls="--", lw=1.0)

    axs[2].set_xlabel(r"$d$")
    axs[2].grid(True, linestyle=":", alpha=0.30)

    axs[2].text(
        -0.15,
        0.96,
        "(c)",
        transform=axs[2].transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
    )

    # -------------------------------------------------------------------------
    # Common formatting
    # -------------------------------------------------------------------------
    for ax in axs:
        ax.set_ylim(levels.min() - 20, levels.max() + 20)
        ax.tick_params(direction="out", length=4, width=1)

        for spine in ax.spines.values():
            spine.set_linewidth(1.1)

    axs[0].set_xlim(np.nanmin(lat_eq) - 0.12, np.nanmax(lat_eq) + 0.12)
    axs[1].set_xlim(np.nanmin(center_lat) - 0.12, np.nanmax(center_lat) + 0.12)
    axs[2].set_xlim(np.nanmin(aspect) - 0.01, np.nanmax(aspect) + 0.01)

    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Figure saved to: {OUT_FIG}")


if __name__ == "__main__":
    main()