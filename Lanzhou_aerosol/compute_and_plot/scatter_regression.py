#!/usr/bin/env python3
"""
scatter_regression.py
─────────────────────
Scatter plot with OLS linear regression for atmospheric chemistry datasets.

Supported datasets (auto-detected from column names):
  • OC/EC thermal/optical  → datetime col: 'datetime', missing: -999
  • Water-soluble ions      → datetime col: 'datetime', missing: -999
  • Trace metals            → datetime col: 'datetime', missing: -999
  • AQI / criteria gases    → datetime col: 'Date',     missing: NaN
  • Aerosol number conc.    → datetime col: '__dt__',       missing: NaN, 10-min resolution

Usage: edit the USER CONFIGURATION section below, then run:
    python scatter_regression.py
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from pathlib import Path

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


# ============================================================
# USER CONFIGURATION
# ============================================================

# --- File paths ---

carbon_data_path = r"D:\Coding\Data\Lanzhou_chemical\Carbon\carbon_data.csv"
ion_data_path = r"D:\Coding\Data\Lanzhou_chemical\Ion\ion_data.csv"
metal_data_path = r"D:\Coding\Data\Lanzhou_chemical\Metal\metal_data.csv"
polution_data_path = r"D:\Coding\Data\Lanzhou_pollution\Xiaolei_Wang\1479A_data.csv"
aerosol_data_path = r"D:\Coding\Data\Lanzhou_aerosol\SMPS+APS\aer_conc_results.csv"
inp_data_path = r"todo"

DATASET_1_PATH = aerosol_data_path   # file containing COLUMN_X
DATASET_2_PATH = metal_data_path   # file containing COLUMN_Y

# --- Variables to correlate ---
COLUMN_X = "N_10-1000nm"        # x-axis column name (must exist in DATASET_1)
COLUMN_Y = "K"       # y-axis column name (must exist in DATASET_2)

# --- Optional axis labels (None → use the column name verbatim) ---
AXIS_LABEL_X = None       # e.g. r"PM$_{2.5}$ ($\mu$g m$^{-3}$)"
AXIS_LABEL_Y = None       # e.g. r"$N_{10-500}$ (cm$^{-3}$)"

# --- Time resolution unification ---
# Applies only when one dataset is the 10-min aerosol number concentration file.
#   True  → resample aerosol data to 1-hour means before merging
#   False → match each aerosol record to the nearest record within ±30 minutes
UNIFY_RESOLUTION = False

# --- Time range filter ---
# Set LIMIT_TIME = True to restrict the analysis to a specific period.
LIMIT_TIME = True
TIME_START = "2025-09-11 00:00"   # inclusive; format: "YYYY-MM-DD HH:MM"
TIME_END   = "2025-09-17 23:59"   # inclusive

# --- Output ---
# Set OUTPUT_PATH = None to display the figure interactively instead of saving.
OUTPUT_PATH = r"D:\Codex\CaseStudy\Fig&Table\scatter_plot.png"
DPI = 300


# ============================================================
# DATASET DETECTION
# ============================================================

def detect_dataset_meta(df: pd.DataFrame) -> dict:
    """
    Infer the datetime column, missing-value sentinel, and time resolution
    from the column names present in a DataFrame.

    Returns
    -------
    dict with keys:
        datetime_col : str   – name of the timestamp column
        is_aerosol   : bool  – True for the 10-min aerosol number dataset
        fill_value   : float or None – -999 for OC/EC / ions / metals; None otherwise
    """
    cols = set(df.columns)

    if "__dt__" in cols:
        return {"datetime_col": "__dt__",       "is_aerosol": True,  "fill_value": None}
    elif "Date" in cols:
        return {"datetime_col": "Date",     "is_aerosol": False, "fill_value": None}
    elif "datetime" in cols:
        return {"datetime_col": "datetime", "is_aerosol": False, "fill_value": -999.0}
    else:
        raise ValueError(
            "Cannot identify dataset type. "
            "Expected a timestamp column named '__dt__', 'Date', or 'datetime'."
        )


# ============================================================
# DATA LOADING
# ============================================================

def load_series(path: str, column: str):
    """
    Read a CSV, detect its metadata, replace sentinel missing values with NaN,
    and return a time-indexed Series for the requested column.

    Parameters
    ----------
    path   : path to CSV file
    column : name of the data column to extract

    Returns
    -------
    series     : pd.Series indexed by datetime
    is_aerosol : bool
    """
    df = pd.read_csv(path)
    print(path)

    if str(path) == str(carbon_data_path) or str(path) == str(ion_data_path) or str(path) == str(metal_data_path):
        df = df.drop(index=0).reset_index(drop=True)

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in '{path}'.\n"
                         f"Available columns: {list(df.columns)}")

    meta     = detect_dataset_meta(df)
    dt_col   = meta["datetime_col"]
    fill     = meta["fill_value"]
    is_aer   = meta["is_aerosol"]

    df[dt_col] = pd.to_datetime(df[dt_col])
    df         = df.set_index(dt_col).sort_index()

    series = df[column].copy().astype(float)

    if fill is not None:
        series = series.replace(fill, np.nan)

    series = series.dropna()
    series.name = column

    return series, is_aer


# ============================================================
# MERGING
# ============================================================

def _resample_aerosol_hourly(series: pd.Series) -> pd.Series:
    """Resample 10-min aerosol data to 1-hour means."""
    return series.resample("1h").mean().dropna()


def _merge_nearest(aerosol: pd.Series, other: pd.Series,
                   tolerance_min: int = 30) -> pd.DataFrame:
    """
    For each aerosol timestamp find the closest timestamp in `other`
    within ±tolerance_min minutes (using pd.merge_asof with tolerance).

    Returns a DataFrame with columns [aerosol.name, other.name].
    """
    tol   = pd.Timedelta(minutes=tolerance_min)
    left  = aerosol.rename_axis("time").reset_index()
    right = other.rename_axis("time").reset_index()

    merged = pd.merge_asof(
        left.sort_values("time"),
        right.sort_values("time"),
        on="time",
        direction="nearest",
        tolerance=tol,
    )
    return merged.dropna(subset=[aerosol.name, other.name]).set_index("time")


def merge_series(s1: pd.Series, is_aer1: bool,
                 s2: pd.Series, is_aer2: bool,
                 unify_resolution: bool) -> pd.DataFrame:
    """
    Align two time series into a paired DataFrame.

    Logic:
      • Same resolution family (both aerosol or both standard):
            inner join on the datetime index.
      • One aerosol + one standard:
            unify_resolution=True  → resample aerosol to 1 h, then inner join.
            unify_resolution=False → nearest-match with ±30 min tolerance.
    """
    if is_aer1 == is_aer2:
        df = pd.concat([s1, s2], axis=1, join="inner").dropna()
        return df

    # One is aerosol, the other is standard (hourly)
    aer_s, std_s = (s1, s2) if is_aer1 else (s2, s1)

    if unify_resolution:
        aer_hourly = _resample_aerosol_hourly(aer_s)
        df = pd.concat([aer_hourly, std_s], axis=1, join="inner").dropna()
    else:
        df = _merge_nearest(aer_s, std_s, tolerance_min=30)

    # Preserve column order: s1 first, s2 second
    col_order = [s1.name, s2.name]
    return df[col_order] if set(col_order).issubset(df.columns) else df


def apply_time_filter(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Return rows whose index falls within [start, end] (inclusive)."""
    return df.loc[start:end]


# ============================================================
# STATISTICS
# ============================================================

def compute_regression(x: np.ndarray, y: np.ndarray) -> dict:
    """
    OLS linear regression + Pearson correlation.

    Returns a dict with: slope, intercept, r2, r, p, n,
                         equation (LaTeX string), p_str (formatted p-value).
    """
    if len(x) < 3:
        raise RuntimeError(
            f"Only {len(x)} paired records remain — at least 3 are required "
            "for a meaningful regression."
        )

    slope, intercept, r, p, _ = stats.linregress(x, y)
    r2  = r ** 2
    n   = len(x)

    sign    = "+" if intercept >= 0 else "-"
    abs_int = abs(intercept)
    eq      = f"$y = {slope:.3f}x {sign} {abs_int:.3f}$"

    if p < 0.001:
        p_str = "$p$ < 0.001"
    elif p < 0.01:
        p_str = f"$p$ = {p:.4f}"
    else:
        p_str = f"$p$ = {p:.3f}"

    return {
        "slope": slope, "intercept": intercept,
        "r2": r2, "r": r, "p": p,
        "n": n, "equation": eq, "p_str": p_str,
    }


def _build_legend_text(reg: dict) -> str:
    """Compose the multi-line annotation for the regression legend entry."""
    return "\n".join([
        reg["equation"],
        f"$R^2$ = {reg['r2']:.3f}",
        f"$n$ = {reg['n']}",
        f"$r$ = {reg['r']:.3f}",
        reg["p_str"],
    ])


def _choose_legend_loc(x: np.ndarray, y: np.ndarray) -> str:
    """
    Return the corner of the scatter plot with the fewest data points.
    Quadrants are defined relative to the median of each axis.
    """
    xm, ym = np.median(x), np.median(y)
    density = {
        "upper right": np.sum((x > xm) & (y > ym)),
        "upper left":  np.sum((x < xm) & (y > ym)),
        "lower right": np.sum((x > xm) & (y < ym)),
        "lower left":  np.sum((x < xm) & (y < ym)),
    }
    return min(density, key=density.get)


# ============================================================
# PLOTTING
# ============================================================

def _set_academic_style() -> None:
    """Configure matplotlib rcParams for a publication-ready figure."""
    plt.rcParams.update({
        "font.family":       "sans-serif",
        "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":         10,
        "axes.labelsize":    11,
        "axes.titlesize":    11,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "legend.fontsize":   9,
        "axes.linewidth":    0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.direction":   "in",
        "ytick.direction":   "in",
        "xtick.top":         True,
        "ytick.right":       True,
        "legend.framealpha": 0.88,
        "legend.edgecolor":  "0.65",
        "legend.fancybox":   False,
        "savefig.bbox":      "tight",
        "savefig.dpi":       DPI,
        "pdf.fonttype":      42,   # embed fonts in PDF/EPS
        "ps.fonttype":       42,
    })


def make_scatter_plot(df: pd.DataFrame,
                      col_x: str, col_y: str,
                      reg: dict,
                      output_path,
                      label_x: str = None,
                      label_y: str = None) -> None:
    """
    Draw scatter plot with regression line and annotated statistics legend.

    Parameters
    ----------
    df          : paired DataFrame with columns col_x and col_y
    col_x/col_y : variable names (used as axis labels)
    reg         : dict returned by compute_regression()
    output_path : file path string to save figure, or None to show interactively
    label_x     : override for the x-axis label (default: col_x)
    label_y     : override for the y-axis label (default: col_y)
    """
    x = df[col_x].values
    y = df[col_y].values

    fig, ax = plt.subplots(figsize=(4.5, 4.0))

    # Scatter points
    ax.scatter(x, y,
               s=18, alpha=0.60, linewidths=0.5, edgecolors='#3A7EBF', facecolors='white',
               zorder=2, label="_nolegend_")

    # Regression line
    x_fit  = np.linspace(x.min(), x.max(), 400)
    y_fit  = reg["slope"] * x_fit + reg["intercept"]
    ax.plot(x_fit, y_fit,
            color="#1A6DBB", linewidth=1.5, zorder=3, linestyle='--',
            label=_build_legend_text(reg))

    # Axis labels
    ax.set_xlabel(label_x if label_x else col_x)
    ax.set_ylabel(label_y if label_y else col_y)

    # Legend – placed in the least-crowded corner
    loc    = _choose_legend_loc(x, y)
    #loc = "upper right"  # fixed position for consistency
    legend = ax.legend(loc=loc, handlelength=1.4,
                       handletextpad=0.5, borderpad=0.75)
    legend.get_frame().set_linewidth(0.6)

    # Tick formatting: use scientific notation only for very large/small ranges
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="sci", axis="both", scilimits=(-3, 4))

    #ax.set_xscale("log")
    #ax.set_yscale("log")

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path)
        print(f"Figure saved → {output_path}")
    else:
        plt.show()

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    _set_academic_style()

    # 1. Load the two variables
    print(f"Loading '{COLUMN_X}' from: {DATASET_1_PATH}")
    s1, is_aer1 = load_series(DATASET_1_PATH, COLUMN_X)
    print(f"  → {len(s1)} valid records  |  aerosol dataset: {is_aer1}")

    print(f"Loading '{COLUMN_Y}' from: {DATASET_2_PATH}")
    s2, is_aer2 = load_series(DATASET_2_PATH, COLUMN_Y)
    print(f"  → {len(s2)} valid records  |  aerosol dataset: {is_aer2}")

    # 2. Merge (with optional resolution unification)
    if is_aer1 != is_aer2:
        mode = "resample to 1 h" if UNIFY_RESOLUTION else "nearest-match (±30 min)"
        print(f"Time resolution mismatch detected → {mode}")

    df = merge_series(s1, is_aer1, s2, is_aer2, UNIFY_RESOLUTION)
    print(f"Merged dataset: {len(df)} paired records")

    # 3. Optional time range filter
    if LIMIT_TIME:
        df = apply_time_filter(df, TIME_START, TIME_END)
        print(f"Time filter applied: {TIME_START} → {TIME_END}  "
              f"({len(df)} records remain)")

    if df.empty:
        raise RuntimeError(
            "No data remain after merging / filtering.\n"
            "Check that the datasets share an overlapping time period "
            "and that the column names and time range are correct."
        )

    # 4. Compute regression statistics
    x   = df[COLUMN_X].values
    y   = df[COLUMN_Y].values
    reg = compute_regression(x, y)

    print("\nRegression summary:")
    print(f"  Equation : {reg['equation']}")
    print(f"  R²       : {reg['r2']:.4f}")
    print(f"  r        : {reg['r']:.4f}")
    print(f"  p-value  : {reg['p']:.3e}")
    print(f"  n        : {reg['n']}")

    # 5. Plot
    make_scatter_plot(df, COLUMN_X, COLUMN_Y, reg, OUTPUT_PATH,
                      label_x=AXIS_LABEL_X, label_y=AXIS_LABEL_Y)


if __name__ == "__main__":
    main()
