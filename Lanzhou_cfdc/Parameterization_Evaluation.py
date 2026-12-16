from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter


# ============================================================
# 1. User Configuration
# ============================================================

@dataclass
class Configuration:
    """Main configuration for INP validation analysis."""

    # File paths
    input_file: Path = Path(r"D:\Coding\Data\Lanzhou_chemical\INP+ns+phys+chem.csv")
    output_dir: Path = Path(r"D:\Coding\master0_2025\Lanzhou_cfdc\parameterization\F27(1)")

    # CSV column names
    col_datetime: str = "Time"
    col_season: str = "Season"
    col_temp_inp: str = "T_INP(degC)"  # Actual activation temperature (averaged)
    col_temp_obs: str = "T_a(degC)"    # Observation temperature setting
    col_obs: str = "N_INP(#/L)"
    col_aerosol_n1: str = "N_1000-2500nm"
    col_aerosol_n0p5: str = "N_500-2500nm"

    # Data units (user must specify)
    unit_obs_inp: str = "#/L"           # Observed INP concentration unit
    unit_obs_aerosol: str = "#/cm3"     # Observed aerosol concentration unit
    unit_temperature: str = "degC"      # Temperature unit

    # Seasonal settings
    season_order: List[str] = None
    season_colors: Dict[str, str] = None

    # Plotting mode
    plot_seasonal: bool = True  # True: 4 seasonal subplots, False: 1 combined plot

    # Temperature range restriction
    restrict_to_published_t_range: bool = False  # If True, exclude records outside the scheme's valid temperature range

    # Time range restriction (optional)
    time_range: Optional[Tuple[str, str]] = ("2025-09-11", "2025-09-18")  # e.g., ("2025-09-11", "2025-09-18") or None for no restriction

    # Detection limit
    detection_limit: Optional[float] = None  # In observed INP unit

    # Active parameterization scheme
    active_scheme: str = "Chen2024"

    def __post_init__(self):
        if self.season_order is None:
            self.season_order = ["Winter", "Spring", "Summer", "Autumn"]
        if self.season_colors is None:
            self.season_colors = {
                "Winter": "#0072B2",
                "Spring": "#009E73",
                "Summer": "#D55E00",
                "Autumn": "#CC79A7",
            }

    def get_aerosol_column(self, variable: str) -> str:
        """Resolve a scheme's aerosol variable to the configured CSV column.

        Add a mapping here when supporting another aerosol size range.
        DataProcessor only uses the column required by the active scheme.
        """
        columns = {
            "n1": self.col_aerosol_n1,
            "n0p5": self.col_aerosol_n0p5,
        }
        if variable not in columns:
            raise ValueError(
                f"No CSV column configured for aerosol variable '{variable}'. "
                f"Available variables: {', '.join(sorted(columns))}"
            )
        return columns[variable]


# ============================================================
# 2. Unit Conversion System
# ============================================================

class UnitConverter:
    """Handles unit conversions for concentration and temperature.

    All unit strings are normalized (lowercase, stripped) before lookup,
    so "L^-1", "l-1", "#/L" variants are accepted via the alias table.
    """

    # Factors convert a value in the given unit to the base unit L^-1.
    CONCENTRATION_TO_PER_L = {
        "l^-1": 1.0, "l-1": 1.0, "per_l": 1.0, "#/l": 1.0, "l^-1 (std)": 1.0,
        "cm^-3": 1000.0, "cm-3": 1000.0, "#/cm3": 1000.0, "#/cm^3": 1000.0,
        "per_cm3": 1000.0,
        "m^-3": 0.001, "m-3": 0.001, "per_m3": 0.001,
    }

    TEMPERATURE_OFFSETS = {
        "degc": 0.0, "c": 0.0, "celsius": 0.0,
        "k": -273.15, "kelvin": -273.15,
    }

    @classmethod
    def _norm(cls, unit: str) -> str:
        return unit.strip().lower().replace(" ", "")

    @classmethod
    def concentration_to_per_l(cls, value, unit: str):
        key = cls._norm(unit)
        if key not in cls.CONCENTRATION_TO_PER_L:
            raise ValueError(
                f"Unknown concentration unit '{unit}'. "
                f"Supported: {sorted(set(cls.CONCENTRATION_TO_PER_L))}"
            )
        return np.asarray(value, dtype=float) * cls.CONCENTRATION_TO_PER_L[key]

    @classmethod
    def per_l_to_concentration(cls, value, unit: str):
        key = cls._norm(unit)
        if key not in cls.CONCENTRATION_TO_PER_L:
            raise ValueError(
                f"Unknown concentration unit '{unit}'. "
                f"Supported: {sorted(set(cls.CONCENTRATION_TO_PER_L))}"
            )
        return np.asarray(value, dtype=float) / cls.CONCENTRATION_TO_PER_L[key]

    @classmethod
    def temperature_to_degc(cls, value, unit: str):
        key = cls._norm(unit)
        if key not in cls.TEMPERATURE_OFFSETS:
            raise ValueError(
                f"Unknown temperature unit '{unit}'. "
                f"Supported: {sorted(cls.TEMPERATURE_OFFSETS)}"
            )
        return np.asarray(value, dtype=float) + cls.TEMPERATURE_OFFSETS[key]

    @classmethod
    def degc_to_temperature(cls, value, unit: str):
        key = cls._norm(unit)
        if key not in cls.TEMPERATURE_OFFSETS:
            raise ValueError(
                f"Unknown temperature unit '{unit}'. "
                f"Supported: {sorted(cls.TEMPERATURE_OFFSETS)}"
            )
        return np.asarray(value, dtype=float) - cls.TEMPERATURE_OFFSETS[key]

    @classmethod
    def convert_concentration(cls, value, from_unit: str, to_unit: str):
        """Convert a concentration between any two supported units."""
        if cls._norm(from_unit) == cls._norm(to_unit):
            return np.asarray(value, dtype=float)
        per_l = cls.concentration_to_per_l(value, from_unit)
        return cls.per_l_to_concentration(per_l, to_unit)

    @classmethod
    def convert_temperature(cls, value, from_unit: str, to_unit: str):
        """Convert a temperature between degC and K."""
        if cls._norm(from_unit) == cls._norm(to_unit):
            return np.asarray(value, dtype=float)
        degc = cls.temperature_to_degc(value, from_unit)
        return cls.degc_to_temperature(degc, to_unit)


# ============================================================
# 3. Parameterization Scheme Framework
# ============================================================

class ParameterizationScheme(ABC):
    """Abstract base class for INP parameterization schemes.

    To add a new scheme:
      1. Subclass ParameterizationScheme.
      2. Implement `predict` and declare its aerosol_variable, aerosol_unit,
         temperature_unit, inp_unit, and valid_t_range. Map a new aerosol
         variable to a CSV column in Configuration.get_aerosol_column.
      3. Register it in SCHEME_REGISTRY below.
    The pipeline converts the user's data units to the scheme's units
    automatically, and converts the prediction back to the user's
    observation unit for validation.
    """

    #: Canonical name used in Configuration.active_scheme
    name: str = "base"

    #: Aerosol variable mapped to a CSV column by Configuration
    aerosol_variable: str = "n1"

    #: Unit the scheme expects for its aerosol concentration (e.g. "cm^-3")
    aerosol_unit: str = "cm^-3"

    #: Unit the scheme expects for temperature (e.g. "degC")
    temperature_unit: str = "degC"

    #: Unit the scheme returns for INP concentration (e.g. "L^-1")
    inp_unit: str = "L^-1"

    #: Valid (published) temperature range in the scheme's unit
    valid_t_range: Tuple[float, float] = (-np.inf, np.inf)

    #: Short reference for captions / notes
    reference: str = ""

    @abstractmethod
    def predict(self, temperature, aerosol_number):
        """Predict INP concentration (in self.inp_unit).

        Parameters
        ----------
        temperature : array-like
            Activation temperature in self.temperature_unit.
        aerosol_number : array-like
            Concentration for self.aerosol_variable in self.aerosol_unit.
            The pipeline supplies this as the second positional argument.
        """
        raise NotImplementedError

    def describe(self) -> str:
        return (
            f"Scheme: {self.name} ({self.reference})\n"
            f"  aerosol input: {self.aerosol_variable}\n"
            f"  aerosol unit:  {self.aerosol_unit}\n"
            f"  temperature:   {self.temperature_unit}\n"
            f"  output unit:  {self.inp_unit}\n"
            f"  valid T range: {self.valid_t_range[0]:g} to "
            f"{self.valid_t_range[1]:g} {self.temperature_unit}\n"
        )


class Chen2024Scheme(ParameterizationScheme):
    """Chen et al. (2024; Table 1) n1.0- and temperature-based scheme.

    n_IN = n1^(-1.835e-5 * (-T_C) + 0.0294)
           * exp(0.6532 * (-T_C) - 12.51)

    Fixed published coefficients; no refitting.
    """

    name = "Chen2024"
    aerosol_variable = "n1"
    aerosol_unit = "cm^-3"
    temperature_unit = "degC"
    inp_unit = "L^-1"
    valid_t_range = (-21.0, -7.0)
    reference = "Chen et al. (2024), Table 1"

    def predict(self, temperature, n1p0):
        temperature = np.asarray(temperature, dtype=float)
        n1p0 = np.asarray(n1p0, dtype=float)

        exponent = -1.835e-5 * (-temperature) + 0.0294
        return (
            np.power(n1p0, exponent)
            * np.exp(0.6532 * (-temperature) - 12.51)
        )


class DeMott2015Scheme(ParameterizationScheme):
    """DeMott et al. (2015; Eq.2) n0.5- and temperature-based scheme.

        N_INP = 1.0 * n0.5^1.25 * exp(0.46 * (273.16 - T_K) - 11.6)
    
    Fixed published coefficients; no refitting.
    """

    name = "DeMott2015"
    aerosol_variable = "n0p5"
    aerosol_unit = "cm^-3"  # Published aerosol input is in standard cm^-3.
    temperature_unit = "kelvin"
    inp_unit = "L^-1"
    valid_t_range = (238, 252)
    reference = "DeMott et al. (2015) - Eq.2"

    def predict(self, temperature, n0p5):
        temperature = np.asarray(temperature, dtype=float)
        n0p5 = np.asarray(n0p5, dtype=float)
        return (1.0 * np.power(n0p5, 1.25) * np.exp(0.46 * (273.16 - temperature) - 11.6))


class Chen2026Scheme(ParameterizationScheme):
    """Chen et al. (2026) n1.0- and temperature-based scheme.

    n_IN = 0.0007 * (273.16 - T_K)^2.6168
           * n1^(0.0934 * (273.16 - T_K) - 1.6206)

    Fixed published coefficients; no refitting.
    """

    name = "Chen2026"
    aerosol_variable = "n1"
    aerosol_unit = "cm^-3"
    temperature_unit = "kelvin"
    inp_unit = "L^-1"
    valid_t_range = (238.15, 258.15)
    reference = "Chen et al. (2026), Eq.S11 and Table S3"

    def predict(self, temperature, n1p0):
        temperature = np.asarray(temperature, dtype=float)
        n1p0 = np.asarray(n1p0, dtype=float)

        exponent = 0.0934 * (273.16 - temperature) - 1.6206
        return (
            0.0007 * (273.16 - temperature) ** 2.6168
            * np.power(n1p0, exponent)
        )


class LocalSchemeN0p5(ParameterizationScheme):
    """Local scheme for n0.5- and temperature-based INP prediction.

    N_INP = cf * n0.5^(0.108* (273.16 - T_K) - 1.937) * exp(0.187 * (273.16 - T_K) - 3.580)

    Local data; refitted from DeMott2015 coefficients.
    """

    name = "LocalSchemeN0p5"
    aerosol_variable = "n0p5"
    aerosol_unit = "cm^-3"
    temperature_unit = "kelvin"
    inp_unit = "L^-1"
    valid_t_range = (238.15, 253.15)
    reference = "Local Scheme (N0.5) - refitted from DeMott2015 coefficients"

    def predict(self, temperature, n0p5):
        temperature = np.asarray(temperature, dtype=float)
        n0p5 = np.asarray(n0p5, dtype=float)

        exponent = 0.108 * (273.16 - temperature) - 1.937
        return (
            1 * np.power(n0p5, exponent)
            * np.exp(0.187 * (273.16 - temperature) - 3.580)
        )


class LocalSchemeN1(ParameterizationScheme):
    """Local scheme for n1.0- and temperature-based INP prediction.

    N_INP = cf * n1^(0.0642 * (273.16 - T_K) - 1.124) * exp(0.303 * (273.16 - T_K) - 5.560)

    Local data; refitted from Chen2026 coefficients; Changed n0.5 to n1.0.
    """

    name = "LocalSchemeN1"
    aerosol_variable = "n1"
    aerosol_unit = "cm^-3"
    temperature_unit = "kelvin"
    inp_unit = "L^-1"
    valid_t_range = (238.15, 258.15)
    reference = "Local Scheme (N1) - refitted from Chen2026 coefficients"

    def predict(self, temperature, n1p0):
        temperature = np.asarray(temperature, dtype=float)
        n1p0 = np.asarray(n1p0, dtype=float)

        exponent = 0.0642 * (273.16 - temperature) - 1.124
        return (
            1 * np.power(n1p0, exponent)
            * np.exp(0.303 * (273.16 - temperature) - 5.560)
        )


# Registry: add new schemes here to make them selectable.
SCHEME_REGISTRY: Dict[str, ParameterizationScheme] = {
    Chen2024Scheme.name: Chen2024Scheme(),
    DeMott2015Scheme.name: DeMott2015Scheme(),
    Chen2026Scheme.name: Chen2026Scheme(),
    LocalSchemeN0p5.name: LocalSchemeN0p5(),
    LocalSchemeN1.name: LocalSchemeN1(),
}


def get_scheme(name: str) -> ParameterizationScheme:
    if name not in SCHEME_REGISTRY:
        available = ", ".join(sorted(SCHEME_REGISTRY))
        raise ValueError(
            f"Unknown scheme '{name}'. Available: {available}"
        )
    return SCHEME_REGISTRY[name]


# ============================================================
# 4. Validation Metrics (log-space)
# ============================================================

def calculate_metrics(observed, predicted):
    """Calculate validation metrics in natural-log space.

    R² follows Eq. S12; can be negative for independent validation.
    RMSE is dimensionless (calculated in ln space).
    FAC5 is the percentage within a factor of 5.
    """
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = (
        np.isfinite(observed)
        & np.isfinite(predicted)
        & (observed > 0)
        & (predicted > 0)
    )

    obs_valid = observed[valid]
    pred_valid = predicted[valid]
    n = len(obs_valid)

    if n == 0:
        return {
            "N": 0,
            "R2_ln": np.nan,
            "RMSE_ln": np.nan,
            "FAC5_percent": np.nan,
        }

    log_obs = np.log(obs_valid)
    log_pred = np.log(pred_valid)
    residual = log_pred - log_obs

    sse = np.sum(residual ** 2)
    sst = np.sum((log_obs - np.mean(log_obs)) ** 2)

    r2 = 1.0 - sse / sst if n >= 2 and sst > 0 else np.nan
    rmse = np.sqrt(np.mean(residual ** 2))
    fac5 = 100.0 * np.mean(np.abs(residual) <= np.log(5.0))

    return {
        "N": int(n),
        "R2_ln": float(r2),
        "RMSE_ln": float(rmse),
        "FAC5_percent": float(fac5),
    }


# ============================================================
# 5. Data Loading and Validation
# ============================================================

class DataProcessor:
    """Handles data loading, unit conversion, screening, and prediction."""

    def __init__(self, config: Configuration, scheme: ParameterizationScheme):
        self.config = config
        self.scheme = scheme
        self.aerosol_column = config.get_aerosol_column(scheme.aerosol_variable)

    def load_and_process(self):
        """Load data, convert units, screen records, and generate predictions."""
        print(f"\n{'='*60}")
        print(f"Active scheme: {self.scheme.name}")
        print(f"{'='*60}")
        print(self.scheme.describe())

        # Load raw data
        data = pd.read_csv(self.config.input_file)

        if self.config.time_range is not None:
            start, end = self.config.time_range
            if self.config.col_datetime not in data.columns:
                raise ValueError("Time range filtering requested but 'Date' column is missing.")
            data[self.config.col_datetime] = pd.to_datetime(data[self.config.col_datetime], errors="coerce")
            mask = data[self.config.col_datetime].between(pd.to_datetime(start), pd.to_datetime(end))
            data = data.loc[mask].copy()
            print(f"Filtered to time range {start} to {end}: {len(data)} records remain.")

        # Only require and screen the aerosol input used by this scheme.
        numeric_cols = [
            self.config.col_temp_inp,
            self.config.col_temp_obs,
            self.config.col_obs,
            self.aerosol_column,
        ]
        required = [self.config.col_season, *numeric_cols]
        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(
                f"Missing required columns for scheme '{self.scheme.name}': {missing}"
            )

        # Convert numeric columns
        for col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        # Unit conversions
        print("\nUnit conversions:")
        print(f"  User INP unit:     {self.config.unit_obs_inp}")
        print(f"  User aerosol unit: {self.config.unit_obs_aerosol}")
        print(f"  User temperature:  {self.config.unit_temperature}")
        print(f"  Aerosol input:     {self.scheme.aerosol_variable} "
              f"from '{self.aerosol_column}'")
        print(f"  Scheme expects:    {self.scheme.aerosol_unit} (aerosol), "
              f"{self.scheme.temperature_unit} (temp), "
              f"{self.scheme.inp_unit} (output)")

        # Convert observed INP to standard L^-1
        data["N_INP_per_L"] = UnitConverter.concentration_to_per_l(
            data[self.config.col_obs], self.config.unit_obs_inp
        )

        # Convert aerosol to scheme's unit
        data["aerosol_scheme_unit"] = UnitConverter.convert_concentration(
            data[self.aerosol_column],
            self.config.unit_obs_aerosol,
            self.scheme.aerosol_unit,
        )

        # Convert temperature to scheme's unit
        data["T_scheme_unit"] = UnitConverter.convert_temperature(
            data[self.config.col_temp_inp],
            self.config.unit_temperature,
            self.scheme.temperature_unit,
        )

        # Screen records
        reason = pd.Series("", index=data.index, dtype="object")

        def flag(mask, message):
            reason.loc[mask & reason.eq("")] = message

        flag(data[self.config.col_season].isna(), "Missing or unrecognized season")

        finite = np.isfinite(data[numeric_cols]).all(axis=1)
        flag(~finite, "Missing or non-finite numerical value")

        flag(data["aerosol_scheme_unit"] <= 0, "Non-positive aerosol concentration")
        flag(data["N_INP_per_L"] <= 0, "Non-positive observed INP concentration")

        if self.config.restrict_to_published_t_range:
            t_min, t_max = self.scheme.valid_t_range
            flag(
                ~data["T_scheme_unit"].between(t_min, t_max),
                f"Outside published temperature range [{t_min}, {t_max}] "
                f"{self.scheme.temperature_unit}",
            )

        if self.config.detection_limit is not None:
            limit_per_l = UnitConverter.concentration_to_per_l(
                self.config.detection_limit, self.config.unit_obs_inp
            )
            flag(
                data["N_INP_per_L"] < limit_per_l,
                f"Below detection limit ({self.config.detection_limit} "
                f"{self.config.unit_obs_inp})",
            )

        excluded = data.loc[reason.ne("")].copy()
        excluded["exclusion_reason"] = reason.loc[reason.ne("")]

        valid = data.loc[reason.eq("")].copy()

        if valid.empty:
            raise ValueError("No valid observations remain after screening.")

        # Generate predictions (in scheme's output unit)
        pred_scheme_unit = self.scheme.predict(
            valid["T_scheme_unit"], valid["aerosol_scheme_unit"]
        )

        # Convert prediction to standard L^-1 for comparison with obs
        valid["INP_pred_per_L"] = UnitConverter.convert_concentration(
            pred_scheme_unit, self.scheme.inp_unit, "L^-1"
        )

        # Check prediction validity
        good_pred = (
            np.isfinite(valid["INP_pred_per_L"])
            & (valid["INP_pred_per_L"] > 0)
        )

        if not good_pred.all():
            bad = valid.loc[~good_pred].copy()
            bad["exclusion_reason"] = "Non-finite or non-positive prediction"
            excluded = pd.concat([excluded, bad], ignore_index=True)
            valid = valid.loc[good_pred].copy()

        if valid.empty:
            raise ValueError("No valid predictions remain.")

        print(f"\nData screening summary:")
        print(f"  Input records:    {len(data)}")
        print(f"  Retained records: {len(valid)}")
        print(f"  Excluded records: {len(excluded)}")

        if len(excluded):
            print("\nExclusion reasons:")
            print(excluded["exclusion_reason"].value_counts().to_string())

        return valid, excluded


# ============================================================
# 6. Visualization
# ============================================================

class ValidationPlotter:
    """Handles plotting of validation results."""

    def __init__(self, config: Configuration):
        self.config = config
        self._setup_plotting_style()

    def _setup_plotting_style(self):
        """Configure matplotlib for publication-quality output."""
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        })

    def _get_temperature_colormap(self, data):
        """Create a colormap for different observation temperatures (T_a).

        Returns a mapping from each unique T_a value to a color.
        """
        unique_temps = sorted(data[self.config.col_temp_obs].unique())

        # Use a perceptually uniform colormap
        if len(unique_temps) <= 10:
            cmap = plt.cm.viridis
        else:
            cmap = plt.cm.turbo

        # Map temperatures to colors
        temp_to_color = {}
        for i, temp in enumerate(unique_temps):
            temp_to_color[temp] = cmap(i / max(len(unique_temps) - 1, 1))

        return temp_to_color, unique_temps

    def plot_combined(self, data, metrics, output_dir: Path):
        """Plot all data in a single figure with colors by observation temperature."""
        fig, ax = plt.subplots(figsize=(5.5, 5.0))

        # Get axis limits
        all_values = data[["N_INP_per_L", "INP_pred_per_L"]].to_numpy().ravel()
        lower = 10.0 ** np.floor(np.log10(all_values.min()))
        upper = 10.0 ** np.ceil(np.log10(all_values.max()))
        if upper <= lower:
            upper = lower * 10.0

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")

        reference_x = np.logspace(np.log10(lower), np.log10(upper), 300)

        # Reference lines
        ax.plot(reference_x, reference_x / 5.0,
                color="0.5", linestyle="--", linewidth=1.0, zorder=1)
        ax.plot(reference_x, reference_x,
                color="black", linestyle="--", linewidth=1.1, zorder=1)
        ax.plot(reference_x, reference_x * 5.0,
                color="0.5", linestyle="--", linewidth=1.0, zorder=1)

        # Get temperature colormap
        temp_to_color, unique_temps = self._get_temperature_colormap(data)

        # Scatter points colored by observation temperature
        for temp in unique_temps:
            subset = data[data[self.config.col_temp_obs] == temp]
            if len(subset) > 0:
                ax.scatter(
                    subset["N_INP_per_L"],
                    subset["INP_pred_per_L"],
                    s=19,
                    color=temp_to_color[temp],
                    alpha=0.6,
                    edgecolors="none",
                    rasterized=True,
                    label=f"{temp:.1f}°C",
                    zorder=2,
                )

        # Overall metrics
        overall_metrics = calculate_metrics(data["N_INP_per_L"], data["INP_pred_per_L"])

        r2_text = (f"{overall_metrics['R2_ln']:.2f}"
                   if np.isfinite(overall_metrics["R2_ln"]) else "NA")

        metrics_text = (
            f"$N$ = {int(overall_metrics['N'])}\n"
            f"$R^2_{{\\ln}}$ = {r2_text}\n"
            f"RMSE$_{{\\ln}}$ = {overall_metrics['RMSE_ln']:.2f}\n"
            f"FAC5 = {overall_metrics['FAC5_percent']:.1f}%"
        )

        ax.text(
            0.04, 0.96, metrics_text,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none",
                  "alpha": 0.85, "pad": 3},
            zorder=3,
        )

        # Axis formatting
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())

        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.grid(which="major", color="0.92", linewidth=0.5)

        ax.set_xlabel(r"Observed INP concentration (L$^{-1}$)")
        ax.set_ylabel(r"Predicted INP concentration (L$^{-1}$)")

        # Legend for temperature colors
        ax.legend(
            title=f"$T_{{obs}}$ ({self.config.unit_temperature})",
            loc="lower right",
            frameon=True,
            framealpha=0.9,
            ncol=2 if len(unique_temps) > 6 else 1,
        )

        fig.tight_layout()
        fig.savefig(output_dir / "combined_inp_validation.pdf")
        fig.savefig(output_dir / "combined_inp_validation.png", dpi=600)
        plt.close(fig)

    def plot_seasonal(self, data, metrics, output_dir: Path):
        """Plot data in 4 seasonal subplots with colors by observation temperature."""
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.6),
                                 sharex=True, sharey=True)

        # Get axis limits
        all_values = data[["N_INP_per_L", "INP_pred_per_L"]].to_numpy().ravel()
        lower = 10.0 ** np.floor(np.log10(all_values.min()))
        upper = 10.0 ** np.ceil(np.log10(all_values.max()))
        if upper <= lower:
            upper = lower * 10.0

        reference_x = np.logspace(np.log10(lower), np.log10(upper), 300)

        # Get temperature colormap (global across all seasons)
        temp_to_color, unique_temps = self._get_temperature_colormap(data)

        for panel, (ax, season) in enumerate(zip(axes.flat, self.config.season_order)):
            subset = data[data[self.config.col_season] == season]
            result = metrics.loc[season]

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_aspect("equal", adjustable="box")

            # Reference lines
            ax.plot(reference_x, reference_x / 5.0,
                    color="0.5", linestyle="--", linewidth=1.0, zorder=1)
            ax.plot(reference_x, reference_x,
                    color="black", linestyle="--", linewidth=1.1, zorder=1)
            ax.plot(reference_x, reference_x * 5.0,
                    color="0.5", linestyle="--", linewidth=1.0, zorder=1)

            # Scatter points by temperature
            for temp in unique_temps:
                temp_subset = subset[subset[self.config.col_temp_obs] == temp]
                if len(temp_subset) > 0:
                    ax.scatter(
                        temp_subset["N_INP_per_L"],
                        temp_subset["INP_pred_per_L"],
                        s=19,
                        color=temp_to_color[temp],
                        alpha=0.6,
                        edgecolors="none",
                        rasterized=True,
                        zorder=2,
                    )

            ax.set_title(f"({chr(97 + panel)}) {season}", loc="left")

            if len(subset):
                r2_text = (f"{result['R2_ln']:.2f}"
                           if np.isfinite(result["R2_ln"]) else "NA")

                metrics_text = (
                    f"$N$ = {int(result['N'])}\n"
                    f"$R^2_{{\\ln}}$ = {r2_text}\n"
                    f"RMSE$_{{\\ln}}$ = {result['RMSE_ln']:.2f}\n"
                    f"FAC5 = {result['FAC5_percent']:.1f}%"
                )

                ax.text(
                    0.04, 0.96, metrics_text,
                    transform=ax.transAxes,
                    ha="left", va="top",
                    fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none",
                          "alpha": 0.85, "pad": 3},
                    zorder=3,
                )
            else:
                ax.text(0.5, 0.5, "No valid data",
                        transform=ax.transAxes,
                        ha="center", va="center")

            # Axis formatting
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())

            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.grid(which="major", color="0.92", linewidth=0.5)

        # Axis labels
        for ax in axes[-1, :]:
            ax.set_xlabel(r"Observed INP concentration (L$^{-1}$)")

        for ax in axes[:, 0]:
            ax.set_ylabel(r"Predicted INP concentration (L$^{-1}$)")

        # Legend for reference lines
        legend_handles = [
            Line2D([0], [0], color="black", linestyle="--",
                   label="Predicted : observed = 1 : 1"),
            Line2D([0], [0], color="0.5", linestyle="--",
                   label="Predicted : observed = 1 : 5 and 5 : 1"),
        ]

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=2,
            frameon=False,
        )

        fig.subplots_adjust(
            left=0.11, right=0.98,
            bottom=0.14, top=0.96,
            wspace=0.10, hspace=0.18,
        )

        fig.savefig(output_dir / "seasonal_inp_validation.pdf")
        fig.savefig(output_dir / "seasonal_inp_validation.png", dpi=600)
        plt.close(fig)

    def plot(self, data, metrics, output_dir: Path):
        """Dispatch to seasonal (4 subplots) or combined (1 plot) mode."""
        if self.config.plot_seasonal:
            self.plot_seasonal(data, metrics, output_dir)
        else:
            self.plot_combined(data, metrics, output_dir)


# ============================================================
# 7. Main Workflow
# ============================================================

def compute_seasonal_metrics(data: pd.DataFrame, config: Configuration) -> pd.DataFrame:
    """Compute validation metrics per season."""
    rows = []
    for season in config.season_order:
        subset = data[data[config.col_season] == season]
        result = calculate_metrics(subset["N_INP_per_L"], subset["INP_pred_per_L"])
        rows.append({"season": season, **result})

    # Add overall row
    overall = calculate_metrics(data["N_INP_per_L"], data["INP_pred_per_L"])
    rows.append({"season": "All", **overall})

    return pd.DataFrame(rows).set_index("season")

def main(config: Optional[Configuration] = None):
    if config is None:
        config = Configuration()

    config.output_dir.mkdir(parents=True, exist_ok=True)

    # Select parameterization scheme (switchable for cross-validation)
    scheme = get_scheme(config.active_scheme)

    # Load, convert units, screen, and predict
    processor = DataProcessor(config, scheme)
    data, excluded = processor.load_and_process()

    # Compute metrics
    metrics = compute_seasonal_metrics(data, config)

    print("\nValidation metrics:")
    print(metrics.to_string(float_format=lambda x: f"{x:.3f}"))

    # Save outputs
    data.to_csv(config.output_dir / "paired_predictions.csv", index=False)
    excluded.to_csv(config.output_dir / "excluded_records.csv", index=False)
    metrics.to_csv(config.output_dir / "seasonal_metrics.csv")

    # Plot (seasonal or combined depending on config)
    plotter = ValidationPlotter(config)
    plotter.plot(data, metrics, config.output_dir)

    (config.output_dir / "implementation_notes.txt").write_text(
        f"Scheme: {scheme.name} ({scheme.reference})\n"
        f"Aerosol variable: {scheme.aerosol_variable}\n"
        f"Aerosol CSV column: {processor.aerosol_column}\n"
        f"Aerosol input unit: {scheme.aerosol_unit}\n"
        "Converted aerosol column: aerosol_scheme_unit\n"
        f"Temperature unit: {scheme.temperature_unit}\n"
        f"Output unit: {scheme.inp_unit}\n"
        f"User data units: INP={config.unit_obs_inp}, "
        f"aerosol={config.unit_obs_aerosol}, "
        f"temperature={config.unit_temperature}\n"
        "All unit conversions are performed automatically by the "
        "UnitConverter class.\n"
        "All coefficients were fixed; no seasonal refitting was done.\n",
        encoding="utf-8",
    )

    print(f"\nOutputs saved to: {config.output_dir.resolve()}")


if __name__ == "__main__":
    # Example: run multiple schemes for cross-comparison
    cfg = Configuration(active_scheme="LocalSchemeN1",
                        plot_seasonal=False)
    
    main(cfg)  # Default: Chen2024

    # To validate with a different scheme, change active_scheme:
    #   cfg = Configuration(active_scheme="DeMott2015",
    #                       plot_seasonal=False)
    #   main(cfg)
