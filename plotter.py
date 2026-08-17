#!/usr/bin/env python3
"""
sim_plotter.py
==============
A general-purpose plotting tool for CSV output from CFD/FEA simulations
(COMSOL Multiphysics, OpenFOAM postProcessing, or any other tool that
exports tabular results).

It auto-detects the file format, classifies columns (time, spatial
coordinates, temperature, velocity, pressure, turbulence quantities,
residuals, etc.), then either:

  1. Interactively asks you what you want to plot, or
  2. Auto-generates a sensible default set of plots for heat-transfer /
     fluid-flow data (contours, streamlines, cut-lines, time histories,
     residual convergence).

USAGE
-----
    python sim_plotter.py data.csv                 # interactive mode
    python sim_plotter.py data.csv --auto           # auto-generate everything sensible
    python sim_plotter.py data.csv --auto --outdir plots --format png
    python sim_plotter.py *.csv --auto              # batch multiple files

Dependencies: pandas, numpy, matplotlib, scipy (all standard for a
scientific-Python setup; scipy is only needed for contour/streamline
interpolation of scattered data).
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe default for headless/script use; interactive
                        # backends still show windows fine if available.
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# 1. FILE LOADING
# --------------------------------------------------------------------------- #

def smart_read_csv(path: str) -> tuple[pd.DataFrame, str]:
    """
    Load a CSV that could come from COMSOL, OpenFOAM postProcessing, or a
    plain CSV export. Returns (dataframe, detected_source_label).

    COMSOL exports: several leading lines start with '%' (metadata), and
    the LAST '%' line usually holds the real column headers, often with
    units in parentheses, e.g. '% x (m), y (m), T (K)'.

    OpenFOAM postProcessing files (residuals, probes, forces, etc.):
    tab/space-separated, header line(s) start with '#', e.g.
    '# Time  Ux  Uy  Uz  p'.

    Anything else: treated as a standard CSV with a normal header row.
    """
    with open(path, "r", errors="replace") as f:
        raw_lines = f.readlines()

    comsol_header_lines = [l for l in raw_lines if l.lstrip().startswith("%")]
    openfoam_header_lines = [l for l in raw_lines if l.lstrip().startswith("#")]

    # ---- COMSOL style ----
    if comsol_header_lines and len(comsol_header_lines) < len(raw_lines):
        header_line = comsol_header_lines[-1].lstrip("%").strip()
        col_names = _split_flexibly(header_line)
        data_lines = [l for l in raw_lines if not l.lstrip().startswith("%")]
        df = pd.read_csv(io.StringIO("".join(data_lines)), header=None, sep=None,
                          engine="python")
        if len(col_names) == df.shape[1]:
            df.columns = col_names
        return _coerce_numeric(df), "COMSOL"

    # ---- OpenFOAM postProcessing style ----
    if openfoam_header_lines:
        header_line = openfoam_header_lines[-1].lstrip("#").strip()
        col_names = _split_flexibly(header_line)
        data_lines = [l for l in raw_lines if not l.lstrip().startswith("#") and l.strip()]
        df = pd.read_csv(io.StringIO("".join(data_lines)), header=None,
                          sep=r"\s+", engine="python")
        if len(col_names) == df.shape[1]:
            df.columns = col_names
        else:
            df.columns = [f"col{i}" for i in range(df.shape[1])]
        return _coerce_numeric(df), "OpenFOAM"

    # ---- Plain CSV ----
    df = pd.read_csv(path, sep=None, engine="python")
    return _coerce_numeric(df), "generic CSV"


def _split_flexibly(header_line: str) -> list[str]:
    """Split a header line on commas if present, else on whitespace/tabs."""
    if "," in header_line:
        parts = [p.strip() for p in header_line.split(",")]
    else:
        parts = [p.strip() for p in re.split(r"\s{1,}", header_line) if p.strip()]
    return parts


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Try to convert every column to numeric; leave non-numeric ones alone."""
    for c in df.columns:
        converted = pd.to_numeric(df[c], errors="coerce")
        # only replace the column if conversion didn't wipe out real data
        # (i.e. it wasn't actually a text column)
        if converted.notna().sum() >= df[c].notna().sum() * 0.9:
            df[c] = converted
    return df


# --------------------------------------------------------------------------- #
# 2. COLUMN CLASSIFICATION
# --------------------------------------------------------------------------- #

# keyword -> category, checked case-insensitively against column names
_KEYWORD_MAP = {
    "time": ["time", "^t$"],
    "x_coord": [r"^x$", r"^x\s*\(", "x-coordinate", "arc.?length", "position"],
    "y_coord": [r"^y$", r"^y\s*\("],
    "z_coord": [r"^z$", r"^z\s*\("],
    "temperature": ["temp", r"^t\s*\(", r"^t$"],
    "pressure": [r"^p$", r"^p\s*\(", "pressure"],
    "velocity_mag": ["velocity magnitude", "speed", r"\|u\|", "u magnitude"],
    "velocity_x": [r"^u$", r"^u\s*\(", r"^ux$", r"u\.x", r"u_x", "velocity.*x", "vx"],
    "velocity_y": [r"^v$", r"^v\s*\(", r"^uy$", r"u\.y", r"u_y", "velocity.*y", "vy"],
    "velocity_z": [r"^w$", r"^w\s*\(", r"^uz$", r"u\.z", r"u_z", "velocity.*z", "vz"],
    "heat_flux": ["heat flux", r"\bq\b"],
    "turbulence_k": [r"^k$", "turbulent kinetic"],
    "turbulence_eps": ["epsilon", "dissipation"],
    "turbulence_omega": ["omega"],
    "viscosity": ["nut", "viscosity"],
    "residual": ["residual", "initial", "final"],
    "density": ["density", "rho"],
}

_COMPILED_MAP = {cat: [re.compile(pat, re.IGNORECASE) for pat in pats]
                  for cat, pats in _KEYWORD_MAP.items()}


def classify_columns(df: pd.DataFrame) -> dict[str, str]:
    """Return {column_name: category}. Category is 'unknown' if unmatched."""
    result = {}
    for col in df.columns:
        label = str(col)
        matched = "unknown"
        for cat, patterns in _COMPILED_MAP.items():
            if any(p.search(label) for p in patterns):
                matched = cat
                break
        # only keep numeric columns as classified data
        if pd.api.types.is_numeric_dtype(df[col]):
            result[col] = matched
        else:
            result[col] = "non_numeric"
    return result


def _cols_of(classification: dict[str, str], category: str) -> list[str]:
    return [c for c, cat in classification.items() if cat == category]


# --------------------------------------------------------------------------- #
# 3. PLOT FUNCTIONS
# --------------------------------------------------------------------------- #

@dataclass
class PlotContext:
    df: pd.DataFrame
    classification: dict
    source_label: str
    outdir: str
    fmt: str
    saved_files: list = field(default_factory=list)

    def savefig(self, fig, name: str):
        os.makedirs(self.outdir, exist_ok=True)
        safe = re.sub(r"[^\w\-.]", "_", name)
        path = os.path.join(self.outdir, f"{safe}.{self.fmt}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        self.saved_files.append(path)
        print(f"  -> saved {path}")


def plot_time_series(ctx: PlotContext, y_cols: list[str], x_col: str | None = None):
    df = ctx.df
    x_col = x_col or (_cols_of(ctx.classification, "time")[0]
                       if _cols_of(ctx.classification, "time") else df.columns[0])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for y in y_cols:
        ax.plot(df[x_col], df[y], label=str(y), linewidth=1.5)
    ax.set_xlabel(str(x_col))
    ax.set_ylabel("value")
    ax.set_title(f"Time history — {ctx.source_label}")
    ax.grid(alpha=0.3)
    if len(y_cols) > 1:
        ax.legend()
    ctx.savefig(fig, f"time_series_{'_'.join(map(str, y_cols))}")


def plot_spatial_profile(ctx: PlotContext, y_col: str, x_col: str):
    df = ctx.df.sort_values(by=x_col)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df[x_col], df[y_col], marker="o", markersize=3, linewidth=1.2)
    ax.set_xlabel(str(x_col))
    ax.set_ylabel(str(y_col))
    ax.set_title(f"Cut-line profile: {y_col} vs {x_col}")
    ax.grid(alpha=0.3)
    ctx.savefig(fig, f"profile_{y_col}_vs_{x_col}")


def plot_xy(ctx: PlotContext, x_col: str, y_col: str, kind: str = "scatter"):
    df = ctx.df
    fig, ax = plt.subplots(figsize=(6.5, 5))
    if kind == "scatter":
        ax.scatter(df[x_col], df[y_col], s=10, alpha=0.7)
    else:
        ax.plot(df[x_col], df[y_col], linewidth=1.2)
    ax.set_xlabel(str(x_col))
    ax.set_ylabel(str(y_col))
    ax.set_title(f"{y_col} vs {x_col}")
    ax.grid(alpha=0.3)
    ctx.savefig(fig, f"xy_{y_col}_vs_{x_col}")


def plot_contour(ctx: PlotContext, x_col: str, y_col: str, value_col: str, filled: bool = True):
    from scipy.interpolate import griddata
    df = ctx.df.dropna(subset=[x_col, y_col, value_col])
    x, y, z = df[x_col].values, df[y_col].values, df[value_col].values

    xi = np.linspace(x.min(), x.max(), 200)
    yi = np.linspace(y.min(), y.max(), 200)
    XI, YI = np.meshgrid(xi, yi)
    ZI = griddata((x, y), z, (XI, YI), method="cubic")
    # fill any NaNs from cubic extrapolation gaps with nearest-neighbor
    if np.isnan(ZI).any():
        ZI_nearest = griddata((x, y), z, (XI, YI), method="nearest")
        ZI = np.where(np.isnan(ZI), ZI_nearest, ZI)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    if filled:
        cs = ax.contourf(XI, YI, ZI, levels=30, cmap="turbo")
    else:
        cs = ax.contour(XI, YI, ZI, levels=20, cmap="turbo")
    fig.colorbar(cs, ax=ax, label=str(value_col))
    ax.set_xlabel(str(x_col))
    ax.set_ylabel(str(y_col))
    ax.set_title(f"Contour of {value_col}")
    ax.set_aspect("equal", adjustable="box")
    ctx.savefig(fig, f"contour_{value_col}")


def plot_vector_field(ctx: PlotContext, x_col: str, y_col: str,
                       u_col: str, v_col: str, streamlines: bool = True):
    from scipy.interpolate import griddata
    df = ctx.df.dropna(subset=[x_col, y_col, u_col, v_col])
    x, y = df[x_col].values, df[y_col].values
    u, v = df[u_col].values, df[v_col].values

    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)
    XI, YI = np.meshgrid(xi, yi)
    UI = griddata((x, y), u, (XI, YI), method="cubic")
    VI = griddata((x, y), v, (XI, YI), method="cubic")
    UI = np.nan_to_num(UI, nan=0.0)
    VI = np.nan_to_num(VI, nan=0.0)
    speed = np.sqrt(UI**2 + VI**2)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    if streamlines:
        strm = ax.streamplot(XI, YI, UI, VI, color=speed, cmap="viridis", density=1.3)
        fig.colorbar(strm.lines, ax=ax, label="velocity magnitude")
        title = "Streamlines"
    else:
        skip = max(1, len(xi) // 25)
        ax.quiver(XI[::skip, ::skip], YI[::skip, ::skip],
                   UI[::skip, ::skip], VI[::skip, ::skip], speed[::skip, ::skip],
                   cmap="viridis")
        title = "Velocity vector field"
    ax.set_xlabel(str(x_col))
    ax.set_ylabel(str(y_col))
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ctx.savefig(fig, "streamlines" if streamlines else "vector_field")


def plot_residuals(ctx: PlotContext, x_col: str, y_cols: list[str]):
    df = ctx.df
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for y in y_cols:
        ax.semilogy(df[x_col], df[y].abs(), label=str(y), linewidth=1.3)
    ax.set_xlabel(x_col)
    ax.set_ylabel("residual (log scale)")
    ax.set_title("Convergence history")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ctx.savefig(fig, "residual_convergence")


def plot_comparison(ctx: PlotContext, x_col: str, y_cols: list[str]):
    """Multiple y-series vs one x, dual axis if scales differ a lot."""
    df = ctx.df
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    colors = plt.cm.tab10.colors
    ranges = [df[y].max() - df[y].min() for y in y_cols]
    use_twin = len(y_cols) == 2 and ranges[0] > 0 and ranges[1] > 0 and \
        (max(ranges) / max(min(ranges), 1e-12)) > 20

    if use_twin:
        ax1.plot(df[x_col], df[y_cols[0]], color=colors[0], label=y_cols[0])
        ax1.set_ylabel(y_cols[0], color=colors[0])
        ax2 = ax1.twinx()
        ax2.plot(df[x_col], df[y_cols[1]], color=colors[1], label=y_cols[1])
        ax2.set_ylabel(y_cols[1], color=colors[1])
    else:
        for i, y in enumerate(y_cols):
            ax1.plot(df[x_col], df[y], color=colors[i % 10], label=str(y))
        ax1.legend()
        ax1.set_ylabel("value")

    ax1.set_xlabel(x_col)
    ax1.set_title("Comparison")
    ax1.grid(alpha=0.3)
    ctx.savefig(fig, f"comparison_{'_'.join(map(str, y_cols))}")


# --------------------------------------------------------------------------- #
# 4. AUTO MODE — sensible defaults for heat/fluid simulation data
# --------------------------------------------------------------------------- #

def auto_plot(ctx: PlotContext):
    cls = ctx.classification
    df = ctx.df
    time_cols = _cols_of(cls, "time")
    x_cols = _cols_of(cls, "x_coord")
    y_cols_spatial = _cols_of(cls, "y_coord")
    temp_cols = _cols_of(cls, "temperature")
    press_cols = _cols_of(cls, "pressure")
    vx_cols = _cols_of(cls, "velocity_x")
    vy_cols = _cols_of(cls, "velocity_y")
    vmag_cols = _cols_of(cls, "velocity_mag")
    residual_like = [c for c in df.columns if re.search(r"residual|initial", str(c), re.I)]

    made_any = False

    # --- Residual / convergence plot (OpenFOAM logs) ---
    if time_cols and residual_like:
        plot_residuals(ctx, time_cols[0], residual_like)
        made_any = True

    # --- Time histories for T, p, velocity ---
    if time_cols:
        y_candidates = temp_cols + press_cols + vmag_cols
        y_candidates = [c for c in y_candidates if c not in residual_like]
        if y_candidates:
            plot_time_series(ctx, y_candidates, x_col=time_cols[0])
            made_any = True

    # --- Spatial cut-line profiles (1D data: single spatial coord + field) ---
    if x_cols and not y_cols_spatial:
        for field_col in temp_cols + press_cols + vmag_cols:
            plot_spatial_profile(ctx, field_col, x_cols[0])
            made_any = True

    # --- 2D contour + streamlines (needs x AND y spatial coords) ---
    if x_cols and y_cols_spatial:
        xk, yk = x_cols[0], y_cols_spatial[0]
        for field_col in temp_cols + press_cols + vmag_cols:
            try:
                plot_contour(ctx, xk, yk, field_col)
                made_any = True
            except Exception as e:
                print(f"  (skipped contour for {field_col}: {e})")
        if vx_cols and vy_cols:
            try:
                plot_vector_field(ctx, xk, yk, vx_cols[0], vy_cols[0], streamlines=True)
                made_any = True
            except Exception as e:
                print(f"  (skipped streamlines: {e})")

        # horizontal & vertical cut-lines through the mid-plane (classic
        # lid-driven-cavity-style report plots)
        for field_col in temp_cols + press_cols + vmag_cols:
            try:
                _cutline_through_midplane(ctx, xk, yk, field_col, axis="horizontal")
                _cutline_through_midplane(ctx, xk, yk, field_col, axis="vertical")
                made_any = True
            except Exception as e:
                print(f"  (skipped cut-line for {field_col}: {e})")

    if not made_any:
        print("Could not confidently auto-detect plottable heat/fluid columns.\n"
              "Re-run without --auto to pick columns manually — detected columns were:")
        for c, cat in cls.items():
            print(f"    {c!r:30s} -> {cat}")


def _cutline_through_midplane(ctx: PlotContext, x_col, y_col, value_col, axis="horizontal"):
    """Extract & plot a profile along the mid-plane, interpolating scattered
    data onto a line the way you'd take a horizontal/vertical cut-line in
    COMSOL/ParaView for a report figure."""
    from scipy.interpolate import griddata
    df = ctx.df.dropna(subset=[x_col, y_col, value_col])
    x, y, z = df[x_col].values, df[y_col].values, df[value_col].values
    xmid, ymid = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2

    if axis == "horizontal":
        line_x = np.linspace(x.min(), x.max(), 150)
        line_y = np.full_like(line_x, ymid)
        line_z = griddata((x, y), z, (line_x, line_y), method="linear")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(line_x, line_z, linewidth=1.6)
        ax.set_xlabel(str(x_col))
        ax.set_ylabel(str(value_col))
        ax.set_title(f"Horizontal cut-line (y={ymid:.3g}): {value_col}")
        ax.grid(alpha=0.3)
        ctx.savefig(fig, f"cutline_horizontal_{value_col}")
    else:
        line_y = np.linspace(y.min(), y.max(), 150)
        line_x = np.full_like(line_y, xmid)
        line_z = griddata((x, y), z, (line_x, line_y), method="linear")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(line_z, line_y, linewidth=1.6)
        ax.set_ylabel(str(y_col))
        ax.set_xlabel(str(value_col))
        ax.set_title(f"Vertical cut-line (x={xmid:.3g}): {value_col}")
        ax.grid(alpha=0.3)
        ctx.savefig(fig, f"cutline_vertical_{value_col}")


# --------------------------------------------------------------------------- #
# 5. INTERACTIVE MODE
# --------------------------------------------------------------------------- #

def _pick(prompt: str, options: list[str], allow_multi: bool = False) -> list[str] | str:
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    raw = input("Enter number" + (" (comma-separated for multiple): " if allow_multi else ": ")).strip()
    if allow_multi:
        idxs = [int(t) - 1 for t in re.split(r"[,\s]+", raw) if t]
        return [options[i] for i in idxs if 0 <= i < len(options)]
    else:
        i = int(raw) - 1
        return options[i]


def interactive_session(ctx: PlotContext):
    df, cls = ctx.df, ctx.classification
    numeric_cols = [c for c, cat in cls.items() if cat != "non_numeric"]

    print(f"\nLoaded '{ctx.source_label}' file — {len(df)} rows, {len(df.columns)} columns.")
    print("Detected columns:")
    for c in df.columns:
        tag = cls.get(c, "unknown")
        marker = "" if tag in ("unknown", "non_numeric") else f"  <- looks like {tag}"
        print(f"    {c!r:30s}{marker}")

    plot_types = [
        "Time series (variable(s) vs time)",
        "Spatial profile / cut-line (variable vs one coordinate)",
        "XY scatter or line (any two columns)",
        "2D contour / surface plot (needs x, y, and a field)",
        "Vector field / streamlines (needs x, y, u, v)",
        "Residual convergence plot (log scale)",
        "Multi-variable comparison (shared or dual axis)",
        "Auto-generate a recommended set of plots for this file",
        "Quit",
    ]

    while True:
        choice = _pick("What do you want to plot?", plot_types)
        idx = plot_types.index(choice)

        try:
            if idx == 0:
                y = _pick("Y column(s):", numeric_cols, allow_multi=True)
                x = _pick("X column (time axis):", numeric_cols)
                plot_time_series(ctx, y, x_col=x)
            elif idx == 1:
                y = _pick("Field to plot:", numeric_cols)
                x = _pick("Along which coordinate:", numeric_cols)
                plot_spatial_profile(ctx, y, x)
            elif idx == 2:
                x = _pick("X column:", numeric_cols)
                y = _pick("Y column:", numeric_cols)
                kind = _pick("Style:", ["scatter", "line"])
                plot_xy(ctx, x, y, kind=kind)
            elif idx == 3:
                x = _pick("X coordinate column:", numeric_cols)
                y = _pick("Y coordinate column:", numeric_cols)
                v = _pick("Field to contour (e.g. temperature/pressure):", numeric_cols)
                plot_contour(ctx, x, y, v)
            elif idx == 4:
                x = _pick("X coordinate column:", numeric_cols)
                y = _pick("Y coordinate column:", numeric_cols)
                u = _pick("U (x-velocity) column:", numeric_cols)
                v = _pick("V (y-velocity) column:", numeric_cols)
                style = _pick("Style:", ["streamlines", "quiver (arrows)"])
                plot_vector_field(ctx, x, y, u, v, streamlines=(style == "streamlines"))
            elif idx == 5:
                x = _pick("X column (usually iteration/time):", numeric_cols)
                y = _pick("Residual column(s):", numeric_cols, allow_multi=True)
                plot_residuals(ctx, x, y)
            elif idx == 6:
                x = _pick("X column:", numeric_cols)
                y = _pick("Y column(s) to compare:", numeric_cols, allow_multi=True)
                plot_comparison(ctx, x, y)
            elif idx == 7:
                auto_plot(ctx)
            else:
                break
        except Exception as e:
            print(f"  Could not make that plot: {e}")

        again = input("\nMake another plot from this file? [y/N]: ").strip().lower()
        if again != "y":
            break


# --------------------------------------------------------------------------- #
# 6. MAIN / CLI
# --------------------------------------------------------------------------- #

def process_file(path: str, args):
    print(f"\n{'=' * 60}\n{path}\n{'=' * 60}")
    df, source_label = smart_read_csv(path)
    classification = classify_columns(df)
    outdir = args.outdir or os.path.join(os.path.dirname(os.path.abspath(path)),
                                          "plots_" + os.path.splitext(os.path.basename(path))[0])
    ctx = PlotContext(df=df, classification=classification, source_label=source_label,
                       outdir=outdir, fmt=args.format)

    if args.auto:
        auto_plot(ctx)
    else:
        interactive_session(ctx)

    return ctx.saved_files


def main():
    parser = argparse.ArgumentParser(
        description="Generate plots from COMSOL / OpenFOAM / generic simulation CSV output.")
    parser.add_argument("files", nargs="+", help="One or more CSV files to process")
    parser.add_argument("--auto", action="store_true",
                         help="Skip the interactive menu and auto-generate a sensible set of plots")
    parser.add_argument("--outdir", default=None,
                         help="Directory to save plots to (default: 'plots_<filename>' next to each CSV)")
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg", "jpg"],
                         help="Image format for saved plots (default: png)")
    args = parser.parse_args()

    all_saved = []
    for f in args.files:
        if not os.path.isfile(f):
            print(f"Skipping '{f}': file not found.")
            continue
        all_saved.extend(process_file(f, args))

    print(f"\nDone. {len(all_saved)} plot(s) saved.")


if __name__ == "__main__":
    main()
  
