"""Plot Figure 4 replay data and separatrix localization from a completed run."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from evaluate_duffing import PAPER_EXCEEDANCE, write_csv


BLUE = "#125e91"
TEAL = "#007b74"
RED = "#b32258"
INK = "#1c2733"


def phase_plane(grid, curve, output):
    x, y = np.unique(grid["x0"]), np.unique(grid["y0"])
    errors = np.log10(grid["rk4_max_error"]).reshape(y.size, x.size)
    switched = grid["rk4_basin_switch"]

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    heatmap = ax.pcolormesh(x, y, errors, shading="nearest", cmap="viridis", rasterized=True)
    ax.plot(curve["x"], curve["y"], c=INK, linewidth=2.2)
    ax.plot(curve["x"], curve["y"], c="white", linewidth=1.1, label="Reference separatrix")
    ax.scatter(grid["x0"][switched], grid["y0"][switched], s=66, marker="X",
               color=RED, edgecolors="white", linewidths=0.8, zorder=4,
               label=f"Basin switches ({switched.sum()})")
    ax.set(xlabel="Initial position x₀", ylabel="Initial velocity y₀", aspect="equal",
           xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), title="Duffing trajectory error across the phase plane")
    fig.colorbar(heatmap, ax=ax, shrink=0.84, label="log₁₀ maximum sampled error")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
              labelcolor=INK, facecolor="white", labelspacing=0.5)
    # Keep the pale separatrix swatch visible against the legend background.
    ax.get_legend().get_lines()[0].set_color("#526774")
    save_figure(fig, output / "duffing_phase_and_separatrix.png")


def binned_errors(grid):
    distances = grid["reference_separatrix_distance"]
    errors = grid["rk4_max_error"]
    axis = np.unique(grid["x0"])
    spacing = (axis[-1] - axis[0]) / (axis.size - 1)
    upper_edges = spacing * np.array([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64])
    last = np.searchsorted(upper_edges, distances.max())
    edges = np.r_[0, upper_edges[:last + 1]]
    membership = np.searchsorted(edges[1:], distances, side="left")
    rows = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = membership == index
        values = errors[selected]
        median, p90 = np.quantile(values, [0.5, 0.9]) if values.size else (np.nan, np.nan)
        rows.append((lower, upper, values.size, median, p90,
                     int(grid["rk4_basin_switch"][selected].sum())))
    return np.array(rows, dtype=[("distance_lower", "f8"), ("distance_upper", "f8"),
                                 ("count", "i8"), ("median_max_error", "f8"),
                                 ("p90_max_error", "f8"), ("basin_switches", "i8")])


def error_vs_distance(grid, bins, output):
    lower, upper = bins["distance_lower"], bins["distance_upper"]
    centers = np.sqrt(lower * upper)
    centers[0] = upper[0] / 2
    switched = grid[grid["rk4_basin_switch"]]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.axvline(upper[2], color="#7b8895", lw=1.2, linestyle=":", label="One grid spacing")
    ax.plot(centers, bins["median_max_error"], "o-", color=BLUE, label="Median")
    ax.plot(centers, bins["p90_max_error"], "s-", color=TEAL, label="90th percentile")
    ax.scatter(switched["reference_separatrix_distance"], switched["rk4_max_error"],
               s=31, marker="X", c=RED, edgecolors="white", linewidths=0.65, zorder=4,
               label=f"Basin switches ({len(switched)})")
    ax.set(xscale="log", yscale="log", xlabel="Distance to the reference separatrix",
           ylabel="Maximum sampled error", title="Duffing trajectory errors peak near the separatrix")
    ax.set_ylim(bottom=0.58 * np.nanmin(bins["median_max_error"]))
    for center, count in zip(centers, bins["count"]):
        ax.text(center, 0.024, f"n={count:,}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color="#475563")
    ax.grid(axis="y", color="#e1e6eb")
    ax.legend(frameon=False)
    save_figure(fig, output / "duffing_error_vs_separatrix_distance.png")


def exceedance_curve(errors, output):
    errors = np.sort(errors)
    thresholds = np.array(list(PAPER_EXCEEDANCE))
    targets = np.array(list(PAPER_EXCEEDANCE.values()))
    lower = min(1e-4, 0.9 * min(errors[0], thresholds[0]))
    epsilon = np.unique(np.r_[lower, errors, thresholds, 1.15 * errors[-1]])
    strict = errors.size - np.searchsorted(errors, epsilon, side="right")
    inclusive = errors.size - np.searchsorted(errors, epsilon, side="left")
    write_csv(output / "exceedance_summary.csv", {
        "epsilon": epsilon, "strict_count": strict, "inclusive_count": inclusive,
        "equal_count": inclusive - strict, "strict_fraction": strict / errors.size,
        "inclusive_fraction": inclusive / errors.size,
        "paper_fraction": [PAPER_EXCEEDANCE.get(value, "") for value in epsilon],
    })

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.step(epsilon, strict / errors.size, where="post", color=BLUE, label="Replay  > ε")
    ax.step(epsilon, inclusive / errors.size, where="pre", color=TEAL, linestyle="--",
            label="Replay  ≥ ε")
    ax.scatter(thresholds, targets, color=RED, marker="D", s=52, edgecolors="white", zorder=4,
               label="Paper targets")
    ax.set(xscale="log", xlabel="Error threshold ε", ylabel="Share of initial conditions",
           title="Duffing trajectory-error exceedance")
    ax.set_yscale("symlog", linthresh=1 / errors.size)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda share, _: f"{100 * share:g}%"))
    ax.grid(axis="y", color="#e1e6eb")
    ax.legend(frameon=False)
    save_figure(fig, output / "duffing_exceedance_curve.png")


def save_figure(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory with the replay CSVs.")
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    grid = np.genfromtxt(args.run / "per_start.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    curve = np.genfromtxt(args.run / "reference_separatrix.csv", delimiter=",", names=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK})
    bins = binned_errors(grid)
    write_csv(args.output_dir / "separatrix_distance_bins.csv", {name: bins[name] for name in bins.dtype.names})
    write_csv(args.output_dir / "phase_grid.csv", {name: grid[name] for name in (
        "x0", "y0", "rk4_max_error", "reference_separatrix_distance", "rk4_basin_switch",
    )})
    write_csv(args.output_dir / "reference_separatrix.csv", {"x": curve["x"], "y": curve["y"]})
    phase_plane(grid, curve, args.output_dir)
    error_vs_distance(grid, bins, args.output_dir)
    exceedance_curve(grid["rk4_max_error"], args.output_dir)


if __name__ == "__main__":
    main()
