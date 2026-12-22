"""The notebook's charts. Each function returns a matplotlib figure."""

from functools import wraps

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
CONTEXT = "#b4b4b4"         # marks that are only background to the highlighted one
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"])
STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "figure.dpi": 110, "font.size": 10.5, "font.family": "sans-serif",
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": BASELINE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "legend.frameon": False, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
}


def _chart(draw):
    """Draw in the house style and close the figure, so that a notebook shows it once."""
    @wraps(draw)
    def styled(*args, **kwargs) -> Figure:
        with plt.rc_context(STYLE):
            figure = draw(*args, **kwargs)
            plt.close(figure)
            return figure
    return styled


def _figure(rows: int = 1, columns: int = 1, size: tuple[float, float] = (10, 5)):
    return plt.subplots(rows, columns, figsize=size, layout="constrained")


def _legend_above(axes) -> None:
    """The legend in one row between the title and the plot, where it covers no data."""
    axes.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.985), ncols=3, fontsize=9.5)
    axes.set_title(axes.get_title(loc="left"), pad=32)


def _cumulative(log_returns: np.ndarray) -> np.ndarray:
    return np.cumsum(log_returns, axis=-1)


def _end_label(axes, dates, values, name: str) -> None:
    axes.annotate(f"{name} {values[-1]:+.2f}", (dates[-1], values[-1]), xytext=(6, 0),
                  textcoords="offset points", va="center", color=INK, fontsize=9.5, annotation_clip=False)


def _equity_axes(axes, title: str) -> None:
    axes.axhline(0, color=BASELINE, linewidth=1)
    axes.set_title(title)
    axes.set_ylabel("Cumulative log return")
    _legend_above(axes)


@_chart
def in_sample_equity(dates: pd.DatetimeIndex, net: np.ndarray, gross: np.ndarray, paths: np.ndarray) -> Figure:
    """The in-sample ensemble over the fan of net CPCV paths. All series start at `dates[0]`."""
    figure, axes = _figure(size=(10, 5.4))
    fan = _cumulative(paths)
    axes.plot(dates, fan.T, color=CONTEXT, linewidth=1, label=[f"{len(fan)} CPCV paths, net"] + [None] * (len(fan) - 1))
    axes.plot(dates, _cumulative(gross), color=ORANGE, linewidth=1.1, label="In-sample, gross (before costs)")
    axes.plot(dates, _cumulative(net), color=BLUE, linewidth=2, label="In-sample, net (after costs)")
    for values, name in ((_cumulative(gross), "Gross"), (_cumulative(net), "Net")):
        _end_label(axes, dates, values, name)
    _equity_axes(axes, "In-sample ensemble and the CPCV paths")
    return figure


@_chart
def walk_forward_equity(dates: pd.DatetimeIndex, net: np.ndarray, gross: np.ndarray) -> Figure:
    figure, axes = _figure(size=(10, 4.8))
    axes.plot(dates, _cumulative(gross), color=ORANGE, linewidth=1.1, label="Walk-forward, gross (before costs)")
    axes.plot(dates, _cumulative(net), color=BLUE, linewidth=2, label="Walk-forward, net (after costs)")
    for values, name in ((_cumulative(gross), "Gross"), (_cumulative(net), "Net")):
        _end_label(axes, dates, values, name)
    _equity_axes(axes, "Walk-forward: trading only what was chosen beforehand")
    return figure


def _overlay(axes, dates, real: np.ndarray, permuted: np.ndarray) -> None:
    axes.plot(dates, np.log(permuted), color=ORANGE, linewidth=1.2, label="Permutation Log Close")
    axes.plot(dates, np.log(real), color=BLUE, linewidth=1.6, label="Log Close")


@_chart
def price_overlay(dates: pd.DatetimeIndex, real: np.ndarray, permuted: np.ndarray, name: str) -> Figure:
    figure, axes = _figure(size=(10, 4.8))
    _overlay(axes, dates, real, permuted)
    axes.set_title(f"{name}: real price and one shuffled price path")
    axes.set_ylabel("Log Close")
    _legend_above(axes)
    return figure


@_chart
def price_overlays(dates: pd.DatetimeIndex, real: dict[str, np.ndarray], permuted: dict[str, np.ndarray]) -> Figure:
    """One panel per coin, all from the same permutation."""
    figure, grid = _figure(2, 2, size=(10, 6.8))
    for axes, name in zip(grid.flat, real):
        _overlay(axes, dates, real[name], permuted[name])
        axes.set_title(name, fontsize=11)
        axes.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        axes.set_xlim(dates[0], dates[-1])
    for axes in grid[:, 0]:
        axes.set_ylabel("Log Close")
    handles, labels = grid[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper left", ncols=2, fontsize=9.5)
    return figure


@_chart
def correlation_matrices(real: pd.DataFrame, permuted: pd.DataFrame) -> Figure:
    figure, grid = _figure(1, 2, size=(10, 4.6))
    for axes, matrix, title in zip(grid, (real, permuted), ("Real prices", "Shuffled prices")):
        image = axes.imshow(matrix, cmap=BLUES, vmin=0, vmax=1)
        for (row, column), value in np.ndenumerate(matrix.to_numpy()):
            axes.text(column, row, f"{value:.2f}", ha="center", va="center",
                      color="white" if value > 0.6 else INK)
        coins = [name.replace("USDT", "") for name in matrix]
        axes.set_xticks(range(len(coins)), coins)
        axes.set_yticks(range(len(coins)), coins)
        axes.grid(False)
        axes.spines[:].set_visible(False)
        axes.tick_params(length=0)
        axes.set_title(title, fontsize=11)
    figure.colorbar(image, ax=grid, shrink=0.8, label="Correlation of daily log returns").outline.set_visible(False)
    return figure


@_chart
def permutation_histogram(permuted: np.ndarray, real: float, p: float, test: str,
                          xlabel: str = "Net profit factor of the selection run on shuffled prices",
                          ylabel: str = "Permutations") -> Figure:
    """Permuted net profit factors with the real score as a red line."""
    figure, axes = _figure(size=(10, 4.6))
    counts, _, _ = axes.hist(permuted[~np.isnan(permuted)], bins=40, color=CONTEXT, edgecolor="white", linewidth=1)
    axes.axvline(real, color=RED, linewidth=2)
    axes.set_ylim(0, counts.max() * 1.18)
    middle = np.mean(axes.get_xlim())
    left = real > middle        # keep the label inside the plot
    axes.annotate(f"Real strategy: {real:.3f}", (real, counts.max() * 1.1), xytext=(-8 if left else 8, 0),
                  textcoords="offset points", ha="right" if left else "left", va="center", fontweight="bold")
    axes.set_title(f"{test}: p-value {p:.4f}")
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.grid(axis="x", visible=False)
    return figure
