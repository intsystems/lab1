"""
visualization.py

Reusable plotting utilities for the acoustic scattering maze project.

All functions return a matplotlib Figure so they can be composed
in a notebook or saved to disk.

Usage:
    from visualization import plot_field, plot_fields_grid, plot_comparison
    fig = plot_field(p, title="Pressure")
    fig.savefig("p.png", dpi=150)
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


# ----------------------------------------------------------------------
# Single field
# ----------------------------------------------------------------------
def plot_field(
    field: np.ndarray,
    title: str = "",
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] = (6, 5),
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    colorbar: bool = True,
    origin: str = "lower",
) -> Figure:
    """Plot a single 2D field as a heatmap."""
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(field, cmap=cmap, origin=origin, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if colorbar:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Multiple fields (grid of subplots)
# ----------------------------------------------------------------------
def plot_fields_grid(
    fields: Sequence[np.ndarray],
    titles: Optional[Sequence[str]] = None,
    cmap: str = "RdBu_r",
    ncols: int = 3,
    figsize: Optional[tuple[float, float]] = None,
    origin: str = "lower",
) -> Figure:
    """Plot several 2D fields side by side."""
    n = len(fields)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    if figsize is None:
        figsize = (5 * ncols, 4.5 * nrows)
    if titles is None:
        titles = [f"Field {i}" for i in range(n)]

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for i, (field, title) in enumerate(zip(fields, titles)):
        r, c = divmod(i, ncols)
        ax = axes[r][c]
        im = ax.imshow(field, cmap=cmap, origin=origin)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Hide unused axes
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].axis("off")

    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Time evolution (several snapshots of the same field)
# ----------------------------------------------------------------------
def plot_time_snapshots(
    field_t: np.ndarray,
    times: np.ndarray,
    n_snapshots: int = 6,
    title: str = "",
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] = (15, 8),
    origin: str = "lower",
) -> Figure:
    """Plot N evenly spaced snapshots of a time-dependent field.

    Parameters
    ----------
    field_t : ndarray, shape (T, H, W)
    times : ndarray, shape (T,)
    n_snapshots : int
    """
    T = field_t.shape[0]
    idx = np.linspace(0, T - 1, n_snapshots).astype(int)

    ncols = 3
    nrows = int(np.ceil(n_snapshots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    vmin = float(np.min(field_t))
    vmax = float(np.max(field_t))

    for k, i in enumerate(idx):
        r, c = divmod(k, ncols)
        ax = axes[r][c]
        im = ax.imshow(field_t[i], cmap=cmap, origin=origin, vmin=vmin, vmax=vmax)
        ax.set_title(f"t = {times[i]:.3f}", fontsize=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for k in range(n_snapshots, nrows * ncols):
        r, c = divmod(k, ncols)
        axes[r][c].axis("off")

    if title:
        fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Comparison: reference vs. computed
# ----------------------------------------------------------------------
def plot_comparison(
    reference: np.ndarray,
    computed: np.ndarray,
    title: str = "Reference vs. computed",
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] = (15, 5),
    origin: str = "lower",
) -> Figure:
    """Plot reference, computed and their difference side by side."""
    diff = computed - reference
    vmin = float(min(reference.min(), computed.min()))
    vmax = float(max(reference.max(), computed.max()))
    dmax = float(np.abs(diff).max()) or 1.0

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    im0 = axes[0].imshow(reference, cmap=cmap, origin=origin, vmin=vmin, vmax=vmax)
    axes[0].set_title("Reference")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(computed, cmap=cmap, origin=origin, vmin=vmin, vmax=vmax)
    axes[1].set_title("Computed")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(diff, cmap="seismic", origin=origin, vmin=-dmax, vmax=dmax)
    axes[2].set_title("Difference (computed − reference)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Error over time
# ----------------------------------------------------------------------
def plot_error_over_time(
    errors: np.ndarray,
    times: np.ndarray,
    title: str = "Relative L2 error over time",
    figsize: tuple[float, float] = (8, 4),
    log_scale: bool = True,
) -> Figure:
    """Plot a scalar error curve over time."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(times, errors, marker="o", markersize=4, linewidth=1.5)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("t")
    ax.set_ylabel("Relative error")
    ax.set_title(title, fontsize=13)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Combined dashboard
# ----------------------------------------------------------------------
def plot_dashboard(result, sample, figsize=(15, 10)):
    p_cmp = result["p"]                    # (T_cmp, H, W)
    p_ref = sample["p_ref"]                # (T_ref, H, W)
    t_ref = sample["times"]                # (T_ref,)
    t_cmp = result["t"]                    # (T_cmp,)

    # --- Align computed to reference times ---
    indices = [np.argmin(np.abs(t_cmp - t)) for t in t_ref]
    p_cmp = p_cmp[indices]                 # (T_ref, H, W)
    t_cmp = t_cmp[indices]

    T = p_ref.shape[0]
    assert p_cmp.shape[0] == T, \
        f"Mismatch after alignment: {p_cmp.shape} vs {p_ref.shape}"

    # Error over time
    errs = np.array([
        np.linalg.norm(p_cmp[i] - p_ref[i]) / (np.linalg.norm(p_ref[i]) + 1e-12)
        for i in range(T)
    ])

    # Use percentile to avoid outliers
    vmax = max(
        np.percentile(np.abs(p_ref[-1]), 99.9),
        np.percentile(np.abs(p_cmp[-1]), 99.9),
        1e-12,
    )
    diff = p_cmp[-1] - p_ref[-1]
    dmax = np.percentile(np.abs(diff), 99.9) or 1e-12

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

    # Top: reference / computed / difference at final time
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(p_ref[-1], cmap="RdBu_r", origin="lower", vmin=-vmax, vmax=vmax)
    ax0.set_title("Reference (final)")
    fig.colorbar(im0, ax=ax0)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(p_cmp[-1], cmap="RdBu_r", origin="lower", vmin=-vmax, vmax=vmax)
    ax1.set_title("Computed (final)")
    fig.colorbar(im1, ax=ax1)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(diff, cmap="seismic", origin="lower", vmin=-dmax, vmax=dmax)
    ax2.set_title("Difference")
    fig.colorbar(im2, ax=ax2)

    # Bottom: error over time
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(t_ref, errs, marker="o", markersize=3)
    ax3.set_yscale("log")
    ax3.set_xlabel("t")
    ax3.set_ylabel("Relative L2 error")
    ax3.set_title("Error over time")
    ax3.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    plt.show()

    print("p_ref[-1] min/max:", p_ref[-1].min(), p_ref[-1].max())
    print("p_cmp[-1] min/max:", p_cmp[-1].min(), p_cmp[-1].max())
    print("p_ref[-1] nonzero:", np.count_nonzero(p_ref[-1]))