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

from typing import Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from metrics import align_trajectory, relative_l2_error, spatial_adequacy, coefficient_of_determination


def _image(field):
    """Convert physical (x, y) arrays to imshow's (row=y, column=x) layout."""
    field = np.asarray(field)
    if field.ndim != 2 or field.size == 0 or not np.isfinite(field).all():
        raise ValueError('Expected a finite, nonempty 2D field')
    return field.T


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
    im = ax.imshow(_image(field), cmap=cmap, origin=origin, vmin=vmin, vmax=vmax)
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
    if n == 0 or not isinstance(ncols, int) or ncols < 1:
        raise ValueError('Provide at least one field and a positive integer ncols')
    if titles is not None and len(titles) != n:
        raise ValueError('Provide one title per field')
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
        im = ax.imshow(_image(field), cmap=cmap, origin=origin)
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
    reference, computed = np.asarray(reference), np.asarray(computed)
    if reference.shape != computed.shape:
        raise ValueError('Reference and computed fields must have matching shapes')
    diff = computed - reference
    vmin = float(min(reference.min(), computed.min()))
    vmax = float(max(reference.max(), computed.max()))
    dmax = float(np.abs(diff).max()) or 1.0

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    im0 = axes[0].imshow(_image(reference), cmap=cmap, origin=origin, vmin=vmin, vmax=vmax)
    axes[0].set_title("Reference")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(_image(computed), cmap=cmap, origin=origin, vmin=vmin, vmax=vmax)
    axes[1].set_title("Computed")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(_image(diff), cmap="seismic", origin=origin, vmin=-dmax, vmax=dmax)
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

    p_cmp = align_trajectory(p_cmp, t_cmp, t_ref)
    errs = relative_l2_error(p_ref, p_cmp)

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
    im0 = ax0.imshow(_image(p_ref[-1]), cmap="RdBu_r", origin="lower", vmin=-vmax, vmax=vmax)
    ax0.set_title("Reference (final)")
    fig.colorbar(im0, ax=ax0)

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(_image(p_cmp[-1]), cmap="RdBu_r", origin="lower", vmin=-vmax, vmax=vmax)
    ax1.set_title("Computed (final)")
    fig.colorbar(im1, ax=ax1)

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(_image(diff), cmap="seismic", origin="lower", vmin=-dmax, vmax=dmax)
    ax2.set_title("Difference")
    fig.colorbar(im2, ax=ax2)

    # Bottom: error over time
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(t_ref, errs, marker="o", markersize=3)
    if np.any(errs > 0) and np.isfinite(errs).all():
        ax3.set_yscale("log")
    ax3.set_xlabel("t")
    ax3.set_ylabel("Relative L2 error")
    ax3.set_title("Error over time")
    ax3.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    return fig


def plot_anisotropy_comparison(baseline, modified, anisotropy, figsize=(15, 9)):
    """Compare model predictions; deviation from baseline is not reference error."""
    times = np.asarray(baseline['t'])
    pressure = np.asarray(baseline['p'])
    changed = align_trajectory(modified['p'], modified['t'], times)
    deviations = relative_l2_error(pressure, changed)
    difference = changed[-1] - pressure[-1]
    vmax = max(float(np.abs(pressure[-1]).max()), float(np.abs(changed[-1]).max()), 1e-12)
    dmax = max(float(np.abs(difference).max()), 1e-12)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.7])
    for column, (field, title, limit) in enumerate([
        (pressure[-1], 'Isotropic pressure (a = 1)', vmax),
        (changed[-1], f'Anisotropic pressure (a = {anisotropy:g})', vmax),
        (difference, 'Anisotropic minus isotropic', dmax),
    ]):
        ax = fig.add_subplot(gs[0, column])
        im = ax.imshow(_image(field), origin='lower', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set_title(title)
        ax.set_xlabel('x (cell index)')
        ax.set_ylabel('y (cell index)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax = fig.add_subplot(gs[1, :])
    ax.plot(times, deviations)
    ax.set_xlabel('t')
    ax.set_ylabel('Relative L2 deviation from isotropic solution')
    ax.set_title('Effect of anisotropy over time')
    ax.grid(alpha=0.3)
    fig.suptitle(f'Pressure at t = {times[-1]:.3f}', fontsize=15)
    fig.tight_layout()
    return fig


def plot_reference_errors(results, sample, figsize=(10, 5)):
    """Plot each model's pressure relative L2 error against the same dataset.

    results maps display labels to solution dictionaries containing p and t.
    Every trajectory must match the reference timestamps and spatial shape.
    """
    if not results:
        raise ValueError('Provide at least one model result')
    times = np.asarray(sample['times'])
    curves = {
        label: relative_l2_error(
            sample['p_ref'], align_trajectory(result['p'], result['t'], times)
        )
        for label, result in results.items()
    }
    fig, ax = plt.subplots(figsize=figsize)
    for label, errors in curves.items():
        ax.plot(times, errors, label=label, linewidth=1.5)
    ax.set_xlabel('t')
    ax.set_ylabel('Pressure relative L2 error')
    ax.set_title('Pressure error against the dataset reference')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_reference_adequacy(results, sample, mask=None, figsize=(13, 9)):
    """Show pattern agreement, amplitude, and whole-field R2 independently."""
    times = np.asarray(sample['times'])
    ref = np.asarray(sample['p_ref'])
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for label, result in results.items():
        pressure = align_trajectory(result['p'], result['t'], times)
        scores = spatial_adequacy(ref, pressure, mask)
        axes[0, 0].plot(times, scores['ccc'], label=label)
        axes[0, 1].plot(times, scores['correlation'], label=label)
        axes[1, 0].plot(times, scores['contrast'], label=label)
        axes[1, 1].plot(times, [coefficient_of_determination(r, p) for r, p in zip(ref, pressure)], label=label)
    region = 'maze paths' if mask is not None else 'whole field'
    titles = [f'Concordance ({region})', f'Spatial correlation ({region})',
              f'Pressure contrast ({region})', 'Whole-field R2 per frame']
    labels = ['CCC (ideal: 1; flat: 0)', 'Pearson correlation',
              'std(computed) / std(reference)', 'R2 (mean baseline: 0)']
    for ax, title, ylabel in zip(axes.ravel(), titles, labels):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('t')
        ax.axhline(1, color='black', linestyle=':', linewidth=1)
        ax.grid(alpha=0.3)
    axes[0, 0].axhline(0, color='gray', linestyle='--', linewidth=1)
    axes[1, 1].axhline(0, color='gray', linestyle='--', linewidth=1)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig
