"""Strict time alignment and reusable trajectory error metrics."""
from __future__ import annotations

import numpy as np


def align_trajectory(computed, computed_times, reference_times):
    """Select matching frames; reject missing times instead of guessing nearby ones."""
    values = np.asarray(computed)
    source = np.asarray(computed_times, dtype=float)
    target = np.asarray(reference_times, dtype=float)
    for times in (source, target):
        if (times.ndim != 1 or times.size == 0 or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)):
            raise ValueError('Time grids must be finite, nonempty, and increasing')
    if values.ndim != 3 or values.shape[0] != source.size:
        raise ValueError('Trajectory must have shape (time, x, y) matching computed_times')
    indices = []
    for time in target:
        i = int(np.argmin(np.abs(source - time)))
        if not np.isclose(source[i], time, rtol=1e-7, atol=1e-10):
            raise ValueError(f'No computed frame matches reference time {time}')
        indices.append(i)
    if len(set(indices)) != len(indices):
        raise ValueError('Reference times must match distinct computed frames')
    return values[indices]


def relative_l2_error(reference, computed):
    """Per-frame relative L2 error; zero/zero is 0, nonzero/zero is infinity."""
    reference = np.asarray(reference, dtype=float)
    computed = np.asarray(computed, dtype=float)
    if reference.ndim != 3 or reference.shape != computed.shape or reference.shape[0] == 0:
        raise ValueError('Expected matching nonempty (time, x, y) trajectories')
    if not np.isfinite(reference).all() or not np.isfinite(computed).all():
        raise ValueError('Trajectories must be finite')
    numerator = np.linalg.norm((computed - reference).reshape(reference.shape[0], -1), axis=1)
    denominator = np.linalg.norm(reference.reshape(reference.shape[0], -1), axis=1)
    errors = np.full(numerator.shape, np.inf)
    np.divide(numerator, denominator, out=errors, where=denominator != 0)
    errors[(denominator == 0) & (numerator == 0)] = 0
    return errors


def trajectory_relative_l2_error(reference, computed):
    """One relative L2 norm over all pressure frames (equal frame weighting).

    Unlike averaging frame-relative errors, this weights errors by the reference
    energy and remains defined when some reference frames are zero. For uniform
    spatial and temporal grids their constant integration weights cancel.
    """
    reference = np.asarray(reference, dtype=float)
    computed = np.asarray(computed, dtype=float)
    if reference.ndim != 3 or reference.shape != computed.shape or reference.size == 0:
        raise ValueError('Expected matching nonempty (time, x, y) trajectories')
    if not np.isfinite(reference).all() or not np.isfinite(computed).all():
        raise ValueError('Trajectories must be finite')
    numerator = float(np.linalg.norm((computed-reference).ravel()))
    denominator = float(np.linalg.norm(reference.ravel()))
    if denominator == 0:
        return 0.0 if numerator == 0 else np.inf
    return numerator / denominator


def coefficient_of_determination(reference, computed):
    """Whole-field R2 = 1-SSE/SST, not squared Pearson correlation.

    For constant references return 1 for an exact prediction and 0 otherwise
    (the finite convention used by scikit-learn). Negative scores are retained.
    """
    reference = np.asarray(reference, dtype=float)
    computed = np.asarray(computed, dtype=float)
    if reference.shape != computed.shape or reference.size == 0:
        raise ValueError('Expected matching nonempty fields')
    if not np.isfinite(reference).all() or not np.isfinite(computed).all():
        raise ValueError('Fields must be finite')
    sse = float(np.sum((reference-computed)**2))
    sst = float(np.sum((reference-reference.mean())**2))
    return (1. if sse == 0 else 0.) if sst == 0 else 1-sse/sst


def spatial_adequacy(reference, computed, mask=None):
    """Per-frame concordance, Pearson correlation, and spatial contrast ratio.

    Lin's CCC = 2*cov/(var_ref+var_pred+(mean_ref-mean_pred)^2).
    All spatial population moments use the SAME cells and 1/N normalization.
    CCC=1 is perfect agreement; a constant prediction against a varying
    reference has CCC=0. Pearson is reported as 0 when either field is constant
    (no spatial pattern). Contrast is std_pred/std_ref, NaN for constant refs.
    mask optionally selects a fixed, nonempty spatial region for every time.
    """
    reference = np.asarray(reference, dtype=float)
    computed = np.asarray(computed, dtype=float)
    if reference.ndim != 3 or reference.shape != computed.shape or reference.size == 0:
        raise ValueError('Expected matching nonempty (time, x, y) trajectories')
    if not np.isfinite(reference).all() or not np.isfinite(computed).all():
        raise ValueError('Trajectories must be finite')
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != reference.shape[1:] or mask.dtype != bool or not mask.any():
            raise ValueError('mask must be a nonempty boolean spatial array')
    ccc, correlation, contrast = [], [], []
    for ref_frame, pred_frame in zip(reference, computed):
        ref = ref_frame.ravel() if mask is None else ref_frame[mask]
        pred = pred_frame.ravel() if mask is None else pred_frame[mask]
        ref_mean, pred_mean = ref.mean(), pred.mean()
        ref_centered, pred_centered = ref-ref_mean, pred-pred_mean
        vr, vp = np.mean(ref_centered**2), np.mean(pred_centered**2)
        covariance = np.mean(ref_centered*pred_centered)
        denominator = vr+vp+(ref_mean-pred_mean)**2
        ccc.append(float(np.clip(2*covariance/denominator, -1, 1)) if denominator > 0 else 1.)
        correlation.append(float(np.clip(covariance/np.sqrt(vr*vp), -1, 1)) if vr > 0 and vp > 0 else 0.)
        contrast.append(float(np.sqrt(vp/vr)) if vr > 0 else np.nan)
    return {'ccc': np.array(ccc), 'correlation': np.array(correlation), 'contrast': np.array(contrast)}


def maze_path_mask(density):
    """Select low-density paths in the maze's two-density material field."""
    density = np.asarray(density, dtype=float)
    if density.ndim != 2 or density.size == 0 or not np.isfinite(density).all() or np.any(density <= 0):
        raise ValueError('density must be a finite positive nonempty 2D field')
    lower, upper = density.min(), density.max()
    if lower == upper:
        return np.ones(density.shape, dtype=bool)
    return density < np.sqrt(lower)*np.sqrt(upper)
