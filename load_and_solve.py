"""Load unnormalized The Well maze trajectories and solve them with PyClaw."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from solver import AcousticSolver

HF_BASE_PATH = 'hf://datasets/polymathic-ai/'
# The generator uses finite-volume cell centers on [-1, 1]^2. The Well
# export's inclusive [0, 1] coordinate vectors are not physical cell centers.
MAZE_BOUNDS = (-1., 1., -1., 1.)


def _channel_names(groups):
    return [name for order in sorted(groups) for name in groups[order]]


def _axis_bounds(coordinates):
    """Recover finite-volume edges from uniform cell-center coordinates."""
    coordinates = np.asarray(coordinates, dtype=float)
    steps = np.diff(coordinates)
    if coordinates.ndim != 1 or coordinates.size < 2 or not np.isfinite(coordinates).all():
        raise ValueError('Each coordinate axis must have at least two finite centers')
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-4, atol=1e-7):
        raise ValueError('PyClaw requires a uniform increasing spatial grid')
    return (float(coordinates[0] - steps[0] / 2), float(coordinates[-1] + steps[0] / 2)), float(steps[0])


def decode_sample(raw, metadata, *, physical_bounds=None):
    """Convert a Well sample to solver inputs using metadata channel names.

    This pure function can also decode locally loaded samples. All arrays use
    (x, y), not image (row, column), axis order. Explicit physical_bounds
    overrides exported coordinates when the generator domain is known.
    """
    fields = _channel_names(metadata.field_names)
    constants = _channel_names(metadata.constant_field_names)
    required = ('pressure', 'velocity_x', 'velocity_y')
    missing = set(required) - set(fields)
    if missing or 'density' not in constants or 'speed_of_sound' not in constants:
        raise ValueError(f'Unexpected maze channels: fields={fields}, constants={constants}')
    inp = np.asarray(raw['input_fields'], dtype=float)
    out = np.asarray(raw['output_fields'], dtype=float)
    const = np.asarray(raw['constant_fields'], dtype=float)
    if inp.ndim != 4 or inp.shape[0] != 1 or out.ndim != 4 or out.shape[1:] != inp.shape[1:]:
        raise ValueError('Expected one initial 2D state and a matching output trajectory')
    if inp.shape[-1] != len(fields) or const.shape != (*inp.shape[1:3], len(constants)):
        raise ValueError('Field shapes do not match metadata')
    initial = [inp[0, ..., fields.index(name)] for name in required]
    reference = [out[..., fields.index(name)] for name in required]
    rho = const[..., constants.index('density')]
    c = const[..., constants.index('speed_of_sound')]
    if not np.isfinite(rho).all() or not np.isfinite(c).all() or np.any(rho <= 0) or np.any(c <= 0):
        raise ValueError('Density and sound speed must be finite and positive')
    # Derive the bulk modulus from the actual coefficients, rather than guessing
    # constant channel ordering or hard-coding K.
    K = rho * c**2
    input_times = np.asarray(raw['input_time_grid'], dtype=float).reshape(-1)
    times = np.asarray(raw['output_time_grid'], dtype=float).reshape(-1)
    if (input_times.size != 1 or times.size != out.shape[0] or times.size == 0
            or not np.isfinite(input_times).all() or not np.isfinite(times).all()
            or times[0] <= input_times[0] or np.any(np.diff(times) <= 0)):
        raise ValueError('Initial and output times must be finite and strictly increasing')
    space = np.asarray(raw['space_grid'], dtype=float)
    if space.shape != (*rho.shape, 2):
        raise ValueError('space_grid must have shape (nx, ny, 2)')
    x, y = space[:, 0, 0], space[0, :, 1]
    if not np.allclose(space[..., 0], x[:, None]) or not np.allclose(space[..., 1], y[None, :]):
        raise ValueError('Expected Cartesian (x, y) spatial coordinates')
    xb, dx = _axis_bounds(x)
    yb, dy = _axis_bounds(y)
    coordinate_bounds = (*xb, *yb)
    if physical_bounds is not None:
        physical_bounds = np.asarray(physical_bounds, dtype=float)
        if (physical_bounds.shape != (4,) or not np.isfinite(physical_bounds).all()
                or physical_bounds[0] >= physical_bounds[1]
                or physical_bounds[2] >= physical_bounds[3]):
            raise ValueError('physical_bounds must contain increasing finite axis bounds')
        xb, yb = physical_bounds[:2], physical_bounds[2:]
        dx = float((xb[1]-xb[0])/rho.shape[0])
        dy = float((yb[1]-yb[0])/rho.shape[1])
    bc = np.asarray(raw['boundary_conditions'])
    if bc.shape != (2, 2) or not np.isin(bc, [0, 1, 2]).all():
        raise ValueError('Unsupported boundary condition metadata')
    return {
        **dict(zip(('p0', 'u0', 'v0'), initial)),
        **dict(zip(('p_ref', 'u_ref', 'v_ref'), reference)),
        'rho': rho, 'c': c, 'K': K, 'times': times,
        't0': float(input_times[0]), 't_end': float(times[-1]),
        'bounds': (*xb, *yb), 'dx': dx, 'dy': dy,
        'exported_coordinate_bounds': coordinate_bounds,
        'dt': float(times[0] - input_times[0]),
        'boundary_conditions': bc.astype(int), 'periodic': bool(np.all(bc == 2)),
    }


def load_sample(sample_idx=0, split='train', base_path=HF_BASE_PATH):
    """Read one complete trajectory remotely or from a local Well directory.

    Remote access uses fsspec range reads and may use library caches. Fields
    stay in physical units. Timestamps come from the file; physical cell edges
    come from the maze generator, since exported coordinates are rescaled.
    """
    if split not in ('train', 'valid', 'test'):
        raise ValueError('split must be train, valid, or test')
    if not isinstance(sample_idx, (int, np.integer)) or sample_idx < 0:
        raise ValueError('sample_idx must be a nonnegative integer')
    try:
        from the_well.data import WellDataset
    except ImportError as exc:
        raise ImportError('Loading requires the_well and its Hugging Face dependencies') from exc
    dataset = WellDataset(
        well_base_path=base_path,
        well_dataset_name='acoustic_scattering_maze',
        well_split_name=split,
        full_trajectory_mode=True,
        max_rollout_steps=10**9,  # Default 100 truncates the 201 output frames.
        use_normalization=False,
        normalize_time_grid=False,
        return_grid=True,
    )
    return decode_sample(dataset[sample_idx], dataset.metadata, physical_bounds=MAZE_BOUNDS)


def solve_sample(sample, dt_max=None):
    """Compute at the reference timestamps using the sample's geometry and BCs."""
    solver = AcousticSolver(
        grid=sample['p0'].shape,
        bounds=sample['bounds'],
        boundary_conditions=sample['boundary_conditions'],
    )
    return solver.solve(
        **{name: sample[name] for name in ('p0', 'u0', 'v0', 'rho', 'K')},
        t_range=(sample['t0'], sample['t_end']),
        save_times=sample['times'], dt_max=dt_max,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--split', choices=('train', 'valid', 'test'), default='train')
    parser.add_argument('--base-path', default=HF_BASE_PATH)
    parser.add_argument('--out', type=Path, default=Path('result.npz'))
    args = parser.parse_args()
    sample = load_sample(args.sample, args.split, args.base_path)
    result = solve_sample(sample)
    np.savez_compressed(args.out, **result, **{
        name: sample[name] for name in ('p_ref', 'u_ref', 'v_ref', 'times', 'rho', 'K', 'bounds', 'boundary_conditions')
    })
    print(f'Saved to {args.out}')


if __name__ == '__main__':
    main()

