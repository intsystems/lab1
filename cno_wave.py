"""CNO/RPB wave test cases with verified exact sine-series references.

Reference: https://arxiv.org/html/2302.01178v2, Appendix C.3.2.
The test archive contains p(x,y,0) and p(x,y,5), not an observed trajectory.
Intermediate references are evaluated from its published exact solution after
checking the recovered sine coefficients against both stored fields.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import zipfile
import numpy as np

ARCHIVE_URL = 'https://zenodo.org/records/10406879/files/data.zip?download=1'
MEMBER = 'data/WaveData_64x64_OUT.h5'
DEFAULT_FILE = Path(__file__).resolve().parent/'data'/'cno_wave'/'WaveData_64x64_OUT.h5'
SOUND_SPEED = 0.1
FINAL_TIME = 5.0
MODES = 32  # Published out-of-distribution test cases.


def download_cno_wave(path=DEFAULT_FILE):
    """Extract only the 16 MB compressed wave test member via HTTP range reads."""
    path = Path(path)
    if path.exists():
        return path
    from remote_archive import HTTPRangeFile
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.h5')
    try:
        with HTTPRangeFile(ARCHIVE_URL, block_size=8*1024*1024) as remote:
            with zipfile.ZipFile(remote) as archive, archive.open(MEMBER) as source:
                with temporary.open('wb') as target:
                    shutil.copyfileobj(source, target, 1024*1024)
        # ZipFile verifies the member CRC when the stream reaches EOF.
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def sine_basis(coordinates, modes):
    return np.sin(np.pi*np.outer(np.asarray(coordinates), np.arange(1, modes+1)))


def recover_coefficients(initial, modes=MODES):
    """Exact band-limited change of basis on the published endpoint grid."""
    initial = np.asarray(initial, dtype=float)
    if (initial.ndim != 2 or min(initial.shape) < modes+2
            or not np.isfinite(initial).all()):
        raise ValueError('Expected a finite nodal field resolving the sine modes')
    sx = sine_basis(np.linspace(0, 1, initial.shape[0]), modes)
    sy = sine_basis(np.linspace(0, 1, initial.shape[1]), modes)
    coefficients = np.linalg.lstsq(sx, initial, rcond=None)[0]
    coefficients = np.linalg.lstsq(sy, coefficients.T, rcond=None)[0].T
    residual = np.linalg.norm(sx@coefficients@sy.T-initial)/max(np.linalg.norm(initial), 1e-30)
    if residual > 1e-5:
        raise ValueError(f'Initial field does not match the published sine grid: residual={residual:g}')
    return coefficients


def exact_pressure(coefficients, x, y, times, *, cell_widths=None):
    """Published solution at points, or exact cell averages about those points."""
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim != 2 or not np.isfinite(coefficients).all():
        raise ValueError('Expected finite 2D sine coefficients')
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError('Expected finite evaluation times')
    sx, sy = sine_basis(x, coefficients.shape[0]), sine_basis(y, coefficients.shape[1])
    i, j = np.meshgrid(np.arange(1, coefficients.shape[0]+1),
                       np.arange(1, coefficients.shape[1]+1), indexing='ij')
    if cell_widths is not None:
        widths = np.asarray(cell_widths, dtype=float)
        if widths.shape != (2,) or not np.isfinite(widths).all() or np.any(widths <= 0):
            raise ValueError('cell_widths must be two finite positive widths')
        coefficients = coefficients*np.sinc(i*widths[0]/2)*np.sinc(j*widths[1]/2)
    omega = SOUND_SPEED*np.pi*np.sqrt(i*i+j*j)
    return np.stack([sx@(coefficients*np.cos(omega*t))@sy.T for t in times])


def load_cno_wave(sample_idx=0, *, path=DEFAULT_FILE, grid_size=128, times=None):
    """Read an original test case, validate its endpoint, and sample exact cell centers.

    rho=1 fixes the arbitrary density scale, K=c**2. The exact cosine time
    dependence specifies p_t(0)=0, realized by zero initial particle velocity.
    No model parameter or time scale is fitted to the reference output.
    """
    if (isinstance(sample_idx, (bool, np.bool_)) or not isinstance(sample_idx, (int, np.integer))
            or not 0 <= sample_idx < 256):
        raise ValueError('sample_idx must be an integer in [0, 256)')
    if isinstance(grid_size, bool) or not isinstance(grid_size, (int, np.integer)) or grid_size < 64:
        raise ValueError('grid_size must be an integer >= 64')
    import h5py
    with h5py.File(download_cno_wave(path), 'r') as dataset:
        group = dataset[f'Sample_{sample_idx}_t_5']
        initial = np.asarray(group['input']).squeeze()
        final = np.asarray(group['output']).squeeze()
    coefficients = recover_coefficients(initial)
    reference_final = exact_pressure(coefficients, np.linspace(0, 1, initial.shape[0]),
                                     np.linspace(0, 1, initial.shape[1]), [FINAL_TIME])[0]
    endpoint_error = np.linalg.norm(reference_final-final)/max(np.linalg.norm(final), 1e-30)
    if endpoint_error > 1e-5:
        raise ValueError(f'Published endpoint disagrees with exact wave reference: {endpoint_error:g}')
    times = np.linspace(0.1, FINAL_TIME, 50) if times is None else np.asarray(times, dtype=float)
    if (times.ndim != 1 or times.size == 0 or not np.isfinite(times).all()
            or times[0] <= 0 or times[-1] > FINAL_TIME or np.any(np.diff(times) <= 0)):
        raise ValueError('Output times must increase in (0, 5]')
    centers = (np.arange(grid_size)+0.5)/grid_size
    widths = (1/grid_size, 1/grid_size)
    p0 = exact_pressure(coefficients, centers, centers, [0.], cell_widths=widths)[0]
    rho = np.ones_like(p0)
    return dict(p0=p0, u0=np.zeros_like(p0), v0=np.zeros_like(p0), rho=rho,
                c=rho*SOUND_SPEED, K=rho*SOUND_SPEED**2,
                p_ref=exact_pressure(coefficients, centers, centers, times, cell_widths=widths),
                times=times, t0=0., t_end=float(times[-1]), bounds=(0., 1., 0., 1.),
                dx=1/grid_size, dy=1/grid_size, coefficients=coefficients,
                sample_idx=int(sample_idx), published_endpoint_error=float(endpoint_error),
                reference_kind='Published exact solution; stored endpoint independently checked')


def solve_cno_models(sample, *, anisotropies=(0.5, 2.), amplitudes=(0.1, 0.2), frequency=1.):
    """Solve all variants with zero-pressure edges via an exact odd periodic extension.

    Odd pressure on a doubled periodic square gives p=0 at x,y=0,1. This is
    pressure release, not the reflective-velocity wall condition of the maze.
    All solvers use the same extended grid and their physical output is cropped
    to the original square. No existing maze solver or boundary code is changed.
    """
    from load_and_solve import solve_sample
    from anisotropy import solve_anisotropic_sample
    from compressibility import solve_modulated_sample
    p0 = np.asarray(sample['p0'])
    n = p0.shape[0]
    if p0.shape != (n, n):
        raise ValueError('The CNO extension requires a square grid')
    # Cell-centered odd reflection; the reflected velocity parity is generated
    # by the acoustic equations from zero initial velocities.
    extended_p = np.concatenate([p0, -p0[::-1]], axis=0)
    extended_p = np.concatenate([extended_p, -extended_p[:, ::-1]], axis=1)
    extended = dict(sample, p0=extended_p, u0=np.zeros_like(extended_p), v0=np.zeros_like(extended_p),
                    rho=np.ones_like(extended_p), c=np.full_like(extended_p, SOUND_SPEED),
                    K=np.full_like(extended_p, SOUND_SPEED**2), bounds=(0., 2., 0., 2.),
                    boundary_conditions=((2, 2), (2, 2)))
    results = {'Isotropic': solve_sample(extended)}
    for a in anisotropies:
        results[f'Anisotropic (a = {a:g})'] = solve_anisotropic_sample(extended, anisotropy=a)
    for amplitude in amplitudes:
        label = rf'Time-modulated ($\varepsilon = {amplitude:g}$)'
        results[label] = solve_modulated_sample(extended, amplitude=amplitude, frequency=frequency)
    return {label: {key: values[:, :n, :n].copy() if key in ('p', 'u', 'v') else values
                    for key, values in solution.items()} for label, solution in results.items()}
