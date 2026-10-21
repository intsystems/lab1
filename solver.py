"""Reusable PyClaw solver for variable-coefficient 2D acoustics.

Arrays have (x, y) axis order. The Riemann solver reads density and sound
speed from aux, rather than the constant-coefficient problem_data dictionary.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class AcousticSolver:
    """Boundary codes: 0 = wall, 1 = open, 2 = periodic (The Well convention)."""

    grid: tuple[int, int] = (256, 256)
    bounds: tuple[float, float, float, float] = (-1., 1., -1., 1.)
    boundary_conditions: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (1, 1))

    def __post_init__(self):
        if len(self.grid) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2 for n in self.grid):
            raise ValueError('grid must contain two integers >= 2')
        if len(self.bounds) != 4 or not np.isfinite(self.bounds).all():
            raise ValueError('bounds must contain four finite values')
        if self.bounds[0] >= self.bounds[1] or self.bounds[2] >= self.bounds[3]:
            raise ValueError('domain bounds must be increasing')
        bc = np.asarray(self.boundary_conditions)
        if bc.shape != (2, 2) or not np.isin(bc, [0, 1, 2]).all():
            raise ValueError('boundary_conditions must be a (2, 2) array of codes 0, 1, 2')
        if any((pair[0] == 2) != (pair[1] == 2) for pair in bc):
            raise ValueError('periodic boundaries must be paired on each axis')

    def _configure_solver(self, solver, state, rho, K):
        """Extension hook for coefficient updates and source terms."""

    def solve(self, p0, u0, v0, rho, K, t_range=(0., 1.), save_times=None, dt_max=None):
        """Return p, u, v at requested times, with actual timestamps in t.

        Coefficients may be scalars or grid-shaped arrays. dt_max caps every
        internal step. Each call creates a fresh state and integrator.
        """
        fields = []
        for name, value in zip(('p0', 'u0', 'v0', 'rho', 'K'), (p0, u0, v0, rho, K)):
            value = np.asarray(value, dtype=float)
            if name in ('rho', 'K') and value.ndim == 0:
                value = np.full(self.grid, value)
            if value.shape != tuple(self.grid) or not np.isfinite(value).all():
                raise ValueError(f'{name} must be finite and have shape {self.grid}')
            if name in ('rho', 'K') and np.any(value <= 0):
                raise ValueError(f'{name} must be strictly positive')
            fields.append(value)
        p0, u0, v0, rho, K = fields
        interval = np.asarray(t_range, dtype=float)
        if interval.shape != (2,) or not np.isfinite(interval).all() or interval[1] <= interval[0]:
            raise ValueError('t_range must be a finite, increasing pair')
        t0, tfinal = interval
        times = np.linspace(t0, tfinal, 11) if save_times is None else np.asarray(save_times, dtype=float)
        if (times.ndim != 1 or times.size == 0 or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0) or times[0] < t0 or times[-1] > tfinal):
            raise ValueError('save_times must be increasing and within t_range')
        c = np.sqrt(K / rho)
        if not np.isfinite(c).all() or np.any(c <= 0):
            raise ValueError('sound speed must be finite and positive')
        dx = (self.bounds[1] - self.bounds[0]) / self.grid[0]
        dy = (self.bounds[3] - self.bounds[2]) / self.grid[1]
        cfl_step = 0.9 * min(dx, dy) / float(c.max())
        if dt_max is None:
            dt_max = cfl_step
        if not np.isscalar(dt_max) or not np.isfinite(dt_max) or dt_max <= 0:
            raise ValueError('dt_max must be finite and positive')
        try:
            from clawpack import pyclaw, riemann
        except ImportError as exc:
            raise ImportError('Solving requires Clawpack with compiled 2D Riemann solvers') from exc
        solver = pyclaw.ClawSolver2D(riemann.vc_acoustics_2D)
        solver.dimensional_split = False
        solver.limiters = pyclaw.limiters.tvd.MC
        # Match the classic unsplit MC solver used by the maze generator.
        # Its 0.9/1.0 defaults differ from the dataset prose's 0.25 CFL.
        solver.cfl_desired, solver.cfl_max = 0.9, 1.0
        solver.dt_initial = min(dt_max, 0.1)
        solver.dt_max = float(dt_max)
        bc_map = {0: pyclaw.BC.wall, 1: pyclaw.BC.extrap, 2: pyclaw.BC.periodic}
        for axis, (lower, upper) in enumerate(self.boundary_conditions):
            solver.bc_lower[axis], solver.bc_upper[axis] = bc_map[lower], bc_map[upper]
            # PyClaw reflects scalar aux arrays at walls without negating them.
            # Match the generator, including heterogeneous boundary material.
            solver.aux_bc_lower[axis], solver.aux_bc_upper[axis] = bc_map[lower], bc_map[upper]
        domain = pyclaw.Domain([
            pyclaw.Dimension(*self.bounds[:2], self.grid[0], name='x'),
            pyclaw.Dimension(*self.bounds[2:], self.grid[1], name='y'),
        ])
        state = pyclaw.State(domain, num_eqn=3, num_aux=2)
        state.t = float(t0)
        state.q[:] = np.stack((p0, u0, v0))
        state.aux[:] = np.stack((rho, c))
        self._configure_solver(solver, state, rho, K)
        include_initial = times[0] == t0
        if times.size == 1 and include_initial:
            return {'p': p0[None].copy(), 'u': u0[None].copy(), 'v': v0[None].copy(), 't': times.copy()}
        claw = pyclaw.Controller()
        claw.solution = pyclaw.Solution(state, domain)
        claw.solver = solver
        claw.keep_copy = True
        claw.output_format = None
        claw.verbosity = 0
        claw.output_style = 2
        # Controller saves the initial frame and skips out_times[0].
        claw.out_times = times.tolist() if include_initial else [float(t0), *times.tolist()]
        claw.tfinal = float(times[-1])
        claw.run()
        frames = claw.frames if include_initial else claw.frames[1:]
        actual_times = np.array([frame.t for frame in frames])
        if actual_times.shape != times.shape or not np.allclose(actual_times, times, rtol=1e-10, atol=1e-12):
            raise RuntimeError('PyClaw did not reach the requested output times')
        return {**{name: np.stack([frame.q[i].copy() for frame in frames])
                   for i, name in enumerate(('p', 'u', 'v'))}, 't': actual_times}
