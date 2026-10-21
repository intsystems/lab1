"""Constant, axis-aligned density anisotropy using an exact coordinate transform.

For rho_x = a*rho and rho_y = rho/a, set X=sqrt(a)*x, Y=y/sqrt(a),
U=sqrt(a)*u, V=v/sqrt(a). The PDE in (X,Y,p,U,V) is isotropic acoustics
with the original rho and K. Pressure and material arrays retain their indices.
This supports a global scalar a, not spatially varying or rotated tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
import numpy as np

from solver import AcousticSolver


@dataclass
class AnisotropicAcousticSolver(AcousticSolver):
    """Solve p_t=-K(u_x+v_y), u_t=-p_x/(a*rho), v_t=-a*p_y/rho."""

    anisotropy: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if (isinstance(self.anisotropy, (bool, np.bool_))
                or not isinstance(self.anisotropy, Real)
                or not np.isfinite(self.anisotropy) or self.anisotropy <= 0):
            raise ValueError('anisotropy must be a finite positive real scalar')

    def solve(self, p0, u0, v0, rho, K, t_range=(0., 1.), save_times=None, dt_max=None):
        """Return pressure and physical velocities on the original sample grid.

        The coordinate transform also changes directional cell widths, so the
        underlying solver's CFL condition accounts for c_x=c/sqrt(a), c_y=c*sqrt(a).
        Wall, open, and periodic boundaries retain their types under scaling.
        """
        scale = np.sqrt(float(self.anisotropy))
        xmin, xmax, ymin, ymax = self.bounds
        solver = AcousticSolver(
            grid=self.grid,
            bounds=(xmin * scale, xmax * scale, ymin / scale, ymax / scale),
            boundary_conditions=self.boundary_conditions,
        )
        result = solver.solve(
            p0, np.asarray(u0) * scale, np.asarray(v0) / scale, rho, K,
            t_range=t_range, save_times=save_times, dt_max=dt_max,
        )
        result['u'] /= scale
        result['v'] *= scale
        return result


def solve_anisotropic_sample(sample, anisotropy=2., dt_max=None):
    """Solve a maze sample with changed inertia and unchanged rho, K, and p0."""
    solver = AnisotropicAcousticSolver(
        grid=sample['p0'].shape, bounds=sample['bounds'],
        boundary_conditions=sample['boundary_conditions'], anisotropy=anisotropy,
    )
    return solver.solve(
        **{name: sample[name] for name in ('p0', 'u0', 'v0', 'rho', 'K')},
        t_range=(sample['t0'], sample['t_end']), save_times=sample['times'], dt_max=dt_max,
    )
