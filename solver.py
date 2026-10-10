"""
solver.py

Thin wrapper around Clawpack (PyClaw) for solving the acoustic scattering maze
equations on a 2D grid.

System (variable-coefficient acoustics):
    p_t + K(x,y) (u_x + v_y) = 0
    u_t + (1/rho(x,y)) p_x = 0
    v_t + (1/rho(x,y)) p_y = 0

The Riemann solver `riemann.vc_acoustics_2D` expects:
    state.problem_data['rho']  : density field (or scalar)
    state.problem_data['bulk'] : bulk modulus field (or scalar)
    state.problem_data['zz']   : impedance = sqrt(rho * bulk)
    state.problem_data['cc']   : sound speed = sqrt(bulk / rho)

Usage:
    from solver import AcousticSolver
    solver = AcousticSolver(grid=(256, 256), bounds=(0,1,0,1))
    result = solver.solve(p0, u0, v0, rho, K, t_range=(0, 1.99), save_times=times)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

# PyClaw imports
from clawpack import pyclaw
from clawpack import riemann

import logging
logging.getLogger("CLAW").setLevel(logging.WARNING)
logging.getLogger("clawpack").setLevel(logging.WARNING)


@dataclass
class AcousticSolver:
    """Solve the variable-coefficient acoustic system with Clawpack.

    Parameters
    ----------
    grid : tuple of int
        Number of grid cells in (x, y).
    bounds : tuple of (float, float, float, float)
        Domain bounds (x_min, x_max, y_min, y_max).
    """

    grid: Tuple[int, int] = (256, 256)
    bounds: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        nx, ny = self.grid
        x_min, x_max, y_min, y_max = self.bounds

        # --- Riemann solver for variable-coefficient acoustics ---
        self._riemann_solver = riemann.vc_acoustics_2D

        # --- PyClaw solver ---
        self._solver = pyclaw.ClawSolver2D(self._riemann_solver)
        self._solver.dimensional_split = False
        self._solver.limiters = pyclaw.limiters.tvd.MC
        self._solver.cfl_desired = 0.24  # safety factor from The Well docs [citation:10]
        self._solver.cfl_max = 0.25

        # --- Boundary conditions ---
        # From The Well docs: open domain in y, reflective walls in x [citation:10]
        self._solver.bc_lower[0] = pyclaw.BC.wall     # x lower
        self._solver.bc_upper[0] = pyclaw.BC.extrap   # x upper
        self._solver.bc_lower[1] = pyclaw.BC.wall     # y lower
        self._solver.bc_upper[1] = pyclaw.BC.extrap   # y upper

        # Auxiliary boundary conditions (for rho, K fields)
        self._solver.aux_bc_lower[0] = pyclaw.BC.wall
        self._solver.aux_bc_upper[0] = pyclaw.BC.extrap
        self._solver.aux_bc_lower[1] = pyclaw.BC.wall
        self._solver.aux_bc_upper[1] = pyclaw.BC.extrap

        # --- Domain ---
        self._x = pyclaw.Dimension(x_min, x_max, nx, name='x')
        self._y = pyclaw.Dimension(y_min, y_max, ny, name='y')
        self._domain = pyclaw.Domain([self._x, self._y])

    def solve(
        self,
        p0, u0, v0, rho, K,
        t_range=(0.0, 1.0),
        save_times=None,
        dt_max=None,
    ):
        nx, ny = self.grid
    
        state = pyclaw.State(self._domain, num_eqn=3, num_aux=2)
    
        c = np.sqrt(K / rho)
        state.aux[0, :, :] = np.asfortranarray(rho)
        state.aux[1, :, :] = np.asfortranarray(c)
    
        state.problem_data['rho'] = rho
        state.problem_data['bulk'] = K
        state.problem_data['zz'] = np.sqrt(rho * K)
        state.problem_data['cc'] = c
    
        state.q[0, :, :] = np.asfortranarray(p0)
        state.q[1, :, :] = np.asfortranarray(u0)
        state.q[2, :, :] = np.asfortranarray(v0)
    
        dx = (self.bounds[1] - self.bounds[0]) / nx
        dy = (self.bounds[3] - self.bounds[2]) / ny
        c_max = float(c.max())
        if dt_max is None:
            dt_max = 0.24 * min(dx, dy) / c_max
        self._solver.dt_initial = dt_max
    
        claw = pyclaw.Controller()
        if save_times is not None:
            save_times = list(save_times)
            claw.tfinal = float(save_times[-1])
            claw.output_style = 2
            claw.out_times = save_times  # <-- ИСПРАВЛЕНО: out_times, а не output_times
            claw.num_output_times = 0    # <-- Явно отключаем равномерную сетку
        else:
            claw.tfinal = float(t_range[1])
            claw.output_style = 1
            claw.num_output_times = 10
        
        claw.solution = pyclaw.Solution(state, self._domain)
        claw.solver = self._solver

        claw.keep_copy = True
        claw.frames = []

        claw.verbosity = 0
        
        claw.run()
    
        p_list, u_list, v_list, t_list = [], [], [], []
        for frame in claw.frames:
            p_list.append(np.array(frame.q[0, :, :]))
            u_list.append(np.array(frame.q[1, :, :]))
            v_list.append(np.array(frame.q[2, :, :]))
            t_list.append(frame.t)
        
        t_array = np.array(t_list)
        if save_times is not None and len(t_array) > 0:
            t_array[0] = float(save_times[0])
        
        return {
            'p': np.stack(p_list),
            'u': np.stack(u_list),
            'v': np.stack(v_list),
            't': t_array,
        }