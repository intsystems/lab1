"""Time-modulated compressibility: beta(x,y,t)=(1/K0(x,y))*b(t).

b(t)=1+epsilon*sin(2*pi*f*t+phase). The pressure equation contains both
K0/b(t) and the source -(b'(t)/b(t))*p; density and momentum equations remain
unchanged. Midpoint material updates and exact source half steps implement
second-order Strang splitting using the existing compiled PyClaw solver.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
import numpy as np

from solver import AcousticSolver


@dataclass
class ModulatedCompressibilitySolver(AcousticSolver):
    amplitude: float = 0.2
    frequency: float = 1.0
    phase: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        for name in ('amplitude', 'frequency', 'phase'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f'{name} must be a finite real scalar')
        if abs(self.amplitude) >= 1:
            raise ValueError('abs(amplitude) must be < 1 to keep compressibility positive')
        if self.frequency < 0:
            raise ValueError('frequency must be nonnegative')

    def modulation(self, time):
        """Dimensionless b(t); frequency is cycles per dataset time unit."""
        return 1+self.amplitude*np.sin(2*np.pi*self.frequency*np.asarray(time)+self.phase)

    def modulation_rate(self, time):
        return self.amplitude*2*np.pi*self.frequency*np.cos(2*np.pi*self.frequency*np.asarray(time)+self.phase)

    def _configure_solver(self, solver, state, rho, K):
        # The exact identity limit must retain the baseline timestep sequence.
        if self.amplitude == 0:
            return
        c0 = np.sqrt(K/rho)
        state.aux[1] = c0/np.sqrt(self.modulation(state.t))
        dx = (self.bounds[1]-self.bounds[0])/self.grid[0]
        dy = (self.bounds[3]-self.bounds[2])/self.grid[1]
        c_max = float(c0.max())/np.sqrt(1-abs(self.amplitude))
        cap = .9*min(dx, dy)/c_max
        if self.frequency > 0:
            cap = min(cap, 1/(80*self.frequency))
        solver.dt_max = min(solver.dt_max, cap)
        solver.dt_initial = min(solver.dt_initial, solver.dt_max)
        solver.source_split = 2
        stage = 0

        def before_step(integrator, current_state):
            # This runs on EVERY attempted step, including CFL retries.
            nonlocal stage
            stage = 0

        def source_step(integrator, current_state, half_dt):
            nonlocal stage
            # PyClaw keeps state.t at the full step's start for BOTH half steps.
            start = current_state.t + (0 if stage == 0 else half_dt)
            current_state.q[0] *= self.modulation(start)/self.modulation(start+half_dt)
            stage += 1

        homogeneous_step = solver.step_hyperbolic

        def midpoint_step(solution):
            # get_dt() has already clipped dt to the requested output time.
            solution.state.aux[1] = c0/np.sqrt(self.modulation(solution.t+solver.dt/2))
            homogeneous_step(solution)

        solver.before_step = before_step
        solver.step_source = source_step
        solver.step_hyperbolic = midpoint_step


def solve_modulated_sample(sample, amplitude=0.2, frequency=1., phase=0., dt_max=None):
    """Use the same maze, initial fields, domain, BCs, and reference times."""
    solver = ModulatedCompressibilitySolver(
        grid=sample['p0'].shape, bounds=sample['bounds'],
        boundary_conditions=sample['boundary_conditions'],
        amplitude=amplitude, frequency=frequency, phase=phase,
    )
    return solver.solve(
        **{name: sample[name] for name in ('p0', 'u0', 'v0', 'rho', 'K')},
        t_range=(sample['t0'], sample['t_end']), save_times=sample['times'], dt_max=dt_max,
    )
