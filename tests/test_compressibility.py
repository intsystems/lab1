"""Analytical and numerical checks for time-modulated compressibility."""
import importlib.util
from types import SimpleNamespace
import unittest
import networkx as nx
import numpy as np

from compressibility import ModulatedCompressibilitySolver
from modulated_acoustic_graph import build_modulated_acoustic_graph
from solver import AcousticSolver


class CompressibilityTests(unittest.TestCase):
    def test_parameters_and_modulation(self):
        for options in ({'amplitude': 1}, {'amplitude': -1}, {'frequency': -1},
                        {'phase': np.inf}, {'amplitude': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ModulatedCompressibilitySolver(**options)
        solver = ModulatedCompressibilitySolver(amplitude=.2, frequency=2, phase=.3)
        times = np.linspace(0, 1, 20)
        step = 1e-6
        np.testing.assert_allclose((solver.modulation(times+step)-solver.modulation(times-step))/(2*step),
                                   solver.modulation_rate(times), rtol=1e-7, atol=1e-9)
        self.assertTrue(np.all(solver.modulation(times) >= .8))

    def test_graph_contains_pressure_source(self):
        graph = build_modulated_acoustic_graph()
        self.assertTrue(nx.is_directed_acyclic_graph(graph))
        self.assertTrue({'p', 'epsilon', 'Omega', 'phase', 't', 'K0', 'u', 'v'}
                        <= nx.ancestors(graph, 'out_dpdt'))
        inputs = {n for n in graph if graph.in_degree(n) == 0}
        self.assertEqual(nx.ancestors(graph, 'out_dudt') & inputs, {'p', 'rho'})
        for derivative, field in [('d_dx_p', 'p'), ('d_dy_p', 'p'), ('d_dx_u', 'u'), ('d_dy_v', 'v')]:
            self.assertEqual(graph.nodes[derivative]['type'], 'op')
            self.assertEqual(list(graph.predecessors(derivative)), [field])
        self.assertIn(('neg_source', 'add_pressure_rhs'), graph.edges)

    def test_source_stage_resets_for_retry_and_uses_clipped_step(self):
        model = ModulatedCompressibilitySolver(grid=(4, 3), amplitude=.3, frequency=2, phase=.1)
        state = SimpleNamespace(t=.17, q=np.ones((3, 4, 3)), aux=np.ones((2, 4, 3)))
        solver = SimpleNamespace(dt_max=1., dt_initial=1., dt=.003, step_hyperbolic=lambda solution: None)
        model._configure_solver(solver, state, np.ones((4, 3)), np.ones((4, 3))*4)
        solver.before_step(solver, state)
        solver.step_source(solver, state, solver.dt/2)
        # Mimic a rejected step: PyClaw restores q and starts another attempt.
        state.q[:] = 1
        solver.dt = .001
        solver.before_step(solver, state)
        solver.step_source(solver, state, solver.dt/2)
        solver.step_hyperbolic(SimpleNamespace(state=state, t=state.t))
        solver.step_source(solver, state, solver.dt/2)
        np.testing.assert_allclose(state.q[0], model.modulation(.17)/model.modulation(.171), atol=1e-14)
        np.testing.assert_allclose(state.aux[1], 2/np.sqrt(model.modulation(.1705)))


@unittest.skipUnless(importlib.util.find_spec('clawpack'), 'Clawpack is optional')
class ModulatedNumericalTests(unittest.TestCase):
    def test_zero_amplitude_matches_baseline(self):
        rng = np.random.default_rng(9)
        shape = (12, 10)
        fields = [rng.normal(size=shape) for _ in range(3)]
        rho = np.ones(shape)*3
        rho[6:] = 1e6
        options = dict(grid=shape, bounds=(-1, 1, -1, 1))
        solve_options = dict(t_range=(2, 2.01), save_times=[2.005, 2.01])
        baseline = AcousticSolver(**options).solve(*fields, rho, 4, **solve_options)
        modified = ModulatedCompressibilitySolver(**options, amplitude=0).solve(*fields, rho, 4, **solve_options)
        for name in ('p', 'u', 'v', 't'):
            np.testing.assert_array_equal(modified[name], baseline[name])

    def test_uniform_pressure_invariant_nonzero_start_and_reuse(self):
        shape = (8, 6)
        model = ModulatedCompressibilitySolver(grid=shape, amplitude=.3, frequency=3, phase=.4)
        times = np.array([.17, .185, .20])
        for _ in range(2):
            result = model.solve(np.ones(shape)*2, np.zeros(shape), np.zeros(shape), 3, 4,
                                 t_range=(times[0], times[-1]), save_times=times)
            expected = 2*model.modulation(times[0])/model.modulation(times)
            np.testing.assert_allclose(result['p'], np.broadcast_to(expected[:, None, None], result['p'].shape), atol=1e-12)
            np.testing.assert_allclose(result['u'], 0, atol=1e-14)
            np.testing.assert_allclose(result['v'], 0, atol=1e-14)

    def test_standing_wave_against_independent_fourier_ode_and_grid_convergence(self):
        # p=A(t)*cos(kx), u=B(t)*sin(kx): A'=-K0*k*B/b-b'/b*A, B'=k*A/rho.
        amplitude, frequency, phase, end = .2, 2., .3, .15
        k, K, rho = 2*np.pi, 4., 1.
        model = ModulatedCompressibilitySolver(amplitude=amplitude, frequency=frequency, phase=phase)
        def rhs(t, q):
            b = model.modulation(t)
            return np.array([-K*k*q[1]/b-model.modulation_rate(t)*q[0]/b, k*q[0]/rho])
        q = np.array([1., 0.])
        nsteps = 3000
        dt = end/nsteps
        for i in range(nsteps):
            t = i*dt
            k1 = rhs(t, q); k2 = rhs(t+dt/2, q+dt*k1/2)
            k3 = rhs(t+dt/2, q+dt*k2/2); k4 = rhs(t+dt, q+dt*k3)
            q += dt*(k1+2*k2+2*k3+k4)/6
        errors = []
        for n in (32, 64):
            shape = (n, 8)
            x = (np.arange(n)+.5)/n
            p = np.broadcast_to(np.cos(k*x[:, None]), shape).copy()
            solver = ModulatedCompressibilitySolver(grid=shape, bounds=(0, 1, 0, 1),
                boundary_conditions=((2, 2), (2, 2)), amplitude=amplitude, frequency=frequency, phase=phase)
            result = solver.solve(p, np.zeros(shape), np.zeros(shape), rho, K, t_range=(0, end), save_times=[end])
            expected_p = np.broadcast_to(q[0]*np.cos(k*x[:, None]), shape)
            expected_u = np.broadcast_to(q[1]*np.sin(k*x[:, None]), shape)
            error = np.sqrt(np.mean((result['p'][0]-expected_p)**2)+np.mean((result['u'][0]-expected_u)**2))
            errors.append(error)
            np.testing.assert_allclose(result['v'], 0, atol=1e-13)
        self.assertLess(errors[-1], .025)
        self.assertLess(errors[-1], errors[0]*.7)


if __name__ == '__main__':
    unittest.main()
