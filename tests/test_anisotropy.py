"""Regression and analytical validation of the anisotropic acoustic equations."""
import importlib.util
import unittest

from plotting_setup import configure_matplotlib
configure_matplotlib()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from anisotropy import AnisotropicAcousticSolver
from anisotropic_acoustic_graph import build_anisotropic_acoustic_graph
from solver import AcousticSolver
from visualization import plot_anisotropy_comparison, plot_reference_errors


class AnisotropyTests(unittest.TestCase):
    def test_error_curves_share_dataset_reference(self):
        sample = {'p_ref': np.ones((2, 4, 3)), 'times': [1., 2.]}
        models = {
            'Isotropic (a = 1)': {'p': np.ones((3, 4, 3))*2, 't': [0., 1., 2.]},
            'Anisotropic (a = 2)': {'p': np.ones((2, 4, 3))*3, 't': [1., 2.]},
        }
        fig = plot_reference_errors(models, sample)
        lines = fig.axes[0].lines
        np.testing.assert_allclose(lines[0].get_ydata(), [1, 1])
        np.testing.assert_allclose(lines[1].get_ydata(), [2, 2])
        self.assertEqual([line.get_label() for line in lines], list(models))
        plt.close(fig)
        models['Anisotropic (a = 2)']['t'] = [1., 2.1]
        with self.assertRaises(ValueError):
            plot_reference_errors(models, sample)
        with self.assertRaises(ValueError):
            plot_reference_errors({}, sample)

    def test_parameter_validation(self):
        for a in (0, -1, np.inf, np.nan, True, [2], '2', 1+0j):
            with self.subTest(a=a), self.assertRaises(ValueError):
                AnisotropicAcousticSolver(anisotropy=a)

    def test_graph_dependencies(self):
        graph = build_anisotropic_acoustic_graph()
        self.assertTrue(nx.is_directed_acyclic_graph(graph))
        inputs = {n for n in graph if graph.in_degree(n) == 0}
        self.assertEqual(nx.ancestors(graph, 'out_dpdt') & inputs, {'K', 'u', 'v'})
        for output in ('out_dudt', 'out_dvdt'):
            self.assertEqual(nx.ancestors(graph, output) & inputs, {'a', 'rho', 'p'})
        for derivative, field in [('d_dx_p', 'p'), ('d_dy_p', 'p'), ('d_dx_u', 'u'), ('d_dy_v', 'v')]:
            self.assertEqual(graph.nodes[derivative]['type'], 'op')
            self.assertEqual(list(graph.predecessors(derivative)), [field])

    def test_comparison_uses_baseline_and_exact_times(self):
        baseline = {'p': np.ones((2, 4, 3)), 't': [1., 2.]}
        modified = {'p': np.ones((2, 4, 3))*2, 't': [1., 2.]}
        fig = plot_anisotropy_comparison(baseline, modified, 2)
        np.testing.assert_allclose(fig.axes[-1].lines[0].get_ydata(), [1, 1])
        plt.close(fig)
        modified['t'] = [1., 2.1]
        with self.assertRaises(ValueError):
            plot_anisotropy_comparison(baseline, modified, 2)


@unittest.skipUnless(importlib.util.find_spec('clawpack'), 'Clawpack is optional')
class AnisotropicNumericalTests(unittest.TestCase):
    def test_isotropic_limit_with_heterogeneous_material_and_nonzero_velocities(self):
        rng = np.random.default_rng(3)
        shape = (12, 10)
        fields = [rng.normal(size=shape) for _ in range(3)]
        rho = np.full(shape, 3.)
        rho[6:] = 1e6
        initial_copies = [field.copy() for field in fields]
        options = dict(grid=shape, bounds=(-1, 1, -2, 2))
        solve_options = dict(t_range=(2., 2.01), save_times=[2.005, 2.01])
        baseline = AcousticSolver(**options).solve(*fields, rho, 4, **solve_options)
        modified = AnisotropicAcousticSolver(**options, anisotropy=1).solve(*fields, rho, 4, **solve_options)
        for name in ('p', 'u', 'v', 't'):
            np.testing.assert_array_equal(modified[name], baseline[name])
        for field, original in zip(fields, initial_copies):
            np.testing.assert_array_equal(field, original)

    def test_directional_wave_speeds_and_convergence(self):
        # a=4, rho=1, K=4 => cx=1, cy=4, Zx=4, Zy=1.
        for axis, speed, impedance in ((0, 1., 4.), (1, 4., 1.)):
            errors = []
            for n in (32, 64):
                shape = (n, 8) if axis == 0 else (8, n)
                x = (np.arange(n) + 0.5) / n
                profile = np.sin(2*np.pi*x)
                p = np.broadcast_to(profile[:, None] if axis == 0 else profile[None, :], shape).copy()
                u, v = np.zeros(shape), np.zeros(shape)
                if axis == 0:
                    u = p / impedance
                else:
                    v = p / impedance
                solver = AnisotropicAcousticSolver(grid=shape, bounds=(0, 1, 0, 1),
                    boundary_conditions=((2, 2), (2, 2)), anisotropy=4)
                result = solver.solve(p, u, v, 1, 4, t_range=(0, .05), save_times=[.05])
                expected_profile = np.sin(2*np.pi*(x-speed*.05))
                expected = np.broadcast_to(expected_profile[:, None] if axis == 0 else expected_profile[None, :], shape)
                errors.append(np.linalg.norm(result['p'][0]-expected)/np.linalg.norm(expected))
                np.testing.assert_allclose(result['u' if axis == 0 else 'v'][0], result['p'][0]/impedance, atol=1e-12)
            self.assertLess(errors[-1], .04)
            self.assertLess(errors[-1], .65*errors[0])

    def test_oblique_plane_wave(self):
        # Checks coupling between both spatial directions, not just 1D slices.
        n, a, K, rho, t = 64, 2., 4., 1., .05
        x = (np.arange(n)+.5)/n
        X, Y = np.meshgrid(x, x, indexing='ij')
        k = 2*np.pi
        omega = np.sqrt(K/rho*(k*k/a+a*k*k))
        pressure = np.sin(k*(X+Y))
        solver = AnisotropicAcousticSolver(grid=(n, n), bounds=(0, 1, 0, 1),
            boundary_conditions=((2, 2), (2, 2)), anisotropy=a)
        result = solver.solve(pressure, k*pressure/(a*rho*omega), a*k*pressure/(rho*omega),
                              rho, K, t_range=(0, t), save_times=[t])
        expected = np.sin(k*(X+Y)-omega*t)
        error = np.linalg.norm(result['p'][0]-expected)/np.linalg.norm(expected)
        self.assertLess(error, .025)

    def test_material_interface_pressure_and_physical_velocity(self):
        shape = (256, 8)
        pressure = np.zeros(shape)
        pressure[:128] = 1
        rho = np.ones(shape)
        rho[128:] = 9
        solver = AnisotropicAcousticSolver(grid=shape, bounds=(-1, 1, 0, 1), anisotropy=4)
        result = solver.solve(pressure, np.zeros(shape), np.zeros(shape), rho, 4,
                              t_range=(0, .15), save_times=[.15])
        # Riemann star state: p*=Z_right/(Z_left+Z_right)=3/4,
        # u*=1/(Z_left+Z_right)=1/16, with Z_left=4 and Z_right=12.
        np.testing.assert_allclose(result['p'][0, 127:130], .75, atol=2e-3)
        np.testing.assert_allclose(result['u'][0, 127:130], 1/16, atol=2e-4)
        np.testing.assert_allclose(result['v'], 0, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
