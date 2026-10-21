"""Offline regression tests; run with python -m unittest discover -s tests."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from acoustic_scattering_maze_graph import build_acoustic_scattering_maze_graph
from graph_builder import GraphBuilder, visualize_graph
from load_and_solve import MAZE_BOUNDS, decode_sample, load_sample, solve_sample
from metrics import align_trajectory, relative_l2_error
from solver import AcousticSolver
from visualization import plot_dashboard, plot_field, plot_fields_grid


class ProjectTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_graph_and_independent_builds(self):
        graph = build_acoustic_scattering_maze_graph()
        self.assertTrue(nx.is_directed_acyclic_graph(graph))
        self.assertEqual(set(nx.ancestors(graph, 'out_dudt')) & {'p', 'u', 'v', 'rho', 'K'}, {'p', 'rho'})
        builder = GraphBuilder()
        builder.add_variable('p')
        copy = builder.build()
        copy.clear()
        self.assertEqual(len(builder.build()), 1)
        with self.assertRaises(KeyError):
            builder.add_edge('p', 'missing')
        builder.add_output('out')
        builder.add_edges([('p', 'out'), ('out', 'p')])
        with self.assertRaises(ValueError):
            builder.build()
        self.assertIsInstance(visualize_graph(graph, colors={'op': 'orange'}), plt.Figure)

    def test_decode_metadata_coordinates_and_times(self):
        # Deliberately permute both variable and constant channels.
        metadata = SimpleNamespace(field_names={0: ['pressure'], 1: ['velocity_y', 'velocity_x']},
                                   constant_field_names={0: ['speed_of_sound', 'density']})
        x = np.array([-0.75, -0.25, 0.25, 0.75])
        y = np.array([-0.5, 0.5])
        space = np.stack(np.meshgrid(x, y, indexing='ij'), axis=-1)
        raw = dict(input_fields=np.ones((1, 4, 2, 3)), output_fields=np.ones((2, 4, 2, 3)),
                   constant_fields=np.broadcast_to([2., 3.], (4, 2, 2)),
                   space_grid=space, input_time_grid=[5.], output_time_grid=[5.1, 5.2],
                   boundary_conditions=[[0, 0], [1, 1]])
        raw['input_fields'][..., 1] = 7
        raw['input_fields'][..., 2] = 9
        sample = decode_sample(raw, metadata)
        np.testing.assert_array_equal(sample['u0'], 9)
        np.testing.assert_array_equal(sample['v0'], 7)
        np.testing.assert_array_equal(sample['K'], 12)
        np.testing.assert_allclose(sample['bounds'], [-1, 1, -1, 1])
        self.assertEqual(sample['t0'], 5)
        self.assertEqual(sample['dx'], 0.5)
        self.assertEqual(sample['dy'], 1)

    def test_maze_export_coordinates_use_generator_cell_edges(self):
        metadata = SimpleNamespace(field_names={0: ['pressure'], 1: ['velocity_x', 'velocity_y']},
                                   constant_field_names={0: ['density', 'speed_of_sound']})
        space = np.stack(np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 4), indexing='ij'), axis=-1)
        raw = dict(input_fields=np.zeros((1, 8, 4, 3)), output_fields=np.zeros((2, 8, 4, 3)),
                   constant_fields=np.broadcast_to([3., 2.], (8, 4, 2)), space_grid=space,
                   input_time_grid=[0.], output_time_grid=[0.02, 0.04],
                   boundary_conditions=[[0, 1], [0, 1]])
        sample = decode_sample(raw, metadata, physical_bounds=MAZE_BOUNDS)
        np.testing.assert_array_equal(sample['bounds'], [-1, 1, -1, 1])
        self.assertEqual(sample['dx'], 0.25)
        self.assertEqual(sample['dy'], 0.5)
        np.testing.assert_array_equal(sample['boundary_conditions'], [[0, 1], [0, 1]])
        np.testing.assert_array_equal(sample['times'], [0.02, 0.04])
        # A generic local sample still derives its edges from true cell centers.
        self.assertNotEqual(decode_sample(raw, metadata)['dx'], sample['dx'])
        with self.assertRaises(ValueError):
            decode_sample(raw, metadata, physical_bounds=(1, -1, -1, 1))

    def test_loader_requests_physical_full_trajectory(self):
        dataset = SimpleNamespace(metadata='metadata')
        constructor = MagicMock()
        with patch.dict('sys.modules', {'the_well.data': SimpleNamespace(WellDataset=constructor)}):
            with patch('load_and_solve.decode_sample') as decode:
                constructor.return_value.__getitem__.return_value = 'raw'
                constructor.return_value.metadata = dataset.metadata
                load_sample(2, 'valid', '/local/well')
                options = constructor.call_args.kwargs
                self.assertTrue(options['full_trajectory_mode'])
                self.assertGreater(options['max_rollout_steps'], 200)
                self.assertFalse(options['use_normalization'])
                self.assertFalse(options['normalize_time_grid'])
                decode.assert_called_once_with('raw', 'metadata', physical_bounds=MAZE_BOUNDS)

    def test_solve_sample_propagates_geometry(self):
        sample = dict(p0=np.zeros((4, 2)), u0=0, v0=0, rho=3, K=4,
                      bounds=(-2, 2, -1, 1), boundary_conditions=((0, 0), (1, 1)),
                      t0=5., t_end=5.2, times=np.array([5.1, 5.2]))
        with patch('load_and_solve.AcousticSolver') as constructor:
            solve_sample(sample, dt_max=0.001)
            self.assertEqual(constructor.call_args.kwargs['grid'], (4, 2))
            self.assertEqual(constructor.call_args.kwargs['bounds'], sample['bounds'])
            options = constructor.return_value.solve.call_args.kwargs
            self.assertEqual(options['t_range'], (5., 5.2))
            self.assertEqual(options['dt_max'], 0.001)

    def test_alignment_rejects_nearest_time(self):
        trajectory = np.arange(12).reshape(3, 2, 2)
        np.testing.assert_array_equal(align_trajectory(trajectory, [0, 1, 2], [1, 2]), trajectory[1:])
        with self.assertRaises(ValueError):
            align_trajectory(trajectory, [0, 1, 2], [0.9, 2])

    def test_error_zero_reference(self):
        reference = np.zeros((2, 3, 4))
        computed = reference.copy()
        computed[1] = 1
        np.testing.assert_array_equal(relative_l2_error(reference, computed), [0, np.inf])
        with self.assertRaises(ValueError):
            relative_l2_error(reference, computed[:, :, :1])

    def test_plot_orientation_and_validation(self):
        field = np.arange(8).reshape(4, 2)
        figure = plot_field(field)
        np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), field.T)
        with self.assertRaises(ValueError):
            plot_fields_grid([])
        with self.assertRaises(ValueError):
            plot_fields_grid([field, field], titles=['one'])
        trajectory = field[None]
        figure = plot_dashboard({'p': trajectory, 't': [1]}, {'p_ref': trajectory, 'times': [1]})
        self.assertIsInstance(figure, plt.Figure)
        with self.assertRaises(ValueError):
            plot_dashboard({'p': trajectory, 't': [0]}, {'p_ref': trajectory, 'times': [1]})

    def test_solver_validation_without_optional_dependency(self):
        with self.assertRaises(ValueError):
            AcousticSolver(grid=(0, 4))
        with self.assertRaises(ValueError):
            AcousticSolver(boundary_conditions=((2, 1), (1, 1)))
        solver = AcousticSolver(grid=(4, 3))
        zeros = np.zeros((4, 3))
        with self.assertRaises(ValueError):
            solver.solve(zeros, zeros, zeros, 0, 4)
        with self.assertRaises(ValueError):
            solver.solve(zeros, zeros, zeros, 3, 4, save_times=[0.1, 0.1])


@unittest.skipUnless(importlib.util.find_spec('clawpack'), 'Clawpack is optional')
class NumericalTests(unittest.TestCase):
    def test_constant_solution_nonzero_start_and_reuse(self):
        solver = AcousticSolver(grid=(8, 6))
        p = np.ones((8, 6))
        zero = np.zeros_like(p)
        for times in ([2.01, 2.02], [2., 2.02], [2.]):
            result = solver.solve(p, zero, zero, 3, 4, t_range=(2, 2.02), save_times=times, dt_max=0.001)
            np.testing.assert_allclose(result['t'], times)
            np.testing.assert_allclose(result['p'], 1)
            np.testing.assert_allclose(result['u'], 0)
            np.testing.assert_allclose(result['v'], 0)

    def test_wall_reflects_material_without_changing_its_sign(self):
        solver = AcousticSolver(grid=(8, 6), boundary_conditions=((0, 1), (0, 1)))
        rho = 3+np.arange(48).reshape(8, 6)/10
        zero = np.zeros_like(rho)
        captured = {}
        def capture(integrator, state, density, bulk_modulus):
            captured['integrator'] = integrator
        with patch.object(solver, '_configure_solver', side_effect=capture):
            solver.solve(zero, zero, zero, rho, 4, t_range=(0, 0.001), save_times=[0.001])
        integrator = captured['integrator']
        self.assertEqual(integrator.cfl_desired, 0.9)
        self.assertEqual(integrator.cfl_max, 1.0)
        ghost = integrator.num_ghost
        expected = np.stack([rho, np.sqrt(4/rho)])
        for i in range(ghost):
            np.testing.assert_allclose(integrator.auxbc[:, ghost-1-i, ghost:-ghost], expected[:, i, :])
            np.testing.assert_allclose(integrator.auxbc[:, ghost:-ghost, ghost-1-i], expected[:, :, i])
        self.assertTrue((integrator.auxbc > 0).all())

    def test_periodic_traveling_wave_converges(self):
        errors = []
        for nx_cells in (32, 64):
            solver = AcousticSolver(grid=(nx_cells, 8), bounds=(0, 1, 0, 1),
                                    boundary_conditions=((2, 2), (2, 2)))
            x = (np.arange(nx_cells) + 0.5) / nx_cells
            p = np.broadcast_to(np.sin(2 * np.pi * x[:, None]), solver.grid).copy()
            # rho=1, K=4 gives c=2, Z=2; a right-moving wave has u=p/Z.
            result = solver.solve(p, p / 2, np.zeros_like(p), 1, 4,
                                  t_range=(0, 0.1), save_times=[0.1])
            exact = np.broadcast_to(np.sin(2 * np.pi * (x[:, None] - 0.2)), solver.grid)
            errors.append(np.linalg.norm(result['p'][0] - exact) / np.linalg.norm(exact))
        self.assertLess(errors[1], 0.04)
        self.assertLess(errors[1], errors[0] * 0.65)


if __name__ == '__main__':
    unittest.main()
