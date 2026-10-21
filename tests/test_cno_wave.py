"""Independent exact-mode checks for the external CNO/RPB wave benchmark."""
from pathlib import Path
import tempfile
import unittest
import importlib.util
import numpy as np
import h5py

from cno_wave import exact_pressure, load_cno_wave, recover_coefficients, solve_cno_models


class CnoWaveTests(unittest.TestCase):
    def test_exact_cell_averages(self):
        coefficients = np.zeros((2, 3)); coefficients[1, 2] = 1
        point_value = exact_pressure(coefficients, [.4], [.3], [.2])
        averaged = exact_pressure(coefficients, [.4], [.3], [.2], cell_widths=(.1, .2))
        np.testing.assert_allclose(averaged, point_value*np.sinc(.1)*np.sinc(.3), atol=1e-15)

    def test_sine_reconstruction_and_published_endpoint_check(self):
        coefficients = np.zeros((32, 32))
        coefficients[1, 2] = 0.7
        coefficients[8, 4] = -0.2
        nodes = np.linspace(0, 1, 64)
        initial, final = exact_pressure(coefficients, nodes, nodes, [0, 5])
        np.testing.assert_allclose(recover_coefficients(initial), coefficients, atol=1e-14)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'wave.h5'
            with h5py.File(path, 'w') as dataset:
                group = dataset.create_group('Sample_0_t_5')
                group['input'], group['output'] = initial, final
            sample = load_cno_wave(0, path=path, grid_size=64, times=[0.5, 5])
            self.assertLess(sample['published_endpoint_error'], 1e-13)
            np.testing.assert_array_equal(sample['u0'], 0)
            np.testing.assert_array_equal(sample['v0'], 0)
            np.testing.assert_allclose(sample['K'], .01)
            np.testing.assert_array_equal(sample['times'], [.5, 5])
            with h5py.File(path, 'a') as dataset:
                dataset['Sample_0_t_5/output'][:] *= -1
            with self.assertRaisesRegex(ValueError, 'endpoint disagrees'):
                load_cno_wave(0, path=path)

    def test_invalid_grid_and_indices_rejected_without_download(self):
        for index in (-1, 256, True, .2):
            with self.subTest(index=index), self.assertRaises(ValueError):
                load_cno_wave(index)
        with self.assertRaises(ValueError):
            load_cno_wave(grid_size=32)
        with self.assertRaises(ValueError):
            recover_coefficients(np.ones((64, 64)))

    @unittest.skipUnless(importlib.util.find_spec('clawpack'), 'Clawpack is optional')
    def test_odd_extension_matches_zero_pressure_mode_and_identity_limits(self):
        n = 64
        x = (np.arange(n)+.5)/n
        coefficients = np.zeros((3, 3)); coefficients[1, 2] = 1
        p0 = exact_pressure(coefficients, x, x, [0])[0]
        sample = dict(p0=p0, times=np.array([.2, .5]), t0=0., t_end=.5)
        results = solve_cno_models(sample, anisotropies=(1.,), amplitudes=(0.,))
        expected = np.sin(2*np.pi*x[:, None])*np.sin(3*np.pi*x[None, :])
        expected *= np.cos(.1*np.pi*np.sqrt(13)*.5)
        self.assertLess(np.linalg.norm(results['Isotropic']['p'][-1]-expected)/np.linalg.norm(expected), .01)
        for solution in results.values():
            for name in ('p', 'u', 'v', 't'):
                np.testing.assert_array_equal(solution[name], results['Isotropic'][name])


if __name__ == '__main__':
    unittest.main()
