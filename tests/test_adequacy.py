"""Adequacy checks against flattening, rescaling, and sign reversal."""
import unittest
import numpy as np
from metrics import spatial_adequacy, coefficient_of_determination, maze_path_mask


class AdequacyTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([-3., -1., 1., 3.]).reshape(1, 2, 2)

    def test_perfect_flat_and_anticorrelated_fields(self):
        self.assertEqual(spatial_adequacy(self.ref, self.ref)['ccc'][0], 1)
        flat = np.zeros_like(self.ref)
        scores = spatial_adequacy(self.ref, flat)
        self.assertEqual(scores['ccc'][0], 0)
        self.assertEqual(scores['correlation'][0], 0)
        self.assertEqual(scores['contrast'][0], 0)
        self.assertEqual(coefficient_of_determination(self.ref, flat), 0)
        self.assertEqual(spatial_adequacy(self.ref, -self.ref)['ccc'][0], -1)
        self.assertEqual(coefficient_of_determination(self.ref, -self.ref), -3)

    def test_correlation_does_not_hide_shrinkage_or_bias(self):
        scores = spatial_adequacy(self.ref, .01*self.ref)
        self.assertAlmostEqual(scores['correlation'][0], 1)
        self.assertAlmostEqual(scores['contrast'][0], .01)
        self.assertAlmostEqual(scores['ccc'][0], .02/1.0001)
        self.assertLess(spatial_adequacy(self.ref, self.ref+10)['ccc'][0], .1)

    def test_mask_and_constant_reference(self):
        mask = np.array([[True, True], [False, False]])
        changed = self.ref.copy()
        changed[:, 1] = 1000
        self.assertAlmostEqual(spatial_adequacy(self.ref, changed, mask)['ccc'][0], 1)
        self.assertLess(spatial_adequacy(self.ref, changed)['ccc'][0], 1)
        with self.assertRaises(ValueError):
            spatial_adequacy(self.ref, self.ref, np.zeros((2, 2), dtype=bool))
        constant = np.ones_like(self.ref)
        self.assertEqual(spatial_adequacy(constant, constant)['ccc'][0], 1)
        self.assertEqual(coefficient_of_determination(constant, constant), 1)
        self.assertEqual(coefficient_of_determination(constant, constant+1), 0)

    def test_r2_preserves_squared_error_ranking(self):
        predictions = [np.zeros_like(self.ref), .2*self.ref, self.ref]
        r2 = [coefficient_of_determination(self.ref, p) for p in predictions]
        sse = [np.sum((self.ref-p)**2) for p in predictions]
        self.assertEqual(list(np.argsort(sse)), list(np.argsort(-np.array(r2))))

    def test_path_density_mask(self):
        rho = np.array([[3., 1e6], [1e6, 3.]])
        np.testing.assert_array_equal(maze_path_mask(rho), rho == 3)
        self.assertTrue(maze_path_mask(np.ones((2, 2))).all())

if __name__ == '__main__':
    unittest.main()
