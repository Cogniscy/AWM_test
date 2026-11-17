import unittest
import numpy as np
from phoneme_embeddings.capacity_bounds import displacement_bounds,grouped_mse_floor


class CapacityTests(unittest.TestCase):
    def test_exact_rank_and_mean_translation(self):
        matrix=np.array([[1,0,0],[-1,0,0],[0,2,0],[0,-2,0]],dtype=float)
        rows=displacement_bounds(matrix,[0,1,2,3])
        self.assertGreater(rows[1]['oracle_mse_lower_bound'],0)
        self.assertAlmostEqual(rows[2]['oracle_mse_lower_bound'],0)
        self.assertEqual(rows,displacement_bounds(matrix+np.array([3,4,5]),[0,1,2,3]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):displacement_bounds([[float('nan')]], [1])

    def test_conflicting_targets_preclude_zero_deterministic_loss(self):
        self.assertAlmostEqual(grouped_mse_floor([[0.],[1.]],[7,7])['empirical_lookup_mse_floor'],.25)
        self.assertAlmostEqual(grouped_mse_floor([[0.],[1.]],[7,7],[1,3])['empirical_lookup_mse_floor'],.1875)
        self.assertEqual(grouped_mse_floor([[0.],[1.]],[7,8])['empirical_lookup_mse_floor'],0)

    def test_invalid_lookup_weights(self):
        with self.assertRaises(ValueError):grouped_mse_floor([[0.]],[0],[0])
