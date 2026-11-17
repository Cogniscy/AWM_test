import unittest
import numpy as np
from phoneme_embeddings.capacity_bounds import displacement_bounds


class CapacityTests(unittest.TestCase):
    def test_exact_rank_and_mean_translation(self):
        matrix=np.array([[1,0,0],[-1,0,0],[0,2,0],[0,-2,0]],dtype=float)
        rows=displacement_bounds(matrix,[0,1,2,3])
        self.assertGreater(rows[1]['oracle_mse_lower_bound'],0)
        self.assertAlmostEqual(rows[2]['oracle_mse_lower_bound'],0)
        self.assertEqual(rows,displacement_bounds(matrix+np.array([3,4,5]),[0,1,2,3]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):displacement_bounds([[float('nan')]], [1])
