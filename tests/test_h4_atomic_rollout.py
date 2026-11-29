"""Check the controlled distinction between free, observed and additive rollouts."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from h4_atomic_forecast import per_route, taylor_step
from probe_h4_atomic_direction import POINTS


class AtomicRolloutTest(unittest.TestCase):
    def setUp(self):
        self.route = dict(tcy=-6,lp=9)
        self.state = np.array([[2.,3.,.2,.4,.5]])

    def forecast(self, method):
        return per_route(self.state,None,self.route,lambda *args:taylor_step(method,*args))[0]

    def test_cross_term_is_used_once_for_both_orders(self):
        independent = self.forecast("local_quadratic")
        coupled = self.forecast("local_full")
        np.testing.assert_allclose(coupled[:2], independent[:2])
        np.testing.assert_allclose(coupled[2:]-independent[2:], [-27., -27.])
        self.assertAlmostEqual(coupled[0]+coupled[2],coupled[1]+coupled[3])

    def test_true_intermediate_cannot_change_first_step(self):
        normal = self.forecast("local_linear")
        diagnostic = per_route(self.state,None,self.route,
                               lambda *args:taylor_step("local_linear",*args),
                               [self.state+1,self.state-1])[0]
        np.testing.assert_allclose(normal[:2],diagnostic[:2])
        self.assertFalse(np.allclose(normal[2:],diagnostic[2:]))

    def test_explicit_probes_omit_both_intermediates_and_ends(self):
        for t,l in ((-4,6),(-6,9)):
            self.assertFalse(set(POINTS).intersection(((t,0),(0,l),(t,l))))
