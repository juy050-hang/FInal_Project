"""Unit tests for the two predictive multiplicity measures."""
import unittest
import numpy as np
from metrics import eligible_mask, disagreement


class MetricsTests(unittest.TestCase):
    def test_unanimous_models(self):
        p = np.array([[0, 1], [0, 1]])
        self.assertEqual(disagreement(p, 0, np.array([True, True])), (0, 0))

    def test_union_larger_than_single_alternative(self):
        p = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]])
        self.assertEqual(disagreement(p, 0, np.array([True, True, True])), (.5, .25))

    def test_ineligible_fit_excluded(self):
        p = np.array([[0, 1], [0, 1], [1, 0]])
        self.assertEqual(disagreement(p, 0, np.array([True, True, False])), (0, 0))

    def test_validation_tolerance(self):
        errors = np.array([29, 30, 31, 32, 33, 37, 38])
        np.testing.assert_array_equal(eligible_mask(errors, 178, .01), [True, True, False, False, False, False, False])
        np.testing.assert_array_equal(eligible_mask(errors, 178, .02), [True, True, True, True, False, False, False])
        np.testing.assert_array_equal(eligible_mask(errors, 178, .05), [True, True, True, True, True, True, False])

    def test_tied_reference_uses_first_minimum(self):
        self.assertEqual(np.argmin([30, 29, 29]), 1)


if __name__ == "__main__":
    unittest.main()
