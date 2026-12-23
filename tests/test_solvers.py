import unittest

import numpy as np

from neural_ode import NFECounter, integrate


class TestSolverOrder(unittest.TestCase):
    """y' = -y, y(0) = 1 has exact solution e^-t: measure convergence order."""

    def _errors(self, method):
        errs = []
        for n in (10, 20, 40):
            ts = np.linspace(0.0, 1.0, n + 1)
            z = integrate(lambda z, t: -z, np.array([1.0]), ts, method=method)
            errs.append(abs(z[-1, 0] - np.exp(-1.0)))
        return errs

    def test_rk4_is_fourth_order(self):
        errs = self._errors("rk4")
        # Halving h should shrink the error ~16x for a 4th-order method.
        self.assertGreater(errs[0] / errs[1], 12.0)
        self.assertGreater(errs[1] / errs[2], 12.0)
        self.assertLess(errs[2], 1e-8)

    def test_euler_is_first_order(self):
        errs = self._errors("euler")
        self.assertGreater(errs[0] / errs[1], 1.8)
        self.assertLess(errs[0] / errs[1], 2.3)

    def test_irregular_grid_integration(self):
        ts = np.array([0.0, 0.03, 0.2, 0.21, 0.55, 0.9, 1.0])
        z = integrate(lambda z, t: -z, np.array([1.0]), ts, method="rk4",
                      substeps=10)
        np.testing.assert_allclose(z[:, 0], np.exp(-ts), atol=1e-6)

    def test_nfe_counting(self):
        counter = NFECounter(lambda z, t: -z)
        ts = np.linspace(0.0, 1.0, 11)
        integrate(counter, np.array([1.0]), ts, method="rk4")
        self.assertEqual(counter.nfe, 40)  # 10 steps x 4 stages
        counter = NFECounter(lambda z, t: -z)
        integrate(counter, np.array([1.0]), ts, method="euler")
        self.assertEqual(counter.nfe, 10)


if __name__ == "__main__":
    unittest.main()
