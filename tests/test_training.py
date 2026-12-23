import unittest

from neural_ode import irregular_sampling_demo, run_experiment

# One full seeded experiment shared by the tests in this module (~20 s).
RESULT = run_experiment()
M = RESULT["metrics"]


class TestTraining(unittest.TestCase):
    def test_loss_drops_by_orders_of_magnitude(self):
        self.assertLess(M["node_final_loss"], M["node_initial_loss"] / 100.0)
        self.assertLess(M["node_final_loss"], 0.01)

    def test_held_out_train_window_accuracy(self):
        self.assertLess(M["node_train_rmse"], 0.08)

    def test_extrapolation_beats_resnet_baseline(self):
        # Measured on the seeded run: ~0.046 vs ~0.079. Thresholds keep a
        # wide margin while still requiring a real extrapolation gap.
        self.assertLess(M["node_extrapolation_rmse"], 0.08)
        self.assertLess(M["node_extrapolation_rmse"],
                        0.75 * M["resnet_extrapolation_rmse"])

    def test_step_size_consistency(self):
        # Rolling out at h=0.05 (never trained on) barely changes the ODE
        # model but breaks the discrete ResNet (measured ~0.032 vs ~0.60).
        self.assertLess(M["node_step_change_rmse"], 0.08)
        self.assertGreater(M["resnet_step_change_rmse"],
                           3.0 * M["node_step_change_rmse"])

    def test_irregular_sampling_without_retraining(self):
        demo = irregular_sampling_demo(RESULT["node"])
        self.assertGreater(demo["n_points"], 20)
        self.assertLess(demo["rmse"], 0.08)

    def test_nfe_accounting(self):
        self.assertEqual(M["node_nfe_extrapolation"], 720)   # 180 steps x 4
        self.assertEqual(M["resnet_nfe_extrapolation"], 18)  # 18 steps x 1


if __name__ == "__main__":
    unittest.main()


class _ZeroModel:
    """Stub whose rollout is all zeros, for metric-alignment checks."""

    def rollout(self, z0, ts):
        import numpy as np
        return np.zeros((len(z0), len(ts), 2))

    def nfe(self, n_steps):
        return n_steps


class TestMetricAlignment(unittest.TestCase):
    def test_extrapolation_rmse_uses_aligned_times(self):
        # Regression test: the coarse-grid (ResNet) extrapolation RMSE must
        # compare predictions and truth at the SAME times. With truth equal
        # to t itself and zero predictions, RMSE over t in (6, 18] sampled
        # every 1.0 is sqrt(mean([7^2, ..., 18^2])) exactly.
        import numpy as np
        from neural_ode.baselines import compare_models

        ts_train = np.round(np.arange(0, 6.1, 0.1), 10)
        ts_extra = np.round(np.arange(0, 18.1, 0.1), 10)
        ts_fine = np.round(np.arange(0, 6.1, 0.05), 10)

        def truth(ts):
            return np.broadcast_to(ts[None, :, None], (2, len(ts), 2)).copy()

        m = compare_models(_ZeroModel(), _ZeroModel(), np.zeros((2, 2)),
                           ts_train, truth(ts_train), ts_extra, truth(ts_extra),
                           ts_fine, truth(ts_fine), resnet_stride=10)
        expected = float(np.sqrt(np.mean(np.arange(7.0, 19.0) ** 2)))
        self.assertAlmostEqual(m["resnet_extrapolation_rmse"], expected, places=10)
