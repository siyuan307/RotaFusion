import unittest
import numpy as np

from rotafusion.metrics import evaluate_metrics


class FusionMetricsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(12345)
        self.a, self.b, self.f = [rng.uniform(0, 255, (64, 64)) for _ in range(3)]

    def test_reference_golden(self):
        expected = {'Qabf': 0.12881085562597017, 'VIF': 0.002926798725127782,
                    'SCD': -0.032832852754816705, 'EN': 7.946530999825659,
                    'SD': 73.63344692092745, 'SF': 148.17641394003212}
        result = evaluate_metrics(self.a, self.b, self.f)
        self.assertEqual(set(result), set(expected))
        for name, value in expected.items():
            self.assertAlmostEqual(result[name], value, places=10, msg=name)

    def test_identity_and_source_order(self):
        same = evaluate_metrics(self.a, self.a, self.a)
        self.assertAlmostEqual(same['VIF'], 2.0, places=8)
        forward = evaluate_metrics(self.a, self.b, self.f)
        reverse = evaluate_metrics(self.b, self.a, self.f)
        for key in forward:
            self.assertAlmostEqual(forward[key], reverse[key], places=12, msg=key)
        self.assertTrue(all(np.isfinite(v) for v in forward.values()))

    def test_constant_and_checkerboard(self):
        z = np.zeros((64, 64), dtype=float)
        result = evaluate_metrics(z, z, z)
        for name in ('Qabf', 'VIF', 'SCD'):
            self.assertTrue(np.isnan(result[name]), name)
        for name in ('EN', 'SD', 'SF'):
            self.assertEqual(result[name], 0)
        board = (np.indices((64, 64)).sum(axis=0) % 2 * 255).astype(float)
        result = evaluate_metrics(board, board, board)
        self.assertAlmostEqual(result['EN'], 1)
        self.assertAlmostEqual(result['SD'], 127.5)
        self.assertAlmostEqual(result['SF'], 255 * np.sqrt(2))

    def test_bad_inputs(self):
        for args in ((self.a, self.b[:-1], self.f), (self.a, self.b, self.f[:, :-1]),
                     (self.a, self.b, self.f.reshape(64, 64, 1)),
                     (self.a, self.b, np.full((64, 64), np.nan)),
                     (self.a, self.b, np.full((64, 64), 256.0))):
            with self.assertRaises(ValueError):
                evaluate_metrics(*args)

    def test_separable_valid_gaussian_matches_direct_convolution(self):
        import rotafusion.metrics as metrics
        from scipy.signal import convolve2d
        self.assertTrue(hasattr(metrics, '_gaussian_valid'), 'Optimized valid Gaussian convolution is missing')
        for size in (3, 5, 9, 17):
            coords = np.arange(size, dtype=float) - (size - 1) / 2
            kernel = np.exp(-coords ** 2 / (2 * (size / 5.0) ** 2))
            kernel /= kernel.sum()
            expected = convolve2d(self.a, np.outer(kernel, kernel), mode='valid')
            actual = metrics._gaussian_valid(self.a, kernel)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)

    def test_small_images_are_undefined_for_vif(self):
        x = np.arange(16, dtype=float).reshape(4, 4)
        self.assertTrue(np.isnan(evaluate_metrics(x, x, x)['VIF']))


if __name__ == '__main__':
    unittest.main()
