import unittest
import numpy as np
from scipy.linalg import toeplitz
from backend import PreparedToeplitz, CausalFIR, echo_filter, filter_audio


class BackendTests(unittest.TestCase):
    def test_nonsymmetric_matrix_and_partial_column_batch(self):
        rng = np.random.default_rng(14)
        c, r = rng.normal(size=(2, 37)); r[0] = c[0]
        x = rng.normal(size=(37, 19))
        operator = PreparedToeplitz(c, r)
        np.testing.assert_allclose(operator.multiply(x), toeplitz(c, r) @ x, atol=3e-14)
        np.testing.assert_allclose(operator.multiply(x[:, 0]), toeplitz(c, r) @ x[:, 0], atol=3e-14)
        self.assertEqual(operator.spectrum_preparations, 1)
        self.assertEqual(operator.fft_batches, 3)

    def test_history_short_blocks_and_final_partial(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(243, 2)); h = rng.normal(size=47)
        operator = CausalFIR(h, 2, block_samples=64)
        chunks = [x[:2], x[2:51], x[51:115], x[115:179], x[179:]]
        actual = np.concatenate([operator.process(chunk) for chunk in chunks])
        expected = np.column_stack([np.convolve(x[:, c], h)[:len(x)] for c in range(2)])
        np.testing.assert_allclose(actual, expected, atol=3e-14)
        operator.reset()
        np.testing.assert_allclose(operator.apply(x), expected, atol=3e-14)
        self.assertEqual(operator.last_block_samples, 51)
        self.assertEqual(operator.block_count, 4)
        self.assertEqual(operator.operator.spectrum_preparations, 1)

    def test_echo_delays_and_boundary_impulse(self):
        for rate in (44100, 48000):
            h, spec = echo_filter(rate)
            self.assertEqual(spec['delay_samples'], [round(rate*t/1000) for t in (0, 10, 23, 40)])
            np.testing.assert_equal(h[spec['delay_samples']], [1, .45, -.23, .11])
            x = np.zeros((5000, 1)); x[1023] = 1
            expected = np.zeros_like(x); expected[1023:1023+len(h), 0] = h
            np.testing.assert_allclose(filter_audio(h, x, block_samples=1024), expected, atol=1e-15)

    def test_single_coefficient_and_invalid_shapes(self):
        x = np.arange(22.).reshape(11, 2)
        np.testing.assert_allclose(filter_audio([2], x, block_samples=3), 2*x, atol=1e-13)
        with self.assertRaises(ValueError): PreparedToeplitz([1, 2], [2, 3])
        with self.assertRaises(ValueError): filter_audio([float('nan')], x)


if __name__ == '__main__': unittest.main()
