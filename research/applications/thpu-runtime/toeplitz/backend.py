"""WARP circulant embedding, with caller coefficients and streaming FIR history.

Origin: research/heritage/toeplitz-service/service.py, CPU branch. The archive
is unchanged. NumPy/SciPy perform CPU FFTs; this module executes no tile ISA.
"""
import numpy as np
from scipy.fft import rfft, irfft

BACKEND = 'cpu_toeplitz_fft'


def vector(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
        raise ValueError(name + ' must be a nonempty finite real vector')
    return result.copy()


class PreparedToeplitz:
    """Prepare T(c,r) once; multiply N-vectors or N-by-B arrays in batches."""
    def __init__(self, column, row=None, *, workers=1, column_block=16):
        c = vector(column, 'column')
        r = np.zeros_like(c) if row is None else vector(row, 'row')
        if row is None: r[0] = c[0]
        if len(r) != len(c) or r[0] != c[0]:
            raise ValueError('Matching first row/column lengths and origins required')
        if type(workers) is not int or not 1 <= workers <= 4 or type(column_block) is not int or column_block < 1:
            raise ValueError('Use 1-4 FFT workers and a positive column block')
        self.n = len(c); self.length = 2*self.n
        self.workers = workers; self.column_block = column_block
        # Same [c, 0, reversed(r[1:])] embedding and spectrum reuse as WARP.
        self.spectrum = rfft(np.r_[c, 0., r[:0:-1]], workers=workers)
        self.spectrum.flags.writeable = False
        self.spectrum_preparations = 1; self.fft_batches = 0

    def multiply(self, x):
        x = np.asarray(x, dtype=np.float64)
        one = x.ndim == 1
        if one: x = x[:, None]
        if x.ndim != 2 or x.shape[0] != self.n or not np.isfinite(x).all():
            raise ValueError('Input must be finite with N rows')
        y = np.empty_like(x)
        for j in range(0, x.shape[1], self.column_block):
            count = min(self.column_block, x.shape[1]-j)
            p = np.zeros((count, self.length))  # including the final partial column batch
            p[:, :self.n] = x[:, j:j+count].T
            f = rfft(p, workers=self.workers)
            f *= self.spectrum
            y[:, j:j+count] = irfft(f, n=self.length, workers=self.workers)[:, :self.n].T
            self.fft_batches += 1
        return y[:, 0] if one else y


class CausalFIR:
    """Causal y[t]=sum(h[k]*x[t-k]); zero initial history, no trailing tail."""
    def __init__(self, coefficients, channels, *, block_samples=4096, workers=1):
        self.coefficients = vector(coefficients, 'coefficients')
        if type(channels) is not int or channels < 1 or type(block_samples) is not int or block_samples < 1:
            raise ValueError('Positive channel and sample-block counts required')
        self.channels = channels; self.block_samples = block_samples
        self.history_length = len(self.coefficients)-1
        n = block_samples+self.history_length
        column = np.zeros(n); column[:len(self.coefficients)] = self.coefficients
        self.operator = PreparedToeplitz(column, workers=workers)
        self.reset()

    def reset(self):
        self.history = np.zeros((self.history_length, self.channels))
        self.block_count = 0; self.sample_count = 0; self.last_block_samples = 0

    def process(self, block):
        x = np.asarray(block, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.channels or len(x) > self.block_samples or not np.isfinite(x).all():
            raise ValueError('Invalid audio block shape or values')
        if not len(x): return x.copy()
        joined = np.concatenate((self.history, x), axis=0)
        padded = np.zeros((self.operator.n, self.channels))
        padded[:len(joined)] = joined
        y = self.operator.multiply(padded)[self.history_length:self.history_length+len(x)].copy()
        if self.history_length: self.history = joined[-self.history_length:].copy()
        self.block_count += 1; self.sample_count += len(x); self.last_block_samples = len(x)
        return y

    def apply(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.channels: raise ValueError('Audio must be samples by channels')
        y = np.empty_like(x)
        for start in range(0, len(x), self.block_samples):
            y[start:start+self.block_samples] = self.process(x[start:start+self.block_samples])
        return y


def filter_audio(coefficients, audio, *, block_samples=4096, workers=1):
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 2: raise ValueError('Audio must be samples by channels')
    return CausalFIR(coefficients, x.shape[1], block_samples=block_samples, workers=workers).apply(x)


def echo_filter(sample_rate):
    """The exact gains and delay times from experiments/audio_echo.py."""
    delays_ms = [0, 10, 23, 40]
    delays = [int(round(sample_rate*ms/1000)) for ms in delays_ms]
    gains = [1., .45, -.23, .11]
    h = np.zeros(max(delays)+1)
    for delay, gain in zip(delays, gains): h[delay] += gain
    return h, {'delay_ms': delays_ms, 'delay_samples': delays, 'gains': gains}
