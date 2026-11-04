"""Verify the installed-job artifacts without starting either inference model."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[key] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/applications/thpu-runtime'))
from toeplitz import CausalFIR, echo_filter
from toeplitz.media import validate, digest

def read(name): return json.loads((HERE/name).read_text(encoding='utf-8'))

def main():
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        assert digest(HERE/name) == expected, name
    for name, expected in read('source-sha256.json').items():
        assert digest(ROOT/name) == expected, name
    params = read('parameters.json')
    params['input'] = str(ROOT/params['input'])
    for tool in ('ffmpeg', 'ffprobe'):
        params[tool] = shutil.which(tool)
        assert params[tool], tool
    report = validate(HERE, params)
    for name, expected in report['source_sha256'].items():
        assert digest(ROOT/'research/applications/thpu-runtime/toeplitz'/name) == expected, name
    info = report['audio']; shape = (info['samples'], info['channels'])
    x = np.fromfile(HERE/'input.f64', '<f8').reshape(shape)
    y = np.fromfile(HERE/'filtered.f64', '<f8').reshape(shape)
    h = np.fromfile(HERE/'coefficients.f64', '<f8')
    np.testing.assert_array_equal(h, echo_filter(info['sample_rate'])[0])
    ref = np.column_stack([np.convolve(x[:, c], h)[:len(x)] for c in range(shape[1])])
    saved_reference = np.fromfile(HERE/'reference.f64', '<f8').reshape(shape)
    np.testing.assert_array_equal(ref, saved_reference)
    operator = CausalFIR(h, shape[1], block_samples=params['block_samples'], workers=params['threads'])
    np.testing.assert_allclose(operator.apply(x), y, atol=1e-16, rtol=1e-12)
    relative = float(np.linalg.norm(y-ref)/np.linalg.norm(ref)); maximum = float(np.abs(y-ref).max())
    assert relative < 1e-10 and maximum < 1e-10
    assert abs(relative-report['accuracy']['relative_l2']) < 1e-20
    assert maximum == report['accuracy']['max_abs']
    block = params['block_samples']
    impulse = np.zeros((2*block+len(h)+7, shape[1])); impulse[block-1] = np.arange(1, shape[1]+1)/shape[1]
    expected = np.column_stack([np.convolve(impulse[:, c], h)[:len(impulse)] for c in range(shape[1])])
    operator.reset()
    np.testing.assert_allclose(operator.apply(impulse), expected, atol=1e-15)
    assert report['effect']['changed'] and not np.array_equal(x, y)
    assert report['video']['export_decoded_frames'] == report['video']['source_decoded_frames'] == 17
    assert report['label'] == 'CPU Toeplitz FFT' and not report['tile_instructions_executed']
    deployed = read('deployment.json')
    assert deployed['job']['state'] == 'passed' and deployed['studio_processes_unchanged']
    assert deployed['original_clip_and_archives_unchanged'] and deployed['startup_targets_checkout']
    audit = read('inference-audit.json')
    native = np.fromfile(HERE/'lowpass-native.f32', '<f4')
    routed = np.fromfile(HERE/'lowpass-toeplitz.f32', '<f4')
    assert len(native) == len(routed) == 6*257
    assert float(np.abs(native-routed).max()) == audit['accuracy']['max_abs']
    assert not audit['enabled_inside_inference']
    print(json.dumps({'passed': True, 'frames': 17, 'relative_l2': relative, 'max_abs': maximum,
                      'operation': report['operation'], 'benchmark_ms': report['benchmark']['medians']}))

if __name__ == '__main__': main()
