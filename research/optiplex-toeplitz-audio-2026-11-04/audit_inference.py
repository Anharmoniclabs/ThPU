"""Read deployed sources/one checkpoint tensor; compare FFT with pinned GGML.

Runs an isolated one-thread probe. Does not change a model or running service.
Windows Python with NumPy/SciPy and WSL Ubuntu g++ are required on this PC.
"""
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[key] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/applications/thpu-runtime'))
from toeplitz import filter_audio

LINUX = '/home/anharoniclabs/.local/share/thpu-ltx-v1'
WSL = Path(r'\\wsl.localhost\Ubuntu')
SOURCE = WSL / LINUX.lstrip('/') / 'source'
MODEL = Path(r'E:\AI-Models\LTX\ThPU-LTX-2.3-22B\ltx-2.3-22b-distilled_audio_vae.safetensors')

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def wslpath(path):
    p = str(path.resolve()); return '/mnt/'+p[0].lower()+'/'+p[3:].replace('\\', '/')

def run(*args):
    p = subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', *args], capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors='replace'))
    return p.stdout.decode().strip()

def main():
    tensor = 'vocoder.bwe_generator.act_post.downsample.lowpass.filter'
    with MODEL.open('rb') as f:
        size = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(size)); meta = header[tensor]
        assert meta['dtype'] == 'BF16' and meta['shape'] == [1, 1, 12]
        f.seek(8+size+meta['data_offsets'][0]); raw = f.read(24)
    weights = (np.frombuffer(raw, '<u2').astype('<u4') << 16).view('<f4')
    # audio_conv_weight_type maps BF16 to F16. These coefficients fit exactly.
    weights = weights.astype('<f2').astype('<f4')
    x = np.zeros((513, 6), dtype='<f4')
    x[:, 0] = np.random.default_rng(124).normal(0, .1234, 513)
    x[0, 1] = 1; x[63, 2] = 1; x[-1, 3] = 1; x[:, 4] = 1
    x[:, 5] = np.where(np.arange(513) % 2, -.123456, .654321)
    (HERE/'lowpass-coefficients.f32').write_bytes(weights.tobytes())
    (HERE/'lowpass-input.f32').write_bytes(x.T.copy().tobytes())
    exe = '/tmp/thpu-toeplitz-lowpass-audit'
    build = ['g++', '-std=c++17', '-O2', wslpath(HERE/'verify_ltx_lowpass.cpp'), '-I'+LINUX+'/source/ggml/include',
             '-L'+LINUX+'/build/bin', '-Wl,-rpath,'+LINUX+'/build/bin', '-lggml-cpu', '-lggml-base', '-o', exe]
    run(*build)
    run(exe, *[wslpath(HERE/name) for name in ('lowpass-coefficients.f32', 'lowpass-input.f32', 'lowpass-native.f32', 'lowpass-native-timings.txt')])
    native = np.fromfile(HERE/'lowpass-native.f32', '<f4').reshape(6, 257).T
    def fft_route(quantize_input):
        # Preserve the im2col conversion at ggml.c:4700 before the linear op.
        source = x.astype('<f2').astype('<f4') if quantize_input else x
        padded = np.pad(source, ((5, 6), (0, 0)), mode='edge')
        causal = filter_audio(weights[::-1], padded, block_samples=64, workers=1)
        return causal[11::2].astype('<f4')
    actual = fft_route(True)
    def error(actual):
        d = actual.astype('f8')-native.astype('f8')
        return {'relative_l2': float(np.linalg.norm(d)/np.linalg.norm(native.astype('f8'))),
                'max_abs': float(np.abs(d).max()), 'bit_exact': bool(np.array_equal(actual, native))}
    measured = error(actual)
    assert measured['relative_l2'] < 2e-6 and measured['max_abs'] < 2e-6
    (HERE/'lowpass-toeplitz.f32').write_bytes(actual.T.copy().tobytes())
    timings = []
    for _ in range(31):
        start = time.perf_counter(); fft_route(True); timings.append((time.perf_counter()-start)*1000)
    grokbase = WSL/'home/anharoniclabs/.local/share/thpu-grok314-v2/source/llama_cpp_python-0.3.36/vendor/llama.cpp'
    paths = {'ltx_audio_vae.hpp': SOURCE/'src/model/vae/ltx_audio_vae.hpp', 'ggml.c': SOURCE/'ggml/src/ggml.c',
             'grok.cpp': grokbase/'src/models/grok.cpp'}
    # Hash the real .so files rather than their symlinks (Windows UNC behavior).
    libraries = {}
    for name in ('libggml-cpu.so.0.27.0', 'libggml-base.so.0.27.0'):
        built = sha(WSL/LINUX.lstrip('/')/'build/bin'/name)
        installed = sha(WSL/LINUX.lstrip('/')/'installed/bin'/name)
        assert built == installed, 'Probe must use the deployed GGML libraries'
        libraries[name] = installed
    receipt = {'operation': tensor, 'operator': 'Activation1D downsample depthwise_conv1d / ggml_conv_1d_dw',
               'enabled_inside_inference': False, 'reason': 'Short native filter remains faster; probe is numerical equivalence, not a full-model quality validation.',
               'tensor': meta, 'checkpoint_tensor_sha256': hashlib.sha256(raw).hexdigest(), 'coefficients': weights.tolist(),
               'padding': {'mode': 'replicate', 'left': 5, 'right': 6}, 'stride': 2, 'dilation': 1,
               'input_shape': list(x.shape), 'output_shape': list(actual.shape), 'test_channels': ['seeded_random', 'left_edge_impulse', 'block_boundary_impulse', 'right_edge_impulse', 'constant', 'alternating'],
               'input_conversion': 'GGML im2col F32 -> F16; FFT consumes the same rounded values', 'accuracy': measured,
               'incorrect_route_without_input_rounding': error(fft_route(False)), 'threads_each': 1,
               'timings_ms': {'native_median': statistics.median(float(v) for v in (HERE/'lowpass-native-timings.txt').read_text().split()),
                              'toeplitz_prepare_and_filter_median': statistics.median(timings), 'toeplitz_trials': timings},
               'ltx_commit': run('git', '-C', LINUX+'/source', 'rev-parse', 'HEAD'),
               'ggml_commit': run('git', '-C', LINUX+'/source/ggml', 'rev-parse', 'HEAD'),
               'source_sha256': {name: sha(path) for name, path in paths.items()},
               'deployed_ggml_library_sha256': libraries,
               'build_command': [s.replace(LINUX, '<LTX_INSTALL>').replace(wslpath(ROOT), '<CHECKOUT>') for s in build],
               'grok': {'exact_nontrivial_toeplitz_route_verified': False,
                   'inspection': 'grok.cpp projections, content-dependent attention, RMSNorm, RoPE and MoE do not establish a constant-diagonal FIR operator. No weights rewritten.'}}
    (HERE/'inference-audit.json').write_bytes((json.dumps(receipt, indent=2)+'\n').encode())
    print(json.dumps({k:receipt[k] for k in ('operation', 'accuracy', 'timings_ms', 'enabled_inside_inference')}))

if __name__ == '__main__': main()
