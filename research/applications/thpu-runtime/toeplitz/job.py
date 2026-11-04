"""Worker entry point for CPU Toeplitz FFT audio post-processing."""
import argparse, hashlib, json, os, statistics, sys, time
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parameters', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(); params = json.loads(args.parameters.read_text(encoding='utf-8')); folder = args.out
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[key] = str(params['threads'])
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import scipy
    from scipy.io import wavfile
    from backend import BACKEND, CausalFIR, echo_filter
    from media import run, probe, digest, validate, video_packets, audio_info
    total_start = time.perf_counter(); info = params['audio']; rate, channels, samples = (info[k] for k in ('sample_rate', 'channels', 'samples'))
    if digest(params['input']) != params['input_sha256']: raise ValueError('Input changed after submission')
    decode_start = time.perf_counter()
    raw = run([params['ffmpeg'], '-v', 'error', '-threads', str(params['threads']), '-i', params['input'], '-map', '0:a:0', '-vn', '-f', 'f64le', '-c:a', 'pcm_f64le', '-'])
    decoded = np.frombuffer(raw, '<f8').reshape(-1, channels)
    if len(decoded) < samples: raise ValueError('Source decoder returned fewer samples than its duration')
    x = np.ascontiguousarray(decoded[:samples]); decode_ms = (time.perf_counter()-decode_start)*1000
    if not np.isfinite(x).all(): raise ValueError('Nonfinite source audio')
    h, spec = echo_filter(rate) if params['filter_coefficients'] is None else (np.array(params['filter_coefficients'], dtype=np.float64), {'preset': 'caller_coefficients'})
    start = time.perf_counter(); fir = CausalFIR(h, channels, block_samples=params['block_samples'], workers=params['threads']); prepare_ms = (time.perf_counter()-start)*1000
    start = time.perf_counter(); y = fir.apply(x); filter_ms = (time.perf_counter()-start)*1000
    counts = {'filter_length': len(h), 'history_samples': fir.history_length, 'block_count': fir.block_count, 'last_block_samples': fir.last_block_samples,
              'fft_length': fir.operator.length, 'spectrum_preparations': fir.operator.spectrum_preparations, 'fft_batches': fir.operator.fft_batches}
    def direct(a):
        return np.column_stack([np.convolve(a[:, c], h, mode='full')[:len(a)] for c in range(a.shape[1])])
    def errors(actual, expected):
        delta = actual-expected; norm = float(np.linalg.norm(expected)); maximum = float(np.max(np.abs(delta)))
        relative = float(np.linalg.norm(delta))/(norm or 1.)
        return {'relative_l2': relative, 'max_abs': maximum, 'passed': bool(np.isfinite(actual).all() and relative <= 1e-10 and maximum <= 1e-10*max(1., float(np.max(np.abs(expected)))))}
    start = time.perf_counter(); reference = direct(x); reference_ms = (time.perf_counter()-start)*1000
    accuracy = errors(y, reference)
    block = params['block_samples']; impulse = np.zeros((2*block+len(h)+7, channels)); impulse[block-1] = np.arange(1, channels+1)/channels
    boundary = errors(CausalFIR(h, channels, block_samples=block, workers=params['threads']).apply(impulse), direct(impulse))
    boundary.update(impulse_index=block-1, block_samples=block, tested_samples=len(impulse))
    if not accuracy['passed'] or not boundary['passed']: raise ValueError('Toeplitz/direct convolution comparison failed')
    nonzero = np.flatnonzero(h)
    def sparse():
        output = np.zeros_like(x)
        for delay in nonzero:
            if delay < len(x): output[delay:] += h[delay]*x[:len(x)-delay]
        return output
    def toeplitz():
        fir.reset(); return fir.apply(x)
    if not errors(sparse(), reference)['passed']: raise ValueError('Sparse baseline differs from direct convolution')
    toeplitz(); sparse(); timing = {'toeplitz_fft_ms': [], 'direct_sparse_taps_ms': []}; rng = np.random.default_rng(1701)
    for _ in range(31):
        for name in rng.permutation(list(timing)):
            start = time.perf_counter(); result = toeplitz() if name == 'toeplitz_fft_ms' else sparse(); timing[name].append((time.perf_counter()-start)*1000)
    medians = {k: statistics.median(v) for k,v in timing.items()}
    benchmark = {'threads_each': params['threads'], 'rounds': 31, 'order': 'seeded_random_pairs', 'preparation_excluded': True, 'medians': medians, 'trials': timing,
                 'winner': min(medians, key=medians.get), 'same_input_sha256': hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()}
    export_start = time.perf_counter()
    for name, array in (('input.f64', x), ('filtered.f64', y), ('reference.f64', reference), ('coefficients.f64', h)):
        (folder/name).write_bytes(array.astype('<f8').tobytes())
    wavfile.write(folder/'filtered.wav', rate, y.astype('<f8'))
    source = probe(params['input'], params['ffprobe'], count=True); videos = [s for s in source['streams'] if s['codec_type'] == 'video']; video = None
    if videos:
        run([params['ffmpeg'], '-v', 'error', '-n', '-i', params['input'], '-i', str(folder/'filtered.wav'), '-map', '0:v:0', '-map', '1:a:0',
             '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-threads', str(params['threads']), '-movflags', '+faststart', str(folder/'filtered.mp4')])
        exported = probe(folder/'filtered.mp4', params['ffprobe'], count=True)
        exported_video = next(s for s in exported['streams'] if s['codec_type'] == 'video')
        video = {'source_decoded_frames': int(videos[0]['nb_read_frames']), 'export_decoded_frames': int(exported_video['nb_read_frames']),
                 'export_audio': audio_info(exported),
                 'video_stream_copied': video_packets(params['input'], params['ffprobe']) == video_packets(folder/'filtered.mp4', params['ffprobe'])}
    export_ms = (time.perf_counter()-export_start)*1000
    outputs = ['input.f64', 'filtered.f64', 'reference.f64', 'coefficients.f64', 'filtered.wav'] + (['filtered.mp4'] if video else [])
    delta = y-x
    report = {'dispatcher_job_id': params.get('dispatcher_job_id'), 'backend': BACKEND, 'label': 'CPU Toeplitz FFT', 'operation': 'causal_fir_echo' if params['filter_coefficients'] is None else 'causal_fir',
              'location': 'generated_audio_after_inference', 'tile_instructions_executed': False, 'filter': spec, **counts,
              'threads': params['threads'], 'audio': info, 'decoded_samples_before_codec_padding_trim': len(decoded),
              'input_sha256': params['input_sha256'], 'floating_input_sha256': digest(folder/'input.f64'), 'floating_output_sha256': digest(folder/'filtered.f64'),
              'spectrum_sha256': hashlib.sha256(fir.operator.spectrum.tobytes()).hexdigest(), 'accuracy': accuracy, 'boundary_impulse': boundary,
              'effect': {'changed': bool(np.max(np.abs(delta)) > 1e-10), 'relative_l2_change': float(np.linalg.norm(delta)/(np.linalg.norm(x) or 1.)), 'max_abs_change': float(np.max(np.abs(delta))), 'peak_output': float(np.max(np.abs(y)))},
              'timings_ms': {'prepare': prepare_ms, 'filter': filter_ms, 'decode': decode_ms, 'direct_reference': reference_ms, 'export': export_ms, 'worker_before_validation': (time.perf_counter()-total_start)*1000},
              'benchmark': benchmark, 'video': video, 'files': {name: digest(folder/name) for name in outputs},
              'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'scipy': scipy.__version__},
              'source_sha256': {name: digest(Path(__file__).with_name(name)) for name in ('backend.py', 'job.py', 'media.py')}}
    (folder/'result.json').write_bytes((json.dumps(report, indent=2)+'\n').encode('utf-8'))
    validate(folder, params)
    print(json.dumps({'backend': BACKEND, 'operation': report['operation'], 'accuracy': accuracy, 'timings_ms': report['timings_ms'], 'winner': benchmark['winner'], 'outputs': outputs}), flush=True)

if __name__ == '__main__': main()
