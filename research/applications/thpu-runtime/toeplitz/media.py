"""Standard-library submission and completion validation for audio jobs."""
import hashlib, json, math, shutil, subprocess
from fractions import Fraction
from pathlib import Path

def run(command):
    result = subprocess.run(command, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode: raise RuntimeError(result.stderr.decode('utf-8', errors='replace')[-3000:])
    return result.stdout

def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def probe(path, ffprobe, *, count=False):
    return json.loads(run([ffprobe, '-v', 'error', *(['-count_frames'] if count else []), '-show_streams', '-show_format', '-of', 'json', str(path)]))

def audio_info(data):
    streams = [s for s in data['streams'] if s['codec_type'] == 'audio']
    if not streams: raise ValueError('Input has no readable audio stream')
    s = streams[0]; rate = int(s['sample_rate']); channels = int(s['channels'])
    duration = Fraction(s['duration_ts'])*Fraction(s['time_base']) if 'duration_ts' in s else Fraction(s.get('duration', data.get('format', {}).get('duration', '0')))
    if not 8000 <= rate <= 384000 or not 1 <= channels <= 32 or duration <= 0:
        raise ValueError('Unsupported audio rate, channel count or duration')
    samples = round(duration*rate)
    if samples*channels*8 > 512*1024**2: raise ValueError('Decoded audio exceeds the 512 MiB per-job limit')
    return {'sample_rate': rate, 'channels': channels, 'samples': samples, 'duration_seconds': float(Fraction(samples, rate)), 'codec': s['codec_name']}

def prepare(input_path, block_samples=4096, threads=1, filter_path=None):
    source = Path(input_path).expanduser().resolve(strict=True)
    if not source.is_file(): raise ValueError('Audio input must be an existing file')
    if type(block_samples) is not int or not 64 <= block_samples <= 65536: raise ValueError('BlockSamples must be 64-65536')
    if type(threads) is not int or not 1 <= threads <= 4: raise ValueError('Threads must be 1-4')
    ffmpeg, ffprobe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    if not ffmpeg or not ffprobe: raise ValueError('FFmpeg and ffprobe are required')
    info = audio_info(probe(source, ffprobe))
    coefficients = None
    if filter_path:
        path = Path(filter_path).expanduser().resolve(strict=True)
        if path.stat().st_size > 4*1024**2: raise ValueError('Filter JSON too large')
        spec = json.loads(path.read_text(encoding='utf-8-sig'));coefficients = spec['coefficients']
        if spec.get('sample_rate', info['sample_rate']) != info['sample_rate']: raise ValueError('Filter sample rate differs from source')
        if not isinstance(coefficients, list) or not 1 <= len(coefficients) <= 65536 or any(type(x) not in (int, float) or not math.isfinite(x) for x in coefficients):
            raise ValueError('Filter requires 1-65536 finite real coefficients')
    return {'input': str(source), 'input_sha256': digest(source), 'audio': info, 'block_samples': block_samples,
            'threads': threads, 'filter_coefficients': coefficients, 'ffmpeg': ffmpeg, 'ffprobe': ffprobe}

def video_packets(path, ffprobe):
    data = json.loads(run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_packets', '-show_data_hash', 'sha256',
                          '-show_entries', 'packet=pts,dts,duration,data_hash', '-of', 'json', str(path)]))
    return data['packets']

def validate(folder, params):
    folder = Path(folder); report = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    if report['backend'] != 'cpu_toeplitz_fft' or report['tile_instructions_executed'] is not False:
        raise ValueError('Wrong audio backend attribution')
    if params.get('dispatcher_job_id') != report.get('dispatcher_job_id'):
        raise ValueError('Audio result belongs to another job')
    required = {'input.f64', 'filtered.f64', 'reference.f64', 'coefficients.f64', 'filtered.wav'}
    if report['video']: required.add('filtered.mp4')
    if set(report['files']) != required:
        raise ValueError('Incomplete audio artifacts')
    if report['block_count'] < 1 or report['spectrum_preparations'] != 1:
        raise ValueError('Missing prepared-spectrum execution evidence')
    for name, sha in report['files'].items():
        if Path(name).name != name or digest(folder/name) != sha: raise ValueError('Audio artifact checksum mismatch: '+name)
    if digest(params['input']) != params['input_sha256'] or report['input_sha256'] != params['input_sha256']:
        raise ValueError('Source changed during job')
    original = params['audio']; actual = audio_info(probe(folder/'filtered.wav', params['ffprobe']))
    for key in ('samples', 'sample_rate', 'channels'):
        if original[key] != actual[key]: raise ValueError('WAV did not preserve '+key)
    raw = run([params['ffmpeg'], '-v', 'error', '-i', str(folder/'filtered.wav'), '-map', '0:a:0', '-f', 'f64le', '-c:a', 'pcm_f64le', '-'])
    if hashlib.sha256(raw).hexdigest() != report['floating_output_sha256']: raise ValueError('WAV decoding differs from filtered floats')
    if not report['accuracy']['passed'] or not report['boundary_impulse']['passed']: raise ValueError('Audio numerical check failed')
    if report['video']:
        output = folder/'filtered.mp4'; data = probe(output, params['ffprobe'], count=True)
        stream = next(s for s in data['streams'] if s['codec_type'] == 'video')
        if int(stream['nb_read_frames']) != report['video']['source_decoded_frames'] or int(stream['nb_read_frames']) != report['video']['export_decoded_frames']:
            raise ValueError('Export lost video frames')
        if video_packets(output, params['ffprobe']) != video_packets(params['input'], params['ffprobe']): raise ValueError('Video stream was not copied intact')
        audio = audio_info(data)
        for key in ('samples', 'sample_rate', 'channels'):
            if original[key] != audio[key]: raise ValueError('MP4 did not preserve audio '+key)
    return report
