#!/usr/bin/env python3
"""Build the ThPU research ICD, run a real Vulkan client, and compare offscreen frames."""
import argparse
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vk_include():
    override = os.environ.get('VULKAN_INCLUDE_DIR')
    for base in ([Path(override)] if override else [Path('/usr/include'), Path('/usr/local/include')]):
        if (base / 'vulkan/vulkan.h').is_file() and (base / 'vulkan/vk_icd.h').is_file():
            return base


def lavapipe_manifest():
    override = os.environ.get('THPU_LAVAPIPE_ICD')
    if override:
        return Path(override).resolve(strict=True)
    for directory in ['/usr/share/vulkan/icd.d', '/etc/vulkan/icd.d', '/usr/local/share/vulkan/icd.d']:
        for path in sorted(Path(directory).glob('lvp*.json')):
            if 'i686' not in path.name:
                return path


def prerequisites(install):
    if platform.system() != 'Linux' or platform.machine().lower() not in ('x86_64', 'amd64'):
        raise RuntimeError('Use a Linux x86-64 CPU runtime for the pinned ThPU emulator toolchain.')
    needed = []
    if not vk_include():
        needed.append('libvulkan-dev')
    if not ctypes.util.find_library('vulkan'):
        needed.append('libvulkan1')
    if not lavapipe_manifest():
        needed.append('mesa-vulkan-drivers')
    if not shutil.which('g++') or not shutil.which('make'):
        needed.append('build-essential')
    if needed:
        if not install or os.geteuid() != 0 or not shutil.which('apt-get'):
            raise RuntimeError('Missing dependencies. On Debian/Ubuntu install: ' + ' '.join(needed))
        print('Installing missing system packages:', ' '.join(needed), flush=True)
        env = {**os.environ, 'DEBIAN_FRONTEND': 'noninteractive'}
        subprocess.run(['apt-get', '-q', 'update'], env=env, check=True)
        subprocess.run(['apt-get', '-q', 'install', '-y', '--no-install-recommends', *needed], env=env, check=True)
    if not vk_include() or not lavapipe_manifest() or not ctypes.util.find_library('vulkan'):
        raise RuntimeError('Missing Vulkan headers, loader, or lavapipe after prerequisite check.')


def checked(argv, **kwargs):
    return subprocess.run([str(s) for s in argv], check=True, **kwargs)


def build(source, tile, cache, work):
    fabric_build = cache / 'fabric'
    fabric_build.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, str(source/'fabric/build_fabric.py'), str(tile), str(fabric_build)],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError('RTL fabric compilation failed:\n' + proc.stdout[-8000:])
    fabric = Path(proc.stdout.strip().splitlines()[-1]).resolve(strict=True)
    icd = work/'libthpu_icd.so'
    client = work/'draw'
    flags = ['g++', '-std=c++17', '-O2', '-I', vk_include()]
    checked([*flags, '-fPIC', '-shared', '-Wl,-Bsymbolic', '-I', source/'fabric',
             '-I', source/'shader', '-I', source/'tiles', '-I', tile/'host/native',
             source/'front/icd.cpp', source/'shader/lower.cpp', source/'tiles/thpu_raster.cpp',
             '-L', fabric.parent, '-Wl,-rpath,'+str(fabric.parent), '-lthpu_fabric', '-o', icd])
    checked([*flags, source/'client/draw.cpp', '-l:libvulkan.so.1', '-o', client])
    manifest = work/'thpu_icd.json'
    manifest.write_text(json.dumps({'file_format_version':'1.0.0','ICD':{'library_path':str(icd),'api_version':'1.0.0'}}, indent=2)+'\n')
    return client, manifest, fabric, icd


def invoke(client, source, work, label, manifest, mapping=None, reject=False, variant=False):
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    env = {**os.environ, 'VK_DRIVER_FILES':str(manifest), 'VK_ICD_FILENAMES':str(manifest)}
    env.pop('VK_ADD_DRIVER_FILES', None)
    env.pop('THPU_FABRIC_UIO', None)  # Reproduction always targets the emulated peripheral.
    if mapping:
        env['THPU_TILE_MAP'] = ','.join(str(i) for i in mapping)
    vertex = source/'shader/triangle.vert.spv'
    fragment = source/'shader'/('unsupported.frag.spv' if reject else 'triangle_alt.frag.spv' if variant else 'triangle.frag.spv')
    raw = work/f'{label}.rgba'
    argv = [client, vertex, fragment, raw] + (['--expect-reject'] if reject else [])
    proc = subprocess.run([str(s) for s in argv], env=env, text=True, capture_output=True)
    (work/f'{label}.stderr.txt').write_text(proc.stderr)
    (work/f'{label}.stdout.txt').write_text(proc.stdout)
    if proc.returncode:
        raise RuntimeError(f'{label} exited {proc.returncode}:\n{proc.stdout[-1000:]}\n{proc.stderr[-4000:]}')
    report = json.loads(proc.stdout.strip())
    trace = [json.loads(s.removeprefix('THPU_TRACE ')) for s in proc.stderr.splitlines() if s.startswith('THPU_TRACE ')]
    if reject:
        if not report.get('rejected') or trace or raw.exists():
            raise RuntimeError('Unsupported shader unexpectedly executed a draw.')
    elif mapping:
        if len(trace) != report['draw_calls'] or not trace or any(t['map'] != mapping or t.get('transport') != 'rtl-emulator' for t in trace):
            raise RuntimeError('ThPU did not execute every logged draw on its selected map.')
    elif trace or 'llvmpipe' not in report.get('device','').lower():
        raise RuntimeError('Expected independently selected Mesa llvmpipe reference, got '+str(report))
    if not reject and raw.stat().st_size != report['width'] * report['height'] * 4:
        raise RuntimeError('Output bytes do not match declared RGBA8 framebuffer dimensions.')
    return report, trace, raw


def counters(trace):
    names = ['candidate_samples','covered_samples','edge_qmuls','shade_qmuls','mmio_completed']
    totals = [{k:0 for k in names} for _ in range(4)]
    for draw in trace:
        tiles = draw['tiles']
        if {t['id'] for t in tiles} != {0,1,2,3}:
            raise RuntimeError('Missing/duplicate endpoint counter.')
        for t in tiles:
            for name in names:
                totals[t['id']][name] += int(t[name])
    if any(t['mmio_completed'] != t['edge_qmuls'] + t['shade_qmuls'] for t in totals):
        raise RuntimeError('Addressed endpoint completion totals disagree with issued instructions.')
    if any(t['edge_qmuls'] <= 0 or t['shade_qmuls'] <= 0 or t['covered_samples'] <= 0 for t in totals):
        raise RuntimeError('Reference scene failed to exercise edge and shade operations on every endpoint.')
    return totals


def compare(reference, actual):
    if len(reference) != len(actual) or len(reference) % 4:
        raise RuntimeError('Invalid frame size.')
    differing = sum(reference[i:i+4] != actual[i:i+4] for i in range(0,len(reference),4))
    covered = reference[3::4]
    if set(covered) != {0,255} or covered != actual[3::4]:
        raise RuntimeError('Foreground/background occupancy differs from the independent reference.')
    maximum = max(abs(a-b) for a,b in zip(reference,actual))
    if maximum > 1:
        raise RuntimeError(f'Reference color differs by {maximum} UNORM8 steps (limit 1).')
    return {'covered_pixels':covered.count(255), 'total_pixels':len(covered), 'different_pixels':differing,
            'max_channel_delta':maximum, 'coverage_exact':True}


def run(source, tile, cache, mapping):
    cache.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='run_', dir=cache))
    print('Output directory:', work, flush=True)
    client, manifest, fabric, icd = build(source, tile, cache, work)
    ref, _, ref_path = invoke(client,source,work,'mesa',lavapipe_manifest())
    ref_bytes = ref_path.read_bytes()
    maps = [mapping,[mapping[j] for j in (2,0,3,1)]]
    runs = []
    images = []
    for i, mapping in enumerate(maps):
        info, trace, path = invoke(client,source,work,'thpu_'+str(i),manifest,mapping)
        pixels = path.read_bytes()
        images.append(pixels)
        runs.append({'client':info,'map':mapping,'draw_count':len(trace),'tiles':counters(trace),
                     'trace':trace, 'rgba_sha256':sha(path), 'vs_mesa':compare(ref_bytes,pixels)})
    if images[0] != images[1]:
        raise RuntimeError('Remapping endpoints changed the image.')
    t0,t1 = [r['tiles'] for r in runs]
    if any(t0[a] != t1[b] for a,b in zip(*maps)):
        raise RuntimeError('Tile work did not follow the requested routing permutation.')
    if not any(t0[i] != t1[i] for i in range(4)):
        raise RuntimeError('The test workloads were indistinguishable across the two mappings.')
    alt_ref, _, alt_ref_path = invoke(client,source,work,'mesa_alt',lavapipe_manifest(),variant=True)
    alt_info, alt_trace, alt_path = invoke(client,source,work,'thpu_alt',manifest,maps[0],variant=True)
    alt_bytes = alt_path.read_bytes()
    if alt_bytes == images[0] or alt_ref_path.read_bytes() == ref_bytes:
        raise RuntimeError('Different fragment program did not change the rendered scene.')
    alt = {'reference':alt_ref, 'client':alt_info, 'map':maps[0], 'tiles':counters(alt_trace),
           'rgba_sha256':sha(alt_path), 'vs_mesa':compare(alt_ref_path.read_bytes(),alt_bytes)}
    rejected,_,_ = invoke(client,source,work,'rejected',manifest,maps[0],reject=True)
    result = {'reference':ref,'reference_rgba_sha256':sha(ref_path),'runs':runs,'alternate_shader':alt,'rejected_shader':rejected,
              'scope':'Experimental offscreen subset. Four addressed RTL tile endpoints in software emulation.',
              'fabric_library_sha256':sha(fabric),'icd_library_sha256':sha(icd),
              'tile_origin':json.loads((tile/'ORIGIN.json').read_text())}
    (work/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Vulkan reference:',ref,flush=True)
    for r in runs:
        q = [t['edge_qmuls'] + t['shade_qmuls'] for t in r['tiles']]
        print('Quadrant → tile',r['map'],'| tile QMUL counts',q,'| reference difference',r['vs_mesa'],flush=True)
    print('Unsupported shader:',rejected,flush=True)
    print('Report:',work/'report.json',flush=True)
    return work


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path.cwd()/'thpu_vulkan_cache')
    parser.add_argument('--tile-map', default='0,1,2,3', help='tile IDs for TL,TR,BL,BR screen regions')
    parser.add_argument('--install-deps',action='store_true',help='install missing Debian/Ubuntu packages if running as root')
    args=parser.parse_args()
    try:
        mapping = [int(i.strip()) for i in args.tile_map.split(',')]
    except ValueError:
        mapping = []
    if sorted(mapping) != [0,1,2,3]:
        parser.error('--tile-map must be a permutation of 0,1,2,3')
    prerequisites(args.install_deps)
    source=Path(__file__).resolve().parent
    if not (source/'fabric').is_dir():
        source=source.parent
    tile=source/'tile'
    if not tile.is_dir():
        tile=source.parent/'live35/tile'
    run(source,tile,args.cache.resolve(),mapping)


if __name__ == '__main__':
    main()
