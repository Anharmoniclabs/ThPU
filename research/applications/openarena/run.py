#!/usr/bin/env python3
"""Build a user-space GL interposer and run the unmodified packaged OpenArena game."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE if (HERE / 'emulator').is_dir() else HERE.parent
sys.path.insert(0, str(SOURCE))
from game.launch import paths, environment, command


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_platform():
    if platform.system()!='Linux' or platform.machine()!='x86_64':
        raise RuntimeError('Use an x86-64 Linux environment, including a Colab CPU runtime.')


def prepare(root, install=False):
    check_platform()
    root = Path(root)
    if root.resolve()==Path('/'):
        needed=[]
        for package, ok in [('g++',shutil.which('g++')),('ffmpeg',shutil.which('ffmpeg')),
                            ('openarena', Path('/usr/lib/openarena/baseoa/pak6-patch088.pk3').is_file()),
                            ('libegl-mesa0',any(Path('/usr/lib').glob('*/libEGL_mesa.so.0'))),
                            ('libgl1-mesa-dri',any(Path('/usr/lib').glob('*/dri/swrast_dri.so')))]:
            if not ok:
                needed.append(package)
        if needed:
            if not install or os.geteuid()!=0 or not shutil.which('apt-get'):
                raise RuntimeError('Install these Debian/Ubuntu packages first: '+' '.join(needed))
            print('Preparing missing stock packages:', ' '.join(needed), flush=True)
            env={**os.environ,'DEBIAN_FRONTEND':'noninteractive'}
            subprocess.run(['apt-get','-q','update'],check=True,env=env)
            subprocess.run(['apt-get','-qy','install','--no-install-recommends',*needed],check=True,env=env)
    return paths(root)


def build(src, out):
    """Return (OpenGL interposer, capture interposer). Both depend only on packaged sources and libc/C++/dl."""
    src,out=Path(src).resolve(),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    inc=src/'include'
    includes=([inc] if inc.is_dir() else [src.parent/'gtransfer/fabric',src.parent/'live35/tile/host/native'])
    files=[src/'emulator/isa.cpp',src/'driver/gl_driver.cpp',src/'math/matrix.cpp',src/'qa/capture.cpp']
    cxx=['g++','-std=c++17','-O2','-shared','-fPIC','-ffp-contract=off']
    compile_=lambda args: subprocess.run([str(p) for p in args],check=True)
    headers=['-I'+str(p) for p in includes]
    grouped = src.parent/'thpu-runtime/fabric180'
    if (grouped/'fabric180.hpp').is_file():
        headers += ['-DTHPU_GAME_FABRIC180','-I'+str(grouped),'-pthread']
    print('Building the CPU-hosted tile emulator and OpenGL interposers…',flush=True)
    lib=out/'libthpu_fabric.so'
    compile_([*cxx,*headers,files[0],'-o',lib])
    driver=out/'libthpu_gl.so'
    compile_([*cxx,*headers,'-I'+str(src/'math'),files[1],files[2],'-L'+str(out),
              '-Wl,-rpath,$ORIGIN','-lthpu_fabric','-ldl','-o',driver])
    capture=out/'libthpu_capture.so'
    compile_([*cxx,files[3],'-ldl','-o',capture])
    return driver,capture


def base_env(p, interactive):
    env=environment(p,interactive=interactive)
    # This release covers the software instruction emulator and software Mesa rasterizer.
    for key in ('THPU_FABRIC_UIO','THPU_VERTEX_PERTURB','THPU_GL_REPORT','THPU_GL_MODE',
                'THPU_CAPTURE_DIR','THPU_CAPTURE_FRAMES','THPU_CAPTURE_SKIP','THPU_GL_CHECK','THPU_GL_FIRST_FRAME','THPU_GL_END_FRAME','LD_PRELOAD'):
        env.pop(key,None)
    env['LIBGL_ALWAYS_SOFTWARE']='1'
    return env


def stop_game(proc):
    if proc.poll() is not None:
        return
    # The timedemo can last several minutes; stop this private worker after
    # the capture has committed every requested frame and the counter report.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def capture_run(p, driver, capture, folder, which, frames):
    folder.mkdir()
    home=folder/'home'; home.mkdir()
    env=base_env(p,False)
    mode={'baseline':'native','native_repeat':'native','host':'host-transfer','tile':'tile','perturb':'tile'}[which]
    env.update(LD_PRELOAD=f'{capture}:{driver}',THPU_GL_MODE=mode,
               THPU_GL_REPORT=str(folder/'stats.json'),THPU_CAPTURE_DIR=str(folder),
               THPU_CAPTURE_FRAMES=str(frames))
    if which=='tile':
        env['THPU_GL_CHECK']='1'
    if which=='perturb':
        env['THPU_VERTEX_PERTURB']='1'
    print(f'Capturing {which} gameplay frames ({frames} requested)…',flush=True)
    args=command(p,home,interactive=False)
    (folder/'command.json').write_text(json.dumps(args,indent=2)+'\n')
    signalfile=folder/'capture.done'
    logfile=folder/'game.log'
    with logfile.open('wb') as log:
        proc=subprocess.Popen(args,cwd=home,env=env,start_new_session=True,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+max(180,frames*12)
            while not signalfile.is_file() and proc.poll() is None and time.monotonic()<deadline:
                time.sleep(0.1)
            if not signalfile.is_file():
                detail=logfile.read_text(errors='replace')[-2400:]
                raise RuntimeError(f'Expected capture.done in {folder}; game status {proc.poll()}.\n{detail}')
        finally:
            stop_game(proc)
    stats=json.loads((folder/'final_stats.json').read_text())
    if mode=='native' and (stats['transformed_draws'] or sum(stats['qmuls_by_tile'])):
        raise RuntimeError('Reference unexpectedly executed tile work.')
    if mode=='tile' and (not stats['transformed_draws'] or not all(stats['qmuls_by_tile'])):
        raise RuntimeError(f'{which}: game frame capture did not activate every selected tile.')
    if which=='perturb' and not stats['perturbed_draws']:
        raise RuntimeError('Perturbed run never modified returned vertex coordinates.')
    return stats


def replay(p,driver,capture,out,frames):
    dirs=[out/s for s in ('baseline','tile','perturb','native_repeat','host')]
    for folder in dirs:
        capture_run(p,driver,capture,folder,folder.name,frames)
    report_dir=out/'comparison'
    subprocess.run([sys.executable,str(SOURCE/'qa/compare.py'),*[str(d) for d in dirs[:3]],
                    str(report_dir),'--native-repeat',str(dirs[3]),'--host',str(dirs[4]),'--mp4'],check=True)
    print('Comparison directory:',report_dir,flush=True)


def timedemo(p, driver, capture, out):
    measured={}
    for mode in ('native','tile'):
        d=out/mode; d.mkdir(); home=d/'home'
        env=base_env(p,False)
        env.update(LD_PRELOAD=f'{capture}:{driver}',THPU_GL_MODE=mode,
                   THPU_GL_REPORT=str(d/'stats.json'),LP_NUM_THREADS='2')
        log=d/'game.log'
        print('Running the complete stock timedemo:',mode,flush=True)
        start=time.monotonic()
        with log.open('wb') as sink:
            subprocess.run(command(p,home),cwd=out,env=env,stdout=sink,stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL,timeout=1200,check=True)
        match=re.search(r'(\d+) frames (?:in )?([.\d]+) seconds:?\s*([.\d]+) fps',
                        log.read_text(errors='replace'))
        if not match:
            raise RuntimeError(f'Missing final timedemo line in {log}.')
        counters=json.loads((d/'stats.json').read_text())
        if (mode=='tile')!=(sum(counters['qmuls_by_tile'])>0):
            raise RuntimeError('Timedemo GPU counter mismatch.')
        measured[mode]=dict(frames=int(match[1]),seconds=float(match[2]),fps=float(match[3]),
                            process_wall_seconds=time.monotonic()-start,driver=counters)
        print(f'{mode}: {match[0]}',flush=True)
    if measured['native']['frames']!=measured['tile']['frames']:
        raise RuntimeError('Complete timedemos have different frame counts.')
    (out/'performance.json').write_text(json.dumps(measured,indent=2)+'\n')

def desktop(p, driver, out):
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        raise RuntimeError('Desktop play needs a local graphics session. Choose replay in a headless runtime.')
    home=out/'home'; home.mkdir()
    env=base_env(p,True)
    env.update(LD_PRELOAD=f'{driver.with_name("libthpu_capture.so")}:{driver}',THPU_GL_MODE='tile',THPU_GL_REPORT=str(out/'tile_stats.json'))
    print('Launching local OpenArena. The stock game owns the keyboard and mouse until you quit.',flush=True)
    subprocess.run(command(p,home,interactive=True),env=env,check=True)


def metadata(p,driver,capture,out):
    result={'engine':str(p['engine']),'engine_sha256':digest(p['engine']),
            'renderer':str(p['renderer']),'renderer_sha256':digest(p['renderer']),
            'demo_archive':str(p['demo_archive']),'demo_archive_sha256':digest(p['demo_archive']),
            'emulator_sha256':digest(driver.parent/'libthpu_fabric.so'),
            'driver':str(driver),'capture':str(capture),'sysroot':str(p['root']),
            'mode':'CPU-hosted tile vertex transforms', 'requested_profile':os.getenv('THPU_FABRIC','legacy')}
    (out/'build.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path.cwd()/'thpu_openarena_cache')
    parser.add_argument('--action',choices=('replay','play','build','timedemo'),default='replay')
    parser.add_argument('--frames',type=int,default=120)
    parser.add_argument('--sysroot',type=Path,default=Path(os.getenv('THPU_OA_SYSROOT','/')))
    parser.add_argument('--install-deps',action='store_true')
    args=parser.parse_args()
    if not 2 <= args.frames <= 360:
        parser.error('Choose 2–360 gameplay frames.')
    p=prepare(args.sysroot,args.install_deps)
    cache=args.cache.resolve();cache.mkdir(exist_ok=True,parents=True)
    out=Path(tempfile.mkdtemp(prefix='game_',dir=cache))
    print('Output directory:',out,flush=True)
    driver,capture=build(SOURCE,out/'build')
    metadata(p,driver,capture,out)
    if args.action=='replay':
        replay(p,driver,capture,out,args.frames)
    elif args.action=='timedemo':
        timedemo(p,driver,capture,out)
    elif args.action=='play':
        desktop(p,driver,out)
    return out

if __name__ == '__main__':
    main()
