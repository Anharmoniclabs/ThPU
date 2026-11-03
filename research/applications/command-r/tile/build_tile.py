"""Verify and build the original ThPU tile; print its library path on the final line."""
import argparse
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

WHEEL = 'verilator-5.38.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl'
WHEEL_SHA256 = '905cb9b18f09741cf310de8a9857cc79baee2e8ffe7fa91614b15299f2b2b79f'
SOURCE = Path(__file__).resolve().parent


def install_tools(cache):
    wheels = cache / 'wheels'
    wheels.mkdir(exist_ok=True)
    override = os.environ.get('THPU_VERILATOR_WHEEL')
    wheel = Path(override).resolve() if override else wheels / WHEEL
    if not wheel.is_file() and not override:
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:',
                        '--dest', str(wheels), 'verilator==5.38.0'], check=True)
    if not wheel.is_file() or hashlib.sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
        raise RuntimeError('Missing or incorrect x86-64 Verilator 5.38.0 wheel: ' + str(wheel))
    install = cache / ('tools-' + WHEEL_SHA256[:12])
    toolroot = install / 'verilator'
    if not (install / 'complete').is_file():
        if install.exists():
            shutil.rmtree(install)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                        '--target', str(install), str(wheel)], check=True)
        (install / 'complete').touch()
    os.environ['VERILATOR_ROOT'] = str(toolroot)
    os.environ['PATH'] = str(toolroot / 'bin') + os.pathsep + os.environ.get('PATH', '')


def build(cache):
    pin = json.loads((SOURCE / 'ORIGIN.json').read_text())
    tree = cache / pin['commit'] / 'hardware' / 'topogpu'
    for name, expected in pin['git_blob_sha1'].items():
        body = (SOURCE / name).read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
        if actual != expected:
            raise RuntimeError('Tile source mismatch: ' + name)
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != body:
            path.write_bytes(body)
    install_tools(cache)
    spec = importlib.util.spec_from_file_location('tgpu_pinned_jit', tree / 'host/rtl_jit.py')
    jit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jit)
    library = jit.build_native()
    compiled = ctypes.CDLL(str(library))
    compiled.tgpu_abi_version.restype = ctypes.c_char_p
    if compiled.tgpu_abi_version() != b'anharmoniclabs.tgpu.host.1':
        raise RuntimeError('Unexpected tile ABI')
    return library


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    cache = parser.parse_args().cache.resolve()
    cache.mkdir(exist_ok=True, parents=True)
    with (cache / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(build(cache))
