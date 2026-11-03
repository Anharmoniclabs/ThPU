"""Restore the pinned offline ThPU distribution to a stable directory for Windows."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


SHA256 = '4885fb3b6f1318adfee6092ae91e6a336653a6c224a28d0283edde11da2f0bb5'
ZIP_NAME = 'AnharmonicLabs_ThPU_Graphics_and_Language_Runtime.zip'


def digest(file):
    h = hashlib.sha256()
    for block in iter(lambda: file.read(1024 * 1024), b''):
        h.update(block)
    return h.digest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', type=Path, help='Existing copy of the original full runtime ZIP')
    ap.add_argument('--cache', type=Path, help='Directory for the archive and immutable release folders')
    args = ap.parse_args()
    cache = args.cache or Path(os.environ.get('LOCALAPPDATA', Path.home() / '.local/share')) / 'AnharmonicLabs/ThPU-Releases'
    cache = cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    archive = args.archive
    if archive is None:
        restore = Path(__file__).resolve().parents[2] / 'distributions/runtime-offline/restore.py'
        if not restore.is_file():
            ap.error('Missing Git distribution. Use the full checkout or pass --archive with the release ZIP.')
        subprocess.run([sys.executable, str(restore), '--output-dir', str(cache)], stdout=sys.stderr, check=True)
        archive = cache / ZIP_NAME
    with archive.open('rb') as raw:
        if digest(raw).hex() != SHA256:
            raise ValueError(f'Unexpected ZIP SHA-256. Expected {SHA256}.')
        release = cache / SHA256[:16]
        with ZipFile(raw) as package:
            if not release.exists():
                with tempfile.TemporaryDirectory(dir=cache) as scratch:
                    staged = Path(scratch) / 'release'
                    package.extractall(staged)
                    if os.name != 'nt':
                        for info in package.infolist():
                            if not info.is_dir() and (info.external_attr >> 16) & 0o111:
                                (staged / info.filename).chmod(0o755)
                    try:
                        staged.rename(release)
                    except OSError:
                        if not release.is_dir():
                            raise
            for info in package.infolist():
                if info.is_dir():
                    continue
                path = release / info.filename
                if path.stat().st_size != info.file_size:
                    raise ValueError(f'Unexpected length for {path}')
                with package.open(info) as expected, path.open('rb') as actual:
                    if digest(actual) != digest(expected):
                        raise ValueError(f'Local release file differs: {path}')
    # PowerShell callers use stdout as a single path; diagnostics go to stderr.
    print(release / 'ThPU-Runtime')


if __name__ == '__main__':
    main()
