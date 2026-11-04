"""Restore the offline ThPU runtime ZIP from the Git-tracked binary parts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


NAME = "AnharmonicLabs_ThPU_Graphics_and_Language_Runtime.zip"
EXPECTED_BYTES = 29_278_431
EXPECTED_SHA256 = "4885fb3b6f1318adfee6092ae91e6a336653a6c224a28d0283edde11da2f0bb5"
HERE = Path(__file__).resolve().parent


def file_digest(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(output_dir):
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["file"], manifest["bytes"], manifest["sha256"]) != (
        NAME, EXPECTED_BYTES, EXPECTED_SHA256
    ):
        raise ValueError("Manifest does not identify the expected distribution.")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / NAME
    if output.exists():
        if output.stat().st_size == EXPECTED_BYTES and file_digest(output) == EXPECTED_SHA256:
            return output
        raise FileExistsError(f"A different file already exists at {output}. Choose another output directory.")

    digest = hashlib.sha256()
    count = 0
    handle, temp_name = tempfile.mkstemp(prefix=".thpu-runtime-", dir=output_dir)
    staging = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as target:
            for index, part in enumerate(manifest["parts"], start=1):
                name = f"runtime.zip.{index:03d}"
                if part["name"] != name:
                    raise ValueError(f"Unexpected part name at position {index}.")
                data = (HERE / "parts" / name).read_bytes()
                if len(data) != part["bytes"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
                    raise ValueError(f"Integrity check failed for {name}. Restore it from Git and retry.")
                target.write(data)
                digest.update(data)
                count += len(data)
        if count != EXPECTED_BYTES or digest.hexdigest() != EXPECTED_SHA256:
            raise ValueError("Integrity check failed for the assembled ZIP.")
        # Publish only verified bytes. Both operations fail if another file wins the race.
        try:
            if os.name == "nt":
                os.rename(staging, output)
            else:
                os.link(staging, output)
        except FileExistsError:
            if not output.is_file() or file_digest(output) != EXPECTED_SHA256:
                raise
        return output
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        path = restore(args.output_dir.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Restore failed. {error}\n")
    print(f"Verified {path}\nSHA-256 {EXPECTED_SHA256}")
