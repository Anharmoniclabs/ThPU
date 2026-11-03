"""Verify whole-file SHA-256 values after extracting the binary release."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    listing = json.loads((ROOT / "files.json").read_text(encoding="utf-8"))
    for row in listing["files"]:
        path = ROOT / row["path"]
        with path.open("rb") as contents:
            sha = hashlib.sha256()
            for block in iter(lambda: contents.read(1024*1024), b""):
                sha.update(block)
        if path.stat().st_size != row["bytes"] or sha.hexdigest() != row["sha256"]:
            raise SystemExit(f"File mismatch: {row['path']}")
    print(f"Verified {len(listing['files'])} release files.")


if __name__ == "__main__":
    main()
