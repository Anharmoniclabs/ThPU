#!/usr/bin/env python3
"""Verify the committed Red Eclipse compatibility checkpoint."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def image_metrics(left: Path, right: Path) -> dict:
    a = np.asarray(Image.open(left).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(right).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        raise AssertionError(f"image shape mismatch: {a.shape} != {b.shape}")
    delta = np.abs(a - b)
    changed = delta.max(axis=2) != 0
    return {
        "different_pixels": int(changed.sum()),
        "total_pixels": int(changed.size),
        "exact_percent": float((~changed).mean() * 100.0),
        "mean_abs_rgb_255": float(delta.mean()),
        "max_channel_delta": int(delta.max()),
    }


def main() -> None:
    tile = json.loads((EVIDENCE / "tile_report.json").read_text())
    native_tile = image_metrics(
        EVIDENCE / "native.png", EVIDENCE / "thpu_tile.png"
    )
    tile_perturb = image_metrics(
        EVIDENCE / "thpu_tile.png", EVIDENCE / "thpu_perturb.png"
    )

    assert native_tile["different_pixels"] == 0
    assert tile_perturb["different_pixels"] > 0
    assert tile["transform_failures"] == 0
    assert tile["numeric_mismatches"] == 0
    assert all(value > 0 for value in tile["tile_qmuls"])

    print(json.dumps({
        "result": "PASS",
        "native_vs_tile": native_tile,
        "tile_vs_perturb": tile_perturb,
        "tile_report": tile,
    }, indent=2))


if __name__ == "__main__":
    main()
