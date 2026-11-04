"""Serialize heavy local ThPU jobs while model contexts remain loaded."""
from pathlib import Path
from locking import acquire

def acquire_compute(path=None):
    path=Path(path) if path else Path.home()/'.cache/AnharmonicLabs/thpu-compute.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    try:return acquire(path)
    except RuntimeError:raise RuntimeError('Another ThPU request is running. Wait for it to finish or cancel it first.') from None
