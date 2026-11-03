"""Recompute the archived journal totals, including the difference between reuse and residency."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence" / "thpu_cuda_journal_quick.zip"
SCRIPT = ROOT / "benchmarks" / "audit_journal.py"


def test_uploaded_quick_archive():
    result = subprocess.run([sys.executable, str(SCRIPT), str(ARCHIVE)], capture_output=True,
                            text=True, check=True)
    audit = json.loads(result.stdout)
    assert audit["rows"] == 30 and len(audit["cases"]) == 6
    assert audit["max_relative_error"] < 1e-10 and audit["max_relative_residual"] < 1e-10


def test_auditor_rejects_corrupt_reuse_estimate(tmp_path):
    with ZipFile(ARCHIVE) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    rows = list(csv.DictReader(io.StringIO(contents["results.csv"].decode())))
    rows[0]["total_16_batch_ms"] = str(float(rows[0]["total_16_batch_ms"]) + 1)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    contents["results.csv"] = text.getvalue().encode()
    damaged = tmp_path / "damaged.zip"
    with ZipFile(damaged, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    result = subprocess.run([sys.executable, str(SCRIPT), str(damaged)], capture_output=True,
                            text=True)
    assert result.returncode != 0
    assert "total_16_batch_ms" in result.stderr
