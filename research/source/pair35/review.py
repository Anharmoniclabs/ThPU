"""Recompute live timing and logit metrics from the recorded binary files."""
import csv
import hashlib
import io
import json
import statistics
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

path=Path(sys.argv[1])
with ZipFile(path) as z:
    assert z.testzip() is None
    report=json.loads(z.read("report.json"))
    assert report["status"]=="completed" and report["expected_parameters"]==34_980_831_232
    def scores(run):
        data=np.frombuffer(z.read(run+"/scores.bin"),"<f4")
        assert data.size==3*256000 and np.isfinite(data).all()
        return data.reshape(3,256000).astype("float64")
    native=scores("A")
    print("CPU tokens",native.argmax(1).tolist())
    if len(sys.argv)>2:
        with ZipFile(sys.argv[2]) as old:
            print("Prior native logits byte exact:",z.read("A/scores.bin")==old.read("A/scores.bin"))
    for width in (128,2):
        refs=scores(f"R{width}")
        duration=[]
        for suffix in "ab":
            label=f"T{width}{suffix}"
            raw=z.read(label+"/scores.bin")
            assert raw==z.read(f"R{width}/scores.bin")
            details=list(csv.DictReader(io.StringIO(z.read(label+"/coverage.tsv").decode()),delimiter="\t"))
            assert {(int(x["layer"]),int(x["step"]),x["kind"]) for x in details}=={
                (layer,step,kind) for layer in range(40) for step in range(3) for kind in "QK"}
            assert sum(int(x["pairs"]) for x in details)*6==72_744_960
            times=sum(int(x["scale_ns"]) for x in details)*1e-9
            scales=sum(int(x["scales"]) for x in details)
            assert scales==189440*128//width
            duration.append(times)
            print(label,"scales",scales,"host seconds",times,"inference",report["runs"][label]["inference_seconds"])
        drift=100*np.linalg.norm(refs-native,axis=1)/np.linalg.norm(native,axis=1)
        print(width,"drift",drift.tolist(),"mean",drift.mean(),"max",drift.max(),
              "median scale time",statistics.median(duration),"tokens",refs.argmax(1).tolist())
