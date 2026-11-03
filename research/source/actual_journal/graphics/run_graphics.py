"""Run stock FFmpeg through the isolated ThPU OpenCL platform and an actual OS limit."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from oracle import frames_and_reference

HERE = Path(__file__).resolve().parent
MIB = 1024**2

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, required=True)
    options = args.parse_args()
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not sys.platform.startswith("linux"):
        raise SystemExit("Linux, stock FFmpeg with program_opencl and a system OpenCL loader are required")
    frames, oracle = frames_and_reference()
    frame_bytes, expected = frames.tobytes(), oracle.tobytes()
    assert not np.array_equal(frames, oracle) and not np.array_equal(oracle[0], oracle[1])
    binary = Path(ffmpeg).read_bytes()
    with TemporaryDirectory(prefix="thpu-ffmpeg-") as temporary:
        work=Path(temporary)
        built=subprocess.run(["bash",str(HERE/"build.sh"),str(work)],cwd=HERE,
                             capture_output=True,text=True)
        (out/"build.log").write_text(built.stdout+built.stderr)
        if built.returncode:
            raise RuntimeError("OpenCL adapter build failed. See "+str(out/"build.log"))
        (work/"input.gray").write_bytes(frame_bytes)
        shutil.copyfile(HERE/"green.cl",work/"green.cl")
        (work/"unsupported.cl").write_text((HERE/"green.cl").read_text()+"\n// deliberately altered source\n")
        (work/"empty-vendors").mkdir()
        rows=[]
        def trial(tag, mode, cap=None, vendors=None, source="green.cl"):
            trace=out/(tag+".jsonl")
            trace.unlink(missing_ok=True)
            target=work/(tag+".gray")
            env={**os.environ,"OCL_ICD_VENDORS":str(work/(vendors or "vendors")),
                 "THPU_ICD_TRACE":str(trace),"THPU_GREEN_MODE":mode,
                 "CUDA_VISIBLE_DEVICES":"","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
            # This process inherits the same OS limit across every FFmpeg allocation,
            # including loader mappings. Install it in the child before exec.
            def limit():
                resource.setrlimit(resource.RLIMIT_AS,(cap*MIB,cap*MIB))
            cmd=[ffmpeg,"-hide_banner","-loglevel","info","-nostdin","-threads","1",
                 "-filter_threads","1","-filter_complex_threads","1",
                 "-init_hw_device","opencl=thpu:0.0","-filter_hw_device","thpu",
                 "-f","rawvideo","-pixel_format","gray","-video_size","64x64","-framerate","1","-i","input.gray",
                 "-vf",f"hwupload,program_opencl=source={source}:kernel=thpu_green,hwdownload,format=gray",
                 "-c:v","rawvideo","-threads","1","-pix_fmt","gray","-f","rawvideo","-y",str(target)]
            proc=subprocess.run(cmd,cwd=work,env=env,capture_output=True,text=True,timeout=50,
                                preexec_fn=limit if cap is not None else None)
            log=proc.stderr
            (out/(tag+".log")).write_text(log)
            raw=target.read_bytes() if target.is_file() else b""
            starts=list(map(int,re.findall(r"start_vm_kib=(\d+)",log)))
            traces=[json.loads(x) for x in trace.read_text().splitlines() if x.strip()] if trace.exists() else []
            mismatch=None if len(raw)!=len(expected) else int(np.count_nonzero(np.frombuffer(raw,dtype="u1")!=np.frombuffer(expected,dtype="u1")))
            row=dict(tag=tag,mode=mode,limit_mib=cap,returncode=proc.returncode,
                     bytes_produced=len(raw),pixel_mismatch=mismatch,frame_sha256=digest(raw) if raw else None,
                     traced_events=traces,successful_kernel_calls=log.count("status=0"),start_vm_kib=starts,
                     allocation_denied="THPU_GREEN_ALLOC_DENIED" in log)
            rows.append(row)
            return row
        calibration=trial("fft_calibration","fft")
        if calibration["returncode"] or not calibration["start_vm_kib"]:
            raise RuntimeError("Stock FFmpeg failed to dispatch. See "+str(out/"fft_calibration.log"))
        # Prespecified rule: first-frame calibration address space plus 48 MiB,
        # rounded up to 16 MiB. The explicit full response table alone is 128 MiB.
        tight=16*math.ceil((calibration["start_vm_kib"][0]/1024+48)/16)
        roomy=tight+256
        for size,cap in [("roomy",roomy),("tight",tight)]:
            for strategy in ["fft","dense","streamed"]:
                trial(f"{size}_{strategy}",strategy,cap)
        trial("no_runtime","fft",roomy,vendors="empty-vendors")
        trial("unknown_program","fft",roomy,source="unsupported.cl")
        by={r["tag"]:r for r in rows}
        def matches(r):
            events=r["traced_events"]
            dispatched=(len(events)==2 and all(e.get("api")=="clEnqueueNDRangeKernel" and
                        e.get("kernel")=="thpu_green" and e.get("index")==i and
                        e.get("global")==[64,64] and e.get("status")==0 for i,e in enumerate(events)))
            return r["returncode"]==0 and r["pixel_mismatch"]==0 and r["successful_kernel_calls"]==2 and dispatched
        checks={"roomy_all_match":all(matches(by["roomy_"+m]) for m in ("fft","dense","streamed")),
                "tight_fft_matches":matches(by["tight_fft"]),
                "tight_dense_real_alloc_failure":by["tight_dense"]["returncode"]!=0 and by["tight_dense"]["allocation_denied"],
                "tight_ordinary_streamed_matches":matches(by["tight_streamed"]),
                "without_platform_dispatch_fails":by["no_runtime"]["returncode"]!=0 and not by["no_runtime"]["successful_kernel_calls"],
                "unknown_program_is_rejected":by["unknown_program"]["returncode"]!=0 and not by["unknown_program"]["successful_kernel_calls"]}
        report=dict(application="stock ffmpeg binary, unchanged",ffmpeg_sha256=digest(binary),
                    version=subprocess.check_output([ffmpeg,"-version"],text=True).splitlines()[0],
                    scope="OpenCL program dispatched to restricted CPU software platform; OS cap is host virtual address space.",
                    workload="Two 64x64 grayscale frames filtered with 0.5*(L+0.5I)^(-1) on periodic grid.",
                    input_sha256=digest(frame_bytes),oracle_sha256=digest(expected),pixels=len(expected),
                    recognized_program_sha256=digest((HERE/"green.cl").read_bytes()),
                    tight_rlimit_as_mib=tight,roomy_rlimit_as_mib=roomy,checks=checks,passed=all(checks.values()),trials=rows)
        (out/"graphics.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({key:report[key] for key in ("tight_rlimit_as_mib","roomy_rlimit_as_mib","checks","passed")},indent=2))
        if not report["passed"]: raise SystemExit(1)
if __name__=="__main__":
    main()
