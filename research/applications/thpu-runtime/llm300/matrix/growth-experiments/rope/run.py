"""Compare four and eight logical tile addresses on the pinned Grok NeoX operator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

COMMIT = "b05af7414d4c50a5cb6c8a38ddcd3a4b1212ab85"
SOURCE = {
    "llm300/generate.cpp": "f8dd8af53f86c63aafaa69591eeff417f6c6af4e746ce645a6f13b1c6f61507a",
    "llm300/operator_test.cpp": "38981993c304dc6c22e986fd84f4eb92b729ed9c86b94800c362fd299a5e7a0b",
    "llm300/isa.cpp": "1b99df3f12eea10ffb538d9e22d393f9c104e478de4262b9aa4b409eca994593",
    "llm300/grok_rope.hpp": "633bddc7c1c73026217dc8003496cd69d61beec726b67c83537629517ca7ff05",
    "llm/limb_rope.hpp": "83b4a5330187740ad84ab9014ae3515262031160413ba5b7c46c3d220770ce2c",
    "llm/functional/isa.cpp": "61021937e13f9d0db685ace225740ea7a006dc84daddbc2819b37c9b893cb0db",
    "llm/functional/fabric.h": "bd010b358f6ed945265f8446fd986554d1536f1ef055cc5786da4db1918e2709",
    "llm/tile/host/native/tgpu_host.h": "09f92731983c0e84103167e1f7f8c672dfca80cc1dac942fffc7f909640e2dd2",
}
LIBRARIES = {
    "libllama.so.0": "2061287d50e4ff082966acbf7403f135c363a1d51428bb4862bcf2d5b4b0f15a",
    "libggml.so.0": "3a6de6f762df8a09f2c2a305c08b8a737bf67bced1d6735bd67d46139fd0e28f",
    "libggml-base.so.0": "db6dce0db335e2d7bcbc068fe5752eaa72bb5eacecac3469a7fefc144633defc",
    "libggml-cpu.so.0": "d270bed261ef6e5d93e63809be03d97e33959a2405e3b95ee2ed359f60a62c62",
}


def verify(root, digests):
    for name, expected in digests.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}: {actual}")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "release", "llama", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tmpdir", type=Path, help="Parent for the private temporary build")
    args = parser.parse_args()
    source = args.checkout.resolve() / "research/applications/thpu-runtime"
    lib = args.release.resolve() / "llm/bin/lib"
    llama = args.llama.resolve()
    verify(source, SOURCE)
    verify(lib, LIBRARIES)
    if args.out.exists():
        raise FileExistsError(args.out)
    runs = []
    with tempfile.TemporaryDirectory(dir=args.tmpdir) as temporary:
        work = Path(temporary)
        for name in SOURCE:
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, work / name)
        patch = Path(__file__).with_name("tile-count.patch").resolve()
        subprocess.run(["patch", "-p0", "--batch", "--fuzz=0", "-i", str(patch)], cwd=work, check=True)
        include = [llama / "include", llama / "ggml/include", llama / "ggml/src",
                   work / "llm", work / "llm/functional", work / "llm/tile/host/native"]
        for n in (4, 8):
            binary = work / f"operator-{n}"
            subprocess.run(["g++", f"-DTILE_COUNT={n}", "-std=c++17", "-O2",
                            "-ffp-contract=off", "-fno-fast-math", *[f"-I{x}" for x in include],
                            "llm300/isa.cpp", "llm300/operator_test.cpp", f"-L{lib}",
                            f"-Wl,-rpath-link,{lib}", *[f"-l:{name}" for name in LIBRARIES],
                            "-o", str(binary)], cwd=work, check=True)
            for fault in (None, n - 1):
                env = dict(os.environ, LD_LIBRARY_PATH=str(lib))
                env.pop("THPU_TEST_ZERO_TILE", None)
                if fault is not None:
                    env["THPU_TEST_ZERO_TILE"] = str(fault)
                result = json.loads(subprocess.check_output([binary], env=env))
                counts = result["tile_instructions"]
                expected_differences = 0 if fault is None else 35840 // n
                if (result["compared_f32"] != 35840 or result["different_bits"] != expected_differences
                        or result["outside_fault_lane"] or len(counts) != n or min(counts) <= 0
                        or sum(counts) != 880966):
                    raise ValueError(f"Unexpected result for {n=} {fault=}: {result}")
                runs.append(dict(logical_tiles=n, zero_tile=fault, **result))
    report = dict(commit=COMMIT, platform=platform.system() + " " + platform.machine(),
                  compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                  scope="Serial single-operator fixture compared against native GGML CPU RoPE",
                  positions=[0, 1, 7, 4095, 8191], head_dimension=128, query_heads=48,
                  key_heads=8, mt19937_seed=314, runs=runs)
    with args.out.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(args.out.resolve())


if __name__ == "__main__":
    run()
