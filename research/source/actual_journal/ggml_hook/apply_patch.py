"""Patch only the matching llama-cpp-python 0.3.36 vendor RoPE source."""
import argparse
import hashlib
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROPE_SHA = "21b424e872267180570dfbc86e6ea67d1a3ced0efd5273d0f23d36da3c621905"
INSERT = """    // AnharmonicLabs. All other CUDA operations and RoPE variants retain upstream behavior.
    if (forward && mode == GGML_ROPE_TYPE_NEOX && n_offs == 0 && src2 == nullptr && set_rows == nullptr) {
        auto native_reference = [&]() {
            rope_neox_cuda<true, float, float>(src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                corr_dims, nullptr, nullptr, 0, inplace, stream);
        };
        if (thpu_neox_dispatch(src0, src1, dst, n_dims, freq_base, freq_scale, ext_factor, attn_factor,
                              corr_dims.v[0], corr_dims.v[1], stream, native_reference)) return;
    }

"""


def apply(root):
    cuda = root / "vendor" / "llama.cpp" / "ggml" / "src" / "ggml-cuda"
    source = cuda / "rope.cu"
    original = source.read_bytes()
    if hashlib.sha256(original).hexdigest() != ROPE_SHA:
        raise ValueError("rope.cu differs from the pinned unmodified 0.3.36 release")
    if '__version__ = "0.3.36"' not in (root / "llama_cpp" / "__init__.py").read_text():
        raise ValueError("llama-cpp-python 0.3.36 required")
    code = original.decode()
    anchor = "    // compute\n    if (is_neox) {"
    if code.count(anchor) != 1 or code.count('#include "rope.cuh"') != 1:
        raise ValueError("Pinned insertion points changed")
    code = code.replace('#include "rope.cuh"', '#include "rope.cuh"\n#include "thpu_neox_bridge.cuh"')
    code = code.replace(anchor, INSERT + anchor)
    for name in ("thpu_neox_cpu.hpp", "thpu_neox_bridge.cuh"):
        shutil.copyfile(HERE / name, cuda / name)
    source.write_text(code)
    print("Patched CUDA RoPE dispatch.", hashlib.sha256(source.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path, help="Fresh extracted llama-cpp-python sdist")
    apply(parser.parse_args().source_root)
