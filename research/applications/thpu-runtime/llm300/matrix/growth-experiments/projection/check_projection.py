"""Bounded Grok layer-zero attention value projection on deterministic synthetic input."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


WIDTH, ROWS = 6144, 1024
SIZE = 3538944
START = 1955011264  # GGUF tensor directory offset 1951850496 plus data start 3160768
DIGEST = "f09ae891f3ac11f949280884df347b6aa4369cb82bafebabb5e8a865ce64ac9d"
REV = "d4359f592cfb45165813558f2cb33ca042ae9403"
SHARD = "IQ2_XXS/grok-1-IQ2_XXS-00001-of-00009.gguf"
PTR = C.c_void_p


def signature(lib, name, result, *args):
    func = getattr(lib, name)
    func.argtypes = list(args)
    func.restype = result
    return func


def matrix_bytes(local=None):
    end = START + SIZE - 1
    url = f"https://huggingface.co/Arki05/Grok-1-GGUF/resolve/{REV}/{SHARD}?slice={START}-{end}"
    req = Request(url, headers={"Range": f"bytes={START}-{end}"})
    if local is None:
        with urlopen(req, timeout=45) as r:
            if r.status != 206 or r.headers.get("Content-Range") != f"bytes {START}-{end}/10734246592":
                raise ValueError("Requested tensor range unavailable")
            raw = r.read(SIZE+1)
    else:
        with local.open("rb") as file:
            raw = file.read(SIZE+1)
    if len(raw) != SIZE or hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Grok tensor does not match the pinned source payload")
    return np.frombuffer(raw, np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runtime", type=Path)
    ap.add_argument("--tensor", type=Path, help="Offline copy of the raw 3,538,944-byte matrix payload")
    args = ap.parse_args()
    runtime = args.runtime.resolve()
    libraries = runtime / "llm/bin/lib"
    base = C.CDLL(str(libraries / "libggml-base.so.0"), mode=os.RTLD_GLOBAL)
    cpu = C.CDLL(str(libraries / "libggml-cpu.so.0"))
    dense = C.CDLL(str(runtime / "small_lm/libthpu_small.so"))
    signature(cpu,"ggml_cpu_init",None)()
    row_size = signature(base,"ggml_row_size",C.c_size_t,C.c_int,C.c_int64)
    unpack = signature(base,"dequantize_row_q4_K",None,PTR,PTR,C.c_int64)
    pack_input = signature(cpu,"quantize_row_q8_K",None,PTR,PTR,C.c_int64)
    dot = signature(cpu,"ggml_vec_dot_q4_K_q8_K",None,C.c_int,PTR,C.c_size_t,PTR,C.c_size_t,PTR,C.c_size_t,C.c_int)
    create = signature(dense,"dense_create",PTR,C.c_int,C.c_int,C.c_int)
    activate = signature(dense,"dense_activate",None,PTR)
    destroy = signature(dense,"dense_destroy",None,PTR)
    count = signature(dense,"dense_count",C.c_uint64,PTR,C.c_uint)
    matmul = signature(dense,"thpu_dense_matmul",C.c_int,PTR,PTR,PTR,C.c_int,C.c_int)
    raw = matrix_bytes(args.tensor)
    stride = row_size(12,WIDTH)  # Q4_K in this tensor, despite overall IQ2_XXS checkpoint designation
    assert stride*ROWS == len(raw)
    w = np.empty((ROWS,WIDTH), dtype=np.float32)
    unpack(raw.ctypes.data,w.ctypes.data,w.size)
    native = np.empty(ROWS,np.float32)
    x = np.random.Generator(np.random.PCG64(314)).standard_normal(WIDTH).astype(np.float32)
    xq = np.empty(row_size(15,WIDTH),np.uint8)  # Q8_K
    pack_input(x.ctypes.data,xq.ctypes.data,WIDTH)
    for j in range(ROWS):
        dot(WIDTH,native.ctypes.data+j*4,0,raw.ctypes.data+j*stride,0,xq.ctypes.data,0,1)
    w_f64 = w.astype(np.float64)
    ref = w_f64 @ x.astype(np.float64)

    def run(mode):
        ctx = create(mode,14,0)
        if not ctx: raise RuntimeError("Functional ISA tile backend unavailable")
        try:
            activate(ctx)
            y = np.empty(ROWS,np.float32)
            assert matmul(y.ctypes.data,x.ctypes.data,w.ctypes.data,WIDTH,ROWS) == 1
            return y, [count(ctx, tile) for tile in range(4)]
        finally:
            destroy(ctx)

    oracle, _ = run(1)  # identical integer quantization, direct host integer sums
    normal,counts = run(2)
    fault,_ = run(3)  # existing dense implementation zeros tile 0's row result
    mask = fault != normal
    assert np.all(np.isfinite(native)) and np.linalg.norm(native)>0
    assert np.array_equal(oracle.view(np.uint32), normal.view(np.uint32))
    assert np.array_equal(mask, np.arange(ROWS)%4==0)
    assert counts == [WIDTH*ROWS]*4
    def error(a,b):
        return float(100*np.linalg.norm(a.astype(np.float64)-b)/np.linalg.norm(b))
    result = dict(source_revision=REV,tensor="blk.0.attn_v.weight",type="Q4_K",bytes=SIZE,sha256=DIGEST,
            input="synthetic PCG64(314) standard_normal cast float32",logical_products=WIDTH*ROWS,
            output_rows=ROWS,host_Q14_reference_bit_matches=ROWS,tile_QMULs=counts,
            tile0_zero_changed_rows=int(mask.sum()),affected_rows="0,4,...,1020",
            relative_l2_percent_vs_dequantized_f64_dot=error(normal,ref),
            relative_l2_percent_vs_ggml_q4_K_q8_K_dot=error(normal,native),
            native_ggml_relative_l2_percent_vs_dequantized_f64_dot=error(native,ref))
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
