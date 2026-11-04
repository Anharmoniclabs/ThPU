"""Generate text offline on the four emulated ThPU tiles. Python stdlib only."""

import argparse
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import tempfile
import time

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "stories260K.bin": "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
    "tok512.bin": "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312",
}
MODES = {"fp32": 0, "integer": 1, "tile": 2, "knockout": 3, "attention_knockout": 4}
VOCAB = 512
CONTEXT = 512


def load_library():
    for name, expected in ASSETS.items():
        if hashlib.sha256((ROOT / "weights" / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Wrong model asset: {name}")
    if platform.system() not in {"Linux", "Windows"} or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("The packaged libraries support x64 Linux and Windows.")
    lib = C.CDLL(str(ROOT / ("thpu_small.dll" if os.name == "nt" else "libthpu_small.so")))
    for name, restype, args in [
            ("tiny_open", C.c_void_p, [C.c_char_p, C.c_char_p, C.c_int, C.c_int, C.c_int]),
            ("tiny_close", None, [C.c_void_p]),
            ("tiny_encode", C.c_int, [C.c_void_p, C.c_char_p, C.POINTER(C.c_int), C.c_size_t]),
            ("tiny_piece", C.c_char_p, [C.c_void_p, C.c_int, C.c_int]),
            ("tiny_step", C.POINTER(C.c_float), [C.c_void_p, C.c_int]),
            ("tiny_counter", C.c_uint64, [C.c_void_p, C.c_uint])]:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, restype
    return lib


class Engine:
    def __init__(self, lib, mode, bits, tile_attention):
        self.lib, self.mode = lib, mode
        self.tile_attention = tile_attention
        paths = [ROOT / "weights" / n for n in ASSETS]
        names = [str(path).encode("utf-8") if os.name == "nt" else os.fsencode(path) for path in paths]
        self.handle = lib.tiny_open(*names, MODES[mode], bits, int(tile_attention))
        if not self.handle:
            raise RuntimeError("Could not open the model or create the tile fabric.")
        self.seconds = 0.0

    def close(self):
        self.lib.tiny_close(self.handle)

    def encode(self, text):
        data = text.encode("utf8")
        if b"\x00" in data or len(data) > 8192:
            raise ValueError("Use a text prompt of at most 8192 UTF-8 bytes, without NUL.")
        ids = (C.c_int * (len(data) + 3))()
        n = self.lib.tiny_encode(self.handle, data, ids, len(ids))
        if n <= 0:
            raise RuntimeError("Encoding failed.")
        return list(ids[:n])

    def step(self, token):
        start = time.perf_counter()
        p = self.lib.tiny_step(self.handle, token)
        self.seconds += time.perf_counter() - start
        if not p:
            raise RuntimeError("Forward failed or model context exhausted.")
        return C.string_at(p, 4 * VOCAB)

    def stats(self):
        data = {
            "forward_seconds": round(self.seconds, 6),
            "dense_matvec_calls": self.lib.tiny_counter(self.handle, 4),
            "retired_qmuls_per_tile": [self.lib.tiny_counter(self.handle, i) for i in range(4)],
        }
        if self.tile_attention:
            qk = [self.lib.tiny_counter(self.handle, 5+i) for i in range(4)]
            av = [self.lib.tiny_counter(self.handle, 9+i) for i in range(4)]
            data["attn_qk_qmuls_per_tile"] = qk
            data["attn_av_qmuls_per_tile"] = av
            data["projection_qmuls_per_tile"] = [
                total-a-b for total,a,b in zip(data["retired_qmuls_per_tile"],qk,av)]
        return data


def top1(values):
    return max(range(len(values)), key=values.__getitem__)


def generate(prompt, n, mode="tile", verify=False, bits=14, tile_attention=False):
    if not 1 <= n <= CONTEXT or bits not in (8,14) or (verify and mode != "tile"):
        raise ValueError("Use 1–512 new tokens and --mode tile for --verify.")
    lib = load_library()
    with ExitStack() as stack:
        modes = ("tile", "integer", "fp32", "knockout") if verify else (mode,)
        if verify and tile_attention:
            modes += ("attention_knockout",)
        engines = {}
        for m in modes:
            engines[m] = Engine(lib,m,bits,tile_attention)
            stack.callback(engines[m].close)
        primary = engines[mode]
        ids = primary.encode(prompt)
        if len(ids) + n - 1 > CONTEXT:
            raise ValueError(f"Prompt ({len(ids)} tokens) and requested generation exceed 512 positions.")
        generated, pieces, drifts = [], [], []
        exact = fp_agree = 0
        fault_peak = 0.0
        attn_fault_peak = 0.0
        previous = ids[0]
        # Every engine sees exactly the same token, including the prompt and the
        # prefix selected by the primary engine during autoregressive decoding.
        for pos in range(len(ids) + n - 1):
            previous = ids[pos] if pos < len(ids) else generated[-1]
            scores = {m:e.step(previous) for m,e in engines.items()}
            if pos < len(ids) - 1:
                continue
            logits = struct.unpack("=512f", scores[mode])
            token = top1(logits)
            if verify:
                exact += int(scores["integer"] == scores["tile"])
                native = struct.unpack("=512f", scores["fp32"])
                fault = struct.unpack("=512f", scores["knockout"])
                fp_agree += int(top1(native) == token)
                energy = sum(v*v for v in native)
                drifts.append(math.sqrt(sum((a-b)**2 for a,b in zip(logits,native)) / max(energy,1e-30)))
                fault_peak = max(fault_peak, max(abs(a-b) for a,b in zip(logits,fault)))
                if tile_attention:
                    fault = struct.unpack("=512f", scores["attention_knockout"])
                    attn_fault_peak = max(attn_fault_peak, max(abs(a-b) for a,b in zip(logits,fault)))
            generated.append(token)
            if token in (1,2):  # training-story delimiter / EOS
                break
            pieces.append(primary.lib.tiny_piece(primary.handle,previous,token))
        result = {"model": "karpathy/tinyllamas stories260K", "mode": mode, "prompt": prompt,
                  "weight_activation_quantizer": "symmetric ±" + str(16383 if bits == 14 else 127),
                  "tile_attention": bool(tile_attention and mode == "tile"),
                  "prompt_tokens": len(ids), "decisions": len(generated),
                  "generated_ids": generated, "continuation": b"".join(pieces).decode("utf8","replace"),
                  "engines": {m:e.stats() for m,e in engines.items()}}
        if verify:
            counts = result["engines"]["tile"]["retired_qmuls_per_tile"]
            expected_calls = (len(ids) + len(generated) - 1) * (5 * 7 + 1)
            result["verification"] = {
                "compared_scores_per_decision": VOCAB, "bit_exact_integer_score_vectors": exact,
                "fp32_top1_matches": fp_agree, "fp32_mean_relative_l2": sum(drifts)/len(drifts),
                "fp32_max_relative_l2": max(drifts),
                "knockout_max_abs_logit_delta": fault_peak,
                "passed": exact == len(generated) and fault_peak > 0 and min(counts) > 0
                          and result["engines"]["tile"]["dense_matvec_calls"] == expected_calls,
            }
            if tile_attention:
                # Every head of every layer reads KV positions [0,pos] for
                # both dot families. Missing head/position dispatches fail.
                processed = len(ids) + len(generated) - 1
                expected = 5*8*8 * (processed*(processed+1)//2) * (4 if bits == 14 else 1)
                stats = result["engines"]["tile"]
                check = result["verification"]
                check["attention_only_knockout_max_abs_logit_delta"] = attn_fault_peak
                check["expected_qmuls_per_attention_family"] = expected
                check["passed"] &= (sum(stats["attn_qk_qmuls_per_tile"]) == expected and
                                    sum(stats["attn_av_qmuls_per_tile"]) == expected and
                                    min(stats["projection_qmuls_per_tile"]) > 0 and attn_fault_peak > 0)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True, help="Story opening; this is a completion model.")
    p.add_argument("--tokens", type=int, default=40)
    p.add_argument("--mode", choices=("tile","fp32","integer"), default="tile")
    p.add_argument("--bits", choices=(8,14), type=int, default=14,
                   help="8: signed int8 (±127); 14: two signed base-128 limbs (±16383, default)")
    p.add_argument("--verify", action="store_true", help="Compare 512 logits per decision on matched prefixes.")
    p.add_argument("--tile-attention", action="store_true",
                   help="Also dispatch causal attention QK dot products and weighted value sums to the tile path.")
    p.add_argument("--json", type=Path, help="Save result and counters.")
    args = p.parse_args()
    r = generate(args.prompt,args.tokens,args.mode,args.verify,args.bits,args.tile_attention)
    print(r["prompt"] + r["continuation"])
    print("Dense passes and counters:", json.dumps(r["engines"][args.mode]))
    if args.verify:
        print("Matched-prefix verification:", json.dumps(r["verification"]))
    if args.json:
        args.json.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile("w", dir=args.json.parent, delete=False, encoding="utf8") as f:
            json.dump(r,f,indent=2)
            f.write("\n")
        os.replace(f.name,args.json)
    if args.verify and not r["verification"]["passed"]:
        raise SystemExit("Numerical or causal check failed.")


if __name__ == "__main__":
    main()
