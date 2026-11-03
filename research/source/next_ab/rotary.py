"""Replay saved Command-R Q/K rotations on verified simulated ThPU Q1.15 instructions."""
import argparse
from contextlib import nullcontext
import ctypes
import hashlib
import json
from math import ceil, hypot, log2
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


MODEL_SHA = "7a1cc81d5f8cd99b11ed92ce1a70dfca257e81f8ace7b391f5a033b4c227a779"
TRACE_SHA = "f815e04c3578d0488fa0ae5afabbcd090f81b2b857a23cfb82ffb217289f97b1"
WIDTHS = (128, 64, 32, 16, 8, 2)
LIBM = ctypes.CDLL("libm.so.6")
for name, arity in (("powf", 2), ("cosf", 1), ("sinf", 1), ("fmaf", 3)):
    func = getattr(LIBM, name)
    func.argtypes = [ctypes.c_float] * arity
    func.restype = ctypes.c_float


def load_trace(path):
    data, checksum = [], hashlib.sha256()
    handle = ZipFile(path) if path.is_file() else nullcontext(None)
    with handle as archive:
        read = archive.read if archive else lambda key: (path / key).read_bytes()
        # Packaged replay traces may contain a manifest limited to this checkpoint.
        if json.loads(read("report.json"))["checkpoint_sha256"] != MODEL_SHA:
            raise ValueError("Unexpected Command-R checkpoint fingerprint")
        for pos in range(37):
            for kind in ("Q", "K"):
                row = []
                for suffix in ("in", "out"):
                    key = f"A/{kind}cur-0_{max(0,pos-34)}_{pos}_{suffix}.f32"
                    buf = read(key)
                    arr = np.frombuffer(buf, "<f4")
                    if arr.size != 128 or not np.isfinite(arr).all():
                        raise ValueError(f"Malformed trace row: {key}")
                    checksum.update(buf)
                    row.append(arr)
                data.append((pos, kind, *row))
    if checksum.hexdigest() != TRACE_SHA:
        raise ValueError("Unexpected native Q/K trace fingerprint")
    return data


def coefficients(position):
    angle = np.float32(position)
    step = np.float32(LIBM.powf(8000000., -2. / 128))
    out = []
    for _ in range(64):
        out.append((LIBM.cosf(angle), LIBM.sinf(angle)))
        angle = np.float32(angle * step)
    return np.asarray(out, dtype=np.float32)


def float_control(inputs, trig):
    rotated = np.empty_like(inputs)
    for i, ((lo, hi), (co, si)) in enumerate(zip(inputs.reshape(-1, 2), trig)):
        rotated[2*i] = LIBM.fmaf(lo, co, -(hi*si))
        rotated[2*i+1] = LIBM.fmaf(lo, si, hi*co)
    return rotated


def q15(x):
    return np.clip(np.rint(x * 32768.), -32768, 32767).astype(np.int32)


class VerifiedTile:
    def __init__(self, tile, wires):
        self.tile = tile
        self.wires = wires
        self.cycles = 0
        self.saturations = 0
        tile.reset()

    def batch(self, ops, a, b):
        cmds = [self.wires(instruction=int(op) << 26, a=int(x), b=int(y))
                for op, x, y in zip(ops, a, b)]
        outputs = self.tile.step_many(cmds)
        if len(outputs) != len(cmds):
            raise RuntimeError("Incomplete RTL response")
        result = []
        for op, x, y, resp in zip(ops, a, b, outputs):
            x, y = int(x), int(y)
            if op == 3:
                product = x*y
                raw = ((abs(product) + 16384) >> 15) * (-1 if product < 0 else 1)
            else:
                raw = x-y if op == 2 else x+y
            sat = not -32768 <= raw <= 32767
            self.cycles += 1
            if (not resp.out_valid or resp.illegal or resp.cycle != self.cycles or
                    resp.saturation != sat or resp.result != min(max(raw, -32768), 32767)):
                raise RuntimeError("RTL result, cycle, or saturation disagrees with integer oracle")
            self.saturations += int(sat)
            result.append(resp.result)
        return np.asarray(result, dtype=np.int32)


def fixed_row(inputs, trig, width, tile):
    groups = inputs.astype(np.float64).reshape(-1, width)
    scale = []
    for group in groups:
        peak = max(hypot(x, y) for x,y in group.reshape(-1, 2))
        scale.append(2.**ceil(log2(peak)) if peak > 0 else 1.)
    scales = np.asarray(scale)[:,None]
    lo, hi = q15(groups / scales).reshape(-1,2).T
    co, si = q15(trig).T
    a = np.column_stack((lo, hi, lo, hi)).ravel()
    b = np.column_stack((co, si, si, co)).ravel()
    p = tile.batch(np.full(a.size, 3), a, b).reshape(-1,4)
    q = tile.batch(np.tile([2,1],64), p[:,::2].ravel(), p[:,1::2].ravel())
    return np.asarray(q.reshape(-1,width) * (scales / 32768.), np.float32).ravel()


def stats(rows):
    err = np.asarray([r["relative_l2"] for r in rows], np.float64)
    return dict(rows=len(rows), mean_row_relative_l2=float(err.mean()),
                worst_row_relative_l2=float(err.max()),
                pooled_relative_l2=float(np.sqrt(sum(r["error_sq"] for r in rows) /
                                                sum(r["reference_sq"] for r in rows))))


def run_rotary(src, trace, out):
    sys.path.insert(0,str(Path(src).resolve() / "hardware/topogpu"))
    from host.driver import TgpuTile, WireInputs
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = load_trace(Path(trace))
    trigs = [coefficients(pos) for pos in range(37)]
    for pos,kind,x,y in rows:
        if float_control(x,trigs[pos]).tobytes() != y.tobytes():
            raise RuntimeError(f"Host floating reference differs from capture: {kind} at {pos}")
    all_rows, summary = [], {}
    with TgpuTile() as device:
        tile = VerifiedTile(device, WireInputs)
        binary_sha = hashlib.sha256(device.library_path.read_bytes()).hexdigest()
        for width in WIDTHS:
            first, sat_before = tile.cycles, tile.saturations
            results, values = [], []
            for pos,kind,x,y in rows:
                guess = fixed_row(x,trigs[pos],width,tile)
                error = guess.astype(np.float64)-y
                ref = y.astype(np.float64)
                e2, r2 = float(error @ error), float(ref @ ref)
                results.append(dict(width=width,position=pos,kind=kind,error_sq=e2,reference_sq=r2,
                                    relative_l2=float(np.sqrt(e2/r2))))
                values.append(guess)
            all_rows += results
            instructions = tile.cycles-first
            if instructions != 74*64*6:
                raise RuntimeError("Incorrect tile instruction count")
            summary[width] = dict(all=stats(results),q=stats([r for r in results if r["kind"]=="Q"]),
                                  k=stats([r for r in results if r["kind"]=="K"]),
                                  selection=stats([r for r in results if r["position"]<24]),
                                  heldout=stats([r for r in results if r["position"]>=24]),
                                  host_scales_per_row=128//width,verified_tile_instructions=instructions,
                                  tile_saturations=tile.saturations-sat_before)
            np.save(out/f"tile_width_{width}.npy",np.asarray(values),allow_pickle=False)
            print(f"RoPE width {width}: pooled row error {summary[width]['all']['pooled_relative_l2']*100:.6f}%",flush=True)
    # The selector can see only positions 0..23. Break ties by fewer scale factors.
    candidate = min(WIDTHS[1:],key=lambda w:(summary[w]["selection"]["pooled_relative_l2"],-w))
    def improves(split):
        baseline, contender = summary[128][split], summary[candidate][split]
        return contender["pooled_relative_l2"] < baseline["pooled_relative_l2"] and contender["worst_row_relative_l2"] <= baseline["worst_row_relative_l2"]
    gate = improves("selection") and improves("heldout")
    verdict = dict(status="completed", trace_sha256=TRACE_SHA,checkpoint_sha256=MODEL_SHA,tile_binary_sha256=binary_sha,
                   host_fma_reference_bit_exact=True,head=0,layer=0,head_width=128,positions=37,rows=74,
                   selection_positions="0..23",heldout_positions="24..36",selected_width=candidate,
                   local_gate_pass=gate,summary=summary,
                   gate="Lower pooled native-output error and no higher worst row error on both splits vs width 128.",
                   scope="Single recorded prompt and first head of layer 0; no model logits, timing or generalized accuracy measured.")
    (out/"rows.json").write_text(json.dumps(all_rows,indent=2,allow_nan=False))
    (out/"report.json").write_text(json.dumps(verdict,indent=2,allow_nan=False))
    print(f"Selected width {candidate}, held-out local gate {'PASS' if gate else 'FAIL'}",flush=True)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("src","trace","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run_rotary(args.src,args.trace,args.out)
