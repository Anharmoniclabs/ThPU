"""Hold a device-memory reservation in an independent Linux CUDA process.

cuMemAlloc ordinary device memory is committed and touched, never managed.
Reserving total device bytes minus the budget bounds remaining physical device
capacity even if unrelated processes later exit. A budget is not a smaller
device's bandwidth, cache hierarchy, or compute throughput.
"""

import argparse
import ctypes as ct
import json
import sys


def hold(budget_mib):
    if not sys.platform.startswith("linux"):
        raise ValueError("CUDA physical-cap reservation requires Linux")
    cuda = ct.CDLL("libcuda.so.1")

    def call(name, argtypes, *args):
        fn = getattr(cuda, name)
        fn.argtypes = argtypes
        fn.restype = ct.c_int
        status = fn(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA driver error {status}")

    pi, ps = ct.POINTER(ct.c_int), ct.POINTER(ct.c_size_t)
    call("cuInit", [ct.c_uint], 0)
    device = ct.c_int()
    call("cuDeviceGet", [pi, ct.c_int], ct.byref(device), 0)
    uuid = (ct.c_ubyte * 16)()
    call("cuDeviceGetUuid", [ct.c_void_p, ct.c_int], ct.byref(uuid), device)
    total = ct.c_size_t()
    call("cuDeviceTotalMem_v2", [ps, ct.c_int], ct.byref(total), device)

    if budget_mib is None:
        print(json.dumps(dict(cuda_device_uuid=bytes(uuid).hex(), device_total_bytes=total.value)))
        return
    ctx = ct.c_void_p()
    call("cuCtxCreate_v2", [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int],
         ct.byref(ctx), 0, device)

    def free_bytes():
        free, ctx_total = ct.c_size_t(), ct.c_size_t()
        call("cuMemGetInfo_v2", [ps, ps], ct.byref(free), ct.byref(ctx_total))
        return free.value, ctx_total.value

    free_before, ctx_total = free_bytes()
    budget = int(budget_mib) * 2**20
    to_hold = max(0, total.value - budget)
    if not 0 < budget <= total.value:
        raise ValueError(f"Budget must be in (0, device total of {total.value} bytes]")
    ptr = ct.c_uint64()
    if to_hold:
        call("cuMemAlloc_v2", [ct.POINTER(ct.c_uint64),ct.c_size_t], ct.byref(ptr), to_hold)
        call("cuMemsetD8_v2", [ct.c_uint64,ct.c_ubyte,ct.c_size_t], ptr, 91, to_hold)
        call("cuCtxSynchronize", [])
    free_after, _ = free_bytes()
    if free_after > budget or free_before - free_after < to_hold:
        raise RuntimeError("CUDA free-memory change does not certify the requested reservation")
    print(json.dumps(dict(pid=__import__("os").getpid(), cuda_device_uuid=bytes(uuid).hex(),
                          device_total_bytes=total.value, context_total_bytes=ctx_total,
                          budget_bytes=budget, reserved_device_bytes=to_hold,
                          free_before_bytes=free_before, free_after_bytes=free_after,
                          physical_capacity_upper_bound_bytes=total.value-to_hold)), flush=True)
    # Parent closes stdin after the paired worker processes exit. Driver frees
    # device allocations and context if either process is interrupted.
    sys.stdin.buffer.read()
    if ptr.value:
        call("cuMemFree_v2", [ct.c_uint64], ptr)
    call("cuCtxDestroy_v2", [ct.c_void_p], ctx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget_mib", type=int, nargs="?", help="Omit to inspect device identity without a context.")
    hold(parser.parse_args().budget_mib)
