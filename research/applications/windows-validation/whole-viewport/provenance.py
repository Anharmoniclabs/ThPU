"""Inspect the current Windows OpenGL context. Call on Blender's draw thread."""

import ctypes as C
import hashlib
import os
from pathlib import Path
import sys


def provider():
    evidence = {"wgl_path": None, "wgl_sha256": None}
    if sys.platform != "win32":
        return evidence

    evidence.update(context_current=False, gl_vendor=None, gl_renderer=None,
                    gl_version=None, entry_point_owners={}, errors=[])
    try:
        _inspect(evidence)
    except Exception as exc:
        evidence["errors"].append(f"{type(exc).__name__}: {exc}")
    return evidence


def _inspect(evidence):
    # Ask the loader about already-loaded modules. Never LoadLibrary an OpenGL
    # provider or create/change a rendering context during measurement.
    kernel = C.WinDLL("kernel32", use_last_error=True)
    handle = C.c_void_p
    dword = C.c_uint32

    def bind(name, returns, *args):
        fn = getattr(kernel, name)
        fn.argtypes = args
        fn.restype = returns
        return fn

    get_process = bind("GetCurrentProcess", handle)
    list_modules = bind("K32EnumProcessModules", C.c_int, handle,
                        C.POINTER(handle), dword, C.POINTER(dword))
    file_name = bind("GetModuleFileNameW", dword, handle, C.c_wchar_p, dword)
    get_proc = bind("GetProcAddress", handle, handle, C.c_char_p)
    from_addr = bind("GetModuleHandleExW", C.c_int, dword, handle, C.POINTER(handle))

    def module_path(module):
        buf = C.create_unicode_buffer(32768)
        length = file_name(module, buf, len(buf))
        if not length or length == len(buf):
            return None
        return buf.value

    capacity = 256
    for _ in range(4):
        modules = (handle * capacity)()
        required = dword()
        if not list_modules(get_process(), modules, C.sizeof(modules), C.byref(required)):
            raise C.WinError(C.get_last_error())
        if required.value <= C.sizeof(modules):
            break
        capacity = required.value // C.sizeof(handle) + 64
    else:
        raise RuntimeError("Process module list did not stabilize")

    wgl_modules = []
    known_icds = []
    for module in modules[:required.value // C.sizeof(handle)]:
        path = module_path(module)
        if not path:
            continue
        name = os.path.basename(path).lower()
        if name == "opengl32.dll":
            wgl_modules.append((module, path))
        if (name in {"nvoglv64.dll", "atio6axx.dll", "atig6pxx.dll",
                     "libgallium_wgl.dll", "opengl32sw.dll"}
                or (name.startswith("ig") and "icd" in name)):
            known_icds.append(path)
    evidence["loaded_opengl32_paths"] = [path for _, path in wgl_modules]
    # Loaded ICDs are hints: other Blender subsystems can load one independently.
    evidence["loaded_known_icd_paths"] = sorted(known_icds)
    active = []
    for module, path in wgl_modules:
        addr = get_proc(module, b"wglGetCurrentContext")
        if addr and C.WINFUNCTYPE(handle)(addr)():
            active.append((module, path))
    if len(active) != 1:
        raise RuntimeError(f"Expected one active WGL module on draw thread, found {len(active)}")
    module, path = active[0]
    evidence.update(wgl_path=path, context_current=True)
    with Path(path).open("rb") as stream:
        evidence["wgl_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()

    string_addr = get_proc(module, b"glGetString")
    if not string_addr:
        raise RuntimeError("Active WGL module lacks glGetString")
    gl_string = C.WINFUNCTYPE(C.c_char_p, C.c_uint)(string_addr)
    for token, field in ((0x1F00, "gl_vendor"), (0x1F01, "gl_renderer"),
                         (0x1F02, "gl_version")):
        value = gl_string(token)
        if value:
            evidence[field] = value.decode("utf-8", errors="replace")
        else:
            evidence["errors"].append(f"Empty GL string for {field}")

    wgl_addr = get_proc(module, b"wglGetProcAddress")
    if not wgl_addr:
        raise RuntimeError("Active WGL module lacks wglGetProcAddress")
    lookup = C.WINFUNCTYPE(handle, C.c_char_p)(wgl_addr)
    invalid = {None, 0, 1, 2, 3, handle(-1).value}
    for name in ("glUseProgram", "glBindFramebuffer", "glTexStorage2D",
                 "glDrawElementsInstanced", "glDrawElementsBaseVertex"):
        addr = lookup(name.encode("ascii"))
        result = {"resolved": addr not in invalid, "module_path": None}
        if result["resolved"]:
            owner = handle()
            # FROM_ADDRESS | UNCHANGED_REFCOUNT. A driver may return a JIT
            # trampoline outside a mapped DLL; record the unresolved owner.
            if from_addr(0x04 | 0x02, addr, C.byref(owner)):
                result["module_path"] = module_path(owner.value)
        evidence["entry_point_owners"][name] = result
