"""Capture just the test process's X11 client viewport on an isolated X display."""
import ctypes as C
import os
import subprocess

import numpy as np


def screenshot(region, window_size):
    lib = C.CDLL("libX11.so.6")
    pointer = C.c_void_p
    xid = C.c_ulong

    def bind(name, ret, *args):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ret
        return fn

    open_display = bind("XOpenDisplay", pointer, C.c_char_p)
    close = bind("XCloseDisplay", C.c_int, pointer)
    root = bind("XDefaultRootWindow", xid, pointer)
    atom = bind("XInternAtom", xid, pointer, C.c_char_p, C.c_int)
    tree = bind("XQueryTree", C.c_int, pointer, xid, C.POINTER(xid), C.POINTER(xid),
                C.POINTER(C.POINTER(xid)), C.POINTER(C.c_uint))
    get = bind("XGetWindowProperty", C.c_int, pointer, xid, xid, C.c_long,
               C.c_long, C.c_int, xid, C.POINTER(xid), C.POINTER(C.c_int),
               C.POINTER(xid), C.POINTER(xid), C.POINTER(pointer))
    free = bind("XFree", C.c_int, pointer)
    display = open_display(None)
    if not display:
        raise RuntimeError("Cannot open the isolated X display")
    try:
        pid_atom = atom(display, b"_NET_WM_PID", 1)
        cardinal = atom(display, b"CARDINAL", 1)
        if not pid_atom or not cardinal:
            raise RuntimeError("Cannot identify the Blender client by its X11 PID property.")
        parents = [root(display)]
        matches = []
        for _depth in range(4):
            children = []
            for parent in parents:
                r, p, n, arr = xid(), xid(), C.c_uint(), C.POINTER(xid)()
                if tree(display, parent, C.byref(r), C.byref(p), C.byref(arr), C.byref(n)):
                    try:
                        children.extend(arr[i] for i in range(n.value))
                    finally:
                        if arr:
                            free(arr)
            for child in children:
                kind, fmt, count, remain, data = xid(), C.c_int(), xid(), xid(), pointer()
                rc = get(display, child, pid_atom, 0, 1, 0, cardinal,
                         C.byref(kind), C.byref(fmt), C.byref(count), C.byref(remain), C.byref(data))
                try:
                    if (rc == 0 and data and kind.value == cardinal and fmt.value == 32 and
                        count.value == 1 and C.cast(data, C.POINTER(xid))[0] == os.getpid()):
                        matches.append(child)
                finally:
                    if data:
                        free(data)
            parents = children
        if len(matches) != 1:
            raise RuntimeError(f"Expected one visible test client matching PID, found {len(matches)}.")
        client = matches[0]
    finally:
        close(display)

    x, y, w, h = region
    winw, winh = window_size
    if min(w,h) < 1 or min(x,y) < 0 or x+w > winw or y+h > winh:
        raise RuntimeError(f"Invalid viewport rectangle {region} for client {window_size}.")
    # Only the selected Blender client is addressed; no root-window capture.
    command = ["import", "-silent", "-window", hex(client), "-crop",
               f"{w}x{h}+{x}+{winh-y-h}", "+repage", "-depth", "8", "rgb:-"]
    raw = subprocess.run(command, check=True, capture_output=True, timeout=10).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(h,w,3).copy()
