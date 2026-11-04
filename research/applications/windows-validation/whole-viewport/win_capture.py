"""Capture an unobscured viewport of the current Blender process on Windows."""

import ctypes as C
from ctypes import wintypes as W
import os
import sys

import numpy as np


class _Monitor(C.Structure):
    _fields_ = [("size", W.DWORD), ("bounds", W.RECT), ("work", W.RECT),
                ("flags", W.DWORD)]


class _BitmapHeader(C.Structure):
    _fields_ = [("size", W.DWORD), ("width", W.LONG), ("height", W.LONG),
                ("planes", W.WORD), ("bits", W.WORD), ("compression", W.DWORD),
                ("image_size", W.DWORD), ("x_ppm", W.LONG), ("y_ppm", W.LONG),
                ("colors", W.DWORD), ("important_colors", W.DWORD)]


def _configure(lib, name, result, *params):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = params


def _check_uncovered(u, dwm, hwnd, rect):
    if u.GetForegroundWindow() != hwnd or u.IsIconic(hwnd) or not u.IsWindowVisible(hwnd):
        raise RuntimeError("Bring the test Blender window to the foreground and keep it visible.")
    monitor = u.MonitorFromRect(C.byref(rect), 0)
    info = _Monitor()
    info.size = C.sizeof(info)
    if not monitor or not u.GetMonitorInfoW(monitor, C.byref(info)):
        raise RuntimeError("Cannot locate the monitor containing the viewport.")
    m = info.bounds
    if (rect.left < m.left or rect.top < m.top or
            rect.right > m.right or rect.bottom > m.bottom):
        raise RuntimeError("Place the entire test viewport on a single monitor.")
    # Refuse every overlapping visible top-level window, including topmost
    # utilities, dialogs and windows in this process. Bounding boxes are
    # intentionally conservative for shaped or translucent windows.
    above = u.GetWindow(hwnd, 3)  # GW_HWNDPREV, immediately higher in z-order
    seen = set()
    while above:
        if above in seen or len(seen) >= 2048:
            raise RuntimeError("Window ordering changed during capture.")
        seen.add(above)
        if u.IsWindowVisible(above) and not u.IsIconic(above):
            cloaked = W.DWORD()
            hr = dwm.DwmGetWindowAttribute(above, 14, C.byref(cloaked), C.sizeof(cloaked))
            if hr != 0 or not cloaked.value:
                other = W.RECT()
                if not u.GetWindowRect(above, C.byref(other)):
                    raise RuntimeError("Cannot verify the viewport is unobscured.")
                if (other.right > rect.left and other.left < rect.right and
                        other.bottom > rect.top and other.top < rect.bottom):
                    raise RuntimeError("Another window overlaps the test viewport.")
        above = u.GetWindow(above, 3)


def screenshot(region, *, window_size=None):
    """Return HxWx3 RGB uint8 from a Blender WINDOW region, top row first.

    region is (x, y, width, height), physical client pixels, bottom-left
    origin. Pass (window.width, window.height) to check scale. Call in a timer
    after presentation. Only read from this foreground process's client DC.
    """
    if sys.platform != "win32":
        raise RuntimeError("win_capture requires native Windows.")
    x, y, width, height = map(int, region)
    if x < 0 or y < 0 or min(width, height) <= 0 or width * height > 32_000_000:
        raise ValueError("Invalid Blender viewport rectangle.")
    u = C.WinDLL("user32", use_last_error=True)
    g = C.WinDLL("gdi32", use_last_error=True)
    d = C.WinDLL("dwmapi", use_last_error=True)
    h = C.c_void_p
    rectptr = C.POINTER(W.RECT)
    for args in [
        (u, "SetThreadDpiAwarenessContext", h, h),
        (u, "GetForegroundWindow", h), (u, "GetWindow", h, h, W.UINT),
        (u, "GetWindowThreadProcessId", W.DWORD, h, C.POINTER(W.DWORD)),
        (u, "GetClassNameW", C.c_int, h, C.c_wchar_p, C.c_int),
        (u, "GetClientRect", W.BOOL, h, rectptr),
        (u, "ClientToScreen", W.BOOL, h, C.POINTER(W.POINT)),
        (u, "GetWindowRect", W.BOOL, h, rectptr), (u, "IsWindowVisible", W.BOOL, h),
        (u, "IsIconic", W.BOOL, h), (u, "MonitorFromRect", h, rectptr, W.DWORD),
        (u, "GetMonitorInfoW", W.BOOL, h, C.POINTER(_Monitor)),
        (u, "GetDC", h, h), (u, "ReleaseDC", C.c_int, h, h),
        (d, "DwmFlush", C.c_int32),
        (d, "DwmGetWindowAttribute", C.c_int32, h, W.DWORD, h, W.DWORD),
        (g, "CreateCompatibleDC", h, h),
        (g, "CreateDIBSection", h, h, C.POINTER(_BitmapHeader), W.UINT,
         C.POINTER(h), h, W.DWORD),
        (g, "SelectObject", h, h, h), (g, "DeleteObject", W.BOOL, h),
        (g, "BitBlt", W.BOOL, h, C.c_int, C.c_int, C.c_int, C.c_int, h,
         C.c_int, C.c_int, W.DWORD),
        (g, "GdiFlush", W.BOOL), (g, "DeleteDC", W.BOOL, h),
    ]:
        _configure(*args)

    old_dpi = u.SetThreadDpiAwarenessContext(h(-4))  # PER_MONITOR_AWARE_V2
    if not old_dpi:
        raise RuntimeError("Unable to establish physical pixel coordinates.")
    hwnd = src = dc = bitmap = previous = None
    try:
        hwnd = u.GetForegroundWindow()
        pid = W.DWORD()
        if not hwnd or not u.GetWindowThreadProcessId(hwnd, C.byref(pid)) or pid.value != os.getpid():
            raise RuntimeError("Bring the test Blender window to the foreground for the capture.")
        window_class = C.create_unicode_buffer(256)
        if not u.GetClassNameW(hwnd, window_class, len(window_class)) or window_class.value != "GHOST_WindowClass":
            raise RuntimeError("The foreground window is not a Blender GHOST viewport window.")
        client = W.RECT()
        origin = W.POINT()
        if not u.GetClientRect(hwnd, C.byref(client)) or not u.ClientToScreen(hwnd, C.byref(origin)):
            raise C.WinError(C.get_last_error())
        cw, ch = client.right - client.left, client.bottom - client.top
        if window_size is not None and tuple(window_size) != (cw, ch):
            raise RuntimeError(f"Blender window {tuple(window_size)} differs from client pixels {(cw, ch)}.")
        if x + width > cw or y + height > ch:
            raise ValueError("Viewport exceeds client rectangle.")
        top = ch - y - height
        rect = W.RECT(origin.x + x, origin.y + top,
                      origin.x + x + width, origin.y + top + height)
        if d.DwmFlush() != 0:
            raise RuntimeError("Desktop composition did not synchronize.")
        _check_uncovered(u, d, hwnd, rect)
        src = u.GetDC(hwnd)
        if not src:
            raise C.WinError(C.get_last_error())
        dc = g.CreateCompatibleDC(src)
        if not dc:
            raise C.WinError(C.get_last_error())
        header = _BitmapHeader()
        header.size, header.width, header.height = C.sizeof(header), width, -height
        header.planes, header.bits = 1, 32
        bits = h()
        bitmap = g.CreateDIBSection(src, C.byref(header), 0, C.byref(bits), None, 0)
        if not bitmap or not bits.value:
            raise C.WinError(C.get_last_error())
        previous = g.SelectObject(dc, bitmap)
        if previous in (None, h(-1).value):
            previous = None
            raise C.WinError(C.get_last_error())
        if not g.BitBlt(dc, 0, 0, width, height, src, x, top, 0x00CC0020) or not g.GdiFlush():
            raise C.WinError(C.get_last_error())
        _check_uncovered(u, d, hwnd, rect)
        final_origin = W.POINT()
        final_client = W.RECT()
        if (not u.ClientToScreen(hwnd, C.byref(final_origin)) or
                not u.GetClientRect(hwnd, C.byref(final_client)) or
                (origin.x, origin.y, cw, ch) != (final_origin.x, final_origin.y,
                    final_client.right - final_client.left, final_client.bottom - final_client.top)):
            raise RuntimeError("The Blender window moved or resized during capture.")
        raw = C.string_at(bits, 4 * width * height)
        return np.frombuffer(raw, np.uint8).reshape(height, width, 4)[:, :, 2::-1].copy()
    finally:
        if previous:
            g.SelectObject(dc, previous)
        if bitmap:
            g.DeleteObject(bitmap)
        if dc:
            g.DeleteDC(dc)
        if src:
            u.ReleaseDC(hwnd, src)
        u.SetThreadDpiAwarenessContext(old_dpi)
