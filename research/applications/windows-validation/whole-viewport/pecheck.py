"""Inspect an application-local Windows opengl32.dll without loading it."""

import hashlib
import struct
from pathlib import Path


# Baseline WGL/context and core GL entry points for the stock Windows
# application-local route. Extension functions may be dynamically resolved.
# Passing this short list says nothing about supported GL features or ownership.
REQUIRED = (
    "wglCreateContext", "wglMakeCurrent", "wglDeleteContext",
    "wglGetProcAddress", "glGetString",
)
MATRIX_API = (
    "otc_matrix_create", "otc_matrix_destroy", "otc_matrix_transform",
    "otc_matrix_qmuls", "otc_matrix_products",
)


def inspect_driver(path):
    """Return JSON-safe export facts. Malformed files raise ValueError."""
    path = Path(path)
    data = path.read_bytes()

    def fields(fmt, offset):
        size = struct.calcsize(fmt)
        if offset < 0 or offset + size > len(data):
            raise ValueError("Truncated PE structure")
        return struct.unpack_from(fmt, data, offset)

    if data[:2] != b"MZ":
        raise ValueError("Missing DOS signature")
    pe, = fields("<I", 0x3C)
    if data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("Missing PE signature")
    machine, count, _, _, _, optional_size, flags = fields("<HHIIIHH", pe + 4)
    optional = pe + 24
    magic, = fields("<H", optional)
    dirs_offset = {0x10B: 96, 0x20B: 112}.get(magic)
    if dirs_offset is None or optional_size < dirs_offset:
        raise ValueError("Invalid PE optional header")
    header_size, = fields("<I", optional + 60)
    dir_count, = fields("<I", optional + dirs_offset - 4)
    sections = []
    first_section = optional + optional_size
    for i in range(count):
        off = first_section + 40 * i
        _, rva, raw_size, raw = fields("<IIII", off + 8)
        if raw_size and raw + raw_size > len(data):
            raise ValueError("Section exceeds file size")
        sections.append((rva, raw_size, raw))

    def location(rva, size=1):
        """Map an RVA to an offset and end of its backed region."""
        if 0 < rva < header_size and rva + size <= min(header_size, len(data)):
            return rva, min(header_size, len(data))
        for start, length, raw in sections:
            relative = rva - start
            if 0 <= relative and relative + size <= length:
                return raw + relative, raw + length
        raise ValueError("Export RVA is outside file-backed PE regions")

    def string(rva):
        start, limit = location(rva)
        end = data.find(b"\0", start, min(start + 8192, limit))
        if end < 0:
            raise ValueError("Unterminated PE export string")
        return data[start:end].decode("ascii")

    exports = set()
    forwarders = {}
    function_count = 0
    if dir_count:
        if optional_size < dirs_offset + 8:
            raise ValueError("Missing export data directory")
        export_rva, export_size = fields("<II", optional + dirs_offset)
        if export_rva:
            if export_size < 40:
                raise ValueError("Truncated export directory")
            offset, _ = location(export_rva, 40)
            function_count, name_count, functions, names, ordinals = fields("<5I", offset + 20)
            if max(name_count, function_count) > 1_000_000:
                raise ValueError("Unreasonable number of exports")
            if name_count:
                fn, _ = location(functions, function_count * 4)
                nt, _ = location(names, name_count * 4)
                ot, _ = location(ordinals, name_count * 2)
                for i in range(name_count):
                    name_rva, = fields("<I", nt + i * 4)
                    ordinal, = fields("<H", ot + i * 2)
                    if ordinal >= function_count:
                        raise ValueError("Export ordinal is out of bounds")
                    target, = fields("<I", fn + ordinal * 4)
                    if not target:
                        continue
                    name = string(name_rva)
                    exports.add(name)
                    if export_rva <= target < export_rva + export_size:
                        forwarders[name] = string(target)

    arch = {0x8664: "x86_64", 0x14C: "x86", 0xAA64: "arm64"}.get(machine, hex(machine))
    native_x64 = machine == 0x8664 and magic == 0x20B
    dll = bool(flags & 0x2000)
    missing = [symbol for symbol in REQUIRED if symbol not in exports]
    matrix = [symbol for symbol in MATRIX_API if symbol in exports]
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(data).hexdigest(),
        "machine": arch,
        "is_x64": native_x64,
        "is_dll": dll,
        "named_export_count": len(exports),
        "export_address_table_entries": function_count,
        "required_symbols": list(REQUIRED),
        "missing_symbols": missing,
        "wgl_exports": sorted(name for name in exports if name.startswith("wgl")),
        "matrix_exports": matrix,
        "forwarded_exports": forwarders,
        "wgl_candidate": native_x64 and dll and not missing,
    }
