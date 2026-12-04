"""Zero-dependency 24-bit RGB lossless PNG encoder and decoder."""

from __future__ import annotations

import struct
import zlib
from typing import List, Tuple

Pixel = Tuple[int, int, int]
ImageGrid = List[List[Pixel]]  # [y][x] -> (R, G, B)


def _make_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def write_png(path: str, grid: ImageGrid) -> None:
    """Write a 2D [y][x] RGB pixel grid to a standard 24-bit PNG file."""
    height = len(grid)
    width = len(grid[0]) if height else 0

    raw = bytearray()
    for row in grid:
        raw.append(0)  # Filter type 0 (None)
        for r, g, b in row:
            raw.append(max(0, min(255, int(r))))
            raw.append(max(0, min(255, int(g))))
            raw.append(max(0, min(255, int(b))))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)

    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _make_chunk(b"IHDR", ihdr)
        + _make_chunk(b"IDAT", idat)
        + _make_chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png_bytes)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png(path: str) -> ImageGrid:
    """Read an 8-bit RGB PNG file back into a 2D [y][x] RGB pixel grid."""
    with open(path, "rb") as f:
        data = f.read()

    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a valid PNG file")

    pos = 8
    width = height = 0
    idat_parts: List[bytes] = []

    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if bit_depth != 8 or color_type != 2:
                raise ValueError(
                    f"Unsupported PNG format: bit_depth={bit_depth}, color_type={color_type}"
                )
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 3
    recon = bytearray(height * stride)

    idx = 0
    for y in range(height):
        filt = raw[idx]
        idx += 1
        row_start = y * stride
        for i in range(stride):
            x_val = raw[idx]
            idx += 1
            a = recon[row_start + i - 3] if i >= 3 else 0
            b = recon[row_start - stride + i] if y > 0 else 0
            c = recon[row_start - stride + i - 3] if (y > 0 and i >= 3) else 0

            if filt == 0:
                val = x_val
            elif filt == 1:
                val = (x_val + a) & 0xFF
            elif filt == 2:
                val = (x_val + b) & 0xFF
            elif filt == 3:
                val = (x_val + ((a + b) >> 1)) & 0xFF
            elif filt == 4:
                val = (x_val + _paeth(a, b, c)) & 0xFF
            else:
                raise ValueError(f"Unknown PNG filter type: {filt}")
            recon[row_start + i] = val

    grid: ImageGrid = []
    for y in range(height):
        row_start = y * stride
        row: List[Pixel] = []
        for x in range(width):
            p = row_start + x * 3
            row.append((recon[p], recon[p + 1], recon[p + 2]))
        grid.append(row)
    return grid


def scale_nearest(grid: ImageGrid, factor: int) -> ImageGrid:
    """Upscale an image cleanly by an integer factor for human inspection."""
    if factor <= 1:
        return grid
    out: ImageGrid = []
    for row in grid:
        scaled_row: List[Pixel] = []
        for px in row:
            scaled_row.extend([px] * factor)
        for _ in range(factor):
            out.append(list(scaled_row))
    return out
