"""Draws the app icons (PNG) with pure Python, no image libraries needed.

Run once:  python web/make_icons.py
The same drawing as icons/mark.svg: the letter N as a railway line between
two stations, in black on station-board yellow.
"""

import math
import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent / "icons"
YELLOW, BLACK, WHITE = (255, 199, 44), (23, 25, 28), (255, 255, 255)
LINE = [(9.5, 22.0), (9.5, 10.2), (22.5, 21.8), (22.5, 10.0)]    # on a 32 x 32 grid
STATIONS = [(9.5, 22.4), (22.5, 9.6)]
LINE_WIDTH, RADIUS, RING_WIDTH, CORNER = 3.6, 3.2, 2.6, 7.0


def cover(distance, soft):
    """1 inside a shape (negative distance), 0 outside, a soft edge in between."""
    return max(0.0, min(1.0, 0.5 - distance / soft))


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def to_segment(x, y, a, b):
    vx, vy, wx, wy = b[0] - a[0], b[1] - a[1], x - a[0], y - a[1]
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / (vx * vx + vy * vy)))
    return math.hypot(x - a[0] - t * vx, y - a[1] - t * vy)


def pixel(px, py, size, rounded, scale):
    soft = 32 / size                                              # one pixel, in grid units
    x, y = (px + 0.5) * soft, (py + 0.5) * soft
    u, v = 16 + (x - 16) / scale, 16 + (y - 16) / scale           # smaller drawing for Android's mask
    line = min(to_segment(u, v, a, b) for a, b in zip(LINE, LINE[1:])) - LINE_WIDTH / 2
    color = mix(YELLOW, BLACK, cover(line, soft / scale))
    for sx, sy in STATIONS:
        d = math.hypot(u - sx, v - sy)
        color = mix(color, BLACK, cover(d - RADIUS - RING_WIDTH / 2, soft / scale))
        color = mix(color, WHITE, cover(d - RADIUS + RING_WIDTH / 2, soft / scale))
    alpha = 1.0
    if rounded:
        inner = 16 - CORNER
        alpha = cover(math.hypot(max(abs(x - 16) - inner, 0), max(abs(y - 16) - inner, 0)) - CORNER, soft)
    return [round(c) for c in color] + [round(alpha * 255)]


def write_png(name, size, rounded=False, scale=1.0):
    rows = bytearray()
    for y in range(size):
        rows.append(0)                                            # filter: none
        for x in range(size):
            rows.extend(pixel(x, y, size, rounded, scale))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    (OUT / name).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
                             + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
    print("wrote", name)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    write_png("icon-192.png", 192, rounded=True)
    write_png("icon-512.png", 512, rounded=True)
    write_png("maskable-512.png", 512, scale=0.78)                # safe zone for Android masks
    write_png("apple-touch-icon.png", 180, scale=0.92)            # iOS rounds it itself
    write_png("favicon-64.png", 64, rounded=True)
