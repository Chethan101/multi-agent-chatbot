"""Generate the app icons (PNG) with pure Python - no image libraries needed.

Run once:  python web/make_icons.py
Design: a glowing gradient ring with a central "planner" node connected to
three "expert" nodes, on a deep-space background.
"""

import math
import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent / "icons"
VIOLET, CYAN, MINT = (139, 92, 246), (34, 211, 238), (52, 211, 153)


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def smooth(edge, width, d):
    """1 inside the shape, 0 outside, soft edge of `width` (anti-aliasing)."""
    return max(0.0, min(1.0, (edge - d) / width + 0.5))


def seg_dist(px, py, ax, ay, bx, by):
    vx, vy, wx, wy = bx - ax, by - ay, px - ax, py - ay
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / (vx * vx + vy * vy)))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def pixel(x, y, size, rounded, scale):
    u, v = (x + 0.5) / size - 0.5, (y + 0.5) / size - 0.5   # -0.5..0.5
    u, v = u / scale, v / scale                             # shrink artwork (maskable)
    aa = 1.5 / size / scale
    r = math.hypot(u, v)
    # background: deep radial gradient
    col = mix((26, 20, 64), (6, 7, 15), min(1.0, r / 0.62 * scale))
    # soft glow behind the ring
    glow = math.exp(-((r - 0.30) ** 2) / 0.004) * 0.35
    col = mix(col, VIOLET, glow)
    # ring with angular gradient violet -> cyan -> mint
    ang = (math.atan2(v, u) + math.pi) / (2 * math.pi)
    stops = (VIOLET, CYAN, MINT, VIOLET)  # loops back to violet: no seam
    i = min(int(ang * 3), 2)
    ring_col = mix(stops[i], stops[i + 1], ang * 3 - i)
    col = mix(col, ring_col, smooth(0.018, aa, abs(r - 0.30)))
    # spokes + nodes
    center = (0.0, 0.0)
    sats = [(0.30 * math.cos(a), 0.30 * math.sin(a)) for a in (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)]
    for (sx, sy), c in zip(sats, (VIOLET, CYAN, MINT)):
        col = mix(col, mix(c, (255, 255, 255), 0.25), 0.8 * smooth(0.010, aa, seg_dist(u, v, 0, 0, sx, sy)))
    for (sx, sy), c in zip(sats, (VIOLET, CYAN, MINT)):
        d = math.hypot(u - sx, v - sy)
        col = mix(col, c, math.exp(-(d ** 2) / 0.003) * 0.6)
        col = mix(col, mix(c, (255, 255, 255), 0.35), smooth(0.055, aa, d))
    d = math.hypot(u - center[0], v - center[1])
    col = mix(col, (200, 190, 255), math.exp(-(d ** 2) / 0.006) * 0.7)
    col = mix(col, (255, 255, 255), smooth(0.085, aa, d))
    alpha = 1.0
    if rounded:  # rounded-square silhouette with transparent corners
        ru, rv = abs((x + 0.5) / size - 0.5), abs((y + 0.5) / size - 0.5)
        k, rad = 0.5 - 0.22, 0.22
        dist = math.hypot(max(ru - k, 0), max(rv - k, 0)) - rad
        alpha = smooth(0.0, 1.5 / size, dist)
    return [int(max(0, min(255, c))) for c in col] + [int(alpha * 255)]


def write_png(path, size, rounded=False, scale=1.0):
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # filter: none
        for x in range(size):
            rows.extend(pixel(x, y, size, rounded, scale))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
    path.write_bytes(png)
    print("wrote", path.name)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    write_png(OUT / "icon-192.png", 192, rounded=True)
    write_png(OUT / "icon-512.png", 512, rounded=True)
    write_png(OUT / "maskable-512.png", 512, scale=0.8)      # safe zone for Android masks
    write_png(OUT / "apple-touch-icon.png", 180)             # iOS rounds it itself
    write_png(OUT / "favicon-64.png", 64, rounded=True)
