from math import *

import cv2 as cv
import numpy as np

rng = np.random.default_rng(2117)
R = rng.uniform
pi2 = 2 * pi
W = 2560
cx = W / 2
scale = 1100


def trace(a, p, w, b, loop=False):
    p = np.array(p)
    if np.iscomplexobj(p):
        p = np.stack((p.real, p.imag), axis=1)
    c = np.rint(p * 4.0).astype("int32")
    cv.polylines(a, [c], loop, int(b), max(1, int(round(w))), cv.LINE_AA, shift=2)


def line(p, w, b, loop=False):
    trace(a, cx * (1 + 1j) + scale * np.array(p), w * scale / 500, b, loop)


def arc(rad, st=0, en=pi2, w=1, b=144, off=0j):
    t = np.linspace(st, en, 1 + max(20, int((en - st) * rad * 210)))
    line(off + rad * np.exp(1j * t), w, b)


def dash(st, r1, r2, w, b):
    line(np.array([r1, r2]) * np.exp(1j * st), w, b)


def dot(pt, rad, b):
    cv.circle(
        a,
        (int(cx + pt.real * scale), int(cx + pt.imag * scale)),
        int(rad * scale),
        int(b),
        -1,
        cv.LINE_AA,
    )


def glyph(k):
    shapes = [
        ["0583", "14", "27"],
        ["0735", "148", "42"],
        ["3684", "0482"],
        ["0385", "624", "17"],
        ["1406", "487", "45"],
        ["6432", "78", "045"],
        ["0648", "471", "542"],
        ["0178", "342", "564"],
        ["31475", "652", "04"],
        ["138", "075", "42"],
        ["6472", "51", "43"],
        ["405", "247", "618"],
        ["047", "216", "58"],
        ["1485", "62", "07"],
        ["0628", "37", "41"],
        ["4521", "780", "64"],
        ["04872", "135"],
        ["0654", "214", "87"],
        ["3217", "685", "04"],
        ["183", "752", "04"],
        ["0846", "138"],
        ["4057", "12", "63"],
        ["3685", "047", "12"],
        ["6521", "074", "48"],
    ]
    grid = [(x - 1) + (y - 1) * 1j for y in range(3) for x in range(3)]
    return [np.array([grid[int(j)] for j in path]) for path in shapes[k % len(shapes)]]


a = np.zeros((W, W), np.uint8)
for r, w, br in [
    (0.426, 1.2, 130),
    (0.442, 3.0, 236),
    (0.459, 0.75, 150),
    (0.688, 1.3, 172),
    (0.706, 2.8, 206),
    (0.724, 0.85, 100),
]:
    arc(r, w=w, b=br)
for k in range(8):
    z = np.exp(1j * pi * k / 4)
    arc(0.470, pi * k / 4 - 0.21, pi * k / 4 + 0.21, 1.35, 176)
    arc(0.479, pi * k / 4 - 0.077, pi * k / 4 + 0.077, 1.0, 150)
    line(np.array([0.478, 0.506 - 0.044j, 0.57, 0.506 + 0.044j, 0.478]) * z, 1.25, 214)
    dot(0.519 * z, 0.007, 255)
    for j in [-1, 1]:
        arc(0.012, 0, pi2, 1, 185, z * (0.52 + 0.071j * j))
        line(np.array([0.526 + 0.079j * j, 0.585 + 0.16j * j, 0.695]) * z, 1.18, 134)
    arc(0.02, 0, pi2, 1.2, 203, z * 0.687)
    arc(0.030, 0, pi2, 0.9, 131, z * 0.687)
    for d in range(2):
        off = pi * k / 4 + 0.3927
        arc(0.015 + 0.023 * d, 0, pi2, 1.1, 148, np.exp(1j * off) * 0.613)
for k in range(2):
    for r, w, b in [
        (0.665, 1.35, 202),
        (0.694, 4 if not k else 2.8, 255 if not k else 229),
    ]:
        poly = r * np.exp(1j * (pi * k / 4 + np.arange(4) * pi / 2))
        line(poly, w, b, True)
for k in range(8):
    rot = np.exp(1j * pi * k / 4)
    dot(rot * 0.691, 0.009, 255)
    for j in [-1, 1]:
        point = rot * (0.490 + 0.202j * j)
        dot(point, 0.009, 255)
        arc(0.015, 0, pi2, 0.75, 218, point)
    line(np.array([0.699, 0.76, 0.791]) * rot, 2.0, 207)
    line(np.array([0.705 + 0.033j, 0.779, 0.705 - 0.033j]) * rot, 1.5, 215)
main = a
a = np.zeros_like(main)
for r, w, br in [
    (0.735, 0.75, 111),
    (0.748, 2.6, 213),
    (0.762, 1.0, 167),
    (0.817, 1.25, 192),
    (0.832, 2, 228),
    (0.867, 1.4, 139),
    (0.901, 1.0, 97),
]:
    arc(r, w=w, b=br)
for k in range(64):
    t = pi2 * k / 64
    z = np.exp(1j * t)
    for j in glyph(k * 7 + k // 8):
        pts = z * (0.790 + 1j * j * 0.021)
        line(pts, 1.9, R(117, 248))
    dot(0.791 * np.exp(1j * (t + pi / 64)), 0.0027, 197)
for k in range(192):
    t = pi2 * k / 192
    dash(
        t,
        0.839,
        0.849 + 0.011 * (k % 4 == 0) + 0.025 * (k % 12 == 0),
        2 if k % 4 == 0 else 1.15,
        R(80, 217),
    )
for k in range(12):
    t = pi2 * k / 12
    arc(0.879, t + 0.014, t + 0.22, 1.1, 172)
    arc(0.887, t + 0.08, t + 0.379, 1.6, 202)
    arc(0.907, t + 0.012, t + 0.182, 0.9, 158)
    z = np.exp(1j * t)
    line(z * np.array([0.91, 0.859 - 0.044j, 0.85, 0.859 + 0.044j]), 1.2, 210, True)
    arc(0.014, 0, pi2, 0.9, 225, 0.872 * z)
    dot(0.872 * z, 0.004, 214)
outer = a
a = np.zeros_like(main)
for k in range(132):
    st = R(0, pi2)
    en = st + R(0.14, 1.39)
    r = R(0.884, 1.055)
    w = R(0.45, 1.65)
    b = min(230, 45 + rng.exponential(49))
    arc(r, st, en, w, b, complex(R(-0.032, 0.032), R(-0.032, 0.032)))
for k in range(600):
    st = R(0, pi2)
    dot(np.exp(1j * st) * R(0.68, 1.095), R(0.0009, 0.0034), R(44, 225))
for k in range(17):
    st = R(0, pi2)
    arc(
        R(0.382, 0.462),
        st,
        st + R(0.12, 1.7),
        R(0.7, 1.55),
        R(82, 186),
        complex(R(-0.018, 0.018), R(-0.018, 0.018)),
    )
arcs = a
cv.imwrite("disk.png", np.stack([main, outer, arcs], -1))
a = np.zeros((256, 4096), np.uint8)
for k in range(32):
    x = k * 128 + 64
    for g in glyph(k * 5 + k // 3):
        trace(a, x + g.real * 43 + 1j * (128 + g.imag * 65), 10.7, R(192, 255))
    trace(a, np.array([x - 63 + 119j, x - 56 + 128j, x - 63 + 137j]), 6, 234)
    if k % 4 == 0:
        cv.circle(a, (x, 128), 61, 200, 3, cv.LINE_AA)
    for y in [27, 226]:
        trace(a, [(x - 42, y), (x + 35, y)], 4, 166)
for y, w, b in [(9, 3, 135), (38, 6, 217), (215, 6, 217), (246, 3, 135)]:
    cv.line(a, (0, y), (4095, y), b, w, cv.LINE_AA)
cv.imwrite("runes.png", a)
cv.imwrite(
    "glyph.jpg",
    cv.resize(np.maximum(np.maximum(main, outer), arcs), (792, 792), interpolation=3),
)
