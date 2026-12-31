import os
import sys

import cv2 as cv
import numpy as np
from scipy.interpolate import PchipInterpolator

os.chdir("revision")
cv.setNumThreads(6)
rng = np.random.default_rng(722)


def clamp(q):
    return np.clip(q, 0.0, 1.0)


def blur(a, w):
    return cv.GaussianBlur(a, (0, 0), w)


def luminance(c):
    return 0.27 * c[..., 0] + 0.64 * c[..., 1] + 0.09 * c[..., 2]


def mono(c):
    return c[..., None]


def rgb(path):
    return cv.imread(path)[:, :, ::-1].astype("f")


def lookup(im, x, y):
    return cv.remap(
        im,
        x.astype("f"),
        y.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT101,
    )


def mix(a, b, alpha):
    return a + (b - a) * mono(alpha)


def sm(lo, hi, a):
    q = clamp((a - lo) / (hi - lo))
    return q * q * (3.0 - 2.0 * q)


def dist(m):
    return cv.distanceTransform(np.uint8(m), cv.DIST_L2, 5)


def rnd(k):
    return cv.resize(
        rng.standard_normal((k, k)).astype("f"), (576, 576), interpolation=2
    )


def meanblur(v, a, s):
    return blur(v * a, s) / np.maximum(blur(a, s), 1.0e-6)


def curve(y, a, b):
    return PchipInterpolator(a, b)(np.clip(y, a[0], a[-1])).astype("f")


def save(file, x):
    cv.imwrite(file, np.clip(x[:, :, ::-1] + 0.5, 0, 255).astype("uint8"))


base = rgb("../apple.png")[32:608, 50:626]
y, x = np.mgrid[:576, :576].astype("f") - 287.5
r = np.hypot(x, y)
rad = np.load("radii.npy")
radius = rad[((np.arctan2(y, x) * 720 / np.pi) % 1440).astype(int)]
inside = radius - r
z0 = 180.0 * np.sqrt(clamp(1.0 - (r / radius) ** 2)) - 0.025 * y


# Project the washed and relit reference surface into the cut in local coordinates.
def photoPatch():
    im = rgb("b31756514.png")
    y1, x1 = np.mgrid[:480, :512].astype("f")
    yy = 176.0 + y1 * 0.775
    yy += np.maximum(0, (230.0 - yy)) * 0.43 * abs(x1 - 250) / 250
    xx1 = curve(
        yy,
        [170, 200, 240, 300, 339, 407, 460, 492, 520, 553],
        [398, 365, 316, 268, 242, 234, 255, 284, 313, 406],
    )
    xx2 = curve(
        yy,
        [170, 200, 240, 300, 339, 407, 460, 492, 520, 553],
        [454, 510, 537, 540, 555, 582, 591, 595, 595, 546],
    )
    xx = xx1 + (xx2 - xx1) * (x1 / 512.0)
    m = lookup(im, xx, yy)
    l = luminance(m)
    return (l - blur(l, 28.0)) * 0.9 + (l - blur(l, 88.0)) * 0.43 + (l - 174.0) * 0.26


# The compact maps keep the default render offline. To remake the maps, place both
# locally prepared reference crops in this directory and pass --from-photos.
groove = rnd(38) * 1.65 + rnd(97) * 1.11 + rnd(163) * 0.61
micro = rnd(438)
pulpNoise = rnd(58) * 1.34 + micro * 1.75 + 0.85 * rnd(192)
fiber = cv.resize(
    rng.standard_normal((57, 352)).astype("f"), (576, 576), interpolation=2
)


# Photographic reference of the inner, already eaten apple with its skin and background omitted
def pipe():
    im = rgb("core.png")
    row = y - 0.197 * x
    at = curve(
        row,
        [-129, -93, -68, -34, 1, 36, 82, 133, 177],
        [182, 218, 245, 280, 342, 408, 495, 565, 587],
    )
    left = curve(
        at,
        [175, 210, 260, 290, 320, 370, 410, 460, 500, 535, 580],
        [78, 95, 98, 93, 83, 94, 108, 128, 129, 130, 121],
    )
    right = curve(
        at,
        [175, 210, 260, 290, 320, 370, 410, 460, 500, 535, 580],
        [389, 412, 468, 465, 453, 418, 416, 431, 407, 376, 355],
    )
    axis = x - 0.208 * y
    w = curve(
        row, [-120, -75, -23, 5, 44, 98, 130, 172], [108, 83, 63, 61, 58, 83, 102, 89]
    )
    u = clamp(0.53 - (axis + 0.13 * groove) / w * 0.467)
    val = lookup(im, left + (right - left) * u, at + groove * 0.23)
    l = luminance(val)
    return (l - 154.0) * 0.85 + (0.32 * (l - blur(l, 4.0))), (
        val[:, :, 0] - val[:, :, 2] - 80.0
    ) * 0.18


if "--from-photos" in sys.argv:
    grain = photoPatch()
    chamber, chroma = pipe()
    np.savez_compressed(
        "material.npz",
        grain=grain.astype("f2"),
        chamber=chamber.astype("f2"),
        chroma=chroma.astype("f2"),
    )
with np.load("material.npz", allow_pickle=False) as maps:
    grain, chamber, chroma = (
        maps[k].astype("f") for k in ("grain", "chamber", "chroma")
    )


# Desk shading in the photographed light, with a continuous contact patch
def desk(i):
    v = sm(2.0, 7.0, np.float32(i))
    dp = y - 142.0
    px = x - 12.0
    shade = np.exp(
        -0.71
        * (((px + 0.57 * dp) / (144.0 - v * 39.0)) ** 2 + (dp / (83.0 - 12 * v)) ** 2)
    )
    sec = np.exp(
        -0.90
        * (
            ((px - 0.12 * dp - 4.0) / (120.0 - v * 33.0)) ** 2
            + ((dp - 4.0) / (77.0 - v * 4.0)) ** 2
        )
    )
    contact = np.exp(-0.98 * (((px - 9.0) / 74.0) ** 2 + ((dp - 21.0) / 39.0) ** 2))
    table = np.array([198, 192, 183], "f") + mono(
        x * 0.024 + y * 0.022 + pulpNoise * 0.55
    )
    table -= mono(shade) * np.array([45.0, 48.0, 53.0], "f")
    table -= mono(sec) * np.array([52.0, 66.0, 65.0], "f")
    table -= mono(contact) * np.array([49.0, 69.0, 69.0], "f")
    table -= mono(
        np.exp(-(((dp - 30.0) / 12.0) ** 2) - ((px - 7.0) / 57.0) ** 2)
    ) * np.array([35, 31, 30], "f")
    # the base shadow remains anchored to the original tabletop
    fix = sm(3.0, 87.0, y) * sm(2.0, 4.0, float(i)) * sm(-90.0, -41.0, inside)
    return mix(base, table, np.maximum(sm(-28.0, -7.0, inside), fix))


def shade(i, q=8):
    dat = np.load(f"depth{i}.npy" if q == 8 else f"d{i}_{q}.npy").astype("f")
    depth = dat[..., 0]
    i = i - 1 + [0.0, 0.0, 0.07, 0.26, 0.54, 0.835, 0.966, 1.0, 1.0][q]
    mask = cv.resize((depth > -210.0).astype("f"), (576, 576), interpolation=3)
    exact = cv.resize((depth > 220.0).astype("f"), (576, 576), interpolation=3)
    active = (abs(depth) < 210.0).astype("f")
    fraction = cv.resize(active, (576, 576), interpolation=3)

    def reduce(c):
        a = cv.resize(c * active, (576, 576), interpolation=3)
        return a / np.maximum(fraction, 0.01)

    z = reduce(depth)
    lo = reduce(dat[..., 1])
    reduce(dat[..., 2])
    spec = reduce(dat[..., 3])
    if i == 0:
        return base.copy(), mask, mask, mask.copy()
    gap = z0 - z
    # Use averaged transmittance at several scales to give ruptured flesh a translucent appearance
    smooth = meanblur(lo, fraction, 5.1)
    broad = meanblur(lo, fraction, 16.0)
    light = 0.38 * lo + 0.46 * smooth + 0.16 * broad
    light = 0.799 + (light - 0.87) * 1.24
    exposure = light - 0.148 * sm(67.0, 167.0, y) + 0.042 * sm(3.0, 8.0, float(i))
    exposure += 0.022 * np.sin((x - 0.18 * y) * 0.034 + y * 0.013)
    H = -0.173 * x - 0.86 * y + 0.48 * z
    X = 0.981 * x - 0.194 * y
    Z = 0.877 * z + 0.480 * (0.194 * x + 0.981 * y)
    cylinder = np.hypot(X, Z)
    x - 0.204 * y
    # local mapping of the apple grain, based on the position on the cut
    umap = (
        148
        + (np.arctan2(X, Z) * np.clip(cylinder, 71, 132) + 0.18 * H) * 2.46
        + groove * 1.13
    )
    vmap = 303.0 - H * 2.05 + 0.29 * X - 0.34 * Z + groove * 1.23
    fleshTexture = lookup(grain, umap, vmap)
    interior = 1.0 - sm(55.0, 89.0, cylinder + groove * 1.56)
    deep = interior * sm(-138.0, -55.0, H) * (1.0 - sm(56.0, 132.0, H))
    core = (1.0 - sm(53.0, 80.0, cylinder + 1.14 * groove)) * (
        1.0 - sm(91.0, 146.0, abs(H))
    )
    albedo = np.array([216.0, 202.0, 164.0], "f") - mono(deep) * [4.0, 12.0, 18.0]
    albedo += mono(fleshTexture) * np.array([0.47, 0.48, 0.47], "f")
    albedo += mono(groove) * np.array([0.74, 1.02, 1.37], "f")
    albedo += mono(chamber * core) * np.array([0.85, 1.0, 1.21], "f")
    albedo += mono(chroma * core) * np.array([0.48, -0.27, -0.81], "f")
    albedo += mono(core * (fiber * 3.15 + micro * 1.96))
    # The lower half gets a cool bounce from the tabletop and a deeper crease at the junction of two bites
    exposure -= 0.042 * sm(44.0, 119.0, y)
    exposure -= (
        0.056
        * np.exp(-(((x - 0.28 * y - 77.0) / 42.0) ** 2) - ((y - 4.0) / 27.0) ** 2)
        * sm(1.0, 2.0, float(i))
        * (1.0 - sm(5.0, 6.0, float(i)))
    )
    exposure += 0.026 * np.exp(-(((x + 96.0) / 58.0) ** 2) - ((y - 59.0) / 59.0) ** 2)
    pulp = albedo * mono(exposure)
    # thin peel, red internal scatter and fresh torn edges
    edgeD = dist(exact < 0.29)
    falloff = np.exp(-edgeD / 7.2)
    shell = (1 - sm(3.0, 14.0, gap)) * sm(0.0, 29.0, inside)
    pulp += mono(falloff) * [4.0, -15.0, -21.0]
    pulp += mono(shell) * [-4.0, -32.0, -35.0]
    pulp += mono(np.maximum(0, 1.0 - abs(edgeD - 1.4) / 1.5)) * [10.0, 4.0, 1.0]
    pulp += mono(
        24.0 * spec + 1.1 * micro + 26.0 * sm(1.72, 2.6, micro) + pulpNoise * 0.5
    )
    pulp += mono(y / 185.0) * [5.0, 0.0, 1.0]
    pulp += mono(sm(17.0, 43.0, fleshTexture)) * [8.0, 11.0, 13.0]
    pulp += mono((fiber * 0.75 + groove * 0.39) * core) * [2.4, 2.5, 3.2]
    pulp += mono(1.0 - sm(13.0, 71.0, cylinder)) * [4.0, 6.0, 9.0]
    zone = sm(2.0, 10.0, dist(fraction > 0.5))
    pulp += mono(zone * (luminance(pulp) - blur(luminance(pulp), 4.6)) * 0.27)
    pulp = np.minimum(pulp, 240.0)
    # Build an explicit holdout over the entire missing sector of the apple.
    cavity = (inside > 4.0) & (mask < 0.05)
    gone = dist(1 - cavity.astype("uint8"))
    naked = dist(fraction < 0.2)
    wash = sm(2.0, 4.0, float(i)) * sm(6.0, 89.0, y) * sm(-95.0, -42.0, inside)
    matte = 1.0 - sm(3.0, 11.0, naked)
    matte = np.maximum(matte, (1.0 - sm(13.0, 31.0, gone)))
    matte = np.maximum(matte, wash)
    matte = np.maximum(matte, (1 - sm(5.0, 19.0, gone)) * sm(156.0, 172.0, -y))
    matte *= 1.0 - sm(180.8, 184.2, -y)
    matte *= 1.0 - sm(241.0, 282.0, r)
    table = desk(i)
    table = mix(table, base, sm(180.7, 184.0, -y))
    remain = exact
    out = mix(table, base, remain)
    out = mix(out, pulp, fraction)
    rim = blur(np.exp(-naked / 1.88) * exact, 1.0)
    out -= mono(rim) * [23.0, 16.0, 12.0]
    # retain lens softness on the material boundaries and avoid doubling the natural edges
    contact = blur((mask * sm(142.0, 170.0, y)).astype("f"), 5.5)
    contact += 0.4 * blur((mask * sm(122.0, 164.0, y)).astype("f"), 14.0)
    out -= mono(contact * (1.0 - mask)) * [49.0, 47.0, 46.0]
    new = blur(out.astype("f"), 0.85)
    same = 1.0 - blur(matte.astype("f"), 1.15)
    same = np.minimum(
        same,
        1.0
        - sm(148.0, 171.0, -y)
        * (1 - sm(181.0, 184.0, -y))
        * (1.0 - sm(8.0, 16.0, gone)),
    )
    col = mix(new, base, same)
    return col, mask, exact, same


if __name__ == "__main__":
    arr = []
    for i in range(9):
        col, m, peel, same = shade(i)
        if i and "motion" in sys.argv:
            for q in range(2, 7):
                result = shade(i, q)
                np.save(f"pass{i}_{q}.npy", np.dstack(result).astype("f2"))
        arr.append(col[79:519, 80:500])
        save(f"paint{i}.png", col)
        np.save(f"pass{i}.npy", np.dstack((col, m, peel, same)).astype("f2"))
    save("paint.jpg", np.vstack([np.hstack(arr[i : i + 3]) for i in range(0, 9, 3)]))
