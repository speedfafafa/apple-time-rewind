import cv2 as cv
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d as gf

N = 902
M = np.load("matrix.npy")
raw = np.load("land.npy")
for point in raw.transpose(1, 2, 0).reshape(-1, len(raw)):
    # MediaPipe may miss a few frames on some builds.
    good = np.isfinite(point)
    if not good.any():
        raise ValueError("No reliable hand landmarks were found.")
    if not good.all():
        point[~good] = np.interp(np.where(~good)[0], np.where(good)[0], point[good])
smooth = gf(raw, 1.55, axis=0, mode="nearest")
H = CubicSpline(np.arange(len(raw)) * 3, smooth, axis=0)(np.arange(N))[:, :, :2]


def armtrack():
    vals = []
    frames = list(range(0, N, 15))
    for i in frames:
        im = cv.imread("keys/%d.jpg" % i)
        wx, wy = H[i, 0]
        x0 = int(wx + 182)
        mx = []
        for x in range(x0 - 100, x0 + 253, 14):
            b, g, r = cv.blur(im[:, x - 6 : x + 6], (9, 7))[:, 6].T.astype("float32")
            th = np.r_[0, (r > g * 1.13 + 5) & (r > b * 1.15 + 1) & (r > 38), 0]
            edges = np.where(np.diff(th))[0]
            vv = [
                (y, z)
                for y, z in zip(edges[::2], edges[1::2])
                if z - y > 152 and abs((y + z) / 2 - wy) < 290
            ]
            if vv:
                top, bot = vv[0]
                mx.append([x - x0, (top + bot) * 0.5, (bot - top) * 0.5])
        dx, y, r = np.array(mx).T
        slope, y0 = np.polyfit(dx, y, 1)
        y0 = np.median(y - slope * dx)
        wid = np.median(r[dx < 125]) / np.hypot(1, slope)
        vals.append([x0, y0, np.arctan(slope), wid])
    vals = np.array(vals)
    np.save(
        "arm.npy",
        gf(
            CubicSpline(frames, vals, axis=0)(np.arange(N)), 6.0, axis=0, mode="nearest"
        ),
    )


if __name__ == "__main__":
    armtrack()
arm = np.load("arm.npy")
# centre and axes of the disk
# derive rotation and the palm-side offset from the arc traced by the thumb
thumb = H[:, 4]
wrist = H[:, 0]
fing = H[:, 12]
al = gf(np.arctan2(wrist[:, 1] - thumb[:, 1], wrist[:, 0] - thumb[:, 0]), 4.0)
rot = 0.89 * al + 1.065
stage = np.clip((al + 0.8) / 1.35, 0.0, 1.0)
norm = np.stack([-np.sin(rot), np.cos(rot)], axis=1)
palm = (H[:, 9] * 0.61 + wrist * 0.39) + norm * (273 + stage[:, None] * 134)
palm[:, 0] -= 146 - 62 * stage
palm[:, 1] += 22 + stage * 20
radius = 553 - 46 * stage
tilt = 0.644 - 0.276 * stage + 0.028 * np.sin(2 * al)
beat = np.array(
    [
        [28, 44, 58, 73, 91, 110, 127, 147],
        [363, 343, 325, 308, 289, 266, 243, 218],
        [423, 443, 464, 488, 512, 540, 570, 602],
        [801, 783, 766, 749, 730, 713, 695, 676],
    ]
)
stages = [0, 1, 2, 3, 5, 7, 8, 9, 10]


def action(fr):
    for k, row in enumerate(beat):
        sign = 1 - 2 * (k % 2)
        if fr > row.max() + 6:
            continue
        for j, t in enumerate(row):
            dt = (fr - t) * sign
            if dt < -4:
                return stages[j], 8
            if dt < 4:
                return stages[j + 1], int(dt) + 5
        return 10, 8
    return 0, 8


def ss(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


time = np.arange(N) / 60
turns = gf(
    PchipInterpolator(
        [
            0,
            25,
            83,
            149,
            201,
            277,
            365,
            393,
            420,
            508,
            605,
            651,
            687,
            770,
            814,
            844,
            901,
        ],
        [
            0,
            0.19,
            0.71,
            1.0,
            1.025,
            0.70,
            0.075,
            0,
            0.09,
            0.568,
            1.0,
            1.045,
            0.90,
            0.332,
            0.04,
            0.025,
            0.01,
        ],
    )(np.arange(N)),
    4,
)
spin = turns * 2 * np.pi * 1.27
pulse = np.exp(-(((np.arange(N)[:, None] - beat.flatten()) / 4.8) ** 2)).sum(1)
fade = ss(np.arange(N) / 27) * ss((891 - np.arange(N)) / 61)
wfade = ss((np.arange(N) + 2) / 18) * ss((900 - np.arange(N)) / 45)
if __name__ == "__main__":
    for i in range(0, N, 30):
        print(
            i,
            *np.rint(arm[i, :2] / 8).astype(int),
            round(arm[i, 2], 2),
            round(arm[i, 3]),
            "p",
            *np.rint(palm[i] / 8).astype(int),
            round(np.rad2deg(rot[i])),
            round(tilt[i], 2),
            action(i),
        )
