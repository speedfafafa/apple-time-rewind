import cv2 as cv
import numpy as np

cv.setNumThreads(3)
T = np.load("atrack.npy")
frames = cv.VideoCapture("../assets/plate.mp4")
L = []


def calc(f):
    g = cv.GaussianBlur(f.astype("float32"), (9, 9), 2.5)
    return (g[..., 2] - g[..., 1]) * 0.65 + g[..., 2] * (-0.35) - g[..., 1] * 0.35


for i, (x, y, _) in enumerate(T):
    ok, f = frames.read()
    x = int(round(x))
    y = int(round(y))
    crop = f[450 + y : 890 + y, 1438 + x : 1878 + x]
    v = calc(crop)
    if i == 0:
        ref = v.copy()
    M = np.eye(2, 3, dtype="float32")
    corr, M = cv.findTransformECC(
        ref, v, M, cv.MOTION_AFFINE, (3, 15, 0.000005), None, 5
    )
    if i % 75 == 0:
        u = cv.warpAffine(
            crop, M, (440, 440), flags=cv.WARP_INVERSE_MAP | cv.INTER_CUBIC
        )
        cv.imwrite("keys/%d_a.png" % i, u)
    M[:, 2] += np.array([x, y]) + M[:, :2] @ np.array([220, 220]) - [220, 220]
    L.append(M)
    if i % 60 == 0:
        print(i, corr, M.ravel(), flush=True)
np.save("matrix.npy", L)
