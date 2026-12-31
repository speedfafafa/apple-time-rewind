import os
import sys

import cv2 as cv
import moderngl as gl
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

ctx = gl.create_standalone_context(require=430)
vert = """#version 430
void main(){gl_Position=vec4(vec2(ivec2(gl_VertexID<<1,gl_VertexID)&2)*2.-1.,0.,1.);}
"""
p = ctx.program(
    vertex_shader=vert, fragment_shader=open("fruit.frag", encoding="utf-8-sig").read()
)
va = ctx.vertex_array(p, [])
r = [
    185,
    184,
    182,
    182,
    181,
    180,
    181,
    182,
    183,
    184,
    184,
    182,
    182,
    181,
    180,
    179,
    179,
    179,
    177,
    177,
    175,
    173,
    171,
    171,
    170,
    169,
    169,
    170,
    170,
    172,
    173,
    175,
    177,
    179,
    181,
    184,
    186,
    188,
    190,
    191,
    191,
    191,
    191,
    190,
    189,
    187,
    188,
    186,
    185,
    183,
    182,
    181,
    181,
    181,
    181,
    182,
    184,
    185,
    187,
    187,
    189,
    190,
    191,
    192,
    191,
    191,
    191,
    190,
    188,
    187,
    186,
    186,
]
r = np.array(gaussian_filter1d(np.array(r, dtype=float), 0.9, mode="wrap"))
rad = CubicSpline(np.arange(len(r) + 1), np.r_[r, r[0]], bc_type="periodic")(
    (np.arange(1440) + 0.5) * len(r) / 1440
).astype("f")
rng = np.random.default_rng(102)
tx = ctx.texture((1440, 1), 1, rad.tobytes(), dtype="f4")
nt = ctx.texture3d(
    (112, 112, 112),
    3,
    rng.standard_normal((112, 112, 112, 3)).astype("f2").tobytes(),
    dtype="f2",
)
base = cv.imread("apple.png")[32:608, 50:626, ::-1].astype("f")
pt = ctx.texture((576, 576), 3, base.tobytes(), dtype="f4")
for i, (name, tex) in enumerate(zip(["rad", "noiseTex", "plate"], [tx, nt, pt])):
    tex.use(i)
    p[name] = i
target = ctx.simple_framebuffer((1152, 1152), components=4, dtype="f4")
target.use()
bites = [
    (66, 19, 83, 112, 103, 138, 0.16),
    (13, -27, 65, 128, 101, 134, -0.23),
    (-46, 16, 65, 121, 109, 141, 0.14),
    (-111, 5, 59, 122, 129, 136, -0.22),
    (-160, 9, 41, 138, 145, 157, 0.1),
    (145, -3, 33, 134, 145, 159, -0.13),
    (89, -7, 32, 145, 157, 150, -0.18),
    (44, 14, 34, 131, 149, 148, -0.15),
    (-60, 6, 34, 137, 151, 156, 0.13),
    (-6, 12, 25, 126, 151, 146, 0.14),
]
A = np.zeros((24, 3), "f")
B = np.zeros((24, 4), "f")
A[: len(bites)] = np.array(bites)[:, :3]
A[:, 0] *= np.pi / 180
B[: len(bites)] = np.array(bites)[:, 3:]
p["cuts"].write(A.tobytes())
p["shape"].write(B.tobytes())


def draw(i, f):
    p["count"] = i
    p["stepB"] = f
    va.render(vertices=3)
    im = np.frombuffer(target.read(components=4, dtype="f4"), dtype="f").reshape(
        1152, 1152, 4
    )
    im = cv.resize(im, (576, 576), interpolation=cv.INTER_AREA)
    mask = (im[:, :, 3] > 0.46).astype("uint8")
    im = im[:, :, :3].copy()
    m = mask
    if i > 0:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
        m = cv.morphologyEx(
            cv.morphologyEx(mask, cv.MORPH_OPEN, kernel), cv.MORPH_CLOSE, kernel
        )
        bad = (mask != m).astype("uint8")
        if bad.any():
            from scipy.ndimage import distance_transform_edt

            for j in [0, 1]:
                sub = (bad > 0) & (m == j)
                if sub.any():
                    idx = distance_transform_edt(
                        (mask != j) | (bad > 0),
                        return_distances=False,
                        return_indices=True,
                    )
                    im[sub] = im[idx[0][sub], idx[1][sub]]
    diff = im - base
    a = np.clip(
        cv.GaussianBlur((np.abs(diff).max(2) > 2).astype("f"), (15, 15), 2.3) * 2, 0, 1
    )[..., None]
    filt = cv.GaussianBlur(im, (9, 9), 1.14)
    rgb = np.clip((base * (1.0 - a) + filt * a + 0.5)[:, :, ::-1], 0, 255).astype(
        "uint8"
    )
    return np.dstack(
        (rgb, cv.GaussianBlur(m.astype("f") * 255, (13, 13), 1.85).astype("uint8"))
    )


if __name__ == "__main__":
    os.makedirs("fruit", exist_ok=True)
    arr = []
    for i in range(11):
        im = draw(i, 1.0)
        arr.append(im[72:522, 68:508])
        cv.imwrite(f"fruit/{i}_8.png", im)
        if i and len(sys.argv) > 1:
            for j in range(1, 8):
                cv.imwrite(f"fruit/{i}_{j}.png", draw(i, j / 8))
    arr.append(arr[-1])
    cv.imwrite(
        "steps.png", np.vstack([np.hstack(arr[j : j + 4]) for j in range(0, 12, 4)])
    )
