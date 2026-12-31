import os
import sys
from pathlib import Path

import moderngl as gl
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

os.chdir("revision")
ctx = gl.create_standalone_context(require=430)
vert = """#version 430
void main(){gl_Position=vec4(vec2(ivec2(gl_VertexID<<1,gl_VertexID)&2)*2.-1.,0.,1.);}
"""
p = ctx.program(
    vertex_shader=vert,
    fragment_shader=Path("light.frag").read_text(encoding="utf-8-sig"),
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
np.save("radii.npy", rad)
rng = np.random.default_rng(6632)
tx = ctx.texture((1440, 1), 1, rad.tobytes(), dtype="f4")
nt = ctx.texture3d(
    (96, 96, 96),
    3,
    rng.standard_normal((96, 96, 96, 3)).astype("f2").tobytes(),
    dtype="f2",
)
vol = ctx.texture3d((400, 400, 400), 1, dtype="f2")
vol.repeat_x = vol.repeat_y = vol.repeat_z = False
for i, (name, tex) in enumerate(zip(["rad", "field", "vol"], [tx, nt, vol])):
    tex.use(i)
    p[name] = i
c = ctx.compute_shader(Path("density.glsl").read_text(encoding="utf-8-sig"))
c["field"] = 1
vol.bind_to_image(0, read=False, write=True)
target = ctx.simple_framebuffer((1152, 1152), components=4, dtype="f4")
target.use()
# azimuth,roll,h,depth,width,height, jaw asymmetry, tilt, side slip, pull
bites = [
    (74, -23, 22, 57, 165, 92, 0.02, 0.15, -0.05, -0.12),
    (21, -18, 19, 73, 116, 83, -0.05, -0.122, -0.10, 0.18),
    (-50, 31, 45, 62, 143, 94, -0.11, 0.12, 0.09, -0.29),
    (-76, -14, 9, 51, 144, 134, 0.07, -0.06, 0.03, -0.02),
    (-135, 11, 9, 30, 178, 186, 0.01, -0.06, 0.23, -0.16),
    (145, -8, -3, 27, 170, 188, 0.00, 0.06, -0.06, 0.0),
    (101, -7, -12, 56, 164, 167, 0.12, 0.03, -0.07, -0.03),
    (58, 12, 7, 32, 182, 194, -0.01, -0.04, -0.08, -0.02),
    (-75, 23, 15, 29, 189, 199, 0.06, -0.09, 0.09, -0.13),
    (-9, 3, 30, 34, 145, 129, 0.015, 0.09, 0.06, 0.14),
]
bites = [bites[k] for k in (0, 1, 2, 3, 4, 8, 5, 6, 9, 7)]
bites += [
    (-112, -9, 90, 29, 134, 122, -0.07, 0.03, 0.04, -0.16),
    (79, -37, -72, 34, 145, 106, 0.11, -0.12, 0.05, 0.01),
    (100, 22, 109, 37, 128, 100, -0.02, 0.17, -0.12, 0.04),
    (-110, 22, -87, 19, 152, 127, 0.08, 0.17, -0.10, 0.01),
    (28, -28, 103, 52, 85, 76, -0.04, 0.13, -0.12, 0.02),
]
bites = [bites[k] for k in (0, 1, 2, 3, 4, 5, 6, 7, 10, 8, 13, 9, 11, 12, 14)]
stages = [0, 1, 2, 3, 5, 6, 9, 11, 15]


def make(index, q=8):
    D = np.zeros((16, 4), "f")
    S = D.copy()
    T = D.copy()
    for i, b in enumerate(bites):
        a, j = np.deg2rad(b[:2])
        D[i] = [np.sin(a), np.cos(a), np.sin(j), np.cos(j)]
        S[i] = b[2:6]
        T[i] = b[6:]
    c["dir"].write(D.tobytes())
    c["size"].write(S.tobytes())
    c["taper"].write(T.tobytes())
    c["n"] = stages[index]
    c["progress"] = [0.0, 0.0, 0.13, 0.32, 0.61, 0.862, 0.965, 1.0, 1.0][q]
    c["prev"] = stages[max(0, index - 1)]
    c.run(50, 50, 100)
    ctx.memory_barrier()
    va.render(vertices=3)
    data = np.frombuffer(target.read(components=4, dtype="f4"), dtype="f").reshape(
        1152, 1152, 4
    )
    np.save(
        "depth%d.npy" % index if q == 8 else "d%d_%d.npy" % (index, q),
        data.astype("f2"),
    )


if __name__ == "__main__":
    for i in range(9):
        make(i)
        if "motion" in sys.argv and i > 0:
            for q in range(2, 7):
                make(i, q)
