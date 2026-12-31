import sys

import cv2 as cv
import moderngl as gl
import numpy as np
from motion import (
    H,
    M,
    N,
    action,
    arm,
    fade,
    palm,
    pulse,
    radius,
    rot,
    spin,
    stage,
    stages,
    tilt,
    time,
    turns,
    wfade,
)

cv.setNumThreads(4)
ctx = gl.create_standalone_context(require=430)
res = (3840, 2160)
vert = """#version 430
void main(){gl_Position=vec4(vec2(ivec2(gl_VertexID<<1,gl_VertexID)&2)*2.-1.,0.,1.);}
"""


def shader(path):
    p = ctx.program(
        vertex_shader=vert,
        fragment_shader=open(path + ".frag", encoding="utf-8-sig").read(),
    )
    return p, ctx.vertex_array(p, [])


a, va = shader("spell")
b, vb = shader("finish")
source = ctx.texture(res, 3)
lit = ctx.texture(res, 4, dtype="f2")
fx = ctx.framebuffer([lit])
final = ctx.simple_framebuffer(res, components=3, dtype="f1")


def loadtex(path, gray=False):
    im = cv.imread(path, 0 if gray else 1)
    tt = ctx.texture((im.shape[1], im.shape[0]), 1 if gray else 3, im.tobytes())
    tt.build_mipmaps()
    return tt


disk = loadtex("disk.png")
band = loadtex("runes.png", True)
for tex in (lit, source, disk, band):
    tex.repeat_x = tex.repeat_y = False
band.repeat_x = True
clean = loadtex("keys/0.jpg")
noise = np.random.default_rng(184).standard_normal((48, 80, 80, 3)).astype("f2")
clouds = ctx.texture3d((80, 80, 48), 3, noise.tobytes(), dtype="f2")
fruit = ctx.texture((576, 576), 4)
fruits = {}
for j in range(len(stages)):
    i = stages[j]
    last = stages[j - 1]
    for q in range(1 if i else 8, 9):
        f = cv.imread(f"fruit/{i}_{q}.png", -1)
        if q < 8:
            start = (
                cv.imread("fruit/%s_%s.png" % (last, 8), -1)
                if q == 1
                else cv.imread("fruit/%s_%s.png" % (i, q - 1), -1)
            )
            end = cv.imread("fruit/%s_%s.png" % (i, q + 1), -1)
            f = cv.addWeighted(
                f, 0.74, cv.addWeighted(start, 0.5, end, 0.5, 0), 0.26, 0
            )
        fruits[i, q] = f.tobytes()


def inputtex(p, things):
    for i, (name, tt) in enumerate(things.items()):
        p[name] = i
        tt.use(i)


def update(p, **kw):
    for k, v in kw.items():
        if k in p:
            v = np.array(v, dtype="f")
            if v.ndim > 1:
                p[k].write(v.tobytes())
            elif v.ndim == 1:
                p[k].value = tuple(v.tolist())
            else:
                p[k].value = float(v)


def frame(i, im, mask=False):
    source.write(im)
    source.build_mipmaps(max_level=4)
    key = action(i)
    fruit.write(fruits[key])
    pp = (
        *[
            palm[i, 0] - 48 + 125 * stage[i] ** 2,
            palm[i, 1] - 64 - 100 * np.sin(stage[i] * np.pi),
        ],
        radius[i] * 0.923,
        tilt[i],
    )
    params = dict(
        t=time[i],
        turn=turns[i],
        palm=pp,
        wrist=arm[i],
        shift=M[i, :, 2],
        pulse=pulse[i],
        spin=spin[i],
        powerA=fade[i],
        powerB=wfade[i],
        joint=H[i],
        pa=rot[i],
        full=key[0],
    )
    fx.use()
    inputtex(a, dict(source=source, clean=clean, clouds=clouds, disk=disk, band=band))
    update(a, **params)
    if i > 0 and i < N - 1:
        ctx.enable(gl.BLEND)
        ctx.blend_func = (gl.ONE, gl.ONE)
        fx.clear()
        for step in [-0.18, 0.18]:
            sgn = int(np.sign(step))
            j = i + sgn
            m = abs(step)
            ppan = np.array(
                [
                    palm[j, 0] - 48 + 125 * stage[j] ** 2,
                    palm[j, 1] - 64 - 100 * np.sin(stage[j] * np.pi),
                    radius[j] * 0.923,
                    tilt[j],
                ]
            )
            update(
                a,
                spin=spin[i] * (1 - m) + spin[j] * m,
                palm=(1 - m) * np.array(pp) + m * ppan,
                wrist=(1 - m) * arm[i] + m * arm[j],
                pa=rot[i] * (1 - m) + rot[j] * m,
                weight=0.5,
            )
            va.render(vertices=3)
        ctx.disable(gl.BLEND)
    else:
        update(a, weight=1.0)
        va.render(vertices=3)
    if mask:
        raw = np.frombuffer(fx.read(components=4, dtype="f1"), np.uint8).reshape(
            2160, 3840, 4
        )
        cv.imwrite(
            f"mask{i}.jpg", cv.resize(raw[:1950, 1890:, 3], (650, 650), interpolation=3)
        )
    lit.build_mipmaps(max_level=9)
    final.use()
    inputtex(b, dict(source=source, lit=lit, fruit=fruit))
    update(b, **params)
    vb.render(vertices=3)
    return final.read(components=3, dtype="f1")


def preview(keys):
    for i in keys:
        im = cv.imread("keys/%d.jpg" % i)
        raw = frame(i, im.tobytes(), True)
        img = np.frombuffer(raw, np.uint8).reshape((2160, 3840, 3))[:, :, ::-1]
        cv.imwrite("full%d.jpg" % i, img, [1, 97])
        cv.imwrite(
            "out%d.jpg" % i,
            cv.resize(img, (1600, 900), interpolation=cv.INTER_AREA),
            [1, 96],
        )


if __name__ == "__main__":
    preview([int(k) for k in sys.argv[1:]])
