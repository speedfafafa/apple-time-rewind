from math import pi

import numpy as np
from motion import beat, turns, wfade
from scipy import signal
from scipy.io import wavfile

sr = 48000
rand = np.random.default_rng(445)
U = rand.uniform


def secs(t):
    return int(round(t * sr))


def time(d):
    return np.arange(secs(d)) / sr


T = time(902 / 60)
length = len(T)


def filt(a, lo, hi, order=2):
    if lo and hi:
        typ, f = "bandpass", (lo, hi)
    elif lo:
        typ, f = "highpass", lo
    else:
        typ, f = "lowpass", hi
    return signal.sosfilt(signal.butter(order, f, typ, fs=sr, output="sos"), a, axis=0)


def rms(a):
    return (np.mean(a * a) + 1e-14) ** 0.5


def norm(x):
    return x / rms(x)


def noise(t, lo, hi, order=2):
    return norm(filt(rand.standard_normal(len(t)), lo, hi, order))


def fadeup(t, x):
    return 1.0 - np.exp(-np.maximum(t, 0) / x)


def osc(hz, start=0):
    return np.sin(2 * pi * np.cumsum(hz) / sr + start)


def field():
    return np.zeros((length, 2), float)


shell, air, space, skin = field(), field(), field(), field()


def put(bus, pos, x, pan=0.0, gain=1.0):
    a = secs(pos)
    b = a + len(x)
    if b <= 0 or a >= length:
        return
    pan = np.asarray(pan)
    st = gain * np.stack((x * np.sqrt(1.0 - pan), x * np.sqrt(1.0 + pan)), axis=-1)
    bus[max(0, a) : min(b, length)] += st[max(0, -a) : len(x) - max(0, b - length)]


def sweep(pos, dur, pan1, pan2, gain, direction):
    x = time(dur)
    u = x / dur
    v = u if direction == 1 else 1 - u
    env = np.sin(u * pi) ** 1.35
    pan = pan1 + (pan2 - pan1) * u
    # layered pressure wake with a moving resonance
    for n in range(6):
        center = U(0.18, 0.81)
        b = np.exp(-(((v - center) / U(0.11, 0.31)) ** 2))
        y = noise(x, 65 * 2**n, 120 * 2**n)
        put(
            air,
            pos,
            env * b * y,
            pan * 0.85,
            gain * [0.19, 0.26, 0.16, 0.093, 0.057, 0.014][n],
        )
    for s in [-1, 1]:
        z = noise(x, 90, 720) * 0.06 + noise(x, 1750, 6400) * 0.012
        put(air, pos, z * env, s * 0.87, gain)
        z = osc(88.0 + 128 * v**1.96 + 2.5 * s + noise(x, 0, 9) * 7.5, U(0, 6.28))
        put(air, pos, z * env * (0.14 + 0.08 * np.sin(17 * x + s)), s * 0.6, gain)


def impact(pos, gain, pitch=1):
    x = time(1.64)
    base = osc(
        (37.0 + 59.0 * np.exp(-x / 0.059) + 15.0 * np.exp(-x / 0.47)) * pitch
        + noise(x, 0, 16) * 0.37
    )
    drop = base * fadeup(x, 0.006) * np.exp(-x / 0.32)
    drop += noise(x, 29, 71) * 0.38 * fadeup(x, 0.036) * np.exp(-x / 0.36)
    drop += noise(x, 64, 176) * 0.51 * fadeup(x, 0.002) * np.exp(-x / 0.079)
    drop += noise(x, 187, 823) * 0.22 * fadeup(x, 0.001) * np.exp(-x / 0.028)
    drop += noise(x, 500, 5400) * 0.08 * fadeup(x, 0.001) * np.exp(-x / 0.022)
    put(shell, pos, drop, 0, gain)


def fracture(size, speed):
    x = time(0.244)
    y = x * 0

    def layer(offset, len_, tone, ampl, body):
        at = secs(offset)
        t = time(min(0.243 - offset, len_))
        if len(t) < 20:
            return
        v = t / max(t)
        f = tone * speed
        rapid = fadeup(t, U(0.00006, 0.00088)) * np.exp(-v * 5)
        zz = noise(t, f * 0.57, min(18090, f * 1.72), 2) * 0.83
        zz += osc(f * (1.33 - 0.59 * v) + noise(t, 0, 139) * f * 0.1) * 0.62
        zz += noise(t, 123, 574) * body
        y[at : at + len(t)] += rapid * ampl * zz

    for at in [0.004, 0.013, 0.023, U(0.034, 0.060), U(0.060, 0.093), U(0.086, 0.130)]:
        scale = U(0.57, 1.28) * np.exp(-at * 8)
        layer(at, U(0.024, 0.058), U(420, 1190), scale, 0.5)
        layer(at + 0.0012, U(0.014, 0.047), U(1770, 4820), scale * 0.69, 0.11)
        for h in range(rand.integers(4, 10)):
            layer(
                at + U(-0.002, 0.015),
                U(0.004, 0.019),
                U(1820, 8220),
                scale * U(0.08, 0.53),
                0.1,
            )
    # internal pressure and the short wet, splintering tail of the bite
    flesh = (
        noise(x, 90, 305) * 0.85
        + noise(x, 345, 1005) * 0.39
        + noise(x, 1840, 5100) * 0.17
    )
    env = (
        (0.25 + np.maximum(0.0, noise(x, 0, 95)) * 0.62)
        * fadeup(x, 0.004)
        * np.exp(-x / 0.061)
    )
    y += flesh * env
    y += (
        osc(119.0 + 186.0 * np.exp(-x / 0.015))
        * fadeup(x, 0.001)
        * np.exp(-x / 0.027)
        * 0.93
    )
    y = filt(np.tanh(y * 0.86), 103, 13120)
    return y * size


def resonance(pos, gain, reverse=False, wide=1.0, pitch=1.0):
    x = time(1.94)
    for k, freq in enumerate([293, 558, 878, 1334, 1731, 2428, 3363, 5354]):
        for j in [-1, 1]:
            f = freq * pitch * (1 + j * 0.0026)
            dev = 0.0022 * noise(x, 0, 11) + 0.05 * np.exp(-x / 0.038)
            tone = osc(f * (1.0 + dev), U(0, 6.28))
            env = fadeup(x, 0.008) * np.exp(-x / ((0.39 - 0.031 * k) * U(0.78, 1.2)))
            pan = U(0.14, 0.84) * j * wide
            a = tone * env * (0.58 + 0.42 * np.cos(10.7 * x + j * 1.24 + k))
            b = 0.28 * noise(x, f * 0.94, f * 1.06, 3) * env
            sig = (a + b) * [0.091, 0.072, 0.059, 0.041, 0.028, 0.019, 0.016, 0.012][k]
            put(
                space,
                pos - (1.925 if reverse else 0.0),
                sig[::-1] if reverse else sig,
                pan,
                gain,
            )


def grain(pos, gain, pan, reverse):
    x = time(0.109)
    hz = U(1073, 6130)
    q = (
        osc(hz * (1 + U(-0.15, 0.09) * fadeup(x, 0.002))) * 0.26
        + noise(x, hz * 0.75, hz * 1.26) * 0.77
    )
    q += 0.23 * noise(x, 360, 890)
    z = q * np.exp(-x / U(0.003, 0.013)) * fadeup(x, 0.0004)
    put(space, pos - (0.106 if reverse else 0.0), z[::-1] if reverse else z, pan, gain)


def full(v):
    return np.interp(np.arange(length) / 800, np.arange(len(v)), v)


turn = full(turns)
spin = turn * 2 * pi * 1.27
active = full(wfade)
speed = full(np.abs(np.gradient(turns)) * 60)
sw = (0.27 + 0.86 * speed) * active
# Low irregular air, glass resonance and the sound of the two rings moving past one another
wind = noise(T, 29, 62) * 0.115 + noise(T, 53, 106) * 0.085 + noise(T, 101, 184) * 0.029
put(shell, 0, wind * (0.43 + 0.68 * sw) * active)
p = 0.45 + 0.19 * np.sin(spin + 0.58)
for side in [-1, 1]:
    v = sw * (0.81 + 0.19 * np.cos(T * 2.8 + spin * 4.0 + side * 1.43))
    hiss = (
        noise(T, 560, 3340) * 0.015
        + noise(T, 115, 449) * 0.052
        + noise(T, 5100, 10090) * 0.006
    )
    put(air, 0, v * hiss, 0.88 * side)
    for k, (freq, amount) in enumerate(
        [
            (112, 0.083),
            (177, 0.047),
            (377, 0.022),
            (771, 0.014),
            (1295, 0.009),
            (4146, 0.004),
        ]
    ):
        drift = (
            0.068 * turn
            + 0.0031 * side
            + (0.11 if k < 3 else 0.23) * speed
            + 0.013 * np.sin(T * 3.0 + k + side)
        )
        mod = noise(T, 0, 7) * 0.008
        carrier = osc(freq * (1 + drift + mod), U(0, 6.28))
        shimmer = 0.5 + 0.5 * np.sin((8.1 + 0.5 * k) * T + spin * (3 + k) + side * 0.97)
        haze = (
            carrier * (0.34 + 0.43 * shimmer)
            + noise(T, freq * 0.89, freq * 1.12) * 0.37
        )
        put(space, 0, haze * amount * active * (0.35 + 0.87 * v), side * 0.58 + 0.19)
for u in np.sort(U(0.15, 14.61, 396)):
    idx = secs(u)
    d = turn[idx] - turn[idx - 120]
    grain(u, U(0.014, 0.094) * sw[idx], U(-0.41, 0.88), d < 0)
# Granular impacts move in lockstep with each fresh bite and play back in reverse.
for rnd in range(2):
    for k in range(8):
        scale = [1.14, 0.91, 0.89, 1.21, 1.18, 0.92, 0.82, 1.05][k]
        speed = U(0.86, 1.14)
        bite = fracture(scale, speed)
        for rev in [0, 1]:
            peak = beat[2 * rnd + rev, k] / 60
            put(
                skin,
                peak - (0.206 if rev else 0.038),
                bite[::-1] if rev else bite,
                -0.195 + U(-0.07, 0.06),
                0.52 if rev else 0.69,
            )
            x = time(0.183)
            y = (
                noise(x, 448, 2734) * 0.37
                + noise(x, 198, 376) * 0.54
                + osc(71.0 + 211.0 * np.exp(-x / 0.021)) * 0.61
            )
            y *= np.exp(-x / 0.035) * fadeup(x, 0.002)
            put(
                skin,
                peak - (0.161 if rev else 0.021),
                y[::-1] if rev else y,
                -0.12,
                0.34,
            )
            grain(peak + 0.005, 0.163, 0.28, rev)
            if rev:
                x = time(0.29)
                zz = (
                    noise(x, 205, 940) * 0.073 + noise(x, 1260, 4860) * 0.037
                ) * np.exp((x - 0.29) / 0.086)
                put(air, peak - 0.276, zz, 0.37, 0.94)
# Primary sweeps and low-end punctuation
for args in [
    (-0.02, 0.72, 0.82, -0.16, 1.0, 1),
    (0.25, 2.31, 0.66, -0.17, 0.54, 1),
    (2.09, 0.74, 0.38, -0.22, 0.67, -1),
    (3.08, 1.04, -0.48, 0.66, 0.74, -1),
    (3.55, 2.75, -0.23, 0.71, 0.68, -1),
    (5.66, 0.79, -0.34, 0.52, 0.85, -1),
    (6.26, 1.12, 0.89, -0.35, 0.92, 1),
    (6.91, 3.13, 0.59, -0.45, 0.55, 1),
    (9.61, 0.83, 0.76, -0.21, 0.59, 1),
    (10.39, 1.30, -0.62, 0.66, 0.77, -1),
    (10.97, 2.71, -0.32, 0.57, 0.73, -1),
    (12.90, 0.83, -0.27, 0.65, 0.88, -1),
    (13.48, 1.37, 0.49, -0.21, 0.84, -1),
]:
    sweep(*args)
for pos, amp, f in [
    (0.29, 0.82, 0.96),
    (2.46, 0.69, 0.93),
    (3.63, 0.44, 1.09),
    (6.05, 0.64, 1.07),
    (6.86, 0.67, 0.98),
    (10.04, 0.67, 0.94),
    (11.28, 0.4, 1.13),
    (13.36, 0.81, 0.89),
    (14.53, 0.37, 1.34),
]:
    impact(pos, amp, f)
for pos, amp, rev, f in [
    (0.28, 1.35, 0, 1.0),
    (2.43, 0.92, 0, 0.91),
    (3.63, 1.05, 1, 0.96),
    (6.05, 0.92, 0, 0.98),
    (6.94, 1.07, 1, 1.0),
    (10.03, 1.04, 0, 0.94),
    (11.28, 0.98, 1, 0.95),
    (13.36, 0.98, 0, 0.98),
    (14.48, 0.78, 1, 1.12),
]:
    resonance(pos, amp, rev, pitch=f)


# Stereo early reflections and a diffuse, high-frequency damped tail
def room(x, d, pre, decay, cutoff):
    ts = time(d)
    out = field()
    for j in [0, 1]:
        src = x[:, j] * 0.69 + 0.31 * x[:, 1 - j]
        ir = noise(ts, 202, cutoff) * fadeup(ts, 0.032) * np.exp(-ts / decay)
        ir[: secs(pre)] = 0
        ir = ir / np.linalg.norm(ir)
        for delay, am in [
            (0.011, 0.37),
            (0.026, -0.26),
            (0.034, 0.32),
            (0.063, 0.23),
            (0.087, -0.19),
        ]:
            ir[secs(delay + pre + U(0.001, 0.005))] += am
        out[:, j] = signal.fftconvolve(src, ir)[:length]
    return out


air *= 0.70
shell *= 0.87
skin *= 0.90
space *= 1.11
mix = skin + air + shell + space
mix += room(
    0.174 * skin + 0.11 * air + 0.23 * shell + 0.22 * space, 0.78, 0.006, 0.118, 7800
)
mix += room(
    0.131 * skin + 0.25 * air + 0.24 * shell + 0.61 * space, 2.8, 0.024, 0.436, 4780
)
mix = filt(mix, 28, 16600, 3)
gain = fadeup(T, 0.034) * np.clip((T[-1] - T) / 0.33, 0, 1) ** 1.36
mix = np.tanh(mix * 0.62) * gain[:, None]
mix = mix / np.max(np.abs(mix)) * 0.753
for name, s in [
    ("pressure", shell),
    ("air", air),
    ("texture", space),
    ("bite", skin),
    ("final", mix),
]:
    print(name, round(rms(s), 3), round(abs(s).max(), 3))
wavfile.write("sfx.wav", sr, mix.astype("f"))
