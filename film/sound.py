"""The soundtrack, made from numbers like everything else: python -m film.sound out.wav"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

from film import timeline as T

SR = 48000
N = int(T.END * SR)
RNG = np.random.default_rng(1375)


def note(name):
    step = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}[name[0]]
    return 440 * 2 ** ((step + ("#" in name) + 12 * (int(name[-1]) - 4)) / 12)


def low(x, f, order=2):
    return sosfilt(butter(order, f, "low", fs=SR, output="sos"), x, axis=0)


def high(x, f, order=2):
    return sosfilt(butter(order, f, "high", fs=SR, output="sos"), x, axis=0)


def put(track, sound, at, gain=1.0, pan=0.0):
    """Mix a mono sound in, wrapping past the end so the loop has no gap."""
    i = (int(at * SR) + np.arange(len(sound))) % N
    left, right = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    np.add.at(track[:, 0], i, sound * gain * left)
    np.add.at(track[:, 1], i, sound * gain * right)


def pad(names, seconds, bright):
    t = np.arange(int(seconds * SR)) / SR
    out = np.zeros((len(t), 2))
    for name in names:
        for d, side in ((-.0028, 0), (0, None), (.0031, 1)):
            f = note(name) * (1 + d)
            wave = sum(np.sin(2 * np.pi * f * h * t + RNG.uniform(0, 6.28)) / h ** 1.6 for h in range(1, 7))
            for c in (0, 1):
                out[:, c] += wave * (.55 if side is None else (.8 if side == c else .2))
    env = np.clip(t / .9, 0, 1) ** 1.5 * np.clip((seconds - t) / 1.1, 0, 1) ** 1.2
    return low(out * env[:, None], bright) / len(names)


def bell(name, seconds=2.4):
    t = np.arange(int(seconds * SR)) / SR
    f = note(name)
    tone = np.sin(2*np.pi*f*t + 1.4*np.exp(-t*7)*np.sin(2*np.pi*f*2*t)) + .25*np.sin(2*np.pi*f*3.01*t)*np.exp(-t*6)
    return tone * np.exp(-t * 2.6) * np.clip(t / .004, 0, 1)


def sub(name, seconds):
    t = np.arange(int(seconds * SR)) / SR
    return np.tanh(1.3 * np.sin(2*np.pi*note(name)*t)) * np.clip(t/.08, 0, 1) * np.clip((seconds-t)/.4, 0, 1)


def key(strong=False):
    t = np.arange(int(.07 * SR)) / SR
    click = high(RNG.normal(size=len(t)), 1800) * np.exp(-t * 260)
    body = np.sin(2*np.pi*RNG.uniform(170, 230)*t) * np.exp(-t * 85)
    return low(click * .28 + body * (.9 if strong else .5), 7000)


def sweep(seconds, f0, f1, shape):
    """Breath of noise that rises or falls."""
    n = int(seconds * SR)
    x, out = RNG.normal(size=n), np.zeros(n)
    parts = 24
    window = np.hanning(2 * n // parts)
    for k in range(-1, parts):
        a = k * n // parts
        i = np.arange(max(a, 0), min(a + len(window), n))
        f = f0 * (f1 / f0) ** (max(k, 0) / parts)
        seg = sosfilt(butter(2, [f * .7, min(f * 1.4, 20000)], "band", fs=SR, output="sos"), x[i])
        out[i] += seg * window[i - a]
    return out * shape(np.linspace(0, 1, n))


# How full each bar is: quiet start, thin during the break, widest at the heal
SWELL = [.085, .12, .15, .165, .09, .075, .21, .15]


def soundtrack():
    music, wet, dry = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2))
    # Eight bars of three seconds. Bars 5 and 6 hold the break.
    chords = [(["D3", "A3", "E4", "F#4"], "D2"), (["B2", "A3", "D4", "F#4"], "B1"),
              (["G2", "B3", "D4", "F#4"], "G1"), (["A2", "B3", "E4", "A4"], "A1"),
              (["G2", "A#3", "D4", "F4"], "G1"), (["A2", "G3", "C#4", "F4"], "A1"),
              (["D3", "A3", "F#4", "A4"], "D2"), (["G2", "B3", "E4", "A4"], "G1")]
    for i, (names, bass) in enumerate(chords):
        broken = i in (4, 5)
        p = pad(names, 4.0, 900 if broken else 2400) * SWELL[i]
        at = (int((i * 3 - .3) * SR) + np.arange(len(p))) % N
        music[at] += p
        put(music, sub(bass, 3.0), i * 3, .42 * SWELL[i])
        order = [0, 2, 1, 3, 2, 1, 3, 2]
        for j in range(0, 8, 2 if broken or i == 0 else 1):
            up = names[order[j]]
            up = up[:-1] + str(int(up[-1]) + 1)
            put(wet, bell(up), i * 3 + j * .375, (.060 if broken else .125) * (SWELL[i] / .15) ** .5 * (.8 + .4 * (j % 4 == 0)),
                .55 * np.sin(j * 2.1 + i))

    for t in T.typing_times():
        big = min(abs(t - e) for e in (T.EDIT_A + .22, T.EDIT_A + .42, T.EDIT_B + .22, T.EDIT_B + .42)) < .01
        put(dry, key(big), t + (0 if big else RNG.uniform(-.008, .008)), .34 if big else .10, RNG.uniform(-.3, .3))
    put(dry, key(True), T.CLICK, .40)                                             # Run
    put(wet, sweep(.5, 900, 3200, lambda x: np.sin(np.pi*x)**2), T.PAN0 - .02, .10)
    put(wet, sweep(.4, 3000, 900, lambda x: np.sin(np.pi*x)**2), T.BACK - .03, .08)
    put(wet, sweep(1.1, 500, 5200, lambda x: np.sin(np.pi*x)**2), T.LIFT - .1, .30)
    put(wet, sweep(1.9, 2600, 220, lambda x: np.sin(np.pi*x**.7)**2), T.BREAK0 - .1, .42)
    put(wet, sweep(1.7, 260, 6000, lambda x: x**2.2 * np.clip((1-x)*9, 0, 1)), T.HEAL1 - 1.65, .17)
    put(wet, sweep(1.4, 5200, 500, lambda x: np.sin(np.pi*x)**2), T.FALL, .16)
    t = np.arange(int(1.8 * SR)) / SR                                          # soft low drop at the break
    put(dry, np.sin(2*np.pi*(38*t + 26*(1-np.exp(-t*3.2))/3.2)) * np.exp(-t*2.3) * np.clip(t/.01, 0, 1), T.BREAK0 + .1, .42)
    for name, d, side in (("D5", 0, -.4), ("A5", .07, .4), ("F#5", .14, 0), ("D6", .24, .2)):
        put(wet, bell(name, 3.2), T.HEAL1 - .05 + d, .13, side)
    for k in np.linspace(0, len(T.SEED_LAND) - 1, 36).astype(int):              # seeds tick up as they land
        scale = ["D5", "E5", "F#5", "A5", "B5", "D6", "E6", "F#6", "A6"]
        put(wet, bell(scale[min(k * 9 // 800, 8)], .5), T.SEED_LAND[k], .022, RNG.uniform(-.7, .7))

    n = int(2.6 * SR)                                                           # room, wrapped for the loop
    tail = RNG.normal(size=(n, 2)) * np.exp(-np.arange(n) / SR * 2.7)[:, None]
    tail = low(high(tail, 250), 6500)
    tail /= np.sqrt((tail ** 2).sum(0))
    send = wet * .9 + music * .25 + dry * .12
    room = np.stack([fftconvolve(send[:, c], tail[:, c]) for c in (0, 1)], 1)
    room[:n - 1] += room[N:]
    mix = music + wet + dry + .55 * room[:N]
    mix = high(np.concatenate([mix, mix]), 28)[N:]                              # settle the filter over one loop
    peak = np.abs(mix).max()
    return np.tanh(mix / peak * 1.1) / np.tanh(1.1) * .68


if __name__ == "__main__":
    wavfile.write(sys.argv[1], SR, (soundtrack() * 32767).astype(np.int16))
