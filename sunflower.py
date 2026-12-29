"""One number holds this flower together.

Run it:     python sunflower.py
Then change ANGLE to 137.0 and run it again.
"""
import numpy as np
from PIL import Image, ImageDraw

ANGLE = 137.5
SEEDS = 800
PETALS = 34
LEAVES = 3


def turn(k):
    return np.radians(ANGLE) * k


def seeds():
    k = np.arange(SEEDS)
    r = np.sqrt(k / SEEDS)
    x = r * np.cos(turn(k))
    y = r * np.sin(turn(k))
    z = 0.28 * (1 - r**2)
    return np.stack([x, y, z], -1)


def petal(k, rows=24, cols=9):
    a = turn(SEEDS + k)
    s = np.linspace(0, 1, rows)[:, None]
    w = np.linspace(-1, 1, cols)[None]
    size = 1.18 + 0.10 * np.sin(7 * k)
    wide = np.sin(np.pi * s**.75)**.8 / 4.6
    out = 0.88 + size * s
    bend = 0.06 * s * np.sin(3 * k)
    side = wide * w + bend
    z = 0.34 * np.sin(2.6 * s) - 0.3 * s**3
    z = z + 0.35 * wide * w**2 - 0.012 * k
    x = out * np.cos(a) - side * np.sin(a)
    y = out * np.sin(a) + side * np.cos(a)
    return np.stack([x, y, z - .12], -1)


def spine(t):
    x = 0.30 * np.sin(1.5 * t)
    return x, -4.6 * t, -0.8 - 0.5 * t


def stem(rows=40, cols=12):
    t = np.linspace(0, 1, rows)[:, None]
    a = np.linspace(0, 6.2832, cols)[None]
    x, y, z = spine(t)
    x = x + 0.085 * np.cos(a)
    z = z + 0.085 * np.sin(a)
    return np.stack([x, y + 0 * a, z], -1)


def leaf(k, rows=24, cols=9):
    a = turn(k) + 0.35
    s = np.linspace(0, 1, rows)[:, None]
    w = np.linspace(-1, 1, cols)[None]
    x, y, z = spine(0.47 + 0.06 * k)
    side = 0.42 * np.sin(np.pi * s**0.6) * w
    out = 1.65 * s
    y = y + 0.9 * s - s**2 + 0.55 * side
    x = x + out*np.cos(a) - side*np.sin(a)
    z = z + out*np.sin(a) + side*np.cos(a)
    y = y + 0.3 * abs(side)
    return np.stack([x, y, z], -1)


def sheet(pen, p, color):
    p = p[..., :2] * [150, -150]
    p = p + [450, 400]
    for a, b in zip(p[:-1], p[1:]):
        for i in range(len(a) - 1):
            q = a[i], a[i+1], b[i+1], b[i]
            f = 0.75 + 0.25 * i / len(a)
            q = [tuple(v) for v in q]
            c = [int(v * f) for v in color]
            pen.polygon(q, tuple(c))


def draw(path="sunflower.png"):
    size, night = (900, 1100), "#080b16"
    img = Image.new("RGB", size, night)
    pen = ImageDraw.Draw(img)
    sheet(pen, stem(), (86, 132, 62))
    for k in range(LEAVES):
        sheet(pen, leaf(k), (74, 128, 58))
    for k in reversed(range(PETALS)):
        sheet(pen, petal(k), (250, 184, 32))
    disc = [300, 250, 600, 550]
    pen.ellipse(disc, "#1c0f0a")
    for x, y, z in seeds():
        x, y = 450 + 150 * x, 400 - 150 * y
        c = "#a8642a" if z < .2 else "olive"
        pen.ellipse([x-3, y-3, x+3, y+3], c)
    img.save(path)
    return img


if __name__ == "__main__":
    draw().show()
