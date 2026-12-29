"""The opening: a real VS Code screen recording, seen through a moving vertical window."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d

from film import timeline as T
from film.panel import SOURCE

SHOTS = Path(__file__).parent / "opening"
# Where the code sits in the recording, in its own pixels
TEXT_X, TEXT_Y, ADVANCE, STEP, ROWS = 58.2, 116.2, 11.945, 28.5, 31
CODE = (1920 / 1010, 16.0)                 # zoom and left edge when the code is in view
RUN = (2.6, 1504.0)                        # and when the Run button is
LAST = T.END - 1 / 60                       # the final frame matches the first one exactly
EDGE = 1500                                # the run*.png pieces start at this column


@lru_cache(maxsize=2)
def shot(name):
    img = np.asarray(Image.open(SHOTS / name).convert("RGB")).astype(np.float32)
    # A small marker from another program sat on the right edge of the screen
    edge = img.shape[1] - 32
    img[462:545, edge:] = img[455:456, edge:]
    if name.startswith("run"):
        return img
    if len(img) < 1012:                    # the taskbar was cut away; continue the last row
        img = np.concatenate([img, np.repeat(img[-1:], 1012 - len(img), 0)])
    return img


def view(img, zoom, left, res, blur=0.0):
    """The part of a recording that fills the vertical frame."""
    w, h = int(1080 * res), int(1920 * res)
    z = zoom * res
    pic = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    out = pic.resize((w, h), Image.LANCZOS, box=(left, 0, left + w / z, h / z))
    if blur > 2:
        out = Image.fromarray(np.clip(uniform_filter1d(np.asarray(out).astype(np.float32), int(blur), axis=1), 0, 255).astype(np.uint8))
    return out


def sweep(img, res, k, speed):
    """Camera between the Run button (k = 0) and the code (k = 1)."""
    zoom = RUN[0] * (CODE[0] / RUN[0]) ** k
    middle = (RUN[1] + 540 / RUN[0]) * (1 - k) + (CODE[1] + 540 / CODE[0]) * k
    return view(img, zoom, min(max(0, middle - 540 / zoom), 1920 - 1080 / zoom), res, abs(speed) * 1336 * zoom * res * .6 / 60)


def pressing(t, res):
    """The recorded click, then the camera moves to the code."""
    if t < T.PAN0:
        img = shot("click.png").copy()
        i = int(t * 60 + 1e-6)
        if i < 36:
            img[:740, EDGE:] = shot(f"run{i:02d}.png")
        out = np.asarray(view(img, *RUN, res)).astype(np.float32)
        x = (t - T.CLICK) / .4             # ring that marks the click
        if 0 < x < 1:
            cy, cx = 77 * RUN[0] * res, (1716 - RUN[1]) * RUN[0] * res
            y, xx = np.ogrid[:out.shape[0], :out.shape[1]]
            d = np.hypot(y - cy, xx - cx) / res
            ring = np.exp(-((d - 40 - 90 * x ** .6) / 5) ** 2) * (1 - x) ** 1.2 * .8
            out += (np.array([255, 196, 92.]) - out) * ring[..., None]
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    k = float(T.ease(T.PAN0, T.PAN1, t))
    speed = float(T.ease(T.PAN0, T.PAN1, t + .004) - T.ease(T.PAN0, T.PAN1, t - .004)) / .008
    return sweep(shot("click.png"), res, k, speed)


def returning(t, res):
    """At the end the camera moves back to Run, exactly onto the first frame."""
    k = float(1 - T.ease(T.BACK, LAST, t))
    speed = float(T.ease(T.BACK, LAST, t + .004) - T.ease(T.BACK, LAST, t - .004)) / .008
    img = shot("before.png").copy()
    img[:740, EDGE:] = shot("run00.png")
    return sweep(img, res, k, speed)


@lru_cache(maxsize=4)
def picture(res):
    return view(shot("click.png"), *CODE, res)


@lru_cache(maxsize=2)
def blank(res):
    """The same screen with its code lifted away: empty columns stand in for the text."""
    img = shot("click.png").copy()
    img[103:1003, 54:700] = img[103:1003, 900:901]
    return view(img, *CODE, res)


@lru_cache(maxsize=2)
def glyphs():
    """Every visible character: character, x, y, recorded colour (in frame pixels)."""
    img, out = shot("click.png"), []
    z, left = CODE
    for row, line in enumerate(SOURCE.splitlines()[:ROWS]):
        for c, ch in enumerate(line):
            if ch == " ":
                continue
            x, y = TEXT_X + (c + .5) * ADVANCE, TEXT_Y + row * STEP
            cell = img[int(y - 11):int(y + 11), int(x - 6):int(x + 6)].reshape(-1, 3)
            strong = cell[np.argsort(cell.sum(1))[-10:]].mean(0)
            out.append((ch, (x - left) * z, y * z, tuple(strong)))
    return out
