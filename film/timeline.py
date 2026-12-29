"""What happens when. Every other film file reads its timing from here."""
import numpy as np

import sunflower as sf

END = 24.0
CLICK, PAN0, PAN1 = 0.62, 0.78, 1.22         # Run is pressed, camera moves to the code
BACK = 23.66                                 # and returns to Run for the loop
LIFT, SEED0, SEED1 = 2.0, 3.3, 5.9           # code lifts off, seeds land
PETAL0, PETAL1 = 6.2, 8.9
STEM0, STEM1 = 9.1, 10.9
EDIT_A, BREAK0, BREAK1 = 13.2, 13.9, 15.6    # 137.5 becomes 137.0
EDIT_B, HEAL0, HEAL1 = 16.9, 17.5, 19.1      # and back again
HERO, FALL = 20.5, 22.4                      # name on screen, flower returns to code
FLIGHT = 0.55

CAPTIONS = [(11.2, 13.0, ["137.5°"]),
            (13.1, 14.6, ["Change it by half a degree…"]),
            (14.7, 17.1, ["…and the pattern breaks."])]
NAME = "Muhammad Ilyas Khan"
INVITE = "Run it yourself: link in comments"

# start, line it begins with, number of lines, typing start, typing end
BLOCKS = [(2.6, "ANGLE", 8, None, None), (3.1, "def seeds", 7, 3.15, 5.5),
          (6.0, "def petal", 7, 6.05, 8.5), (8.95, "def leaf", 6, 9.0, 10.8),
          (11.1, "ANGLE", 4, None, None)]


def ease(a, b, t):
    x = np.clip((np.asarray(t, float) - a) / (b - a), 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def pop(x):
    """0 to 1 with a small overshoot."""
    x = np.clip(x, 0, 1)
    return 1 + 2.2 * (x - 1) ** 3 + 1.2 * (x - 1) ** 2


SEED_LAND = SEED0 + (SEED1 - SEED0) * (np.arange(sf.SEEDS) / sf.SEEDS) ** 0.72
PETAL_OPEN = PETAL0 + 0.15 + (PETAL1 - PETAL0 - 0.95) * np.arange(sf.PETALS) / sf.PETALS

CAMERA = [(2.0, 400, 0, 0, 640), (3.6, 400, 0, 0, 640), (6.0, 330, 0, 0, 640),
          (8.6, 204, 0, 0, 655), (11.0, 204, 0, 0, 655), (12.7, 345, .42, .30, 640),
          (14.0, 262, 0, 0, 645), (17.0, 276, 0, 0, 645), (19.0, 204, 0, 0, 655),
          (22.4, 214, 0, 0, 655), (24.0, 214, 0, 0, 655)]
YAW = [(2.0, 26), (8.6, 16), (13.0, 9), (17.0, 9), (19.4, 16), (22.4, -8), (24, -8)]


def track(keys, t):
    keys = np.array(keys, float)
    i = int(np.clip(np.searchsorted(keys[:, 0], t) - 1, 0, len(keys) - 2))
    a, b = keys[i], keys[i + 1]
    return a[1:] + (b[1:] - a[1:]) * ease(a[0], b[0], t)


def camera(t):
    scale, cx, cy, y = track(CAMERA, t)
    return {"scale": float(scale), "centre": (float(cx), float(cy)), "at": (545, float(y))}


def angle(t):
    return 137.5 - 0.5 * float(ease(BREAK0, BREAK1, t) - ease(HEAL0, HEAL1, t))


def cool(t):
    return float(ease(BREAK0 - .1, BREAK1 - .4, t) - ease(HEAL0 - .1, HEAL1 - .4, t))


def growth(t):
    from film.scene import Growth
    stem = float(ease(STEM0, STEM1 - .5, t))
    leaves = pop((t - (STEM0 + .55 + .22 * np.arange(sf.LEAVES)[::-1])) / .8)
    leaves = np.where(t > STEM0 + .55 + .22 * np.arange(sf.LEAVES)[::-1], leaves, 0)
    seeds = np.where(t >= SEED_LAND, pop((t - SEED_LAND) / .22), 0)
    petals = np.where(t >= PETAL_OPEN, ease(0, .95, t - PETAL_OPEN) * .999 + .001, 0)
    # The camera follows the petals, so the change shows inside the flower
    spin = -(angle(t) - 137.5) * (sf.SEEDS + sf.PETALS / 2)
    return Growth(seeds, petals, stem, leaves, float(track(YAW, t)[0]), spin)


def angle_text(t):
    """The number exactly as it is being typed."""
    for start, old, new in ((EDIT_B, "137.0", "137.5"), (EDIT_A, "137.5", "137.0")):
        if t >= start:
            return old if t < start + .22 else (old[:-1] if t < start + .42 else new)
    return "137.5"


def typing_times():
    """When each key is pressed, for the sound."""
    from film.panel import visible_lines
    out = []
    for _, first, count, a, b in BLOCKS:
        if a is not None:
            n = sum(len(line.strip()) for _, line in visible_lines(first, count))
            out += list(np.linspace(a, b, n)[::4])
    return np.array(sorted(out + [EDIT_A + .22, EDIT_A + .42, EDIT_B + .22, EDIT_B + .42]))
