"""Camera, light, background and finishing for one frame."""
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from film import scene
from film.raster import finish, raster, shade

W, H, SS = 1080, 1920, 2
VIEW = 1330                  # rows that hold the flower; code sits below
DIST = 13.0
SHADOW = 2048
TEX, SOLID = scene.text_texture()
MIPS = [TEX]
for _ in range(3):
    t = MIPS[-1]
    MIPS.append((t[::2, ::2] + t[1::2, ::2] + t[::2, 1::2] + t[1::2, 1::2]) / 4
                if min(t.shape) % 2 == 0 else t)


def unit(v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


def mix(a, b, t):
    return (np.array(a, float) * (1 - t) + np.array(b, float) * t).astype(np.float32)


@lru_cache(maxsize=4)
def backdrop(cool, res, seed=4):
    w, h = int(W * res), int(H * res)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / res
    v = (y / H)[..., None]
    top, low = mix([.0035, .0055, .015], [.003, .005, .013], cool), mix([.012, .010, .018], [.004, .007, .015], cool)
    img = top * (1 - v) + low * v
    glow = np.exp(-(((x - 420) / 520) ** 2 + ((y - 560) / 560) ** 2))[..., None]
    img = img + glow * mix([.060, .030, .016], [.010, .020, .040], cool)
    rng = np.random.default_rng(seed)
    for _ in range(26):
        cx, cy, r = rng.uniform(0, W), rng.uniform(120, 1230), rng.uniform(10, 46)
        d = np.hypot(x - cx, y - cy)
        disc = np.clip((r - d) / 5, 0, 1) * (0.55 + 0.45 * np.clip(d / r, 0, 1) ** 4)
        img += disc[..., None] * mix([.050, .026, .010], [.008, .016, .030], cool) * rng.uniform(.08, .5)
    return img.astype(np.float32)


@lru_cache(maxsize=2)
def vignette(res):
    y, x = np.mgrid[0:int(H * res), 0:int(W * res)].astype(np.float32) / res
    return (1 - 0.34 * np.clip(np.hypot((x - 540) / 900, (y - 800) / 1300), 0, 1) ** 2)[..., None]


def filmic(x):
    return np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)


def project(p, scale, centre, at):
    """Flower units to pixels of the 1080x1920 frame."""
    k = scale * DIST / (DIST - p[:, 2])
    return at[0] + (p[:, 0] - centre[0]) * k, at[1] - (p[:, 1] - centre[1]) * k


def flower(angle, scale, centre, at, cool, grow, res, ss, detail, gain):
    """Lit flower and its coverage, both at res size, or None."""
    built = scene.build(angle, SOLID, grow, detail)
    w, view = int(W * res), int(VIEW * res)
    if built is None:
        return None
    p, attr, faces = built
    k = res * ss
    eye = np.array([centre[0], centre[1], DIST], np.float32)
    iz = (1 / (DIST - p[:, 2])).astype(np.float32)
    px, py = project(p, scale, centre, at)
    depth, face, bj, bk = raster((px * k).astype(np.float32), (py * k).astype(np.float32), iz, faces, w * ss, view * ss)

    L = unit([-0.62, 0.62, 0.62])
    X = unit(np.cross([0, 1, 0], L))
    LB = np.stack([X, np.cross(L, X), L]).astype(np.float32)
    size = SHADOW
    ls = size / 11.0
    q = p @ LB.T
    shadow = raster(q[:, 0] * ls + size / 2, q[:, 1] * ls + size / 2,
                       (q[:, 2] + 20).astype(np.float32), faces, size, size)[0]
    smin, smax = minimum_filter(shadow, 17), maximum_filter(shadow, 17)

    # Soft contact shading: darker where a point sits behind its surroundings
    cut = max(1, round(4 * k / 2))
    small = depth[::cut, ::cut]
    mask = (small > 0).astype(np.float32)
    dist = np.where(small > 0, 1 / np.maximum(small, 1e-6), 0)
    ao = np.ones_like(small)
    unit_px = scale * k / cut
    for sigma, reach, power in ((unit_px * .060, .16, .55), (unit_px * .22, .42, .60)):
        near = (gaussian_filter(dist, sigma, truncate=2.5)
                / np.maximum(gaussian_filter(mask, sigma, truncate=2.5), 1e-3))
        ao *= 1 - power * np.clip((dist - near) / reach, 0, 1)
    ao = gaussian_filter(ao, .4).astype(np.float32)

    level = int(np.clip(round(np.log2(scene.CELL_H / (scene.LINE * scale * k))), 0, 2))
    return shade(depth, face, bj, bk, iz, attr, faces, ss, ao, cut, MIPS[level], scene.CELL_W / 2**level, scene.CELL_H / 2**level,
                 shadow, smin, smax, LB, np.float32(ls), eye,
                gain * mix([3.5, 2.75, 1.85], [1.75, 1.95, 2.35], cool),
                mix([.30, .36, .55], [.22, .32, .52], cool),
                mix([.26, .16, .10], [.08, .11, .18], cool),
                mix([.55, .75, 1.25], [.55, .85, 1.4], cool),
                np.array([1, .34, .34, .34], np.float32))


def render(angle=137.5, scale=204.0, centre=(0.0, 0.0), at=(545, 655), cool=0.0, grain=1,
           grow=None, res=1.0, ss=SS, detail=1.0, gain=1.0, keep=None, lit=None):
    """One finished picture. keep is an optional 0-1 mask for dissolving the flower;
    lit is a flower already drawn, when it has not moved."""
    w, h, view = int(W * res), int(H * res), int(VIEW * res)
    img = backdrop(0.0, res) * (1 - cool) + backdrop(1.0, res) * cool
    lit = lit or flower(angle, scale, centre, at, cool, grow, res, ss, detail, np.float32(gain))
    if lit is not None:
        lit, cover = lit
        fade = (np.clip((1226 - np.arange(view) / res) / 110, 0, 1)[:, None, None] ** 1.3).astype(np.float32)
        if keep is not None:
            fade = fade * keep[:view]
        img[:view] = img[:view] * (1 - cover * fade) + lit * fade
        cut = max(1, int(4 * res))
        bright = np.maximum(img - 0.75, 0)[::cut, ::cut]
        for sigma, amount in ((3, .26), (16, .16)):
            sigma *= 4 * res / cut
            for c in range(3):
                b = Image.fromarray(gaussian_filter(bright[..., c], sigma, truncate=3).astype(np.float32))
                img[..., c] += amount * np.asarray(b.resize((w, h), Image.BILINEAR))
    noise = np.random.default_rng(grain).normal(0, 1.1 / 255, (h, w, 1)).astype(np.float32)
    return Image.fromarray(finish(img.astype(np.float32), vignette(res), np.float32(.82), noise))
