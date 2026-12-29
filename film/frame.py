"""Draw the film at any moment: frame(t) -> picture."""
from functools import lru_cache

import numpy as np
from PIL import Image

import sunflower as sf
from film import editor, look, scene
from film import timeline as T
from film.panel import Panel, words
from film.sprites import characters, lights

ATLAS = " ".join(scene.SOURCE.split())
CELLS = {}
for _i, _c in enumerate((ATLAS + " ") * 2):
    if _i < scene.COLS * scene.ROWS:
        CELLS.setdefault(_c, _i)
WARM = np.array([255, 205, 95.])


@lru_cache(maxsize=16)
def panel(first, count, res, number):
    return Panel(first, count, res, number)


def fly(img, res, cell, start, stop, x, a0, a1, s0, s1, c0, c1, lift=90, swirl=0, wait=False):
    """Move characters from start to stop. x is progress, 0 to 1, per character.
    With wait, a character stays visible at its start until it leaves."""
    if wait:
        x = np.maximum(x, 1e-6)
    e = T.ease(0, 1, x)
    bow = np.sin(np.pi * e)
    n = np.arange(len(x))
    px = start[0] + (stop[0] - start[0]) * e + bow * (swirl * np.sin(n * 2.4) + 22 * np.sin(n * 1.7))
    py = start[1] + (stop[1] - start[1]) * e - bow * lift * (.6 + .4 * np.sin(n * 3.1))
    size = s0 + (s1 - s0) * e
    alpha = np.where((x > 0) & (x < 1), a0 + (a1 - a0) * e, 0)
    if not wait:
        alpha = alpha * np.clip(x * 12, 0, 1)
    rgb = c0 + (c1 - c0) * e[:, None]
    mip = 0 if res > .75 else 1
    characters(img, look.MIPS[mip], scene.CELL_W >> mip, scene.CELL_H >> mip, scene.COLS,
               cell, px * res, py * res, size * res, rgb, alpha)


def last_typed(block, when, res):
    """Where the typing cursor was at each time in `when`."""
    _, first, count, a, b = block
    g = panel(first, count, res, "137.5").glyphs
    i = np.clip(((when - a) / (b - a) * len(g)).astype(int), 0, len(g) - 1)
    pos = np.array([(q[1], q[2]) for q in g])
    ink = np.array([q[3] for q in g], float)
    return pos[i].T, ink[i]


def seeds_in_flight(img, t, res):
    leave = T.SEED_LAND - T.FLIGHT
    on = np.flatnonzero((t > leave) & (t < T.SEED_LAND))
    if not len(on):
        return
    p = scene.seed_points(T.angle(t), T.growth(t))[on]
    cam = T.camera(t)
    stop = np.array(look.project(p, cam["scale"], cam["centre"], cam["at"]))
    start, ink = last_typed(T.BLOCKS[1], leave[on], res)
    fly(img, res, scene.seed_cells(look.SOLID)[on], start, stop, (t - leave[on]) / T.FLIGHT,
        .12, 1, 34, cam["scale"] * .062, ink, np.broadcast_to(WARM, ink.shape))


def parts_in_flight(img, t, res):
    """Characters streaming into each petal, then into the stem and leaves."""
    cam, grow = T.camera(t), T.growth(t)
    each = 12
    jobs = []
    for k in range(sf.PETALS):
        jobs.append((T.PETAL_OPEN[k] + .1 + np.arange(each) * .045, 2, k))
    for k in range(sf.LEAVES):
        jobs.append((T.STEM0 + .6 + .22 * (sf.LEAVES - 1 - k) + np.arange(each * 3) * .02, 3, k))
    for land, block, k in jobs:
        leave = land - T.FLIGHT
        if t < leave[0] or t > land[-1]:
            continue
        along = np.linspace(.1, .9, len(land))
        if block == 2:
            p = sf.petal(k, 24, 9)
            p = scene.unfold(p, sf.turn(sf.SEEDS + k), grow.petals[k]) if grow.petals[k] else p[:1].repeat(24, 0)
            p = p[(along * 23).astype(int), 4] @ grow.rotation().T
            goal = WARM
        else:
            p = sf.leaf(k, 24, 9)
            p = (p[:1, 4:5] + (p - p[:1, 4:5]) * max(grow.leaves[k], .02))[(along * 23).astype(int), 4]
            goal = np.array([120, 215, 95.])
        stop = np.array(look.project(p, cam["scale"], cam["centre"], cam["at"]))
        start, ink = last_typed(T.BLOCKS[block], leave, res)
        cell = look.SOLID[(k * 31 + np.arange(len(land)) * 7) % len(look.SOLID)]
        fly(img, res, cell, start, stop, (t - leave) / T.FLIGHT, .12, 1, 34, 17, ink,
            np.broadcast_to(goal, ink.shape), swirl=26)


@lru_cache(maxsize=2)
def editor_marks():
    g = [q for q in editor.glyphs() if q[0] in CELLS]
    return (np.array([CELLS[q[0]] for q in g]), np.array([(q[1], q[2]) for q in g], float).T,
            np.array([q[3] for q in g], float))


def lift_off(img, t, res):
    """Characters leave the editor; some become the code panel, the rest drift up as dust."""
    cell, start, ink = editor_marks()
    rng = np.random.default_rng(2)
    n = len(cell)
    goal = np.stack([rng.normal(545, 210, n), rng.normal(610, 190, n)])
    end_alpha = np.zeros(n)
    land = ink.copy()
    marks = panel("ANGLE", 8, res, "137.5").glyphs
    taken = 0
    for ch, x, y, shade, _ in marks:         # match each panel character to the same one in the editor
        hits = np.flatnonzero((cell == CELLS.get(ch, -1)) & (end_alpha == 0))
        if len(hits):
            goal[:, hits[0]], end_alpha[hits[0]], land[hits[0]] = (x, y), 1, shade
            taken += 1
    delay = np.where(end_alpha > 0, 0, rng.uniform(0, .3, n))
    x = (t - T.LIFT - .02 - delay) / .8
    fly(img, res, cell, start, goal, x, 1, 0, 41, 24, ink, np.where(end_alpha[:, None] > 0, ink, WARM), lift=60, swirl=70, wait=True)
    keep = end_alpha > 0
    fly(img, res, cell[keep], start[:, keep], goal[:, keep], np.minimum(x[keep], .9999), 0, float(1 - T.ease(2.82, 2.92, t)), 41, 38, ink[keep], land[keep], lift=60, swirl=0)


CELL = (12, 22)                              # size of one falling character


@lru_cache(maxsize=1)
def standing(res, ss, detail):
    """The flower holds still while it comes apart, so it is lit only once."""
    return look.flower(137.5, grow=T.growth(T.FALL), res=res, ss=ss, detail=detail, gain=np.float32(1), cool=0.0,
                       **T.camera(T.FALL))


@lru_cache(maxsize=1)
def pieces(res, ss, detail):
    """Cut the flower into characters: atlas cell, place, colour, moment, and landing spot."""
    lit, cover = standing(res, ss, detail)
    rng = np.random.default_rng(8)
    cw, ch = CELL
    y, x = np.mgrid[ch / 2:1210:ch, cw / 2:1080:cw]
    x, y = x.ravel(), y.ravel()
    iy, ix = (y * res).astype(int), (x * res).astype(int)
    on = cover[iy, ix, 0] > .5
    x, y, iy, ix = x[on], y[on], iy[on], ix[on]
    r = max(1, int(3 * res))                 # average colour of the patch, not one pixel
    tone = np.mean([lit[np.clip(iy + a, 0, lit.shape[0] - 1), np.clip(ix + b, 0, lit.shape[1] - 1)]
                    for a in (-r, 0, r) for b in (-r, 0, r)], 0)
    fade = np.clip((1226 - y) / 110, 0, 1)[:, None] ** 1.3
    rgb = np.clip(look.filmic(tone * fade * .82) ** (1 / 2.2) * 255 * 1.1 + 8, 0, 255).astype(float)
    n = len(x)
    cell = rng.choice(look.SOLID, n)
    # Outer characters leave first, with some disorder
    far = np.hypot(x - 545, y - 655) / 420
    when = np.clip(.62 - .42 * far + rng.normal(0, .07, n), .04, .70)
    goal = np.stack([x + rng.normal(0, 50, n), y + rng.uniform(160, 420, n)])
    lands, ink = np.zeros(n, bool), rgb.copy()
    marks, spots, inks = editor_marks()
    m = min(len(marks), n)
    early = np.argsort(when)[:max(m, int(n * .9))]
    pick = rng.choice(early, m, replace=False)
    order = rng.permutation(len(marks))[:m]
    cell[pick], goal[:, pick], ink[pick], lands[pick] = marks[order], spots[:, order], inks[order], True
    when[pick] = np.minimum(when[pick], .48)
    return cell, np.stack([x, y]), rgb, when, goal, ink, lands


def crumble(t, res, ss, detail):
    """Mask that turns each patch of flower into its character, then hands it to the flyer."""
    cell, (x, y), _, when, _, _, _ = pieces(res, ss, detail)
    cw, ch = CELL
    keep = np.ones((int(look.H * res), int(look.W * res), 1), np.float32)
    if t <= T.FALL:
        return keep
    tex, s = look.MIPS[1], t - T.FALL
    tw, th = scene.CELL_W >> 1, scene.CELL_H >> 1
    v = ((np.arange(int(ch * res) + 1) + .5) / (ch * res) * th).astype(int).clip(0, th - 1)
    u = ((np.arange(int(cw * res) + 1) + .5) / (cw * res) * tw).astype(int).clip(0, tw - 1)
    shape = np.clip((s - when + .20) / .20, 0, 1)
    gone = np.clip((s - when) / .06, 0, 1)
    # Edges of the flower that hold no character fade with the first ones
    keep *= float(np.clip(1 - s / .16, 0, 1))
    for i in range(len(x)):
        y0, x0 = int((y[i] - ch / 2) * res), int((x[i] - cw / 2) * res)
        y1, x1 = int((y[i] + ch / 2) * res), int((x[i] + cw / 2) * res)
        if gone[i] >= 1:
            keep[y0:y1, x0:x1] = 0
            continue
        r, c = cell[i] // scene.COLS * th, cell[i] % scene.COLS * tw
        glyph = tex[np.ix_(r + v[:y1 - y0], c + u[:x1 - x0])]
        keep[y0:y1, x0:x1, 0] = (1 - shape[i] * (1 - glyph)) * (1 - gone[i])
    return keep


def fall_back(img, t, res, ss, detail):
    """The characters of the flower land as the code in the editor; the rest drift down and fade."""
    cell, start, rgb, when, goal, ink, lands = pieces(res, ss, detail)
    s = t - T.FALL - when
    a, b = lands, ~lands
    fly(img, res, cell[b], start[:, b], goal[:, b], np.clip(s[b] / .75, -1, 1), 1, 0, 22, 18, rgb[b], rgb[b], lift=-10, swirl=14)
    x = np.clip(s[a] / .68, -1, .9999)
    fly(img, res, cell[a], start[:, a], goal[:, a], x, 1, 1, 22, 41, rgb[a], ink[a], lift=-20, swirl=30)


def pollen(img, t, res):
    n = 70
    rng = np.random.default_rng(11)
    x0, y0, sp, ph, rad = rng.uniform(40, 1040, n), rng.uniform(160, 1200, n), rng.uniform(18, 60, n), rng.uniform(0, 6.28, n), rng.uniform(2, 5.5, n)
    show = .35 * (T.ease(6, 9, t) - T.ease(13.4, 14.4, t)) + 1.0 * (T.ease(18.1, 19.4, t) - T.ease(22.2, 22.9, t))
    if show <= 0:
        return
    y = 160 + (y0 - sp * t) % 1060
    x = x0 + 26 * np.sin(t * .9 + ph)
    power = show * (.35 + .4 * np.sin(t * 2.1 + ph) ** 2) * np.clip((y - 160) / 90, 0, 1) * np.clip((1220 - y) / 90, 0, 1)
    lights(img, x * res, y * res, np.maximum(rad * res, .7), np.broadcast_to(np.array([255, 196, 92.]), (n, 3)), power)


def code(layer, t, res):
    for i, (start, first, count, a, b) in enumerate(T.BLOCKS):
        stop = T.BLOCKS[i + 1][0] if i + 1 < len(T.BLOCKS) else T.FALL
        if not start <= t < stop + .2:
            continue
        # The first block arrives as flying characters, so it only appears once they land
        alpha = float(T.ease(start + (.2 if i == 0 else 0), start + (.32 if i == 0 else .2), t) * (1 - T.ease(stop, stop + .2, t)))
        if i == len(T.BLOCKS) - 1:
            alpha *= float(1 - T.ease(T.HERO - .1, T.HERO + .35, t))
        typed = 1.0 if a is None else float(np.clip((t - a) / (b - a), 0, 1))
        shift = -30 * float(T.ease(stop, stop + .2, t)) if i + 1 < len(T.BLOCKS) else 0
        editing = any(e - .1 <= t < e + .75 for e in (T.EDIT_A, T.EDIT_B))
        panel(first, count, res, T.angle_text(t)).draw(
            layer, typed, alpha, shift, "ANGLE" if i == len(T.BLOCKS) - 1 else None, editing)


def titles(layer, t, res):
    for a, b, lines in T.CAPTIONS:
        alpha = float(T.ease(a, a + .25, t) * (1 - T.ease(b - .25, b, t)))
        if alpha > 0:
            for i, line in enumerate(lines):
                words(layer, line, 1580 + 96 * i, 92 if line == "137.5°" else 60, alpha, res)
    alpha = float(T.ease(T.HERO + .2, T.HERO + .6, t) * (1 - T.ease(T.FALL - .1, T.FALL + .25, t)))
    if alpha > 0:
        words(layer, T.NAME, 1370, 78, alpha, res)
        words(layer, T.INVITE, 1470, 46, alpha, res, "segoeui.ttf", (255, 205, 120))


def frame(t, res=1.0, ss=2, detail=1.0):
    if t < T.LIFT:
        return editor.pressing(t, res)
    if t >= T.BACK:                           # the code is home; the camera returns to Run
        return editor.returning(t, res)
    keep = crumble(t, res, ss, detail) if t > T.FALL else None
    glow = 1 + .28 * float(T.ease(18.2, 19.3, t) - T.ease(19.6, 21.2, t))
    img = look.render(T.angle(t), cool=T.cool(t), grow=T.growth(t), res=res, ss=ss, detail=detail,
                      gain=glow, keep=keep, grain=int(t * 60),
                      lit=standing(res, ss, detail) if t > T.FALL else None, **T.camera(t))
    px = np.asarray(img).astype(np.float32)
    if t < T.LIFT + .5:                       # editor fades to dusk
        k = float(1 - T.ease(T.LIFT, T.LIFT + .5, t))
        px = px * (1 - k) + np.asarray(editor.blank(res)).astype(np.float32) * k
    if t > 22.95:                             # dusk fades back to the editor
        k = float(T.ease(22.95, 23.5, t))
        px = px * (1 - k) + np.asarray(editor.blank(res)).astype(np.float32) * k
    pollen(px, t, res)
    if t < 3.2:
        lift_off(px, t, res)
        k = float(1 - T.ease(T.LIFT - .02, T.LIFT + .13, t))   # recorded text melts into the flying text
        if k > 0:
            px = px * (1 - k) + np.asarray(editor.picture(res)).astype(np.float32) * k
    seeds_in_flight(px, t, res)
    parts_in_flight(px, t, res)
    if t > T.FALL:
        fall_back(px, t, res, ss, detail)
        k = float(T.ease(23.5, 23.64, t))     # settle exactly on the recording
        if k > 0:
            px = px * (1 - k) + np.asarray(editor.returning(T.BACK, res)).astype(np.float32) * k
    img = Image.fromarray(np.clip(px, 0, 255).astype(np.uint8)).convert("RGBA")
    layer = Image.new("RGBA", img.size)
    code(layer, t, res)
    titles(layer, t, res)
    return Image.alpha_composite(img, layer).convert("RGB")
