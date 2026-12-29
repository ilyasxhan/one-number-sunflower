"""Turn the shapes from sunflower.py into one coloured, text-mapped mesh."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sunflower as sf

SOURCE = Path(sf.__file__).read_text(encoding="utf-8")
CONSOLAS = "C:/Windows/Fonts/consolab.ttf"
COLS, ROWS = 64, 64          # characters in the text texture
CELL_W, CELL_H = 20, 38      # texels per character
LINE = 0.060                 # height of one line of code, in flower units
CHAR = LINE * CELL_W / CELL_H
DISC, PETAL, SEED, GREEN = 0, 1, 2, 3


def text_texture():
    words = " ".join(SOURCE.split())
    text = (words + " ") * (COLS * ROWS // len(words) + 1)
    img = Image.new("L", (COLS * CELL_W, ROWS * CELL_H))
    pen = ImageDraw.Draw(img)
    font = ImageFont.truetype(CONSOLAS, 36)
    for r in range(ROWS):
        for c in range(COLS):
            pen.text((c * CELL_W + CELL_W / 2, r * CELL_H + CELL_H / 2),
                     text[r * COLS + c], 255, font, anchor="mm")
    solid = [i for i in range(COLS * ROWS) if text[i].isalnum()]
    return np.asarray(img, np.float32) / 255, np.array(solid)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ramp(x, stops, colors):
    colors = np.array(colors, float)
    return np.stack([np.interp(x, stops, colors[:, c]) for c in range(3)], -1)


def grid_normals(p):
    du, dv = np.gradient(p, axis=0), np.gradient(p, axis=1)
    n = np.cross(du, dv)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def grid_faces(rows, cols):
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                           np.stack([a, c, d], -1).reshape(-1, 3)])


class Mesh:
    def __init__(self):
        self.p, self.a, self.f, self.n = [], [], [], 0

    def add(self, p, normal, color, uv, material, faces):
        flat = lambda v, w: np.broadcast_to(v, p.shape[:-1] + (w,)).reshape(-1, w)
        mat = np.full((p[..., 0].size, 1), material)
        self.p.append(p.reshape(-1, 3))
        self.a.append(np.hstack([flat(normal, 3), flat(color, 3), flat(uv, 2), mat,
                                 p.reshape(-1, 3)]))
        self.f.append(faces + self.n)
        self.n += p[..., 0].size

    def arrays(self):
        return (np.concatenate(self.p).astype(np.float32),
                np.concatenate(self.a).astype(np.float32),
                np.concatenate(self.f).astype(np.int32))


def head_rotation(yaw=16, pitch=-9):
    y, x = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    return ry @ rx


def sheet_uv(p, line_offset, mirror=False):
    """Code runs along the sheet; lines stack across it."""
    mid = p[:, p.shape[1] // 2]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
    across = np.linalg.norm(p - mid[:, None], axis=-1)
    across *= np.sign(np.linspace(-1, 1, p.shape[1]))[None]
    v = across / LINE * (1 if mirror else -1) + line_offset
    return np.stack([np.broadcast_to(along[:, None] / CHAR, v.shape), v], -1)


class Growth:
    """How far each part has grown: 0 is absent, 1 is complete."""
    def __init__(self, seeds=1.0, petals=1.0, stem=1.0, leaves=1.0, yaw=16.0, spin=0.0):
        self.seeds = np.broadcast_to(np.asarray(seeds, float), sf.SEEDS)
        self.petals = np.broadcast_to(np.asarray(petals, float), sf.PETALS)
        self.leaves = np.broadcast_to(np.asarray(leaves, float), sf.LEAVES)
        self.stem, self.yaw, self.spin = stem, yaw, spin

    def rotation(self):
        a = np.radians(self.spin)
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        return head_rotation(self.yaw) @ turn


def seed_cells(solid):
    return solid[(np.arange(sf.SEEDS) * 5) % len(solid)]


def seed_points(angle, grow):
    old, sf.ANGLE = sf.ANGLE, angle
    try:
        return sf.seeds() @ grow.rotation().T
    finally:
        sf.ANGLE = old


def unfold(p, a, o):
    """Open a petal from a small folded bud. a is its direction."""
    if o >= 1:
        return p
    ca, sa = np.cos(a), np.sin(a)
    rho = p[..., 0] * ca + p[..., 1] * sa - 0.90
    side = -p[..., 0] * sa + p[..., 1] * ca
    z = p[..., 2] + 0.12
    f, size = (1 - o) * 1.75, 0.10 + 0.90 * o
    rho, z = (rho * np.cos(f) - z * np.sin(f)) * size, (rho * np.sin(f) + z * np.cos(f)) * size
    rho, side = rho + 0.90, side * size * (0.45 + 0.55 * o)
    return np.stack([rho * ca - side * sa, rho * sa + side * ca, z - 0.12], -1)


def build(angle, solid, grow=None, detail=1.0):
    grow = grow or Growth()
    old, sf.ANGLE = sf.ANGLE, angle
    try:
        m, R = Mesh(), grow.rotation()
        rows, cols = int(84 * detail), int(31 * detail) | 1
        s = np.linspace(0, 1, rows)[:, None]
        w = np.linspace(-1, 1, cols)[None]
        faces = grid_faces(rows, cols)
        for k in range(sf.PETALS):
            if grow.petals[k] <= 0:
                continue
            p = sf.petal(k, rows, cols)
            veins = 0.0075 * np.cos(w * np.pi * 5) * np.sin(np.pi * s) ** 0.6
            p = p + grid_normals(p) * veins[..., None]
            uv = sheet_uv(p, 11.5 * k + 3)
            p = unfold(p, sf.turn(sf.SEEDS + k), grow.petals[k]) @ R.T
            tone = 1 + 0.07 * np.sin(11 * k + 1)
            col = ramp(np.broadcast_to(s, (rows, cols)), [0, 0.22, 0.6, 1],
                       [[.62, .13, .008], [.95, .34, .012], [1, .50, .022], [1, .62, .06]])
            col = col * tone * (1 - 0.10 * np.abs(w)[..., None] ** 3)
            m.add(p, grid_normals(p), col, uv, PETAL, faces)

        on = np.flatnonzero(grow.seeds > 0)
        if len(on):
            # Dark bed under the seeds, as wide as the seeds that have landed
            reach = 1.03 * np.sqrt((on.max() + 1) / sf.SEEDS)
            a = np.linspace(0, 2 * np.pi, 73)[None]
            r = np.linspace(0, reach, 24)[:, None]
            bed = np.stack([r * np.cos(a), r * np.sin(a), 0.28 * (1 - r**2) - 0.022 + 0 * a], -1) @ R.T
            m.add(bed, grid_normals(bed), [.016, .008, .006], [0, 0], DISC, grid_faces(24, 73))

            # One small dome per seed, each carrying one character
            c = sf.seeds()[on]
            g = grow.seeds[on]
            q = np.hypot(c[:, 0], c[:, 1])
            size = (0.0335 + 0.003 * smooth(0.7, 1, q)) * g
            tall = (0.026 + 0.034 * smooth(0.72, 1, q) - 0.012 * smooth(0.3, 0, q)) * g
            nr, na = 6, 13
            t = np.linspace(0, np.pi / 2, nr)[:, None]
            a = np.linspace(0, 2 * np.pi, na)[None]
            lx, ly, lz = np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t) + 0 * a
            e = lambda v: v[:, None, None]
            p = np.stack([e(c[:, 0]) + e(size) * lx, e(c[:, 1]) + e(size) * ly,
                          e(c[:, 2]) - 0.02 + e(tall) * lz], -1)
            n = np.stack([lx / e(size), ly / e(size), lz / e(tall)], -1)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            col = ramp(q, [0, .22, .42, .72, .9, 1],
                       [[.34, .36, .07], [.30, .22, .05], [.15, .060, .020],
                        [.20, .075, .020], [.62, .24, .030], [.85, .38, .035]])
            col = col * (1 + 0.12 * np.sin(on * 12.9))[:, None]
            cell = seed_cells(solid)[on]
            u = e(cell % COLS + 0.5) + np.clip(lx * 0.95, -0.5, 0.5)
            v = e(cell // COLS + 0.5) - np.clip(ly * 0.62, -0.5, 0.5)
            one = grid_faces(nr, na)
            faces = (one[None] + (np.arange(len(on)) * nr * na)[:, None, None]).reshape(-1, 3)
            m.add(p @ R.T, n @ R.T, col[:, None, None], np.stack([u, v], -1), SEED, faces)

        if grow.stem > 0:
            rows, cols = 90, 20
            p = sf.stem(rows, cols)
            at = np.linspace((1 - grow.stem) * (rows - 1), rows - 1, rows)
            lo = np.minimum(at.astype(int), rows - 2)
            mixv = (at - lo)[:, None, None]
            p = p[lo] * (1 - mixv) + p[lo + 1] * mixv
            uv = np.stack([np.broadcast_to((at / (rows - 1) * 4.7 / CHAR)[:, None], (rows, cols)),
                           np.broadcast_to(np.linspace(0, 9, cols)[None], (rows, cols))], -1)
            m.add(p, grid_normals(p), [.095, .23, .045], uv, GREEN, grid_faces(rows, cols))
        rows, cols = int(70 * detail), int(33 * detail) | 1
        s = np.linspace(0, 1, rows)[:, None]
        w = np.linspace(-1, 1, cols)[None]
        for k in range(sf.LEAVES):
            if grow.leaves[k] <= 0:
                continue
            p = sf.leaf(k, rows, cols)
            ribs = 0.012 * np.cos((s * 9 - np.abs(w) * 2.2) * 2 * np.pi) * (1 - np.abs(w)) ** 0.5
            p = p + grid_normals(p) * ribs[..., None]
            uv = sheet_uv(p, 17 * k + 5)
            root = p[:1, cols // 2:cols // 2 + 1]
            p = root + (p - root) * grow.leaves[k]
            mid = np.exp(-(w / 0.05) ** 2) * np.ones_like(s)
            col = np.array([.060, .20, .040]) * (1 + 1.1 * mid[..., None])
            m.add(p, grid_normals(p), col, uv, GREEN, grid_faces(rows, cols))
        return m.arrays() if m.p else None
    finally:
        sf.ANGLE = old
