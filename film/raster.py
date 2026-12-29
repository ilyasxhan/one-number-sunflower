"""A small triangle renderer. Every array is float32 unless noted."""
import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True, cache=True)
def raster(sx, sy, iz, faces, W, H):
    """Return (depth, face, wj, wk): 1/distance (0 where empty), winning triangle, position in it."""
    depth = np.zeros((H, W), np.float32)
    face = np.empty((H, W), np.int32)
    bj = np.empty((H, W), np.float32)
    bk = np.empty((H, W), np.float32)
    bands = 24
    step = (H + bands - 1) // bands
    for b in prange(bands):
        y0b, y1b = b * step, min(H, (b + 1) * step)
        for f in range(faces.shape[0]):
            i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
            ylo, yhi = min(sy[i], sy[j], sy[k]), max(sy[i], sy[j], sy[k])
            if yhi < y0b or ylo >= y1b:
                continue
            xlo, xhi = min(sx[i], sx[j], sx[k]), max(sx[i], sx[j], sx[k])
            if xhi < 0 or xlo >= W:
                continue
            area = (sx[j]-sx[i])*(sy[k]-sy[i]) - (sx[k]-sx[i])*(sy[j]-sy[i])
            if abs(area) < 1e-9:
                continue
            inv = 1 / area
            for y in range(max(y0b, int(np.floor(ylo))), min(y1b, int(np.ceil(yhi)) + 1)):
                py = y + 0.5
                for x in range(max(0, int(np.floor(xlo))), min(W, int(np.ceil(xhi)) + 1)):
                    px = x + 0.5
                    wj = ((px-sx[i])*(sy[k]-sy[i]) - (sx[k]-sx[i])*(py-sy[i])) * inv
                    wk = ((sx[j]-sx[i])*(py-sy[i]) - (px-sx[i])*(sy[j]-sy[i])) * inv
                    wi = 1 - wj - wk
                    if wi < -1e-5 or wj < -1e-5 or wk < -1e-5:
                        continue
                    d = wi*iz[i] + wj*iz[j] + wk*iz[k]
                    if d > depth[y, x]:
                        depth[y, x], face[y, x], bj[y, x], bk[y, x] = d, f, wj, wk
    return depth, face, bj, bk


@njit(parallel=True, fastmath=True, cache=True)
def finish(img, vig, gain, noise):
    """Vignette, filmic tone, gamma and grain, straight to 8 bits."""
    H, W = img.shape[:2]
    out = np.empty((H, W, 3), np.uint8)
    for y in prange(H):
        for x in range(W):
            for c in range(3):
                v = img[y, x, c] * vig[y, x, 0] * gain
                v = min(max(v * (2.51*v + .03) / (v * (2.43*v + .59) + .14), 0.0), 1.0) ** (1 / 2.2)
                out[y, x, c] = int(min(max(v + noise[y, x, 0], 0.0), 1.0) * 255 + .5)
    return out


@njit(fastmath=True, inline="always")
def sample(tex, u, v):
    """Bilinear lookup that repeats. u, v are in texels."""
    h, w = tex.shape
    u -= 0.5
    v -= 0.5
    iu, iv = int(np.floor(u)), int(np.floor(v))
    fu, fv = u - iu, v - iv
    a, b = iu % w, (iu + 1) % w
    c, d = iv % h, (iv + 1) % h
    return ((tex[c, a]*(1-fu) + tex[c, b]*fu)*(1-fv)
            + (tex[d, a]*(1-fu) + tex[d, b]*fu)*fv)


@njit(parallel=True, fastmath=True, cache=True)
def shade(depth, face, bj, bk, iz, attr, faces, ss, aos, cut, tex, cell_w, cell_h, shadow, smin, smax, LB, lscale,
          eye, key, sky, ground, rim, text_low):
    """Light each sample and average ss*ss of them. attr = normal3 color3 uv2 material1 position3."""
    H, W = depth.shape[0] // ss, depth.shape[1] // ss
    S, A = shadow.shape[0], attr.shape[1]
    out = np.zeros((H, W, 3), np.float32)
    cover = np.zeros((H, W, 1), np.float32)
    share = 1.0 / (ss * ss)
    L = LB[2]
    for yy0 in prange(H):
        q = np.empty(A, np.float32)
        for sub in range(W * ss * ss):
            y, x = yy0 * ss + sub // (W * ss), sub % (W * ss)
            if depth[y, x] <= 0:
                continue
            f, wj, wk = face[y, x], bj[y, x], bk[y, x]
            i0, i1, i2 = faces[f, 0], faces[f, 1], faces[f, 2]
            c0, c1, c2 = (1-wj-wk)*iz[i0]/depth[y, x], wj*iz[i1]/depth[y, x], wk*iz[i2]/depth[y, x]
            for a in range(A):
                q[a] = c0*attr[i0, a] + c1*attr[i1, a] + c2*attr[i2, a]
            # Contact shading, smoothly read from its smaller map
            fy, fx = min(max((y + .5)/cut - .5, 0.0), aos.shape[0] - 1.001), min(max((x + .5)/cut - .5, 0.0), aos.shape[1] - 1.001)
            iy, ix = int(fy), int(fx)
            fy, fx = fy - iy, fx - ix
            ao = ((aos[iy, ix]*(1-fx) + aos[iy, ix+1]*fx)*(1-fy) + (aos[iy+1, ix]*(1-fx) + aos[iy+1, ix+1]*fx)*fy)
            m = int(q[8] + 0.5)
            nx, ny, nz = q[0], q[1], q[2]
            n = np.sqrt(nx*nx + ny*ny + nz*nz) + 1e-9
            nx, ny, nz = nx/n, ny/n, nz/n
            vx, vy, vz = eye[0]-q[9], eye[1]-q[10], eye[2]-q[11]
            n = np.sqrt(vx*vx + vy*vy + vz*vz)
            vx, vy, vz = vx/n, vy/n, vz/n
            ndv = nx*vx + ny*vy + nz*vz
            if ndv < 0:
                nx, ny, nz, ndv = -nx, -ny, -nz, -ndv
            ndl = nx*L[0] + ny*L[1] + nz*L[2]
            lx = (q[9]*LB[0, 0] + q[10]*LB[0, 1] + q[11]*LB[0, 2]) * lscale + S/2
            ly = (q[9]*LB[1, 0] + q[10]*LB[1, 1] + q[11]*LB[1, 2]) * lscale + S/2
            lz = q[9]*L[0] + q[10]*L[1] + q[11]*L[2] + 20.0
            lit, cnt = 0.0, 0
            bias = 0.022 + 0.03*(1 - max(ndl, 0.0))
            mx, my = int(lx), int(ly)
            if 8 <= mx < S - 8 and 8 <= my < S - 8 and smax[my, mx] < lz + bias:
                lit = 1.0                    # everything nearby is lit
            elif 8 <= mx < S - 8 and 8 <= my < S - 8 and smin[my, mx] >= lz + bias:
                lit = 0.0                    # everything nearby is in shadow
            else:
                for a in range(-3, 4):
                    for b in range(-3, 4):
                        xx, yy = int(lx + a*2.2), int(ly + b*2.2)
                        cnt += 1
                        if xx < 0 or yy < 0 or xx >= S or yy >= S or shadow[yy, xx] < lz + bias:
                            lit += 1
                lit /= cnt
            t = 1.0
            if m != 0:
                t = sample(tex, q[6]*cell_w, q[7]*cell_h)
            trans = 0.62 if m == 1 else (0.35 if m == 3 else 0.0)
            low = text_low[m]
            tf = low + (1.18 - low)*t if m != 0 else 1.0
            front = max((ndl + 0.12)/1.12, 0.0) * lit
            back = max(-ndl, 0.0) * trans * (0.35 + 0.65*lit)
            hx, hy, hz = L[0]+vx, L[1]+vy, L[2]+vz
            n = np.sqrt(hx*hx + hy*hy + hz*hz) + 1e-9
            ndh = max((nx*hx + ny*hy + nz*hz)/n, 0.0)
            gloss = 0.0 if m == 0 else (0.05 if m == 1 else (0.14 if m == 2 else 0.10))
            sp = gloss * ndh**28 * lit
            fres = (1 - min(ndv, 1.0))**3 * max(0.25 + 0.75*nx, 0.0) * (0.0 if m == 0 else (0.35 if m == 1 else 0.22))
            up = 0.5 + 0.5*ny
            for c in range(3):
                alb = q[3 + c]
                amb = (ground[c]*(1-up) + sky[c]*up) * ao
                v = alb*tf*(key[c]*front + amb) + alb*np.sqrt(alb)*tf*key[c]*back
                v += tf*(key[c]*sp + rim[c]*fres*ao)
                out[yy0, x // ss, c] += v * share
            cover[yy0, x // ss, 0] += share
    return out, cover
