"""Flying characters and points of light, drawn straight onto the picture."""
import numpy as np
from numba import njit


@njit(fastmath=True, cache=True)
def characters(img, tex, cw, ch, cols, cell, x, y, size, rgb, alpha):
    H, W = img.shape[:2]
    for i in range(len(x)):
        if alpha[i] <= 0.003 or size[i] < 0.5:
            continue
        h, w = size[i], size[i] * cw / ch
        c0, r0 = (cell[i] % cols) * cw, (cell[i] // cols) * ch
        for py in range(max(0, int(y[i] - h/2)), min(H, int(y[i] + h/2) + 1)):
            for px in range(max(0, int(x[i] - w/2)), min(W, int(x[i] + w/2) + 1)):
                u, v = (px + .5 - x[i]) / w + .5, (py + .5 - y[i]) / h + .5
                if u <= 0 or v <= 0 or u >= 1 or v >= 1:
                    continue
                fu, fv = min(max(u*cw - .5, 0), cw - 1.001), min(max(v*ch - .5, 0), ch - 1.001)
                a, b = int(fu), int(fv)
                fu, fv = fu - a, fv - b
                a, b = a + c0, b + r0
                k = ((tex[b, a]*(1-fu) + tex[b, a+1]*fu)*(1-fv)
                     + (tex[b+1, a]*(1-fu) + tex[b+1, a+1]*fu)*fv) * alpha[i]
                for c in range(3):
                    img[py, px, c] += (rgb[i, c] - img[py, px, c]) * k


@njit(fastmath=True, cache=True)
def lights(img, x, y, radius, rgb, power):
    H, W = img.shape[:2]
    for i in range(len(x)):
        r = radius[i] * 3
        if power[i] <= 0.003:
            continue
        for py in range(max(0, int(y[i]-r)), min(H, int(y[i]+r) + 1)):
            for px in range(max(0, int(x[i]-r)), min(W, int(x[i]+r) + 1)):
                d = ((px-x[i])**2 + (py-y[i])**2) / radius[i]**2
                k = np.exp(-d*1.6) * power[i]
                for c in range(3):
                    img[py, px, c] = min(255.0, img[py, px, c] + rgb[i, c]*k)
