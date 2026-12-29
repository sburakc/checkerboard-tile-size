"""Current of every patch and Floquet harmonics of the scattered field for one lossless or lossy surface (data of figure 1).

Uses the routines of second_code.py.  About one minute for n = 4.

    python code/surface_field.py             recomputes data/figure1_surface.npz of the article and prints the difference
"""

import os
import sys

import numpy as np
from scipy.linalg import solve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from second_code import _square_transform as F, layer, pi


def surface_field(p, h, eps, w, n, L=4, C=20, block=24):
    """w: the two widths in wavelengths.  Returns the current coefficients (Jx then Jy, patch by patch, L x L each) and the
    harmonics |m|, |l| <= 6 n of the scattered field just above the patches; E is relative to the incident field."""
    T = 2 * n * p
    M = int(C * T / p)
    m = np.arange(-M, M + 1)
    k = m / T
    t = np.arange(2 * n)
    patches = [(i * p, j * p, w[((i // n) + (j // n)) % 2]) for i in t for j in t]
    fU = {v: F(k, v, L, 'U') for v in w}
    fT = {v: F(k, v, L, 'T') for v in w}
    e = lambda x: np.exp(-2j * pi * k * x)
    N = len(patches) * 2 * L * L
    H = N // 2
    Z = np.zeros((N, N), complex)

    def basis(ii):
        Bx = np.concatenate([np.einsum('ai,bj->abij', fU[v][:, ii] * e(x)[ii], fT[v] * e(y)).reshape(L * L, -1) for x, y, v in patches])
        return Bx, np.concatenate(
            [np.einsum('ai,bj->abij', fT[v][:, ii] * e(x)[ii], fU[v] * e(y)).reshape(L * L, -1) for x, y, v in patches]
        )

    for b in range(0, len(m), block):
        ii = np.arange(b, min(b + block, len(m)))
        X, Y = [u.ravel() for u in np.meshgrid(k[ii], k, indexing='ij')]
        xx, xy, yy, _ = layer(X, Y, eps, h)
        W = np.where((abs(X) <= 2 * M / 3 / T + 1e-9) & (abs(Y) <= 2 * M / 3 / T + 1e-9), 1.0, 3.0)
        Bx, By = basis(ii)
        Z[:H, :H] += (Bx.conj() * xx * W) @ Bx.T
        Z[:H, H:] += (Bx.conj() * xy * W) @ By.T
        Z[H:, H:] += (By.conj() * yy * W) @ By.T
        Z[H:, :H] += (By.conj() * xy * W) @ Bx.T
        if M in ii:
            i0 = list(ii).index(M) * len(m) + M
            bx0 = Bx[:, i0].copy()
            xx0 = xx[i0]
    Z /= T * T
    I = solve(Z, np.concatenate([bx0.conj() * 2 * xx0, np.zeros(H)]))
    K = 6 * n
    s = np.arange(M - K, M + K + 1)
    Bx, By = basis(s)
    jx = np.tensordot(I[:H], Bx.reshape(H, len(s), len(m))[:, :, s], 1) / T**2
    jy = np.tensordot(I[H:], By.reshape(H, len(s), len(m))[:, :, s], 1) / T**2
    X, Y = np.meshgrid(k[s], k[s], indexing='ij')
    xx, xy, yy, g = [u.reshape(X.shape) for u in layer(X.ravel(), Y.ravel(), eps, h)]
    ex = -(xx * jx + xy * jy)
    ey = -(xy * jx + yy * jy)
    ex[K, K] += 2 * xx0 - 1
    ez = -(X * ex + Y * ey) / g
    return dict(wavenumber=k[s], Ex=ex, Ey=ey, Ez=ez, kz=g, current_coefficients=I, R=ex[K, K])


def patch_current(d, patch, u, v):
    """Surface current (Jx, Jy) inside a patch; -1 < u, v < 1 are the normalized coordinates.  d: figure1_surface.npz."""
    I = d['current_coefficients']
    L = int(round(np.sqrt(len(I) / 2 / (2 * int(d['n'])) ** 2)))
    H = len(I) // 2
    c = slice(patch * L * L, (patch + 1) * L * L)
    cx = I[:H][c].reshape(L, L)
    cy = I[H:][c].reshape(L, L)
    U = lambda m, t: np.sin((m + 1) * np.arccos(t))
    T = lambda m, t: np.cos(m * np.arccos(t)) / np.sqrt(1 - t * t)
    return sum(cx[i, j] * U(i, u) * T(j, v) for i in range(L) for j in range(L)), sum(
        cy[i, j] * T(i, u) * U(j, v) for i in range(L) for j in range(L)
    )


def field_magnitude(d, x, y, z):
    """|E| of the scattered field at the points (x, y, z > 0), relative to the incident field."""
    k = d['wavenumber']
    ax = np.exp(2j * pi * np.multiply.outer(x, k))
    ay = np.exp(2j * pi * np.multiply.outer(y, k))
    o = 0
    for c in ('Ex', 'Ey', 'Ez'):
        o = o + abs(np.einsum('pi,ij,pij,pj->p', ax, d[c], np.exp(2j * pi * np.multiply.outer(z, d['kz'])), ay, optimize=True)) ** 2
    return np.sqrt(o)


if __name__ == '__main__':
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'figure1_surface.npz'))
    q = surface_field(float(d['period']), float(d['thickness']), float(d['permittivity']), [float(x) for x in d['widths']], int(d['n']))
    print(
        'reduction %.2f dB; largest difference from the stored field %.1e'
        % (-20 * np.log10(abs(q['R'])), max(np.abs(q[c] - d[c]).max() for c in ('Ex', 'Ey', 'Ez')))
    )
