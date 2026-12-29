"""The second integral-equation code of the article.  It was written separately and shares no routine with the main solvers.

It uses the same type of basis functions, but no symmetry of the surface and no interpolation: the spectral sum is taken directly
over all harmonics up to C per period.  Either the tail is extrapolated in the matrix (extrapolate=True) or the results of two
cutoffs are extrapolated (two_cutoffs).  It is slow and serves only as a check.  exp(-i omega t), lengths in wavelengths.

    square(kind, n, p, h, eps, (w1, w2), ...)    kind: 'cell', 'checkerboard', 'stripes_x', 'stripes_y'; widths in wavelengths
    circular(n, p, h, eps, d1, d2, ...)          n = 0: uniform array; diameters divided by the period
"""

import numpy as np
from scipy.linalg import solve
from scipy.special import jv

pi = np.pi


def layer(kx, ky, er, h):
    q = kx * kx + ky * ky
    g = np.sqrt(1 - q + 0j)
    b = np.sqrt(er - q + 0j)
    c = 1j / np.tan(2 * pi * b * h)
    te = 1 / (g + b * c)
    tm = 1 / (1 / g + er / b * c)
    q = np.where(q < 1e-24, 1, q)
    cx, cy = kx / np.sqrt(q), ky / np.sqrt(q)
    z = (kx * kx + ky * ky) < 1e-24
    cx = np.where(z, 1, cx)
    cy = np.where(z, 0, cy)
    return tm * cx * cx + te * cy * cy, (tm - te) * cx * cy, tm * cy * cy + te * cx * cx, g


def _square_transform(k, w, L, kind):
    z = pi * w * k
    if kind == 'U':  # second kind, zero at the edges
        z = np.where(abs(z) < 1e-9, 1e-9, z)
        return np.array([(-1j) ** m * (m + 1) * jv(m + 1, z) / z for m in range(L)]) * pi * w / 2
    return np.array([(-1j) ** m * jv(m, z) for m in range(L)]) * pi * w / 2  # first kind, singular at the edges


def square(kind, n, p, h, eps, w, theta_deg=0.0, polarization='TM', L=4, C=20, C1=None):
    """Specular reflection coefficient and total reflected power.  With C1 the tail is extrapolated from C1 and C in the matrix."""
    if kind == 'cell':
        Tx = Ty = p
        patches = [(0, 0, w[0])]
    else:
        t = np.arange(2 * n)
        Tx = 2 * n * p if kind != 'stripes_y' else p
        Ty = 2 * n * p if kind != 'stripes_x' else p
        X = t if kind != 'stripes_y' else [0]
        Y = t if kind != 'stripes_x' else [0]
        patches = [(i * p, j * p, w[((i // n) + (j // n)) % 2]) for i in X for j in Y]
    s = np.sin(np.radians(theta_deg))
    Mx, My = int(round(C * Tx / p)), int(round(C * Ty / p))
    m = np.arange(-Mx, Mx + 1)
    l = np.arange(-My, My + 1)
    kx = s + m / Tx
    ky = l / Ty
    ws = sorted({a[2] for a in patches})
    fU = {v: _square_transform(kx, v, L, 'U') for v in ws}
    fT = {v: _square_transform(kx, v, L, 'T') for v in ws}
    gU = {v: _square_transform(ky, v, L, 'U') for v in ws}
    gT = {v: _square_transform(ky, v, L, 'T') for v in ws}
    N = len(patches) * 2 * L * L
    H = N // 2
    Z = np.zeros((N, N), complex)
    A = Tx * Ty
    orders = {}
    ex = np.array([np.exp(-2j * pi * ky * y) for _, y, _ in patches])
    if C1:
        inner = (abs(m)[:, None] <= C1 * Tx / p + 1e-9) & (abs(l)[None, :] <= C1 * Ty / p + 1e-9)
    step = max(1, int(4e8 / 16 / N / len(l)))
    for b in range(0, len(m), step):
        ii = np.arange(b, min(b + step, len(m)))
        KX, KY = np.meshgrid(kx[ii], ky, indexing='ij')
        xx, xy, yy, g = layer(KX.ravel(), KY.ravel(), eps, h)
        W = np.where(inner[ii].ravel(), 1.0, 1 / (1 - C1 / C)) if C1 else 1.0
        Bx = np.zeros((H, len(ii) * len(l)), complex)
        By = np.zeros_like(Bx)
        for c, (x0, y0, v) in enumerate(patches):
            fx = np.exp(-2j * pi * kx[ii] * x0)
            fy = ex[c]
            q = slice(c * L * L, (c + 1) * L * L)
            Bx[q] = np.einsum('ai,bj->abij', fU[v][:, ii] * fx, gT[v] * fy).reshape(L * L, -1)
            By[q] = np.einsum('ai,bj->abij', fT[v][:, ii] * fx, gU[v] * fy).reshape(L * L, -1)
        Z[:H, :H] += (Bx.conj() * xx * W) @ Bx.T
        Z[:H, H:] += (Bx.conj() * xy * W) @ By.T
        Z[H:, H:] += (By.conj() * yy * W) @ By.T
        Z[H:, :H] += (By.conj() * xy * W) @ Bx.T
        for t in np.flatnonzero((KX**2 + KY**2).ravel() < 1):
            orders[(m[ii[t // len(l)]], l[t % len(l)])] = (Bx[:, t], By[:, t], xx[t], xy[t], yy[t], g[t].real, KX.ravel()[t], KY.ravel()[t])
    Z /= A
    bx, by, xx, xy, yy, g0, _, _ = orders[(0, 0)]
    te = polarization == 'TE'
    Yi = g0 if te else 1 / g0
    E0 = 2 * Yi * (yy if te else xx)
    I = solve(Z, np.concatenate([bx.conj() * (not te), by.conj() * te]) * E0)
    total = 0
    for key, (bx, by, xx, xy, yy, g, a, b) in orders.items():
        jx, jy = bx @ I[:H] / A, by @ I[H:] / A
        e = np.array([-(xx * jx + xy * jy), -(xy * jx + yy * jy)])
        if key == (0, 0):
            e[int(te)] += E0 - 1
            R = e[int(te)]
        r = np.hypot(a, b)
        c, d = (a / r, b / r) if r > 1e-12 else (1, 0)
        total += (abs(c * e[0] + d * e[1]) ** 2 / g + abs(-d * e[0] + c * e[1]) ** 2 * g) / Yi
    return R, total


def two_cutoffs(*args, C=(16, 24), **kw):
    """The leading cutoff error is proportional to 1/C and is removed with two solutions."""
    r = [square(*args, C=c, **kw)[0] for c in C]
    q = C[0] / C[1]
    return (r[1] - q * r[0]) / (1 - q)


def _circular_transforms(kx, ky, r, M, N):
    k = np.hypot(kx, ky)
    f = np.arctan2(ky, kx)
    z = np.maximum(2 * pi * k * r, 1e-7)
    o = []
    for m in range(M + 1):
        for c in (np.cos,) if m == 0 else (np.cos, np.sin):
            for n in range(N):
                o.append(jv(m + 2 * n + 1.5, z) / z**1.5 * c(m * f) * (2 * m + 4 * n + 3))
    o = np.array(o)
    s = 0 * o
    return np.concatenate([o, s, -ky * r * o * 6]), np.concatenate([s, o, kx * r * o * 6])


def circular(n, p, h, eps, d1, d2=None, M=3, N=2, C=24, C1=16):
    """Circular patches; M: azimuthal orders, N: radial functions.  Specular reflection coefficient and total reflected power."""
    if n == 0:
        T = p
        patches = [(0, 0, d1 * p / 2)]
    else:
        T = 2 * n * p
        patches = [(i * p, j * p, (d1, d2)[((i // n) + (j // n)) % 2] * p / 2) for i in range(2 * n) for j in range(2 * n)]
    K = int(round(C * T / p))
    m = np.arange(-K, K + 1)
    q = C1 / C
    inner = abs(m) <= C1 * T / p + 1e-9
    Nb = 3 * (1 + 2 * M) * N
    D = Nb * len(patches)
    Z = np.zeros((D, D), complex)
    A = T * T
    orders = {}
    step = max(1, int(4e8 / 16 / D / len(m) / 2))
    rs = sorted({a[2] for a in patches})
    for b in range(0, len(m), step):
        ii = np.arange(b, min(b + step, len(m)))
        X, Y = [u.ravel() for u in np.meshgrid(m[ii] / T, m / T, indexing='ij')]
        xx, xy, yy, g = layer(X, Y, eps, h)
        W = np.where((inner[ii][:, None] & inner[None, :]).ravel(), 1.0, 1 / (1 - q))
        t = {r: _circular_transforms(X, Y, r, M, N) for r in rs}
        Bx = np.empty((D, len(X)), complex)
        By = np.empty_like(Bx)
        for c, (x0, y0, r) in enumerate(patches):
            e = np.exp(-2j * pi * (X * x0 + Y * y0))
            Bx[c * Nb : (c + 1) * Nb] = t[r][0] * e
            By[c * Nb : (c + 1) * Nb] = t[r][1] * e
        Z += (Bx.conj() * (xx * W)) @ Bx.T + (Bx.conj() * (xy * W)) @ By.T + (By.conj() * (xy * W)) @ Bx.T + (By.conj() * (yy * W)) @ By.T
        for u in np.flatnonzero(X * X + Y * Y < 1):
            orders[(round(X[u] * T), round(Y[u] * T))] = (Bx[:, u].copy(), By[:, u].copy(), xx[u], xy[u], yy[u], g[u].real, X[u], Y[u])
    Z /= A
    bx, by, xx = orders[(0, 0)][:3]
    E0 = 2 * xx
    I = solve(Z + 1e-13 * np.trace(abs(Z)) / D * np.eye(D), bx.conj() * E0)
    total = 0
    for key, (bx, by, xx, xy, yy, g, a, b) in orders.items():
        jx, jy = bx @ I / A, by @ I / A
        e = np.array([-(xx * jx + xy * jy), -(xy * jx + yy * jy)])
        if key == (0, 0):
            e[0] += E0 - 1
            R = e[0]
        r = np.hypot(a, b)
        c, d = (a / r, b / r) if r > 1e-12 else (1, 0)
        total += abs(c * e[0] + d * e[1]) ** 2 / g + abs(-d * e[0] + c * e[1]) ** 2 * g
    return R, total
