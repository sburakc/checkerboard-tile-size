"""Specular reflection of a checkerboard of circular metallic patches at normal incidence.

The same integral equation as square_solver.py with another basis: gradients and rotated gradients of weighted Zernike
functions up to the degree D (the article uses D = 9 with C = 144 harmonics per period).  The mirror symmetry and the
symmetry between x and y reduce the matrix, which is solved with GMRES.

Units and convention as in square_solver.py: lengths in wavelengths, exp(-i omega t).

    from circular_solver import checkerboard
    checkerboard(p=0.28, h=0.06, er=4.4, d1=0.45, d2=0.80, n=5)['reduction_dB']
"""

from functools import lru_cache
from math import pi

import numpy as np
from scipy import fft, special
from scipy.sparse.linalg import LinearOperator, gmres

CUTOFF = {5: 56, 7: 96, 9: 144, 11: 192}  # harmonics per period used in the article for each degree


def layer_admittance(r, p, h, eps):
    """TM and TE response of a current sheet on the grounded layer; r is the harmonic index (wavenumber times p)."""
    q = (r / p) ** 2
    g = np.sqrt(1 - q + 0j)
    b2 = eps - q
    b = np.sqrt(b2 + 0j)
    c = np.where(abs(b) < 1.0e-10, 1 / (2 * pi * h), b / np.tan(2 * pi * h * np.where(abs(b) < 1e-10, 1, b)))
    return g * b2 / (b2 + 1j * g * eps * c), 1 / (g + 1j * c)


def _roll(t):
    x = np.clip(2 * t - 1, 0, 1)
    return 1 - x**4 * (35 - 84 * x + 70 * x * x - 20 * x**3)


def tail_weight(t):
    """Smooth cutoff which also extrapolates the leading tail."""
    return 2 * _roll(t) - _roll(2 * t)


@lru_cache(None)
def modes(D, single_cell=False):
    """Rows: degree, rotated (0/1), azimuthal index, sine (0/1), parity in x, parity in y."""
    rows = []
    for d in range(1, D + 1):
        for rot in (0, 1):
            for m in range(d - 2 * rot, -1, -2):
                for sine in range(1 + int(m > 0)):
                    sx = (-1) ** (m + sine + rot)
                    sy = (-1) ** (sine + rot)
                    if not single_cell or (sx == -1 and sy == 1):
                        rows.append((d, rot, m, sine, sx, sy))
    return np.array(rows)


def _angular(x, y, r, D):
    den = np.where(r > 0, r, 1)
    c = np.where(r > 0, x / den, 1)
    s = y / den
    cs = [np.ones_like(r), c]
    sn = [np.zeros_like(r), s]
    for _ in range(2, D + 1):
        cs.append(cs[-1] * c - sn[-1] * s)
        sn.append(cs[-2] * s + sn[-1] * c)
    return cs, sn


def _bessel(z, D):
    small = z < max(1, D * 0.55)
    v = np.where(small, 1.0, z)
    j = [np.sin(v) / v]
    j.append((j[0] - np.cos(v)) / v)
    for d in range(1, D):
        j.append((2 * d + 1) * j[d] / v - j[d - 1])
    if small.any():
        for d in range(D + 1):
            j[d][small] = special.spherical_jn(d, z[small])
    return j


def transforms(r, f, D, harm, desc):
    """Longitudinal and transverse Fourier transforms of the basis functions of a disk with the diameter f p."""
    z = pi * r * f
    b = _bessel(z, D)
    L = np.empty((len(desc), len(r)))
    T = np.empty_like(L)
    for d in range(1, D + 1):
        jz = b[d] / np.where(z == 0, 1, z)
        if d == 1:
            jz[z == 0] = 1 / 3
        jl = (d + 1) * jz
        jt = b[d - 1] / d - jz
        for k in np.where(desc[:, 0] == d)[0]:
            _, rot, m, sine, _, _ = desc[k]
            factor = (-1) ** ((d - 1) // 2)
            if rot:
                L[k] = 0.0
                T[k] = b[d - 1] * harm[sine][m] * factor
            else:
                L[k] = factor * jl * harm[sine][m]
                T[k] = factor * jt * (m if sine else -m) * harm[1 - sine][m]
    return L, T


# ---------------------------------------------------------------- uniform array
@lru_cache(5)
def _cell_grid(D, C):
    i, j = np.indices((C, C)).reshape(2, -1)
    t = np.hypot(i, j)
    u = t < C
    r = t[u]
    x = i[u]
    y = j[u]
    return r, tail_weight(r / C) * np.where(x > 0, 2.0, 1) * np.where(y > 0, 2.0, 1), _angular(x, y, r, D)


def cell(p, h, er, d, loss_tangent=0.0, D=9, C=None):
    """Reflection coefficient of the uniform array of one cell; d is the patch diameter divided by the period."""
    eps = er * (1 + 1j * loss_tangent)
    r, w, harm = _cell_grid(D, C or CUTOFF[D])
    tm, te = layer_admittance(r, p, h, eps)
    s = tm[0]
    u, v = tm * w, te * w
    L, T = transforms(r, d, D, harm, modes(D, True))
    A = (L * u.real) @ L.T + (T * v.real) @ T.T + 1j * ((L * u.imag) @ L.T + (T * v.imag) @ T.T)
    b = L[:, 0]
    return complex(2 * s - 1 - s * (b @ np.linalg.solve(A, 2 * s * b)))


# ---------------------------------------------------------------- checkerboard
@lru_cache(3)
def _base(C):
    i, j = np.indices((C, C)).reshape(2, -1)
    u = np.hypot(i, j) < C
    return i[u], j[u]


def _phase(desc):
    return np.where(desc[:, 0] % 2, 1, -1j)


@lru_cache(12)
def _symmetry(n, D):
    """Independent unknowns of the checkerboard and their mirror images."""
    q = modes(D)
    B = len(q)
    rows = []
    for t in (0, 1):
        for i in range((n + 1) // 2):
            for j in range((n + 1) // 2):
                for k, (_, _, _, _, sx, sy) in enumerate(q):
                    if (i * 2 == n - 1 and sx != -1) or (j * 2 == n - 1 and sy != 1):
                        continue
                    rows.append((i + n * t, j, k + t * B))
    x, y, m = np.array(rows).T
    u = n - 1 - 2 * (x % n)
    v = n - 1 - 2 * y
    norm = np.sqrt((1 + (u > 0).astype(int)) * (1 + (v > 0).astype(int)))
    xs = -q[m % B, 4] * (u > 0)
    ys = q[m % B, 5] * (v > 0)
    return x, y, m, norm, [(x, y, 1.0 / norm), (x + u, y, xs / norm), (x, y + v, ys / norm), (x + u, y + v, xs * ys / norm)]


@lru_cache(4)
def _exchange(D):
    """Permutation and signs of the exchange of x and y."""
    q = modes(D)
    index = {tuple(row[:4]): i for i, row in enumerate(q)}
    idx = np.array([index[d, rot, m, s ^ (m % 2)] for d, rot, m, s, _, _ in q])
    sign = np.array([(-1) ** (m // 2 + (m % 2 == 0) * s + rot) for d, rot, m, s, _, _ in q])
    idx = np.r_[idx, idx + len(q)]
    return np.ix_(idx, idx), np.outer(np.tile(sign, 2), np.tile(sign, 2))


def _partial_sum(x, y, r, p, h, eps, fs, D, W):
    q = modes(D)
    harm = _angular(x, y, r, D)
    tm, te = layer_admittance(r, p, h, eps)
    raw = [transforms(r, f, D, harm, q) for f in fs]
    grad = np.flatnonzero(q[:, 1] == 0)
    idx = np.r_[grad, grad + len(q)]
    A = None
    for side, z in [(1, te), (0, tm)]:
        F = np.concatenate([a[side] if side else a[side][grad] for a in raw])
        w = z * W
        R = 1j * ((F * w.imag) @ F.T)
        if eps.imag != 0:
            R += (F * w.real) @ F.T
        elif w.real.any():
            t = w.real != 0
            H = F[:, t]
            R += (H * w.real[t]) @ H.T
        if side:
            A = R
        else:
            A[np.ix_(idx, idx)] += R
    return A


def _spectral_blocks(n, p, h, eps, fs, D, C):
    T = 2 * n
    a, b = _base(C)
    q = modes(D)
    B = len(q)
    perm, sign = _exchange(D)
    images = lambda k: (k,) if k == 0 or k == n else (k, k - T)
    out = []
    for e in (0, 1):
        k = np.arange(e, n + 1, 2)
        s = len(k)
        H = np.empty((s, s, 2 * B, 2 * B), complex)
        u = _phase(q) * (-1j) ** ((q[:, 4] == 1).astype(int) + (q[:, 5] == -1).astype(int))
        u = np.r_[u.real, (-1) ** e * u.real] * n
        factors = np.outer(u, u)
        for ii, i in enumerate(k):
            for jj, j in enumerate(k[: ii + 1]):
                A = np.zeros((2 * B, 2 * B), complex)
                for v in images(i):
                    for w in images(j):
                        if i == j and v < w:
                            continue
                        x = a + abs(v) / T
                        y = b + abs(w) / T
                        r = np.hypot(x, y)
                        take = r < C
                        x = x[take]
                        y = y[take]
                        r = r[take]
                        W = tail_weight(r / C)
                        if i in (0, n):
                            W *= np.where(x == 0, 1.0, 2.0)
                        if j in (0, n):
                            W *= np.where(y == 0, 1.0, 2.0)
                        if v < 0:
                            x = -x
                        if w < 0:
                            y = -y
                        M = _partial_sum(x, y, r, p, h, eps, fs, D, W)
                        A += M
                        if i == j and v != w:
                            A += M[perm] * sign
                H[ii, jj] = factors * A
                if i != j:
                    H[jj, ii] = factors * A[perm] * sign
        out.append(H.reshape(s * s, 2 * B, 2 * B))
    return out


@lru_cache(4)
def _position_transforms(n, D):
    x, y, m, norm, _ = _symmetry(n, D)
    q = modes(D)
    B = len(q)
    v = (m % B == 0) * (2 / 3) * norm
    out = []
    for e in (0, 1):
        k = np.arange(e, n + 1, 2)
        s = len(k)
        active = np.zeros((s * s, 2 * B), bool)
        trans = []
        for rx in (1, -1):
            for ry in (1, -1):
                idx = np.where((-q[:, 4] == rx) & (q[:, 5] == ry))[0]
                if not len(idx):
                    continue
                kk = np.where(m == idx[0])[0]
                if not len(kk):
                    continue
                both = np.r_[idx, idx + B]
                pix = np.where(np.isin(m, both))[0].reshape(2, len(kk), len(idx)).transpose(1, 0, 2).reshape(len(kk), -1)

                def f(pos, parity):
                    z = pi / n * k[:, None] * (pos[None, :] - (n - 1) / 2)
                    return (np.cos(z) if parity == 1 else np.sin(z)) * np.sqrt(np.where(k % n == 0, 1.0, 2.0) / n)[:, None]

                M = (f(x[kk], rx)[:, None, :] * f(y[kk], ry)[None, :, :] * norm[kk]).reshape(s * s, -1)
                M[abs(M) < 1e-14] = 0.0
                active[:, both] = (M != 0).any(axis=1)[:, None]
                trans.append((both, pix, M.astype(complex)))
        out.append((trans, active))
    return v, out


class FoldedSystem:
    def __init__(self, p, h, eps, fs, n, D, C):
        self.D = D
        self.v, self.data = _position_transforms(n, D)
        self.z0 = layer_admittance(np.zeros(1), p, h, eps)[0][0]
        self.rhs = 2 * self.z0 * self.v
        self.H = _spectral_blocks(n, p, h, eps, fs, D, C)
        self.size = len(self.v)

    def forward(self, u, e):
        maps, active = self.data[e]
        Y = np.empty(active.shape, complex)
        for both, pix, M in maps:
            Y[:, both] = M @ u[pix]
        return Y

    def backward(self, Y, e):
        z = np.empty(self.size, complex)
        for both, pix, M in self.data[e][0]:
            z[pix] = M.T @ Y[:, both]
        return z

    def matvec(self, x):
        return sum(self.backward((self.H[e] @ self.forward(x, e)[:, :, None])[:, :, 0], e) for e in (0, 1))

    def preconditioner(self):
        active = self.data[0][1]
        B = len(modes(self.D))
        W = []
        for sl in (slice(B), slice(B, None)):
            a = 2 * self.H[0][:, sl, sl]
            ok = active[:, sl]
            a *= ok[:, :, None]
            a *= ok[:, None, :]
            a[:, np.arange(B), np.arange(B)] += ~ok
            W.append(np.linalg.inv(a))
        W = np.stack(W, axis=1)
        return lambda x: self.backward((W @ self.forward(x, 0).reshape(-1, 2, B, 1)).reshape(-1, 2 * B), 0)

    def solve(self):
        pc = self.preconditioner()
        A = LinearOperator((self.size,) * 2, matvec=lambda x: self.matvec(pc(x)), dtype=complex)
        y, flag = gmres(A, self.rhs, rtol=3e-12, restart=145, maxiter=2)
        if flag:
            y, flag = gmres(A, self.rhs, x0=y, rtol=1e-11, restart=320, maxiter=2)
        c = pc(y)
        residual = np.linalg.norm(self.matvec(c) - self.rhs) / np.linalg.norm(self.rhs)
        if residual > 2e-10:
            raise ArithmeticError('GMRES residual %.1e' % residual)
        return c


def far_field(c, n, p, h, eps, fs, D):
    """Specular reflection coefficient (co- and cross-polar), total power of the propagating orders and their number."""
    q = modes(D)
    T = 2 * n
    _, _, m, _, images = _symmetry(n, D)
    K = int(np.ceil(T * p))
    i, j = np.indices((2 * K + 1, 2 * K + 1)).reshape(2, -1) - K
    r = np.hypot(i, j) / T
    live = (r < p - 1.0e-12) & ((i + j) % 2 == 0)
    i = i[live]
    j = j[live]
    r = r[live]
    harm = _angular(i / T, j / T, r, D)
    w = np.tile(_phase(q), 2)
    U = np.zeros((T, T, len(w)), complex)
    for X, Y, s in images:
        use = s != 0
        U[X[use], Y[use], m[use]] = c[use] * s[use]
    V = fft.fft2(U, axes=(0, 1), workers=1, overwrite_x=True)[i, j].T * w[:, None]
    tm, te = layer_admittance(r, p, h, eps)
    raw = [transforms(r, f, D, harm, q) for f in fs]
    l = -tm * np.sum(V * np.concatenate([a[0] for a in raw]), axis=0)
    t = -te * np.sum(V * np.concatenate([a[1] for a in raw]), axis=0)
    k = np.flatnonzero(r == 0)[0]
    l[k] += 2 * tm[k] - 1
    g = np.sqrt(1 - (r / p) ** 2)
    return l[k], t[k], (abs(l) ** 2 / g + abs(t) ** 2 * g).sum(), len(r)


def checkerboard(p, h, er, d1, d2, n, loss_tangent=0.0, D=9, C=None):
    """Cells and complete checkerboard.  p, h in wavelengths; d1, d2 divided by p; n x n patches in a tile."""
    C = C or CUTOFF[D]
    eps = complex(er * (1 + 1j * loss_tangent))
    fs = [d1, d2]
    g1, g2 = [cell(p, h, er, d, loss_tangent, D, C) for d in fs]
    S = FoldedSystem(p, h, eps, fs, n, D, C)
    c = S.solve()
    R, cross, total, orders = far_field(c, n, p, h, eps, fs, D)
    assert abs(R - (S.z0 * (2 - S.v @ c) - 1)) < 1e-9 and abs(cross) < 1e-9
    if not (total < 1 + 1e-7 and (loss_tangent or abs(total - 1) < 1e-7)):
        raise ArithmeticError('total power %.8f' % total)
    R0 = (g1 + g2) / 2
    return dict(
        tile_size=n * p,
        gamma1=g1,
        gamma2=g2,
        phase_deviation_deg=float(abs(np.angle(-g1 * np.conj(g2), deg=True))),
        R0=R0,
        R=complex(R),
        delta=complex(R - R0),
        power=float(abs(R) ** 2),
        reduction_dB=float(-20 * np.log10(abs(R))),
        total_power=float(total),
        propagating_orders=orders,
        unknowns=S.size,
    )
