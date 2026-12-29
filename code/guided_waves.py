"""Guided waves of the uniform lossless array of square patches, from the homogeneous integral equation of one cell.

beta/k is searched between 1 and 1/(2p), along x or along y, for the waves which couple to the stripe surfaces with an
incident field along x.  The matrix is real and symmetric; its determinant is zero where one of its eigenvalues changes sign.

    from guided_waves import guided_waves
    guided_waves(p=0.2417, h=0.0629, er=3.034, w=0.8342)['x']
"""

from functools import lru_cache

import numpy as np
from scipy import linalg, optimize, sparse, special

from square_solver import CUTOFF, spectral_grid, tail_weight


def _transforms(z, L):
    J = np.array([special.j0(z), special.j1(z)] + [special.jv(j, z) for j in range(2, L + 1)])
    A = 2 * np.arange(1, L + 1)[:, None] * J[1:] / np.where(z == 0, 1, z)
    A[0, z == 0] = 1
    return A, J[:-1]


def _cot_term(b2, h):
    r = np.sqrt(abs(b2))
    a = 2 * np.pi * h * r
    return np.where(r < 1.0e-8, 1 / (2 * np.pi * h), r / np.where(r == 0, 1, np.where(b2 >= 0, np.tan(a), np.tanh(a))))


def _product(x, y, W):
    return W @ (x[:, None, :] * y[None, :, :]).reshape(len(x) * len(y), -1).T


class UniformCell:
    def __init__(self, p, h, er, widths, L=7, C=None, M=14):
        C = C or CUTOFF[L]
        self.p, self.h, self.e, self.L, self.C, self.f = p, h, er, L, C, list(widths)
        if not 2 * np.pi * h * np.sqrt(er - 1) < np.pi / 2:
            raise ValueError('the layer must be thinner than a quarter wavelength of the TE cutoff')
        nodes, S = spectral_grid(C, M)
        self.harmonics = np.arange(-C, C + 1)
        self.xnodes = np.r_[-nodes[:0:-1], nodes]
        self.ynodes = nodes / p
        self.P = sparse.block_diag([S[1:, 1:][::-1, ::-1], S], format='csr')
        j = np.arange(C + 1)
        V = S.multiply((tail_weight(j, C) * np.where(j, 2.0, 1.0))[None, :]).tocsr()
        self.short = {}
        for k, f in enumerate(self.f):
            B = _transforms(np.pi * f * j, L)
            for o in (0, 1):
                sh = [B[1 - t][(t ^ o) :: 2] for t in (0, 1)]
                self.short[k, o] = [_product(sh[t], sh[s], V) for t, s in [(0, 0), (0, 1), (1, 1)]]
        self._layer = lru_cache(maxsize=4)(self._layer_values)
        self._long = lru_cache(maxsize=8)(self._long_values)

    def _layer_values(self, q):
        p, h, e = self.p, self.h, self.e
        x = (q + self.xnodes / p)[:, None]
        y = self.ynodes[None, :]
        s = x * x + y * y
        b2 = e - s
        G = np.sqrt(s - 1)
        c = _cot_term(b2, h)
        te = -1 / (G + c)
        d = b2 - e * G * c
        ix = np.flatnonzero((self.xnodes == 0) | (self.xnodes == -1))
        rest = d.copy()
        rest[ix, 0] = -1  # the surface-wave pole is moved to extra unknowns
        assert rest.max() < 0
        tm = G * b2 / rest
        tm[ix, 0] = G[ix, 0]
        F = (tm - te) / s
        return (te + x * x * F, x * y * F, te + y * y * F), G[ix, 0] * np.sqrt(e * c[ix, 0]), -d[ix, 0]

    def _long_values(self, q, k):
        t = self.harmonics + q * self.p
        A = _transforms(np.pi * self.f[k] * t, self.L)
        W = self.P.multiply(tail_weight(abs(t), self.C)[None, :]).tocsr()
        return [_product(A[i], A[j], W) for i, j in [(0, 0), (0, 1), (1, 1)]], A[0][:, self.C - 1 : self.C + 1]

    def matrix(self, q, k, o):
        L = self.L
        H, alpha, d = self._layer(q)
        X, V = self._long(q, k)
        Y = self.short[k, o]
        l = [len(range(t ^ o, L, 2)) for t in (0, 1)]
        cut = slice(0, L * l[0]), slice(L * l[0], L * L)
        A = np.zeros((L * L + 2 * (1 - o),) * 2)
        for t, s in [(0, 0), (0, 1), (1, 1)]:
            j = t + s
            B = (X[j].T @ (H[j] @ Y[j])).reshape(L, L, l[t], l[s]).transpose(0, 2, 1, 3).reshape(L * l[t], L * l[s])
            A[cut[t], cut[s]] = B
            if t != s:
                A[cut[s], cut[t]] = B.T
        if o == 0:
            A[: L * l[0] : l[0], -2:] = V * alpha[None, :]
            A[-2:, : L * L] = A[: L * L, -2:].T
            A[-2:, -2:] = np.diag(d)
        return (A + A.T) * 0.5

    def eigenvalues(self, q, k, o):
        return linalg.eigvalsh(self.matrix(q, k, o), check_finite=False)

    def search(self, intervals=256):
        """{(cell, direction): list of beta/k}; direction 0 = along x, 1 = along y."""
        qs = np.linspace(1 + 1.0e-10, 1 / (2 * self.p), intervals + 1)
        keys = [(k, o) for k in range(len(self.f)) for o in (0, 1)]
        E = {u: [] for u in keys}
        roots = {}
        for q in qs:
            for k, o in keys:
                E[k, o].append(self.eigenvalues(q, k, o))
        for (k, o), e in E.items():
            e = np.asarray(e)
            iq, im = np.where((e[:-1] < 0) != (e[1:] < 0))
            roots[k, o] = [optimize.brentq(lambda q: self.eigenvalues(q, k, o)[m], qs[i], qs[i + 1], xtol=1.0e-11) for i, m in zip(iq, im)]
        return roots


def guided_waves(p, h, er, w, L=7, C=None, intervals=256):
    """beta/k of the guided waves of one cell; w is the patch width divided by the period."""
    r = UniformCell(p, h, er, [w], L, C).search(intervals)
    return {'x': r[0, 0], 'y': r[0, 1]}
