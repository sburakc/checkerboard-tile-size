"""The two stripe surfaces of the article: stripes of the width a = n p which alternate along x, or along y.

Same basis functions, cutoff and units as square_solver.py (exp(-i omega t), lengths in wavelengths).  The incident electric
field is along x.  Only the long axis is folded, therefore a solution takes a few hundredths of a second for small n.

    from stripe_solver import stripe_errors
    stripe_errors(p=0.26912, h=0.08611, er=3.7136, w1=0.55734, w2=0.89028, n=4)      # delta_x, delta_y
"""

from functools import lru_cache
from math import pi

import numpy as np
from scipy import sparse, special
from scipy.sparse.linalg import LinearOperator, gmres

from square_solver import CUTOFF, cell, spectral_grid, tail_weight


def layer_admittance(x, y, eps, h):
    """As in square_solver.py for different axes; the first axis is the long one."""
    x = x[:, None]
    y = y[None, :]
    q = x * x + y * y
    g = np.sqrt(1 - q + 0j)
    b2 = eps - q
    b = np.sqrt(b2 + 0j)
    small = np.abs(b) < 1.0e-8
    c = np.where(small, 1 / (2 * pi * h), b / np.tan(2 * pi * h * np.where(small, 1, b)))
    te = 1 / (g + 1j * c)
    tm = g * b2 / (b2 + 1j * g * eps * c)
    d = (tm - te) / np.where(q > 0, q, 1.0)
    return te + x * x * d, x * y * d, te + y * y * d


def _transforms(z, L):
    j = np.empty((L + 1, len(z)))
    j[0] = special.j0(z)
    j[1] = special.j1(z)
    ix = np.searchsorted(z, L + 4)  # upward recurrence for large arguments
    for m in range(2, L + 1):
        j[m, :ix] = special.jv(m, z[:ix])
        j[m, ix:] = (2 * (m - 1) / z[ix:]) * j[m - 1, ix:] - j[m - 2, ix:]
    a = 2 * np.arange(1, L + 1)[:, None] * j[1:] / np.where(z == 0, 1, z)
    a[0, 0] = 1.0
    return a, j[:-1]


@lru_cache(maxsize=6)
def _projection(n, C, first):
    K = 2 * n * C
    u = np.arange(K + 1)
    k = u % (2 * n)
    q = np.minimum(k, 2 * n - k)
    nodes, S = spectral_grid(K, 14)
    if first > 25:  # keep the harmonics around the light line
        keep = nodes >= first
        S = sparse.block_diag([sparse.eye(first, format='csr'), S[keep, first:]], format='csr')
        nodes = np.r_[np.arange(first), nodes[keep]]
    N = len(nodes)
    S = S.tocoo()
    wt = tail_weight(u, K) * np.where(u == 0, 1, 2)
    return (
        sparse.csr_matrix((S.data * wt[S.col], (S.row + q[S.col] * N, S.col)), shape=((n + 1) * N, K + 1)),
        nodes,
        np.where(k <= n, 1.0, -1.0),
    )


@lru_cache(maxsize=12)
def _positions(n, L):
    centre = np.arange(n) - (n - 1) / 2
    k = np.arange(n + 1)
    scale = np.where(k % n == 0, n, n / 2)
    out = []
    for c in range(2):
        x, m = np.array([(x, m) for x in centre if x >= 0 for m in range(L) if x != 0 or m % 2 == c]).T
        angle = pi * x[None, :] * k[:, None] / n + m[None, :] * pi / 2
        U = (np.sin(angle) if c else np.cos(angle)) * np.where(x[None, :] == 0, 1, np.sqrt(2))
        U[abs(U) < 1e-13] = 0
        T = np.zeros((n + 1, L, len(x)))
        T[:, m.astype(int), np.arange(len(m))] = U / np.sqrt(scale[:, None])
        out.append(T)
    return out, scale


class _Common:
    """Products of the transforms along the long axis; common to the two directions."""

    def __init__(self, p, h, eps, widths, n, L, C):
        self.n, self.L, self.eps = n, L, eps
        self.T = 2 * n * p
        first = 25
        while first < 3.1 * self.T:
            first *= 2
        R, x, mirror = _projection(n, C, first)
        y, S = spectral_grid(C, 14)
        v = np.arange(C + 1)
        self.S = S.multiply((tail_weight(v, C) * np.where(v == 0, 1, 2))[None, :]).tocsr()
        G = layer_admittance(x / self.T, y / p, eps, h)
        self.z0 = G[0][0, 0]
        self.real = [np.ascontiguousarray(z.real) for z in G]
        self.imag = [np.ascontiguousarray(z.imag) for z in G]
        self.open = np.where(x < self.T - 1.0e-12)[0]
        self.gains = [z[self.open, 0] for z in G]
        self.long = []
        self.short = []
        u = np.arange(2 * n * C + 1)
        for width in widths:
            for b, f in enumerate(_transforms(pi * width * u / self.T, L)):
                f[(1 - b) :: 2] *= mirror
                self.long.append(np.ascontiguousarray(f.T))
            self.short.extend(_transforms(pi * width * v / p, L))
        self.H = {}
        for a, X in enumerate(self.long):
            for b, Y in enumerate(self.long[: a + 1]):
                V = (R @ (X[:, :, None] * Y[:, None, :]).reshape(len(u), L * L)).reshape(n + 1, len(x), L * L)
                self.H[a, b] = np.ascontiguousarray(V.transpose(0, 2, 1).reshape(-1, len(x)))
        self.U, self.scale = _positions(n, L)

    def blocks(self, o):
        """o = 0: stripes alternate along x; o = 1: along y."""
        n, L = self.n, self.L
        sl = []
        size = 0
        for a in range(4):
            l = len(range((a % 2) ^ o, L, 2))
            sl.append(slice(size, size + L * l))
            size += L * l
        B = np.empty((n + 1, size, size), complex)
        for a in range(4):
            X = self.short[a ^ 1][(a % 2) ^ o :: 2]
            for b in range(a + 1):
                Y = self.short[b ^ 1][(b % 2) ^ o :: 2]
                k = a % 2 + b % 2
                V = self.S @ (X[:, None, :] * Y[None, :, :]).reshape(len(X) * len(Y), -1).T
                H = self.H[a, b]
                M = H @ (self.real[k] @ V) + 1j * (H @ (self.imag[k] @ V))
                M = M.reshape(n + 1, L, L, len(X), len(Y)).transpose(0, 1, 3, 2, 4).reshape(n + 1, L * len(X), L * len(Y))
                if a // 2 != b // 2:
                    M[1::2] *= -1
                B[:, sl[a], sl[b]] = M
                if a != b:
                    B[:, sl[b], sl[a]] = M.transpose(0, 2, 1)
        B *= self.scale[:, None, None]
        return B, sl


class _Direction:
    def __init__(self, common, o):
        self.h = common
        n, L = common.n, common.L
        self.o = o
        self.B, self.sl = common.blocks(o)
        self.s = []
        self.tr = []
        size = 0
        for a in range(4):
            c = (a % 2) ^ o
            t = common.U[c]
            l = len(range(c, L, 2))
            d = t.shape[2] * l
            self.s.append(slice(size, size + d))
            size += d
            self.tr.append((np.ascontiguousarray(t.reshape(-1, t.shape[-1])), l))
        self.size = size
        self.v = np.zeros(size)
        for a in (o, o + 2):
            T, l = self.tr[a]
            self.v[self.s[a]][::l] = T[0] * np.sqrt(n)
        self.rhs = 2 * common.z0 * self.v

    def forward(self, x, step=1):
        h = self.h
        nk = h.n // step + 1
        out = np.empty((nk, self.B.shape[1]), complex)
        for s, sl, (T, l) in zip(self.s, self.sl, self.tr):
            if step != 1:
                T = T.reshape(h.n + 1, h.L, -1)[::step].reshape(nk * h.L, -1)
            out[:, sl] = (T @ x[s].reshape(-1, l)).reshape(nk, -1)
        return out

    def backward(self, y, step=1):
        h = self.h
        nk = h.n // step + 1
        out = np.empty(self.size, complex)
        for s, sl, (T, l) in zip(self.s, self.sl, self.tr):
            if step != 1:
                T = T.reshape(h.n + 1, h.L, -1)[::step].reshape(nk * h.L, -1)
            out[s] = (T.T @ y[:, sl].reshape(-1, l)).ravel()
        return out

    def matvec(self, x):
        return self.backward((self.B @ self.forward(x)[:, :, None])[:, :, 0])

    def preconditioner(self):
        H = self.h
        L = H.L
        dk = L * L
        a = self.B[::2].copy() * 2
        ok = np.concatenate([np.repeat(np.any(T != 0, axis=1).reshape(H.n + 1, L)[::2], l, axis=1) for T, l in self.tr], axis=1)
        a *= ok[:, :, None]
        a *= ok[:, None, :]
        a[:, np.arange(2 * dk), np.arange(2 * dk)] += ~ok
        W = np.linalg.inv(np.stack((a[:, :dk, :dk], a[:, dk:, dk:]), axis=1))
        return lambda x: self.backward((W @ self.forward(x, 2).reshape(len(a), 2, dk, 1)).reshape(len(a), 2 * dk), 2)

    def solve(self):
        P = self.preconditioner()
        A = LinearOperator((self.size, self.size), matvec=lambda x: self.matvec(P(x)), dtype=complex)
        y, flag = gmres(A, self.rhs, rtol=2.0e-12, restart=125, maxiter=2)
        if flag:
            y, flag = gmres(A, self.rhs, rtol=8.0e-12, restart=320, maxiter=2)
        x = P(y)
        residual = np.linalg.norm(self.matvec(x) - self.rhs) / np.linalg.norm(self.rhs)
        if residual > 2.0e-10:
            raise ArithmeticError('GMRES residual %.1e' % residual)
        h = self.h
        o = self.o
        u = h.open
        v = self.forward(x)[u]
        f = np.zeros(len(u), complex)
        for a in (o, o + 2):
            f += (
                (-1.0) ** (u * (a // 2))
                * np.sqrt(h.scale[u])
                * (h.long[a][u] * v[:, self.sl[a]].reshape(len(u), h.L, -1)[:, :, 0]).sum(axis=1)
            )
        E = -h.gains[2 * o] * f
        E[0] += 2 * h.z0 - 1
        assert abs(E[0] - (h.z0 * (2 - self.v @ x) - 1)) < 1.0e-9
        g = np.sqrt(1 - (u / h.T) ** 2)
        total = (np.where(u == 0, 1.0, 2.0) * (g if o else 1 / g) * abs(E) ** 2).sum()
        assert total <= 1 + 1.0e-6 and (h.eps.imag != 0 or abs(total - 1) < 1.0e-6)
        return E[0], total, residual, self.size


def stripes(p, h, er, w1, w2, n, loss_tangent=0.0, L=7, C=None):
    """((R, total power, residual, unknowns) for the stripes along x, the same for the stripes along y)."""
    common = _Common(p, h, complex(er * (1 + 1j * loss_tangent)), [p * w1, p * w2], n, L, C or CUTOFF[L])
    return tuple(_Direction(common, o).solve() for o in (0, 1))


def stripe_errors(p, h, er, w1, w2, n, loss_tangent=0.0, L=7, C=None):
    """Coupling errors delta_x and delta_y of the two stripe surfaces."""
    R0 = sum(cell(p, h, er, w, loss_tangent, L, C) for w in (w1, w2)) / 2
    x, y = stripes(p, h, er, w1, w2, n, loss_tangent, L, C)
    return x[0] - R0, y[0] - R0
