"""Specular reflection of a checkerboard of square metallic patches at normal incidence (main code of the article).

Electric field integral equation of the periodic patch layer, solved in the spectral domain with the method of moments.
  * Patches: perfectly conducting squares on a grounded dielectric layer; tiles A and B have n x n patches (widths w1, w2).
  * Basis: L x L Chebyshev functions with the edge behaviour of the current, for each of the two current components.
  * Spectral sum: C harmonics per period; the leading 1/k^2 term of the tail is extrapolated.
  * The mirror symmetry of the checkerboard is used.  Large tiles are solved with GMRES on the folded matrix
    (the same discrete equations, see solve_folded); small tiles with a direct solution.

Units and convention: all lengths are divided by the free-space wavelength.  The code uses exp(-i omega t); the article uses
exp(+j omega t), so the reflection coefficients of this code are the complex conjugates of those of the article.  Powers,
phase deviations and |delta| do not depend on the convention.

    from square_solver import checkerboard
    checkerboard(p=0.26912, h=0.08611, er=3.7136, w1=0.55734, w2=0.89028, n=4)['reduction_dB']
"""

from functools import lru_cache
from math import pi

import numpy as np
from scipy import linalg, sparse, special
from scipy.sparse.linalg import LinearOperator, gmres

CUTOFF = {5: 160, 7: 248, 8: 320, 14: 560, 16: 640}  # harmonics per period used in the article for each L
NODES = {14: 26, 16: 30}  # interpolation nodes per dyadic interval (14 otherwise)


# ---------------------------------------------------------------- grounded layer
def layer_admittance(k, eps, h):
    """Spectral response (xx, xy, yy, te, tm) of a current sheet on a grounded layer; k in units of the free-space wavenumber."""
    x = k[:, None]
    y = k[None, :]
    q = x * x + y * y
    g = np.sqrt((1 - q) + 0j)
    b2 = eps - q
    b = np.sqrt(b2 + 0j)
    small = np.abs(b) < 1e-8
    c = np.where(small, 1 / (2 * pi * h), b / np.tan(2 * pi * h * np.where(small, 1, b)))
    te = 1 / (g + 1j * c)
    tm = g * b2 / (b2 + 1j * g * eps * c)
    d = (tm - te) / np.where(q > 0, q, 1.0)
    return te + x * x * d, x * y * d, te + y * y * d, te, tm


# ---------------------------------------------------------------- spectral sum
@lru_cache(maxsize=20)
def spectral_grid(K, M=14):
    """Nodes in [0, K] and the sparse matrix which moves a sum over the harmonics 0..K to these nodes.

    The first 25 harmonics are kept.  Above them the layer response is smooth and is interpolated from M Chebyshev nodes on
    dyadic intervals; the transforms of the patches are never interpolated."""
    start = min(25, K + 1) if M else K + 1
    nodes = list(range(start))
    rows = list(range(start))
    cols = list(range(start))
    val = [1.0] * start
    while start <= K:
        end = min(2 * start - 1, K)
        if end - start + 1 <= M:
            for i in range(start, end + 1):
                rows.append(len(nodes))
                cols.append(i)
                val.append(1.0)
                nodes.append(i)
        else:
            angle = pi * (np.arange(M) + 0.5) / M
            c = (start + end) / 2 + (end - start) / 2 * np.cos(angle)
            harmonics = np.arange(start, end + 1)
            difference = harmonics[:, None] - c
            assert np.min(abs(difference)) > 1.0e-11
            W = np.sin(angle) * (-1.0) ** np.arange(M) / difference
            W /= W.sum(axis=1, keepdims=True)
            rows.extend(np.tile(np.arange(len(nodes), len(nodes) + M), len(harmonics)))
            cols.extend(np.repeat(harmonics, M))
            val.extend(W.ravel())
            nodes.extend(c)
        start = end + 1
    return np.array(nodes), sparse.csr_matrix((val, (rows, cols)), shape=(len(nodes), K + 1))


def _roll(x):
    t = np.clip(2 * x - 1, 0, 1)
    return 1 - t**4 * (35 + t * (-84 + t * (70 - 20 * t)))


def tail_weight(u, K):
    """Smooth cutoff which also extrapolates the leading k^-2 tail."""
    return 2 * _roll(u / K) - _roll(2 * u / K)


# ---------------------------------------------------------------- basis functions, direct matrix
@lru_cache(maxsize=24)
def _positions(n, L, K):
    N = max(1, n)
    A = 2 * n if n else 1
    u = np.arange(K + 1)
    centre = np.arange(N) - (N - 1) / 2
    out = []
    for odd in (0, 1):
        items = [(x, m) for x in centre if x >= 0 for m in range(L) if x != 0 or m % 2 == odd]
        x, m = np.array(items).T
        angle = 2 * pi * x[:, None] * u / A + m[:, None] * pi / 2
        out.append((m.astype(int), (np.sin(angle) if odd else np.cos(angle)) * np.where(x[:, None] == 0, 1, np.sqrt(2))))
    return out


def patch_transforms(n, L, K, w, p):
    z = pi * w * np.arange(K + 1) / ((2 * n if n else 1) * p)
    J = np.array([special.j0(z), special.j1(z)] + [special.jv(m, z) for m in range(2, L + 1)])
    A = 2 * np.arange(1, L + 1)[:, None] * J[1:] / np.where(z == 0, 1, z)  # zero at the edges
    A[0, 0] = 1.0
    B = J[:-1]  # singular at the edges
    (m, U), (l, V) = _positions(n, L, K)
    return [(U * A[m], U * B[m]), (V * B[l], V * A[l])]


def blocks(n, L, K, p, widths):
    """One block for each tile and current component: (tile, component, x transforms, y transforms)."""
    return [(tile, c, X, Y) for tile, w in enumerate(widths) for c, (X, Y) in enumerate(patch_transforms(n, L, K, w, p)) if len(X)]


def assemble(n, p, h, eps, parts, K, M=14):
    """Dense Galerkin matrix, excitation vector, slices of the blocks and the admittance of the bare layer."""
    nodes, S = spectral_grid(K, M)
    u = np.arange(K + 1)
    weights = tail_weight(u, K) * np.where(u == 0, 1, 2)
    zs = layer_admittance(nodes / ((2 * n if n else 1) * p), eps, h)[:3]
    zr = [np.ascontiguousarray(z.real) for z in zs]
    zi = [np.ascontiguousarray(z.imag) for z in zs]
    slices = []
    size = 0
    for _, _, X, Y in parts:
        slices.append(slice(size, size + len(X) * len(Y)))
        size += len(X) * len(Y)
    Z = np.zeros((size, size), complex)
    v = np.zeros(size)
    parity = (0, 1) if n else (0,)
    R = [S[:, j :: len(parity)].multiply(weights[None, j :: len(parity)]).tocsr() for j in parity]
    for i, (a, c, X, Y) in enumerate(parts):
        if c == 0:
            v[slices[i]] = np.outer(X[:, 0], Y[:, 0]).ravel()
        for j in range(i + 1):
            b, d, U, V = parts[j]
            total = 0
            for r, Rr in enumerate(R):
                f = slice(r, None, len(parity))
                A = Rr @ (X[:, None, f] * U[None, :, f]).reshape((len(X) * len(U), -1)).T
                B = Rr @ (Y[:, None, f] * V[None, :, f]).reshape(len(Y) * len(V), -1).T
                sign = -1 if a != b and r == 1 else 1  # tile B is displaced by one tile
                total = total + sign * ((A.T @ zr[c + d]) @ B + 1j * ((A.T @ zi[c + d]) @ B))
            z = total.reshape(len(X), len(U), len(Y), len(V)).transpose(0, 2, 1, 3).reshape(len(X) * len(Y), -1)
            Z[slices[i], slices[j]] = z
            if j != i:
                Z[slices[j], slices[i]] = z.T
    return Z, v, slices, zs[0][0, 0]


def far_field(n, p, h, eps, parts, slices, current):
    """Specular reflection coefficient, total power of the propagating orders and their number."""
    T = p * (2 * n if n else 1)
    m = np.arange(int(T) + 1)
    xx, xy, yy, _, _ = layer_admittance(m / T, eps, h)
    J = np.zeros((2, len(m), len(m)), complex)
    for (t, c, X, Y), s in zip(parts, slices):
        J[c] += ((-1.0) ** (m * t))[:, None] * (X[:, : len(m)].T @ current[s].reshape(len(X), len(Y)) @ Y[:, : len(m)])
    ex = -xx * J[0] - xy * J[1]
    ey = -xy * J[0] - yy * J[1]
    ex[0, 0] += 2 * xx[0, 0] - 1
    u = m[:, None]
    v = m[None, :]
    rho = np.hypot(u, v)
    used = rho < T - 1.0e-12
    if n:
        used &= (u + v) % 2 == 0
    g = np.sqrt(np.maximum(0.0, 1 - (rho / T) ** 2))
    a = u / np.where(rho == 0, 1, rho)
    a[0, 0] = 1
    b = v / np.where(rho == 0, 1, rho)
    w = np.where(u > 0, 2, 1) * np.where(v > 0, 2, 1) * used
    powers = w * (g * abs(a * ey - b * ex) ** 2 + abs(a * ex + b * ey) ** 2 / np.where(used, g, 1))
    return ex[0, 0], powers.sum(), int(w.sum())


def solve_direct(p, h, eps, widths, n, L=7, C=None, M=None):
    """Dense solution.  n = 0: uniform array of one cell (widths has one entry); n > 0: checkerboard (two entries).
    widths are in wavelengths, eps is complex for a lossy layer.  Returns (R, total power, orders, unknowns)."""
    C = C or CUTOFF[L]
    M = NODES.get(L, 14) if M is None else M
    eps = complex(eps)
    K = int(round((2 * n if n else 1) * C))
    parts = blocks(n, L, K, p, widths)
    Z, v, slices, z0 = assemble(n, p, h, eps, parts, K, M)
    x = linalg.solve(Z, 2 * z0 * v, assume_a='sym', check_finite=False)
    R, total, orders = far_field(n, p, h, eps, parts, slices, x)
    assert abs(R - (z0 * (2 - v @ x) - 1)) < 1e-9
    return R, total, orders, len(v)


# ---------------------------------------------------------------- folded matrix and iterative solution
def _folded_transforms(n, L, K, p, widths, M):
    u = np.arange(K + 1)
    k = u % (2 * n)
    mirror = np.where(k <= n, 1.0, -1.0)
    q = np.minimum(k, 2 * n - k)
    nodes, S = spectral_grid(K, M)
    S = S.tocoo()
    N = len(nodes)
    wt = tail_weight(u, K) * np.where(u == 0, 1, 2)
    R = sparse.csr_matrix((S.data * wt[S.col], (S.row + q[S.col] * N, S.col)), shape=((n + 1) * N, K + 1))
    F = []
    for width in widths:
        z = pi * width * u / (2 * n * p)
        J = np.array([special.j0(z), special.j1(z)] + [special.jv(m, z) for m in range(2, L + 1)])
        A = 2 * np.arange(1, L + 1)[:, None] * J[1:] / np.where(z == 0, 1, z)
        A[0, 0] = 1.0
        for c, X in enumerate([A, J[:-1]]):
            X[(1 - c) :: 2] *= mirror
            F.append(np.ascontiguousarray(X.T))
    return R, F, nodes


def _position_transforms(n, L):
    out = []
    for c in (0, 1):
        centre = np.arange(n) - (n - 1) / 2
        items = [(x, m) for x in centre if x >= 0 for m in range(L) if x != 0 or m % 2 == c]
        x, m = np.array(items).T
        angle = pi * x[None, :] * np.arange(n + 1)[:, None] / n + m[None, :] * pi / 2
        M = (np.sin(angle) if c else np.cos(angle)) * np.where(x[None, :] == 0, 1, np.sqrt(2))
        M[abs(M) < 1e-13] = 0
        M /= np.where((np.arange(n + 1) % n) == 0, np.sqrt(n), np.sqrt(n / 2))[:, None]
        T = np.zeros((n + 1, L, len(x)))
        T[:, m.astype(int), np.arange(len(m))] = M
        out.append([np.ascontiguousarray(T[j::2].reshape(-1, len(x))) for j in (0, 1)])
    return out


class FoldedSystem:
    """The matrix of assemble() written as small blocks, one for each pair of folded lattice indices."""

    def __init__(self, p, h, eps, widths, n, L, C, M=14):
        self.n, self.L = n, L
        self.A = A = L * L
        R, F, nodes = _folded_transforms(n, L, 2 * n * C, p, widths, M)
        Z = layer_admittance(nodes / (2 * n * p), eps, h)
        self.z0 = Z[0][0, 0]
        Z = [(np.ascontiguousarray(z.real), np.ascontiguousarray(z.imag)) for z in Z[:3]]
        N = len(nodes)
        H = {}
        for a in range(4):
            for b in range(a + 1):
                V = (R @ (F[a][:, :, None] * F[b][:, None, :]).reshape(-1, A)).reshape(n + 1, N, A)
                H[a, b] = [np.ascontiguousarray(V[j::2].transpose(0, 2, 1).reshape(-1, N)) for j in (0, 1)]
        self.B = []
        for j in (0, 1):
            k = np.arange(j, n + 1, 2)
            s = len(k)
            scale = np.where(k % n == 0, n, n * 0.5)
            scale = np.outer(scale, scale).ravel()
            B = np.empty((s * s, 4, A, 4, A), complex)
            for a in range(4):
                for b in range(a + 1):
                    if (a, b) in [(1, 1), (3, 3), (3, 1), (3, 0)]:  # follows from the exchange of x and y
                        f = B[:, a - 1, :, b ^ 1, :].reshape(s, s, L, L, L, L)
                        B[:, a, :, b, :] = f.transpose(1, 0, 3, 2, 5, 4).reshape(s * s, A, A)
                    else:
                        X = H[a, b][j]
                        Y = H[max(a ^ 1, b ^ 1), min(a ^ 1, b ^ 1)][j]
                        if (a ^ 1) < (b ^ 1):
                            Y = Y.reshape(s, L, L, N).transpose(0, 2, 1, 3).reshape(-1, N)
                        re, im = Z[(a % 2) + (b % 2)]
                        P = (X @ re) @ Y.T + 1j * ((X @ im) @ Y.T)
                        if j and (a // 2 != b // 2):
                            P *= -1
                        B[:, a, :, b, :] = P.reshape(s, L, L, s, L, L).transpose(0, 3, 1, 4, 2, 5).reshape(s * s, A, A)
                    if a != b:
                        B[:, b, :, a, :] = B[:, a, :, b, :].transpose(0, 2, 1)
            B = B.reshape(s * s, 4 * A, 4 * A)
            B *= scale[:, None, None]
            self.B.append(B)
        self.T = T = _position_transforms(n, L)
        self.s = [T[0][j].shape[0] // L for j in (0, 1)]
        size = 0
        self.slices = []
        self.shapes = []
        for c in [0, 1, 0, 1]:
            d = T[c][0].shape[1]
            self.shapes.append((d, d))
            self.slices.append(slice(size, size + d * d))
            size += d * d
        self.size = size
        self.v = np.zeros(size)
        for c in [0, 2]:
            X = T[0][0][0]
            self.v[self.slices[c]] = n * np.outer(X, X).ravel()
        self.rhs = 2 * self.z0 * self.v

    def forward(self, x, j):
        L = self.L
        s = self.s[j]
        Y = np.empty((s, s, 4, L, L), complex)
        for c, sl in enumerate(self.slices):
            T = self.T[c % 2][j]
            Y[:, :, c] = (T @ x[sl].reshape(self.shapes[c]) @ T.T).reshape(s, L, s, L).transpose(0, 2, 1, 3)
        return Y.reshape(s * s, 4 * self.A)

    def backward(self, y, j):
        L = self.L
        s = self.s[j]
        out = np.empty(self.size, complex)
        U = y.reshape(s, s, 4, L, L)
        for c, sl in enumerate(self.slices):
            T = self.T[c % 2][j]
            out[sl] = (T.T @ U[:, :, c].transpose(0, 2, 1, 3).reshape(s * L, s * L) @ T).ravel()
        return out

    def matvec(self, x):
        return sum(self.backward(np.matmul(self.B[j], self.forward(x, j)[:, :, None])[:, :, 0], j) for j in (0, 1))

    def preconditioner(self):
        """Inverse of the blocks without the coupling of the two tiles."""
        A = self.A * 2
        s = self.s[0]
        L = self.L
        occupied = []
        for c in (0, 1):
            t = (self.T[c][0] != 0).any(axis=1).reshape(s, L)
            occupied.append((t[:, None, :, None] & t[None, :, None, :]).reshape(s * s, -1))
        ok = np.concatenate(occupied, axis=1)
        inverse = []
        for sl in (slice(A), slice(A, None)):
            a = self.B[0][:, sl, sl] * 2
            a *= ok[:, :, None]
            a *= ok[:, None, :]
            a[:, np.arange(A), np.arange(A)] += ~ok
            inverse.append(np.linalg.inv(a))
        W = np.stack(inverse, axis=1)
        return lambda x: self.backward((W @ self.forward(x, 0).reshape(s * s, 2, A, 1)).reshape(s * s, 2 * A), 0)


def solve_folded(p, h, eps, widths, n, L=7, C=None, M=None):
    """Iterative solution of the same discrete equations; memory and time grow slowly with n."""
    C = C or CUTOFF[L]
    M = NODES.get(L, 14) if M is None else M
    eps = complex(eps)
    S = FoldedSystem(p, h, eps, widths, n, L, C, M)
    pc = S.preconditioner()
    A = LinearOperator((S.size, S.size), matvec=lambda x: S.matvec(pc(x)), dtype=complex)
    y, flag = gmres(A, S.rhs, rtol=2.0e-12, restart=160, maxiter=2)
    if flag:
        y, flag = gmres(A, S.rhs, rtol=1.0e-11, restart=350, maxiter=2)
    x = pc(y)
    residual = np.linalg.norm(S.matvec(x) - S.rhs) / np.linalg.norm(S.rhs)
    if residual > 2.0e-10:
        raise ArithmeticError('GMRES residual %.1e' % residual)
    parts = blocks(n, L, int(2 * n * p), p, widths)  # only the propagating orders are needed
    slices = []
    size = 0
    for _, _, X, Y in parts:
        slices.append(slice(size, size + len(X) * len(Y)))
        size += len(X) * len(Y)
    R, total, orders = far_field(n, p, h, eps, parts, slices, x)
    return R, total, orders, size


# ---------------------------------------------------------------- simple interface
def phase_deviation(g1, g2):
    """|180 deg - |arg g1 - arg g2|| in degrees."""
    return float(abs(np.angle(-g1 * np.conj(g2), deg=True)))


def cell(p, h, er, w, loss_tangent=0.0, L=7, C=None):
    """Reflection coefficient of the uniform array of one cell; w is the patch width divided by the period."""
    return solve_direct(p, h, er * (1 + 1j * loss_tangent), [w * p], 0, L, C)[0]


def checkerboard(p, h, er, w1, w2, n, loss_tangent=0.0, L=7, C=None, method='auto'):
    """Cells and complete checkerboard.  p, h in wavelengths; w1, w2 divided by p; n x n patches in a tile."""
    eps = er * (1 + 1j * loss_tangent)
    g1, g2 = [cell(p, h, er, w, loss_tangent, L, C) for w in (w1, w2)]
    if method == 'auto':
        method = 'direct' if n <= 5 else 'folded'
    R, total, orders, unknowns = {'direct': solve_direct, 'folded': solve_folded}[method](p, h, eps, [w1 * p, w2 * p], n, L, C)
    if not (total <= 1 + 5.0e-7 and (loss_tangent or abs(total - 1) < 5.0e-7)):
        raise ArithmeticError('total power %.8f' % total)
    R0 = (g1 + g2) / 2
    return dict(
        tile_size=n * p,
        gamma1=complex(g1),
        gamma2=complex(g2),
        phase_deviation_deg=phase_deviation(g1, g2),
        R0=complex(R0),
        R=complex(R),
        delta=complex(R - R0),
        power=float(abs(R) ** 2),
        reduction_dB=float(-20 * np.log10(abs(R))),
        total_power=float(total),
        propagating_orders=orders,
        unknowns=unknowns,
    )
