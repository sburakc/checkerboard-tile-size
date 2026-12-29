"""Finite checkerboard of tiles x tiles square-patch tiles on an infinite grounded layer, normal incidence.

The patches are finite in number, the layer and the ground plane are infinite.  The spectral integrals are taken along a
deformed contour, the translation symmetry of the grid is used with fast Fourier transforms and the system is solved with GMRES.
The backscattered field is the sum of the fields of the patch currents and of the bare layer over the area n p tiles x n p tiles,
divided by the field of a perfect conductor with the same area.  Units and convention as in square_solver.py.

    from finite_array import finite_checkerboard
    finite_checkerboard(p=0.26912, h=0.08611, er=3.7136, w1=0.55734, w2=0.89028, n=4, tiles=6, L=5)['reduction_dB']

With six tiles on a side: L = 5 needs about 1-2 s and 0.5 GB for n = 4; L = 7 needs 3-10 s and 1.5-3 GB.
"""

from math import pi

import numpy as np
from scipy import fft, linalg, sparse, special
from scipy.sparse.linalg import LinearOperator, gmres

from square_solver import CUTOFF


def _layer(t, p, h, eps):
    x = t[:, None] / p
    y = x.T
    q = x * x + y * y
    g = np.sqrt(1 - q + 0j)
    b2 = eps - q
    b = np.sqrt(b2 + 0j)
    c = b / np.tan(2 * pi * h * b)
    te = 1 / (g + 1j * c)
    tm = g * b2 / (b2 + 1j * g * eps * c)
    d = (tm - te) / q
    return te + x * x * d, x * y * d


def _bare(h, e):
    b = np.sqrt(e + 0j)
    return 1 / (1 + 1j * b / np.tan(2 * pi * h * b))


def _roll(t):
    x = np.clip(t * 2 - 1, 0, 1)
    return 1 - x**4 * (35 - 84 * x + 70 * x * x - 20 * x**3)


def _patch(t, f, L):
    v = pi * t * f
    J = np.array([special.jv(m, v) for m in range(L + 1)])
    return J[:-1], 2 * np.arange(1, L + 1)[:, None] * J[1:] / v


def _axis(N, C, acc):
    """Integration nodes of one spectral axis: a contour below the real axis up to 0.78, then the real axis."""
    lo = 0.78
    hi = 1.50
    seg = int(np.ceil(max(18, N * 0.45) * acc))
    gl, gw = special.roots_legendre(18)

    def rule(a, b, m):
        h = (b - a) / m
        return (a + h * (np.arange(m)[:, None] + 0.5 + 0.5 * gl)).ravel(), np.tile(0.5 * h * gw, m)

    s, w = rule(0, lo, seg)
    strength = (0.121 if acc == 1 else 0.103) * min(1.0, 34 / max(N, 1))
    u = (s / lo) ** 2
    t = s * (1 - 1j * strength * (1 - u) ** 3)
    wl = w * (1 - 1j * strength * (1 - u) ** 2 * (1 - 7 * u))
    r, wr = rule(lo, hi, int(np.ceil((4 + N * 0.20) * acc)))
    t = np.r_[t, r]
    wl = np.r_[wl, wr * special.betainc(11, 11, (hi - r) / (hi - lo))]
    T = N + int(34 * acc)
    idx = np.arange(int(np.ceil(T * lo)), T * C + 1)
    v = idx / T
    wh = (2 * _roll(v / C) - _roll(2 * v / C)) * special.betainc(11, 11, np.minimum(1, (v - lo) / (hi - lo))) / T
    m = int(16 * acc)
    a = lo
    nodes = []
    R = []
    J = []
    W = []
    angle = pi * (np.arange(m) + 0.5) / m
    while a < C:
        b = min(C, a * 2)
        j = np.where((v >= a) & (v < b))[0]
        d = (a + b) / 2 + (b - a) / 2 * np.cos(angle)
        diff = v[j, None] - d
        H = (-1.0) ** np.arange(m) * np.sin(angle) / np.where(diff == 0, 1e-50, diff)
        H /= H.sum(axis=1)[:, None]
        R.extend(np.tile(np.arange(len(nodes), len(nodes) + m), len(j)))
        J.extend(np.repeat(j, m))
        W.extend((H * wh[j, None]).ravel())
        nodes.extend(d)
        a = b
    return np.r_[t, nodes], t, wl, v, sparse.csr_matrix((W, (R, J)), shape=(len(nodes), len(v))), idx, T


def _axis_moments(L, N, axis, f, g):
    nodes, t, w, v, S, idx, T = axis
    lt = [_patch(t, r, L) for r in [f, g]]
    hv = [_patch(v, r, L) for r in [f, g]]
    ix = (np.arange(L)[:, None] - np.arange(L)).ravel()
    a = 2 * pi * np.arange(N)[:, None] * t
    trig = [np.cos(a) * 2 * w, np.sin(a) * 2 * w]

    def calc(c, d):
        parity = c ^ d
        b = (lt[0][c][:, None, :] * lt[1][d]).reshape(L * L, -1)
        bh = (hv[0][c][:, None, :] * hv[1][d]).reshape(L * L, -1)
        S2 = S.tocoo()
        code = S2.row * T + idx[S2.col] % T
        data = np.array([np.bincount(code, weights=S2.data * x[S2.col], minlength=S.shape[0] * T) for x in bh])
        ht = fft.ifft(data.reshape(L * L, -1, T), axis=2)[:, :, :N].transpose(2, 0, 1) * (2 * T)
        P = (ix - parity) % 4
        m = np.empty((N, L * L, len(nodes)), complex)
        for j in range(4):
            s = np.where(P == j)[0]
            sign = 1 if j in [0, 3] else -1
            m[:, s, : len(t)] = sign * trig[j % 2][:, None, :] * b[None, s, :]
            m[:, s, len(t) :] = sign * (ht[:, s, :].real if j % 2 == 0 else ht[:, s, :].imag)
        return m.reshape(N * L * L, -1)

    return {(i, j): calc(i, j) for i in [0, 1] for j in [0, 1]}


def _kernel(N, p, h, eps, fs, L, C, acc):
    """Interaction of two patches as a function of their displacement."""
    a = _axis(N, C, acc)
    xx, xy = _layer(a[0], p, h, eps)
    V = len(fs)
    D = 2 * L * L
    K = np.empty((V, V, N, N, D, D), complex)
    c, m, l = np.indices((2, L, L)).reshape(3, -1)
    sx = (-1.0) ** (c + m)
    sy = (-1.0) ** (c + l)
    for i, f in enumerate(fs):
        for j, g in enumerate(fs):
            if i < j:
                continue
            T = _axis_moments(L, N, a, f, g)
            for e in [0, 1]:
                z = (T[1, 1 - e] @ (xx if e == 0 else -xy)) @ T[0, e].T
                Z = z.reshape(N, L, L, N, L, L).transpose(0, 3, 1, 4, 2, 5)
                K[i, j, :, :, : D // 2, e * D // 2 : (e + 1) * D // 2] = Z.reshape(N, N, D // 2, D // 2)
                K[i, j, :, :, D // 2 :, (1 - e) * D // 2 : (2 - e) * D // 2] = Z.transpose(1, 0, 3, 2, 5, 4).reshape(N, N, D // 2, D // 2)
            if i != j:
                rot = sx * sy
                K[j, i] = K[i, j].swapaxes(-1, -2) * rot[None, None, :, None] * rot
    return K, sx, sy


def _kernel_transform(K, sx, sy):
    """Discrete transform of the kernel over the displacements (block Toeplitz product)."""
    V, _, N, _, D, _ = K.shape
    H = np.zeros((N + 1, N + 1, V, D, V, D), complex)
    for a in range(V):
        for b in range(a + 1):
            R = K[a, b].transpose(2, 3, 0, 1)
            A = H[:, :, a, :, b, :].transpose(2, 3, 0, 1)
            for x in [1, -1]:
                for y in [1, -1]:
                    ii, jj = np.where(((sx[:, None] * sx) == x) & ((sy[:, None] * sy) == y))
                    for start in range(0, len(ii), 256):
                        ix = ii[start : start + 256]
                        iy = jj[start : start + 256]
                        d = R[ix, iy]
                        d = fft.dct(d, type=1, n=N + 1, axis=-2) if x > 0 else -1j * fft.dst(d[:, 1:, :], type=1, axis=-2)
                        d = fft.dct(d, type=1, n=N + 1, axis=-1) if y > 0 else -1j * fft.dst(d[:, :, 1:], type=1, axis=-1)
                        A[ix, iy, slice(None) if x > 0 else slice(1, N), slice(None) if y > 0 else slice(1, N)] = d
            if a != b:
                rot = sx * sy
                for i in range(0, N + 1, 2):
                    H[i : i + 2, :, b, :, a, :] = H[i : i + 2, :, a, :, b, :].swapaxes(-1, -2) * rot[None, None, :, None] * rot
    return H.reshape((N + 1) ** 2, V * D, V * D)


def _matrix_product(H, sx, sy, g, N):
    V = H.shape[-1] // len(sx)
    D = len(sx)
    N2 = N // 2
    assert N % 2 == 0 and np.all(g == g[::-1])
    mask = np.arange(N * N)
    sy1 = np.tile(sy, V)
    rot = sx * sy
    phase = np.exp(2j * pi * (N - 1) * np.arange(2 * N) / (2 * N))
    phase = (phase[1:N, None] * phase[None, :])[:, :, None] * np.tile(rot, V)
    jp = (-np.arange(2 * N)) % (2 * N)

    def product(x):
        U = np.zeros((N * N, V, D), complex)
        U[mask[: N * N // 2], g[: N * N // 2]] = x.reshape(-1, D)
        U[N * N // 2 :] = U[N * N // 2 - 1 :: -1] * rot
        E = fft.fft2(U.reshape(N, N, V * D), s=(2 * N, 2 * N), axes=(0, 1), overwrite_x=True)
        R = E[: N + 1]
        a = R[:, : N + 1].reshape(-1, V * D)
        b = R[:, jp[: N + 1]].reshape(-1, V * D) * sy1
        out = H @ np.stack((a, b), axis=-1)
        R[:, : N + 1] = out[:, :, 0].reshape(N + 1, N + 1, -1)
        R[:, N + 1 :] = out[:, :, 1].reshape(N + 1, N + 1, -1)[:, N - 1 : 0 : -1] * sy1
        E[N + 1 :] = (R[1:N] * phase)[::-1, jp, :]
        F = fft.ifft2(E, axes=(0, 1), overwrite_x=True)[:N2, :N]
        return F.reshape(-1, V, D)[mask[: N * N // 2], g[: N * N // 2]].ravel()

    return product


def _dense(K, g, N, project):
    V = K.shape[0]
    D = K.shape[-1]
    B = np.empty((V, V, N, N, 2, 2), complex)
    for i in range(V):
        for j in range(V):
            B[i, j] = ((project[i].T @ K[i, j].reshape(N * N, D, D)) @ project[j]).reshape(N, N, 2, 2)
    K = B
    sx = np.array([1, -1])
    sy = sx
    D = 2
    ix, iy = np.indices((N // 2, N)).reshape(2, -1)
    m = len(ix)
    out = np.empty((m * D, m * D), complex, order='F')
    for i in range(0, m, 16):
        s = slice(i, min(i + 16, m))
        b = 0.0
        for sign in [1, -1]:
            ox = ix if sign == 1 else N - 1 - ix
            oy = iy if sign == 1 else N - 1 - iy
            dx = ix[s, None] - ox
            dy = iy[s, None] - oy
            z = K[g[s, None], g[:m][None, :], abs(dx), abs(dy)]
            u = np.where(dx[:, :, None] < 0, sx, 1) * np.where(dy[:, :, None] < 0, sy, 1)
            z *= u[:, :, :, None] * u[:, :, None, :]
            if sign == -1:
                z *= sx * sy
            b = b + z
        out[i * D : (i + 16) * D, :] = b.transpose(0, 2, 1, 3).reshape(-1, D * m)
    return out


def _preconditioner(K, g, N):
    V = K.shape[0]
    D = K.shape[-1]
    IL = [0, D // 2]
    B = []
    P = []
    for v in range(V):
        U = linalg.inv(K[v, v, 0, 0])
        q = U[:, IL] @ linalg.inv(U[np.ix_(IL, IL)])
        B.append(U - q @ U[IL, :])
        P.append(q)
    LU = linalg.lu_factor(_dense(K, g, N, P), overwrite_a=True, check_finite=False)
    I = [np.where(g[: N * N // 2] == v)[0] for v in range(V)]

    def apply(x):
        X = x.reshape(-1, D)
        d = np.empty((len(X), 2), complex)
        y = np.empty_like(X)
        for v, j in enumerate(I):
            d[j] = X[j] @ P[v]
            y[j] = X[j] @ B[v].T
        a = linalg.lu_solve(LU, d.ravel(), check_finite=False).reshape(-1, 2)
        for v, j in enumerate(I):
            y[j] += a[j] @ P[v].T
        return y.ravel()

    return apply


def finite_checkerboard(p, h, er, w1, w2, n, loss_tangent=0.0, tiles=6, L=7, C=None, accuracy=1.0, rtol=1e-9):
    """tiles x tiles tiles with n x n patches each.  'power' is the backscattered power relative to a conductor of the same area."""
    N = tiles * n
    eps = er * (1 + 1j * loss_tangent)
    K, sx, sy = _kernel(N, p, h, eps, [w1, w2], L, C or CUTOFF[L], accuracy)
    z = _bare(h, eps)
    i = np.arange(N) // n
    g = ((i[:, None] + i) % 2).ravel()
    D = len(sx)
    b = np.zeros((N * N // 2, D), complex)
    b[:, 0] = 2 * z
    b = b.ravel()
    product = _matrix_product(_kernel_transform(K, sx, sy), sx, sy, g, N)
    pc = _preconditioner(K, g, N)
    A = LinearOperator((len(b), len(b)), matvec=lambda x: product(pc(x)), dtype=complex)
    y, info = gmres(A, b, atol=0, rtol=rtol, restart=150, maxiter=4)
    x = pc(y)
    residual = linalg.norm(product(x) - b) / linalg.norm(b)
    if info or residual > 2 * rtol:
        raise ArithmeticError('GMRES residual %.1e' % residual)
    c = x.reshape(-1, D)[:, [0, D // 2]]
    co = 2 * z - 1 - z * c[:, 0].mean()
    cross = -z * c[:, 1].mean()
    P = float(abs(co) ** 2 + abs(cross) ** 2)
    return dict(
        R=complex(co),
        cross=complex(cross),
        power=P,
        reduction_dB=float(-10 * np.log10(P)),
        residual=float(residual),
        patches=N * N,
        unknowns=D * N * N,
    )
