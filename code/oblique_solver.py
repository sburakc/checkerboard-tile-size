"""Checkerboard of square patches at oblique incidence in the plane y = 0 (TE or TM polarization).

Same basis functions, cutoff and units as square_solver.py (exp(-i omega t), lengths in wavelengths).  The mirror symmetry in x
is lost, therefore the number of unknowns is doubled and a dense matrix is solved (about 5 s and 0.3 GB for n = 5).

    from oblique_solver import checkerboard
    checkerboard(p=0.26912, h=0.08611, er=3.7136, w1=0.55734, w2=0.89028, n=4, theta_deg=15, polarization='TE')['reduction_dB']
"""

from math import pi, radians, sin

import numpy as np
from scipy import linalg, sparse, special

from square_solver import CUTOFF, _positions, spectral_grid, tail_weight
from stripe_solver import layer_admittance


def _shape(z, L):
    J = np.array([special.j0(z), special.j1(z)] + [special.jv(l, z) for l in range(2, L + 1)])
    A = 2 * np.arange(1, L + 1)[:, None] * J[1:] / np.where(z == 0, 1, z)
    A[0, z == 0] = 1.0
    return A, J[:-1]


def _blocks(n, p, widths, L, K, s, pol):
    t = 2 * n if n else 1
    u = np.arange(K + 1)
    axis = _positions(n, L, K)
    kx = np.r_[u, -u[1:]] / (t * p) + s
    ky = u / (t * p)
    order = np.concatenate([a[0] for a in axis])
    local = np.concatenate([np.c_[B, ((-1.0) ** (l + r))[:, None] * B[:, 1:]] for r, (l, B) in enumerate(axis)])
    out = []
    for tile, w in enumerate(widths):
        ax, bx = _shape(pi * w * kx, L)
        ay, by = _shape(pi * w * ky, L)
        for c in (0, 1):
            l, V = axis[c ^ pol]
            X = local * (ax if c == 0 else bx)[order]
            Y = V * (by if c == 0 else ay)[l]
            if len(Y):
                out.append((tile, c, X, Y))
    return out


def _assemble(n, p, h, eps, bl, K, s, pol, M):
    t = 2 * n if n else 1
    nodes, S = spectral_grid(K, M)
    signed = np.r_[nodes, -nodes[1:]]
    z = layer_admittance(s + signed / (t * p), nodes / (t * p), eps, h)
    u = np.arange(K + 1)
    wt = tail_weight(u, K)
    Sx = sparse.block_diag((S, S[1:, 1:]), format='csr')
    iu = np.r_[u, -u[1:]]
    steps = 2 if n else 1
    proj = []
    for r in range(steps):
        ix = np.flatnonzero(iu % steps == r)
        iy = slice(r, None, steps)
        proj.append(
            (
                ix,
                iy,
                Sx[:, ix].multiply(wt[abs(iu[ix])][None, :]).tocsr(),
                S[:, iy].multiply((wt[iy] * np.where(u[iy] > 0, 2.0, 1.0))[None, :]).tocsr(),
            )
        )
    size = np.cumsum([0] + [len(a) * len(b) for _, _, a, b in bl])
    sl = [slice(l, r) for l, r in zip(size[:-1], size[1:])]
    A = np.empty((size[-1], size[-1]), complex, order='F')
    v = np.zeros(size[-1])
    zr = [np.ascontiguousarray(g.real) for g in z]
    zi = [np.ascontiguousarray(g.imag) for g in z]
    for i, (a, c, X, Y) in enumerate(bl):
        if c == pol:
            v[sl[i]] = np.outer(X[:, 0], Y[:, 0]).ravel()
        for j, (b, d, U, V) in enumerate(bl[: i + 1]):
            part = 0
            for r, (ix, iy, Xp, Yp) in enumerate(proj):
                H = np.ascontiguousarray(X[:, ix])[:, None, :] * np.ascontiguousarray(U[:, ix])[None, :, :]
                Px = Xp @ H.reshape(len(X) * len(U), -1).T
                del H
                Py = Yp @ ((Y[:, None, iy] * V[None, :, iy]).reshape(len(Y) * len(V), -1).T)
                sign = -1 if a != b and r == 1 else 1
                part = part + sign * (Px.T @ (zr[c + d] @ Py) + 1j * (Px.T @ (zi[c + d] @ Py)))
            R = part.reshape(len(X), len(U), len(Y), len(V)).transpose(0, 2, 1, 3).reshape(len(X) * len(Y), -1)
            A[sl[i], sl[j]] = R
            if i != j:
                A[sl[j], sl[i]] = R.T
    return A, v, sl, z[2 * pol][0, 0]


def _far_field(n, p, h, eps, bl, sl, I, K, s, pol, Yin):
    T = p * (2 * n if n else 1)
    m = np.arange(-int(np.ceil(T * (1 + s))), int(np.ceil(T * (1 - s))) + 1)
    l = np.arange(int(np.ceil(T)) + 1)
    x = s + m[:, None] / T
    y = l[None, :] / T
    xx, xy, yy = layer_admittance(x.ravel(), y.ravel(), eps, h)
    J = np.zeros((2, len(m), len(l)), complex)
    ix = np.where(m >= 0, m, K - m)
    for (t, c, X, Y), q in zip(bl, sl):
        J[c] += ((-1.0) ** (m * t))[:, None] * (X[:, ix].T @ I[q].reshape(len(X), len(Y)) @ Y[:, : len(l)])
    Ex = -xx * J[0] - xy * J[1]
    Ey = -xy * J[0] - yy * J[1]
    i0 = np.flatnonzero(m == 0)[0]
    E = (Ex, Ey)
    E[pol][i0, 0] += 2 * Yin * (xx, yy)[pol][i0, 0] - 1.0
    rho = np.hypot(x, y)
    used = rho < 1 - 1.0e-12
    if n:
        used &= (m[:, None] + l[None, :]) % 2 == 0
    g = np.sqrt(np.maximum(0.0, 1 - rho**2))
    a = x / np.where(rho == 0, 1, rho)
    a[rho == 0] = 1.0
    b = y / np.where(rho == 0, 1, rho)
    count = used * np.where(l[None, :] == 0, 1, 2)
    powers = count * (g * abs(a * Ey - b * Ex) ** 2 + abs(a * Ex + b * Ey) ** 2 / np.where(used, g, 1)) / Yin
    return E[pol][i0, 0], E[1 - pol][i0, 0] / Yin, float(powers.sum()), int(count.sum())


def solve(p, h, eps, widths, n, theta_deg, polarization, L=7, C=None, M=14):
    """n = 0: uniform array (one width); n > 0: checkerboard (two widths, in wavelengths)."""
    C = C or CUTOFF[L]
    pol = {'TM': 0, 'TE': 1}[polarization]
    s = sin(radians(theta_deg))
    g = np.sqrt(1.0 - s * s)
    Yin = g if pol else 1.0 / g
    K = (2 * n if n else 1) * C
    bl = _blocks(n, p, widths, L, K, s, pol)
    A, v, sl, z0 = _assemble(n, p, h, complex(eps), bl, K, s, pol, M)
    I = linalg.solve(A, 2 * Yin * z0 * v, assume_a='sym', lower=True, overwrite_a=True, check_finite=False)
    R, cross, total, orders = _far_field(n, p, h, complex(eps), bl, sl, I, K, s, pol, Yin)
    assert abs(R - (z0 * (2 * Yin - v @ I) - 1)) < 1.0e-9
    return R, cross, total, orders, len(v)


def checkerboard(p, h, er, w1, w2, n, theta_deg, polarization, loss_tangent=0.0, L=7, C=None):
    """Cells at the same angle and polarization, and the complete checkerboard."""
    eps = er * (1 + 1j * loss_tangent)
    g1, g2 = [solve(p, h, eps, [w * p], 0, theta_deg, polarization, L, C)[0] for w in (w1, w2)]
    R, cross, total, orders, unknowns = solve(p, h, eps, [w1 * p, w2 * p], n, theta_deg, polarization, L, C)
    return dict(
        tile_size=n * p,
        gamma1=complex(g1),
        gamma2=complex(g2),
        phase_deviation_deg=float(abs(np.angle(-g1 * np.conj(g2), deg=True))),
        R=complex(R),
        power=float(abs(R) ** 2 + abs(cross) ** 2),
        reduction_dB=float(-10 * np.log10(abs(R) ** 2 + abs(cross) ** 2)),
        total_power=total,
        propagating_orders=orders,
        unknowns=unknowns,
    )
