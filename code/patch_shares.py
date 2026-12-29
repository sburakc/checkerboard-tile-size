"""Share of every patch in the coupling error, equation (4) of the article (exact identity, no fitting).

from patch_shares import patch_shares
s = patch_shares(p=0.26912, h=0.08611, er=3.7136, w1=0.55734, w2=0.89028, n=6)
s['share_percent']           # (2, n, n): tiles A and B; the sum is 100
s['edge_net_share']          # net share of the patches next to the tile edges
"""

import numpy as np
from scipy import linalg

from square_solver import assemble, blocks


def _currents(p, h, eps, widths, n, L, C):
    """R, average x current of each patch (quarter of the tiles) and the admittance of the bare layer."""
    K = int(round((2 * n if n else 1) * C))
    B = blocks(n, L, K, p, widths)
    Z, v, sl, z0 = assemble(n, p, h, eps, B, K)
    x = linalg.solve(Z, 2 * z0 * v, assume_a='sym', check_finite=False)
    N = max(1, n)
    centre = np.arange(N) - (N - 1) / 2
    pos = [q for q in centre if q >= 0 for m in range(L) if q != 0 or m % 2 == 0]
    out = {}
    for (t, c, X, Y), s in zip(B, sl):
        if c:
            continue
        g = (v[s] * x[s]).reshape(len(X), len(Y))
        for i, a in enumerate(pos):
            for j, b in enumerate(pos):
                out[t, a, b] = out.get((t, a, b), 0) + g[i, j]
    return z0 * (2 - v @ x) - 1, out, z0


def patch_shares(p, h, er, w1, w2, n, loss_tangent=0.0, L=5, C=96):
    """The article uses L = 5 and C = 96 for these shares."""
    e = complex(er * (1 + 1j * loss_tangent))
    w = (w1 * p, w2 * p)
    T = [_currents(p, h, e, [x], 0, L, C) for x in w]
    R, out, z0 = _currents(p, h, e, list(w), n, L, C)
    s = [t[1][0, 0.0, 0.0] for t in T]
    delta = R - (T[0][0] + T[1][0]) / 2
    ring = {}
    magnitude = {}
    total = 0
    q = np.zeros((2, n, n))
    half = (n - 1) / 2
    for (t, a, b), g in out.items():
        copies = (1 if a == 0 else 2) * (1 if b == 0 else 2)
        c = -z0 * (g - copies / (2 * n * n) * s[t])
        k = int(round(half - max(a, b)))
        ring[k] = ring.get(k, 0) + (c * np.conj(delta)).real / abs(delta) ** 2
        magnitude[k] = magnitude.get(k, 0) + abs(c)
        total += c
        for i in {int(round(half + a)), int(round(half - a))}:
            for j in {int(round(half + b)), int(round(half - b))}:
                q[t, i, j] = 100 * (c * np.conj(delta)).real / abs(delta) ** 2 / copies
    area = 1 - ((n - 2) / n) ** 2
    return dict(
        power=float(abs(R) ** 2),
        delta=complex(delta),
        identity_residual=float(abs(total - delta)),
        share_percent=q,
        edge_area_share=area,
        edge_net_share=float(ring[0]),
        edge_magnitude_share_over_area_share=float(magnitude[0] / sum(magnitude.values()) / area),
        second_ring_net_share=float(ring.get(1, 0)),
    )
