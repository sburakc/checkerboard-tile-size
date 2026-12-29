"""Three-dimensional finite element solution of the checkerboard at normal incidence (lossless layer, square patches).

Needs NGSolve (pip install ngsolve), which is not required by the rest of the package.  One quarter of a tile pair is meshed; the
walls normal to x are electric and those normal to y are magnetic walls.  The mesh is refined geometrically towards the patch edges
and corners (hp refinement), the unknown is the scattered electric field, and the open side is closed by the exact sum of the Floquet
modes.  It shares nothing with the integral-equation codes.

    python code/finite_element.py --p 0.28 --h 0.06 --er 4.4 --w1 0.4 --w2 0.6866 --n 4 --order 2
Meshes of the article: order 3 with two edge layers for n <= 9 and order 2 with two edge layers for n >= 10.
"""

import argparse
import time

import numpy as np


def solve(p, h, er, w1, w2, n, order=3, edge_layers=2, layer_ratio=0.1, edge_mesh_size=0.2, height=0.4, threads=1):
    """w1, w2 divided by p.  n > 0: checkerboard, n = 0: uniform array of cell 1, n = -1: uniform array of cell 2."""
    import ngsolve
    from netgen.occ import Axes, Box, Glue, OCCGeometry, WorkPlane, X, Y, Z  # noqa: F401
    from ngsolve import (
        BND,
        CF,
        HCurl,
        BilinearForm,
        GridFunction,
        Integrate,
        LinearForm,
        Mesh,
        SetNumThreads,
        TaskManager,
        cos,
        curl,
        ds,
        dx,
        sin,
        x,
        y,
    )

    ngsolve.ngsglobals.msg_level = 0
    SetNumThreads(threads)
    start = time.time()
    H = height
    k = 2 * np.pi
    ke = edge_mesh_size
    if n > 0:
        a = n * p
        centres = [((i + 0.5) if n % 2 == 0 else i) * p for i in range(n + 1)]
        width = lambda u, v: w1 if ((u < a / 2) == (v < a / 2)) else w2
    else:
        a = p / 2
        centres = [0.0]
        width = lambda u, v: w1 if n == 0 else w2
    S = Box((0, 0, 0), (a, a, h))
    S.mat('d')
    A = Box((0, 0, h), (a, a, h + H))
    A.mat('h')
    faces = []
    area = 0
    for cx in centres:
        for cy in centres:
            w = width(cx, cy) * p / 2
            x0, x1, y0, y1 = max(0, cx - w), min(a, cx + w), max(0, cy - w), min(a, cy + w)
            if x1 - x0 < 1e-9 or y1 - y0 < 1e-9:
                continue
            f = WorkPlane(Axes((x0, y0, h), Z)).Rectangle(x1 - x0, y1 - y0).Face()
            f.name = 'patch'
            faces.append(f)
            area += (x1 - x0) * (y1 - y0)
            for e in f.edges:
                e.maxh = ke
                q = e.center
                if min(abs(abs(q.x - cx) - w), abs(abs(q.y - cy) - w)) < 1e-9:
                    e.hpref = 1  # an edge cut by a symmetry plane is not singular
            for v in f.vertices:
                if abs(abs(v.p.x - cx) - w) < 1e-9 and abs(abs(v.p.y - cy) - w) < 1e-9:
                    v.hpref = 1
    G = Glue([S, A] + faces)
    for f in G.faces:
        m = f.center
        if f.name == 'patch':
            f.maxh = 2.5 * ke
            continue
        f.name = (
            'xw'
            if min(abs(m.x), abs(m.x - a)) < 1e-8
            else 'yw'
            if min(abs(m.y), abs(m.y - a)) < 1e-8
            else 'ground'
            if abs(m.z) < 1e-8
            else 'top'
            if abs(m.z - h - H) < 1e-8
            else 'inner'
        )
    mesh = Mesh(OCCGeometry(G).GenerateMesh(maxh=0.2, grading=0.45))
    if edge_layers:
        mesh.RefineHP(edge_layers, layer_ratio)
    assert abs(Integrate(1, mesh, BND, definedon=mesh.Boundaries('patch')) - area) < 1e-7 * max(1, area)
    V = HCurl(mesh, order=order, dirichlet='patch|xw|ground')
    u, v = V.TnT()
    eps = mesh.MaterialCF({'d': er}, default=1.0)
    pi = np.pi
    k1 = k * np.sqrt(er)
    q = k1 / np.tan(k1 * h)
    R0 = (1j * k + q) / (1j * k - q)  # bare layer
    B = BilinearForm(V, symmetric=True, condense=True)
    B += (curl(u) * curl(v) - k * k * eps * u * v) * dx
    g = GridFunction(V)
    g.Set(CF((1, 0, 0)), definedon=mesh.Boundaries('patch'))
    modes = [(CF((1, 0, 0)) / a, k)]
    mm = int(np.ceil(a / pi * np.sqrt(k * k + (4.5 / H) ** 2)))
    for i in range(mm + 1):
        for j in range(mm + 1):
            if i == j == 0:
                continue
            kx, ky = i * pi / a, j * pi / a
            kt = np.hypot(kx, ky)
            kz = np.sqrt(complex(k * k - kt * kt))
            nr = np.sqrt((2 if i else 1) * (2 if j else 1)) / a / kt
            if kz.imag * H > 4.5:
                continue
            if j:
                modes.append((nr * CF((ky * cos(kx * x) * cos(ky * y), kx * sin(kx * x) * sin(ky * y), 0)), kz))
            if i:
                modes.append((nr * CF((kx * cos(kx * x) * cos(ky * y), -ky * sin(kx * x) * sin(ky * y), 0)), k * k / kz))

    def load(e):
        f = LinearForm(V)
        f += e * v.Trace() * ds('top', bonus_intorder=8)
        f.Assemble()
        return f

    with TaskManager():
        B.Assemble()
        inverse = B.mat.Inverse(V.FreeDofs(True), inverse='sparsecholesky')
        used = np.zeros(V.ndof, dtype=bool)
        W = []
        Xs = []
        r = g.vec.CreateVector()
        r.data = -B.mat * g.vec
        r2 = g.vec.CreateVector()
        r2.data = inverse * r
        g.vec.data += r2
        z = g.vec.CreateVector()
        for e, _ in modes:
            used |= load(e).vec.FV().NumPy() != 0
        I = np.nonzero(used)[0]
        for e, _ in modes:
            f = load(e)
            z.data = inverse * f.vec
            W.append(f.vec.FV().NumPy()[I].copy())
            Xs.append(z.FV().NumPy()[I].copy())
    W = np.array(W)
    C = W @ np.array(Xs).T
    d = W @ g.vec.FV().NumPy()[I]
    Y_ = np.array([-1j * c for _, c in modes])
    E0 = -(1 + R0)
    t = np.linalg.solve(np.eye(len(modes)) + C * Y_[None, :], d * E0)
    R = R0 + t[0] / a * np.exp(-1j * k * H)
    other = sum(abs(t[i]) ** 2 * (c.real / k) for i, (_, c) in enumerate(modes) if abs(c.imag) < 1e-12 and i) / a**2
    return dict(
        R=complex(R),
        power=float(abs(R) ** 2),
        reduction_dB=float(-20 * np.log10(abs(R))),
        total_power=float(abs(R) ** 2 + other),
        elements=mesh.ne,
        degrees_of_freedom=V.ndof,
        unknowns=int(sum(V.FreeDofs(True))),
        seconds=round(time.time() - start, 1),
    )


if __name__ == '__main__':
    c = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for name in ('p', 'h', 'er', 'w1', 'w2'):
        c.add_argument('--' + name, type=float, required=True)
    c.add_argument('--n', type=int, required=True)
    c.add_argument('--order', type=int, default=3)
    c.add_argument('--threads', type=int, default=1)
    q = c.parse_args()
    for key, value in solve(q.p, q.h, q.er, q.w1, q.w2, q.n, q.order, threads=q.threads).items():
        print('%-20s %s' % (key, value))
