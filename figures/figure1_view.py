"""Figure 1 of the article from data/figure1_surface.npz.

    python figures/figure1_view.py [folder]

(a) three-dimensional view of the computed patch current and scattered field, without the lettering of the article.  It needs
PyVista (pip install pyvista), which is not required by the rest of the package.  (b) share of every patch in the coupling error.
All dimensions are to scale.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'code')]
import style as st
from surface_field import field_magnitude, patch_current

D = np.load(os.path.join(HERE, '..', 'data', 'figure1_surface.npz'))
p, h, T, a = [float(D[k]) for k in ('period', 'thickness', 'checkerboard_period', 'tile_size')]
n = int(D['n'])
w = D['widths']


def view(path, periods=2):
    import pyvista as pv

    pv.OFF_SCREEN = True
    q = pv.Plotter(off_screen=True, window_size=(2400, 1700))
    q.set_background('white')
    S = periods * T
    g = np.linspace(-0.96, 0.96, 25)
    U, V = np.meshgrid(g, g, indexing='ij')
    patches = []
    for i in range(2 * n):
        for j in range(2 * n):
            v = w[(i // n + j // n) % 2]
            jx, jy = patch_current(D, i * 2 * n + j, U, V)
            s = np.sqrt(abs(jx) ** 2 + abs(jy) ** 2)
            for sx in range(periods):
                for sy in range(periods):
                    m = pv.StructuredGrid(i * p + sx * T + U * v / 2 / 0.96, j * p + sy * T + V * v / 2 / 0.96, 0 * U + 0.004)
                    m['J'] = s.ravel(order='F')
                    patches.append(m)
    top = np.percentile(np.concatenate([m['J'] for m in patches]), 97)
    q.add_mesh(pv.Box((-p / 2, S - p / 2, -p / 2, S - p / 2, -h, 0)), color='#e9e4d8', ambient=0.35)
    q.add_mesh(pv.Box((-p / 2, S - p / 2, -p / 2, S - p / 2, -h - 0.03, -h)), color='#8a8a8a')
    for m in patches:
        q.add_mesh(m, scalars='J', cmap='inferno', clim=(0, top), show_scalar_bar=False, lighting=False)
    Z = np.linspace(0.03, 2.0, 110)
    s = np.linspace(-p / 2, S - p / 2, 260)
    for side in (0, 1):  # scattered field in two vertical planes
        A, B = np.meshgrid(s, Z, indexing='ij')
        edge = np.full(A.size, S - p / 2)
        x, y = (A.ravel(), edge) if side == 0 else (edge * 0 - p / 2, A.ravel())
        f = np.concatenate([field_magnitude(D, x[i : i + 2000], y[i : i + 2000], B.ravel()[i : i + 2000]) for i in range(0, A.size, 2000)])
        m = pv.StructuredGrid(x.reshape(A.shape), y.reshape(A.shape), B)
        m['E'] = f.reshape(A.shape).ravel(order='F')
        q.add_mesh(m, scalars='E', cmap='GnBu', clim=(0, 1.8), show_scalar_bar=False, lighting=False)
    c0 = np.array([S / 2 - p / 2, S / 2 - p / 2, 0.02])
    t1 = 1 / (2 * a)
    arrow = lambda b, v, l, r, c: q.add_mesh(
        pv.Arrow(
            start=b,
            direction=v,
            scale=l,
            tip_length=0.16,
            tip_radius=0.045 * r / l,
            shaft_radius=0.017 * r / l,
            tip_resolution=40,
            shaft_resolution=40,
        ),
        color=c,
        smooth_shading=True,
    )
    arrow(c0 + [-0.72, -0.54, 2.75], (0, 0, -1), 1.3, 1.7, st.DARK)
    for i in (1, -1):
        for j in (1, -1):
            arrow(c0, (i * t1, j * t1, np.sqrt(1 - 2 * t1 * t1)), 2.0, 1.7, st.RED)
    arrow(c0, (0, 0, 1), 1.35, 1.7, st.BLUE)
    q.camera_position = [(S * 1.75, -S * 1.25, S * 1.12), (S * 0.47, S * 0.47, 0.62), (0, 0, 1)]
    q.camera.zoom(0.86)
    q.enable_anti_aliasing('ssaa')
    q.screenshot(path)


def shares(path):
    st.setup()
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    q = 2 * D['share_percent']
    tile = D['tile_index']
    m = q.shape[0]
    g, ax = plt.subplots(figsize=(80 / 25.4, 70 / 25.4), constrained_layout=True)
    norm = TwoSlopeNorm(0, -13, 13)
    cm = plt.get_cmap('RdBu_r')
    for i in range(m):
        for j in range(m):
            e = w[tile[i, j]] / p
            ax.add_patch(plt.Rectangle((i - e / 2, j - e / 2), e, e, fc=cm(norm(q[i, j])), ec=st.DARK, lw=0.35))
            if abs(q[i, j]) >= 0.5:
                ax.text(i, j, f'{q[i, j]:.0f}', ha='center', va='center', fontsize=6, color='white' if abs(q[i, j]) > 9 else 'black')
    for z in (-0.5, m / 2 - 0.5, m - 0.5):
        ax.axhline(z, color=st.DARK, lw=0.8)
        ax.axvline(z, color=st.DARK, lw=0.8)
    ax.set(
        xlim=(-0.5, m - 0.5),
        ylim=(-0.5, m - 0.5),
        xticks=[],
        yticks=[],
        xlabel=r'$x$, incident electric field $\rightarrow$',
        ylabel=r'$y$',
    )
    ax.set_aspect('equal')
    g.colorbar(
        plt.cm.ScalarMappable(norm, cm), ax=ax, label=r'share of $\delta$ (%), one tile A and one tile B = 100', ticks=[-12, -6, 0, 6, 12]
    )
    g.savefig(path, dpi=200)
    plt.close(g)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'output')
    os.makedirs(out, exist_ok=True)
    shares(os.path.join(out, 'Fig1b_shares.png'))
    try:
        view(os.path.join(out, 'Fig1a_view.png'))
    except ImportError:
        print('Fig1a_view.png is skipped: PyVista is not installed')
    print('written to', out)
