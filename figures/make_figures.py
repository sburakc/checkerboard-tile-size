"""Draw figures 2 to 8 of the article from the files in data/.

    python figures/make_figures.py                       all figures to figures/output (pdf and png)
    python figures/make_figures.py --only 6 --out DIR    one figure
    python figures/make_figures.py --overview            overview.png of the README

Needs numpy and matplotlib.  With the font Times New Roman and matplotlib 3.11 the result is identical to the printed figures; other
fonts change only the lettering.  Figure 1 is a three-dimensional view and is drawn by figures/figure1_view.py.
"""

import argparse
import csv
import os
import sys
from math import sqrt

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path[:0] = [HERE, os.path.join(ROOT, 'code')]
import style as st

st.setup()
import matplotlib.pyplot as plt

MM = 1 / 25.4
LIMIT = 10**-0.5


def read(name):
    with open(os.path.join(ROOT, 'data', name), newline='') as f:
        return list(csv.DictReader(f))


col = lambda rows, k: np.array([float(r[k]) for r in rows])
cplx = lambda rows, k: col(rows, k + '_re') + 1j * col(rows, k + '_im')
dB = lambda P: -10 * np.log10(np.maximum(P, 1e-12))


def panel(ax, text):
    ax.set_title(text, loc='left', fontsize=8.6, pad=3)


def wilson(k, n, z=1.96):
    """95% interval of a proportion."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


def figure2():
    S = read('square_surfaces.csv')
    A = [r for r in S if r['group'] == '1']
    g, (a, b) = plt.subplots(1, 2, figsize=(160 * MM, 68 * MM), constrained_layout=True, width_ratios=[1.25, 1])
    x, y = col(A, 'phase_deviation_deg'), dB(col(A, 'power'))
    k = y < 10
    a.scatter(x[~k], y[~k], s=4, c=st.BLUE, lw=0, alpha=0.6, label=f'meets 10 dB ({(~k).sum()})')
    a.scatter(x[k], y[k], s=4, c=st.RED, lw=0, alpha=0.6, label=f'misses 10 dB ({k.sum()})')
    t = np.linspace(0.3, 37, 300)
    a.plot(t, -20 * np.log10(np.sin(np.radians(t / 2))), color=st.DARK, lw=1.1, label='cell phases alone', zorder=5)
    a.axhline(10, color=st.DARK, lw=0.6, ls=(0, (4, 2)))
    a.set(xlim=(0, 37), ylim=(0, 45), xlabel=r'Phase deviation $\Delta$ (deg)', ylabel='Specular reduction (dB)')
    a.legend(loc='upper right', frameon=True, framealpha=0.92, edgecolor='none', fontsize=7.6)
    panel(a, '(a)')
    e = [(1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4)]
    X = np.arange(len(e))
    size, dev, P = (col(S, q) for q in ('tile_size', 'phase_deviation_deg', 'power'))
    for d0, c, ls, mk, kx in ((37, st.RED, st.DASHED, 's', -0.09), (30, st.ORANGE, '-', '^', 0), (20, st.BLUE, '-', 'o', 0.09)):
        n = [((size >= lo) & (size < hi) & (dev <= d0)) for lo, hi in e]
        s = [(int((P[m] > 0.1).sum()), int(m.sum())) for m in n]
        p = np.array([u / v for u, v in s]) * 100
        w = np.array([wilson(u, v) for u, v in s]) * 100
        b.errorbar(
            X + kx,
            p,
            [p - w[:, 0], w[:, 1] - p],
            color=c,
            lw=1.1,
            ls=ls,
            marker=mk,
            ms=3.6,
            capsize=2,
            elinewidth=0.7,
            label=rf'within $\pm{d0}^\circ$',
        )
    b.set_xticks(X, [f'{lo:g}–{hi:g}' for lo, hi in e])
    b.set(xlabel=r'Tile size $a/\lambda$', ylabel='Surfaces missing 10 dB (%)', ylim=(0, 60))
    b.legend(loc='upper right')
    panel(b, '(b)')
    return g


def figure3():
    T = read('stripe_errors.csv')
    C = read('circular_surfaces.csv')
    g, ax = plt.subplots(1, 2, figsize=(160 * MM, 62 * MM), constrained_layout=True, sharey=True)
    for a, x, y, name, p, c in (
        (ax[0], col(T, 'tile_size'), abs(cplx(T, 'delta')), 'Square patches', '(a)', st.BLUE),
        (ax[1], col(C, 'tile_size'), col(C, 'delta_abs'), 'Circular patches', '(b)', st.GREEN),
    ):
        q = np.percentile(x * y, 95)
        a.scatter(x, y, s=4, c=c, lw=0, alpha=0.5)
        t = np.linspace(1, 4.1, 200)
        a.plot(t, 0.5 / t, color=st.DARK, lw=1.1)
        a.text(
            0.96,
            0.93,
            f'{name}, {len(x)} surfaces\n95% of $|\\delta|a/\\lambda$ below {q:.3f}',
            transform=a.transAxes,
            ha='right',
            va='top',
            fontsize=7.8,
        )
        a.set(xlabel=r'Tile size $a/\lambda$', xlim=(1, 4.1), ylim=(0, 0.72))
        panel(a, p)
    ax[0].set_ylabel(r'Coupling error $|\delta|$')
    ax[0].annotate(r'$0.50\,\lambda/a$', (2.05, 0.5 / 2.05), (2.5, 0.40), fontsize=7.8, arrowprops=dict(arrowstyle='-', lw=0.5))
    return g


def figure4():
    T = read('stripe_errors.csv')
    g, ax = plt.subplots(1, 3, figsize=(160 * MM, 60 * MM), constrained_layout=True)
    ds = cplx(T, 'delta').conj()            # stored with exp(-i omega t), drawn with the exp(+j omega t) of the article
    dt = (cplx(T, 'delta_x') + cplx(T, 'delta_y')).conj()
    size = col(T, 'tile_size')
    z = size >= 1.5
    for a, h, name, p in ((ax[0], np.real, 'Re', '(a)'), (ax[1], np.imag, 'Im', '(b)')):
        a.plot([-0.8, 0.8], [-0.8, 0.8], **st.REFERENCE)
        a.scatter(h(dt)[~z], h(ds)[~z], s=4, c=st.RED, lw=0, alpha=0.45, label=r'$a<1.5\lambda$')
        a.scatter(h(dt)[z], h(ds)[z], s=4, c=st.BLUE, lw=0, alpha=0.55, label=r'$a\geq1.5\lambda$', zorder=3)
        a.set(
            xlim=(-0.6, 0.6),
            ylim=(-0.6, 0.6),
            xlabel=rf'{name}$(\delta_x+\delta_y)$, stripes',
            ylabel=rf'{name}$(\delta)$, checkerboard',
            xticks=[-0.5, 0, 0.5],
            yticks=[-0.5, 0, 0.5],
        )
        a.set_aspect('equal')
        panel(a, p)
    ax[0].legend(loc='lower right', markerscale=2, handletextpad=0.2)
    P = col(T, 'power')
    e = [(1, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4.2)]

    def accuracy(q, m):
        t = P[m] > 0.1
        q = q[m] > 0.1
        return 50 * ((q & t).sum() / max(1, t.sum()) + (~q & ~t).sum() / max(1, (~t).sum()))

    s = {k: [accuracy(col(T, k), (size >= lo) & (size < hi)) for lo, hi in e] for k in ('power_with_stripes', 'power_cells_only')}
    X = np.arange(6)
    ax[2].plot(X, s['power_cells_only'], color=st.GREY, lw=2.2, label='cell phases alone')
    ax[2].plot(X, s['power_with_stripes'], color=st.BLUE, lw=1.1, marker='o', label='with the two stripes')
    ax[2].set_xticks(
        X, ['1–1.5', '1.5–2', '2–2.5', '2.5–3', '3–3.5', '3.5–4'], fontsize=7.6, rotation=35, ha='right', rotation_mode='anchor'
    )
    ax[2].set(xlabel=r'Tile size $a/\lambda$', ylabel='Balanced accuracy (%)', ylim=(40, 102))
    ax[2].legend(loc='center right')
    panel(ax[2], '(c)')
    return g


def figure5():
    W = read('wave_series.csv')
    F = read('wave_families.csv')
    R = read('wave_periods.csv')
    order = sorted(F, key=lambda r: float(r['oscillation_ratio']))
    family = order[len(order) // 2]['family']
    g, ax = plt.subplots(1, 3, figsize=(160 * MM, 60 * MM), constrained_layout=True, width_ratios=[1.35, 1, 1])
    for loss, s in (
        (0.0, dict(st.FIRST, marker='o', ms=2.4, label='lossless')),
        (0.05, dict(st.SECOND, marker='s', ms=2.2, label='loss tangent 0.05')),
    ):
        q = sorted([r for r in W if r['family'] == family and float(r['loss_tangent']) == loss], key=lambda r: float(r['tile_size']))
        ax[0].plot(col(q, 'tile_size'), abs(col(q, 'tile_size') * (cplx(q, 'delta_x') + cplx(q, 'delta_y'))), **s)
    ax[0].set(xlabel=r'Tile size $a/\lambda$', ylabel=r'$|\delta_x+\delta_y|\,a/\lambda$', ylim=(0, 0.76))
    ax[0].legend(loc='upper right', ncol=2, columnspacing=1)
    panel(ax[0], '(a)')
    q = [r for r in R if r['used'] == '1' and r['nearest_beta_over_k']]
    ax[1].plot([1, 2], [1, 2], **st.REFERENCE)
    for y, c, m in (('x', st.BLUE, 'o'), ('y', st.RED, '^')):
        u = [r for r in q if r['stripes'] == y]
        ax[1].plot(
            col(u, 'nearest_beta_over_k'),
            col(u, 'wavelength_over_T'),
            ls='',
            marker=m,
            ms=3.6,
            mfc='none',
            mec=c,
            mew=0.8,
            label=f'{y} stripes',
        )
    ax[1].set(
        xlabel=r'Guided wave $\beta/k$, one cell',
        ylabel=r'Oscillation of $\delta_xa$, $\delta_ya$, $\lambda/T$',
        xlim=(1, 1.75),
        ylim=(0.65, 1.9),
    )
    ax[1].legend(loc='lower right')
    panel(ax[1], '(b)')
    for i, (k, c) in enumerate((('oscillation', st.BLUE), ('mean_abs', st.DARK))):
        r = col(F, k + '_loss_005') / col(F, k + '_lossless')
        ax[2].plot(np.full(len(r), i) + np.linspace(-0.16, 0.16, len(r)), np.sort(r), ls='', marker='o', ms=2.6, color=c, alpha=0.6, mew=0)
        ax[2].plot([i - 0.24, i + 0.24], [np.median(r)] * 2, color=c, lw=1.6)
    ax[2].set_xticks([0, 1], ['oscillation', 'mean'])
    ax[2].set(ylabel=r'Lossy / lossless', ylim=(0, 1.05), xlim=(-0.5, 1.5))
    panel(ax[2], '(c)')
    return g


def chart(a, C=0.5):
    S = read('square_surfaces.csv')
    D = read('circular_surfaces.csv')
    x, y, P = (np.concatenate([col(S, k), col(D, k)]) for k in ('tile_size', 'phase_deviation_deg', 'power'))
    k = P > 0.1
    u = np.random.default_rng(6).permutation(len(x))
    a.scatter(x[u], y[u], s=4.5, c=np.where(k[u], st.RED, st.BLUE), lw=0, alpha=0.5)
    for c, label in ((st.BLUE, 'meets 10 dB'), (st.RED, 'misses 10 dB')):
        a.scatter([], [], s=9, c=c, lw=0, label=label)
    t = np.linspace(C / LIMIT + 1e-6, 4.1, 300)
    a.plot(t, np.degrees(2 * np.arcsin(LIMIT - C / t)), color=st.DARK, lw=1.4, zorder=5, label=r'$2\,\arcsin(0.316-0.50\lambda/a)$')
    a.set(xlim=(1, 4.1), ylim=(0, 37), xlabel=r'Tile size $a/\lambda$', ylabel=r'Phase deviation $\Delta$ (deg)')
    m = np.where(x > C / LIMIT, np.degrees(2 * np.arcsin(np.clip(LIMIT - C / x, 0, 1))), -1)
    f = (y <= m) & k
    a.plot(x[f], y[f], ls='', marker='o', ms=8, mfc='none', mec='black', mew=0.9, zorder=6)


def figure6():
    g, a = plt.subplots(figsize=(109 * MM, 80 * MM), constrained_layout=True)
    chart(a)
    a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, markerscale=2, columnspacing=1.2, handletextpad=0.4)
    return g


def predicted_band(ok, start):
    """Largest interval around the design frequency in which the phase rule holds."""
    lo = hi = start
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(ok) - 1 and ok[hi + 1]:
        hi += 1
    return lo, hi


def figure7():
    E = read('band_example.csv')
    q1, q2 = ([r for r in E if r['tile_factor'] == c] for c in '12')
    Z = {}
    g, (a, b) = plt.subplots(1, 2, figsize=(160 * MM, 64 * MM), constrained_layout=True, width_ratios=[1.5, 1])
    f = col(q1, 'f_over_f0')
    lo, hi = predicted_band(col(q1, 'phase_deviation_deg') <= 37, int(np.argmin(abs(f - 1))))
    for r in read('band_scan.csv'):
        Z.setdefault((int(r['design']), int(r['tile_factor'])), []).append(
            (int(r['step']), float(r['phase_deviation_deg']), float(r['power']))
        )
    share = {1: [], 2: []}
    for i in range(60):
        v = sorted(Z[i, 1])
        l_, h_ = predicted_band([p[1] <= 37 for p in v], 20)
        for c in (1, 2):
            share[c].append(100 * np.mean([p[2] <= 0.1 for p in sorted(Z[i, c])[l_ : h_ + 1]]))
    a.axvspan(f[lo], f[hi], color='#eef3f7', lw=0, zorder=0)
    a.plot(f, -10 * np.log10(col(q1, 'power_cells_only')), **dict(st.REFERENCE, label='cell phases alone'))
    a.plot(f, dB(col(q1, 'power')), **dict(st.FIRST, label=r'$n=4$'))
    a.plot(f, dB(col(q2, 'power')), **dict(st.SECOND, label=r'$n=8$'))
    a.axhline(10, color=st.DARK, lw=0.6, ls=(0, (4, 2)))
    a.set(xlim=(0.8, 1.2), ylim=(0, 50), xlabel=r'Relative frequency $f/f_0$', ylabel='Specular reduction (dB)')
    a.legend(loc='upper right', borderaxespad=0.2)
    panel(a, '(a)')
    b.plot([0, 100], [0, 100], **st.REFERENCE)
    b.plot(share[1], share[2], ls='', marker='o', ms=3.4, mfc='none', mec=st.BLUE, mew=0.8)
    b.set(
        xlim=(-3, 103),
        ylim=(-3, 103),
        xlabel=r'Band which meets 10 dB, $n$ cells (%)',
        ylabel=r'Same band, $2n$ cells (%)',
        xticks=range(0, 101, 25),
        yticks=range(0, 101, 25),
    )
    b.set_aspect('equal')
    panel(b, '(b)')
    return g


def figure8():
    O = read('oblique_surfaces.csv')
    g, (a, b) = plt.subplots(1, 2, figsize=(160 * MM, 60 * MM), constrained_layout=True)
    cases = [('15', 'TE'), ('15', 'TM'), ('30', 'TE'), ('30', 'TM')]
    colours = (st.BLUE, st.RED, st.GREEN, st.ORANGE)
    sets = [[r for r in O if r['theta_deg'] == t and r['polarization'] == p] for t, p in cases]
    for i, q in enumerate(sets):
        m = int((col(q, 'power') > 0.1).sum())
        lo, hi = wilson(m, len(q))
        a.bar(i, 100 * m / len(q), color=colours[i], width=0.62)
        a.errorbar(i, 100 * m / len(q), [[100 * (m / len(q) - lo)], [100 * (hi - m / len(q))]], color=st.DARK, lw=0.8, capsize=2)
    a.set_xticks(range(4), [rf'{t}$^\circ$ {p}' for t, p in cases])
    a.set(ylabel='Surfaces missing 10 dB (%)', ylim=(0, 70))
    panel(a, '(a)')
    for (t, p), q, c, m in zip(cases, sets, colours, 'o^sD'):
        b.plot(
            col(q, 'phase_deviation_deg'),
            dB(col(q, 'power')),
            ls='',
            marker=m,
            ms=2.8,
            mfc='none',
            mec=c,
            mew=0.7,
            label=rf'{t}$^\circ$ {p}',
        )
    b.axhline(10, color=st.DARK, lw=0.6, ls=(0, (4, 2)))
    b.set(xlim=(0, 37), ylim=(0, 40), xlabel='Phase deviation at the same angle (deg)', ylabel='Specular reduction (dB)')
    b.legend(loc='upper right', ncol=2, columnspacing=0.8, frameon=True, framealpha=1, edgecolor=st.GREY, fancybox=False)
    panel(b, '(b)')
    return g


def overview(path):
    """Surface with the current of its patches, the failure of the phase rule and the chart of the phase margin."""
    from surface_field import patch_current

    d = np.load(os.path.join(ROOT, 'data', 'figure1_surface.npz'))
    g, ax = plt.subplots(1, 3, figsize=(230 * MM, 78 * MM), constrained_layout=True, width_ratios=[1, 1.12, 1.3])
    a = ax[0]
    p, n = float(d['period']), int(d['n'])
    w = d['widths']
    t = np.linspace(-0.96, 0.96, 25)
    U, V = np.meshgrid(t, t, indexing='ij')
    cells = []
    for i in range(2 * n):
        for j in range(2 * n):
            v = float(w[(i // n + j // n) % 2])
            jx, jy = patch_current(d, i * 2 * n + j, U, V)
            cells.append((i * p + U * v / 2 / 0.96, j * p + V * v / 2 / 0.96, np.sqrt(abs(jx) ** 2 + abs(jy) ** 2)))
    top = np.percentile(np.concatenate([c[2] for c in cells]), 97)
    a.set_facecolor('#e9e4d8')
    for x, y, c in cells:
        im = a.pcolormesh(x, y, c / top, cmap='inferno', vmin=0, vmax=1, shading='gouraud', rasterized=True)
    T = 2 * n * p
    a.axvline(n * p - p / 2, color='white', lw=0.8, ls=(0, (4, 3)))
    a.axhline(n * p - p / 2, color='white', lw=0.8, ls=(0, (4, 3)))
    a.set(xlim=(-p / 2, T - p / 2), ylim=(-p / 2, T - p / 2), xlabel=r'$x/\lambda$', ylabel=r'$y/\lambda$')
    a.set_aspect('equal')
    g.colorbar(im, ax=a, shrink=0.62, pad=0.02, ticks=[0, 1], label='Patch current (relative)')
    panel(a, r'One period, $a=1.08\lambda$: 9.4 dB instead of 22 dB')
    S = [r for r in read('square_surfaces.csv') if r['group'] == '1']
    b = ax[1]
    x, y = col(S, 'phase_deviation_deg'), dB(col(S, 'power'))
    k = y < 10
    b.scatter(x[~k], y[~k], s=4, c=st.BLUE, lw=0, alpha=0.6)
    b.scatter(x[k], y[k], s=4, c=st.RED, lw=0, alpha=0.6)
    q = np.linspace(0.3, 37, 300)
    b.plot(q, -20 * np.log10(np.sin(np.radians(q / 2))), color=st.DARK, lw=1.1, label='cell phases alone')
    b.axhline(10, color=st.DARK, lw=0.6, ls=(0, (4, 2)))
    b.set(xlim=(0, 37), ylim=(0, 45), xlabel=r'Phase deviation $\Delta$ (deg)', ylabel='Specular reduction (dB)')
    b.legend(loc='upper right')
    panel(b, r'Phase rule, $a=1$–$1.5\lambda$: %d of %d miss 10 dB' % (k.sum(), len(k)))
    chart(ax[2])
    panel(ax[2], 'Phase margin: 560 of 562 below the curve meet 10 dB')
    ax[2].legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=3, markerscale=2, columnspacing=1.2, handletextpad=0.4)
    g.savefig(path, dpi=200)
    plt.close(g)


NAMES = {
    2: ('Fig2_rule', figure2),
    3: ('Fig3_envelope', figure3),
    4: ('Fig4_edges', figure4),
    5: ('Fig5_waves', figure5),
    6: ('Fig6_chart', figure6),
    7: ('Fig7_band', figure7),
    8: ('Fig8_oblique', figure8),
}


def draw(number, folder):
    name, function = NAMES[number]
    os.makedirs(folder, exist_ok=True)
    g = function()
    g.savefig(os.path.join(folder, name + '.pdf'))
    g.savefig(os.path.join(folder, name + '.png'), dpi=200)
    plt.close(g)
    return os.path.join(folder, name + '.png')


if __name__ == '__main__':
    c = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    c.add_argument('--out', default=os.path.join(HERE, 'output'))
    c.add_argument('--only', type=int, choices=sorted(NAMES))
    c.add_argument('--overview', action='store_true')
    q = c.parse_args()
    if q.overview:
        overview(os.path.join(ROOT, 'overview.png'))
        print('overview.png')
        sys.exit()
    for i in [q.only] if q.only else sorted(NAMES):
        print(os.path.relpath(draw(i, q.out)))
