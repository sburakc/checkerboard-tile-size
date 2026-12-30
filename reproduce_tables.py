"""Recompute the numbers of the article from the stored data and compare them with the printed values.

    python reproduce_tables.py

Needs numpy and scipy (about half a minute).  Every line shows where the number appears, the printed value, the value found and
PASS or FAIL.  A printed value passes when the found value is within half a unit of its last digit; inequalities are checked as
stated.  Only the files of this package are read.  The last line counts the checks.
"""

import csv
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
sys.path[:0] = [HERE, os.path.join(HERE, 'code')]
import phase_margin as pm
import wave_analysis as wa

start = time.time()
R = []


def show(where, printed, found, ok):
    R.append(bool(ok))
    print('%-4s %-88s printed %-16s found %s' % ('PASS' if ok else 'FAIL', where, printed, found))


def rounds(where, printed, value, up=False):
    """printed: string of the article; the value is compared at its precision (up: rounded upwards, for 'at most')."""
    nd = len(printed.split('.')[1]) if '.' in printed else 0
    v = math.ceil(value * 10**nd - 1e-9) / 10**nd if up else value
    show(where, printed, '%.*f' % (nd + 2, value), abs(v - float(printed)) <= 0.5 * 10**-nd + 1e-9)


def equal(where, printed, value):
    show(where, str(printed), str(value), value == printed)


def holds(where, statement, value, ok):
    show(where, statement, value, ok)


def section(text):
    print('\n--- ' + text)


def read(name):
    with open(os.path.join(DATA, name), newline='') as f:
        return list(csv.DictReader(f))


num = lambda rows, k: np.array([float(r[k]) for r in rows])
cplx = lambda rows, k: num(rows, k + '_re') + 1j * num(rows, k + '_im')
dB = lambda P: -10 * np.log10(P)
S = read('square_surfaces.csv')
T = read('stripe_errors.csv')
E = read('edge_shares.csv')
D = read('circular_surfaces.csv')
assert [r['surface_id'] for r in S] == [r['surface_id'] for r in T] == [r['surface_id'] for r in E]
W1, W2 = ('w1_over_p', 'w2_over_p'), ('d1_over_p', 'd2_over_p')


def pairs(rows, w):
    """Index of the pair of cells of every surface (equal geometry of the two cells)."""
    g = np.array([[round(float(r[k]), 7) for k in ('period', 'thickness', 'permittivity') + w] for r in rows])
    return np.unique(g, axis=0, return_inverse=True)[1].ravel()


a, P, dev, loss, gs = num(S, 'tile_size'), num(S, 'power'), num(S, 'phase_deviation_deg'), num(S, 'loss_tangent'), pairs(S, W1)
delta, R0 = cplx(T, 'delta'), cplx(T, 'R0')
fail = P > 0.1
ac, Pc, devc, lossc, gc = num(D, 'tile_size'), num(D, 'power'), num(D, 'phase_deviation_deg'), num(D, 'loss_tangent'), pairs(D, W2)
dc = cplx(D, 'delta')
R0c = (cplx(D, 'gamma1') + cplx(D, 'gamma2')) / 2
failc = Pc > 0.1
first = np.array([r['group'] == '1' for r in S])
a_all, P_all, dev_all, R0_all = np.r_[a, ac], np.r_[P, Pc], np.r_[dev, devc], np.r_[abs(R0), abs(R0c)]
f_all = P_all > 0.1
g_all = np.r_[gs, gc + 10**6]
print('Reproduction of the numbers of the article from data/ (checkerboard-tile-size 1.1.1)')

section('Section 2: phase rule')
rounds('Sec. 2.2: 2 arcsin(10^(-1/2)) (deg)', '36.9', 2 * math.degrees(math.asin(10**-0.5)))
rounds('Sec. 4.1: exact window (deg)', '36.87', 2 * math.degrees(math.asin(10**-0.5)))
lossless = loss == 0
holds(
    'Sec. 2.2: |R0| = sin(deviation/2) for the lossless surfaces',
    'equal',
    '%.1e' % abs(abs(R0) - np.sin(np.radians(dev / 2)))[lossless].max(),
    abs(abs(R0) - np.sin(np.radians(dev / 2)))[lossless].max() < 1e-9,
)
r0f = np.array(
    [
        pm.average_magnitude(
            float(r['gamma1_phase_deg']), float(r['gamma2_phase_deg']), float(r['gamma1_magnitude']), float(r['gamma2_magnitude'])
        )
        for r in S
    ]
)
holds(
    'Eq. (6): |R0| from magnitudes and phases, all square surfaces',
    'equal',
    '%.1e' % abs(r0f - abs(R0)).max(),
    abs(r0f - abs(R0)).max() < 1e-9,
)
holds(
    'Eq. (4): identity residual, all square surfaces',
    'exact',
    '%.1e' % num(E, 'identity_residual').max(),
    num(E, 'identity_residual').max() < 1e-12,
)
holds('Eq. (5): |R| <= |R0| + |delta|, 3030 surfaces', 'holds', 'yes', (np.sqrt(P_all) <= R0_all + np.abs(np.r_[delta, dc]) + 1e-12).all())

section('Section 3.1 and 3.2: convergence and set of surfaces')
equal('Abstract, Sec. 1, 3.2: all surfaces', 3030, len(S) + len(D))
equal('Sec. 3.1: square-patch surfaces', 2314, len(S))
equal('Sec. 3.2: circular-patch surfaces', 716, len(D))
equal('Sec. 3.2: first group', 1314, int(first.sum()))
d57 = abs(num(S, 'power_L5') - P)
rounds('Sec. 3.1: median difference between five and seven functions (1e-5)', '7', 1e5 * np.median(d57))
rounds('Sec. 3.1: largest difference between five and seven functions', '0.0028', d57.max())
equal('Sec. 3.1: decisions changed between five and seven functions', 3, int(((num(S, 'power_L5') > 0.1) != fail).sum()))
C7 = [r for r in D if r['power_degree7']]
equal('Sec. 3.1: circular surfaces solved with degrees 7 and 9', 216, len(C7))
d79 = abs(num(C7, 'power') - num(C7, 'power_degree7'))
rounds('Sec. 3.1: largest difference between degrees 7 and 9', '0.0003', d79.max())
equal('Sec. 3.1: decisions changed between degrees 7 and 9', 0, int(((num(C7, 'power') > 0.1) != (num(C7, 'power_degree7') > 0.1)).sum()))
tp = max(abs(num(S, 'total_power') - 1)[lossless].max(), abs(num(D, 'total_power') - 1)[lossc == 0].max())
holds('Sec. 3.1: total power of the lossless surfaces', '1', 'deviation %.1e' % tp, tp < 1e-6)
for name, rows, k, lo, hi in (
    ('period (square)', S, 'period', '0.23', '0.33'),
    ('thickness', S, 'thickness', '0.03', '0.10'),
    ('small patch width / p', S, 'w1_over_p', '0.30', '0.84'),
    ('large patch width / p', S, 'w2_over_p', '0.60', '0.96'),
    ('period (circular)', D, 'period', '0.20', '0.33'),
    ('small diameter / p', D, 'd1_over_p', '0.30', '0.84'),
    ('large diameter / p', D, 'd2_over_p', '0.74', '0.96'),
):
    v = num(rows, k)
    rounds('Sec. 3.2: %s, from' % name, lo, v.min())
    rounds('Sec. 3.2: %s, to' % name, hi, v.max())
v = np.r_[num(S, 'permittivity'), num(D, 'permittivity')]
holds('Sec. 3.2: permittivity between', '2.2 and 4.4', '%.3f, %.3f' % (v.min(), v.max()), v.min() >= 2.2 and v.max() <= 4.4)
equal('Sec. 3.2: loss tangents', '0, 0.01', ', '.join('%g' % v for v in sorted(set(loss) | set(lossc))))
holds('Sec. 3.2: phase deviation of all surfaces', '<= 37', '%.3f' % dev_all.max(), dev_all.max() <= 37)
G1 = [r for r in S if r['group'] == '1']
equal('Sec. 3.2: n of the first group', [4, 5, 6], sorted({int(r['n']) for r in G1}))
holds(
    'Sec. 3.2: tile size of the first group',
    '1 to 1.5',
    '%.4f, %.4f' % (a[first].min(), a[first].max()),
    a[first].min() >= 1 and a[first].max() <= 1.5,
)
equal('Sec. 3.2: pairs of cells in the first group', 390, len(set(gs[first])))
holds(
    'Sec. 3.2: tiles of the first group above 1/sqrt(2) and with at least four periods',
    'all',
    'min a %.3f, min n %d' % (a[first].min(), min(int(r['n']) for r in G1)),
    a[first].min() > 2**-0.5,
)
fam = {}
for r in S:
    if r['group'] == '2':
        fam.setdefault(r['family'], []).append(int((float(r['tile_size']) - 1.5) // 0.5))
equal('Sec. 3.2: families of the second group', 200, len(fam))
holds(
    'Sec. 3.2: one surface in every interval of 0.5 between 1.5 and 4',
    'all',
    'yes',
    all(sorted(v) == [0, 1, 2, 3, 4] for v in fam.values()),
)
equal('Sec. 3.2: circular surfaces below 1.5', 216, int((ac < 1.5).sum()))
holds('Sec. 3.2: tile size of the circular surfaces', '1 to 4', '%.4f, %.4f' % (ac.min(), ac.max()), ac.min() >= 1 and ac.max() <= 4)

section('Section 3.3 and Table 2: verification')
X = read('second_code_comparison.csv')
q = lambda k: [r for r in X if r['quantity'] == k]
diff = lambda rows: abs(cplx(rows, 'main') - cplx(rows, 'second'))
u = q('stripe_error_x') + q('stripe_error_y')
equal('Table 2: stripe surfaces solved with the second code', 10, len(u) // 2)
rounds('Table 2: largest difference of the stripe errors', '0.0085', diff(u).max())
u = q('circular_specular_power')
equal('Table 2: circular surfaces', 4, len(u))
rounds('Table 2: largest difference of the specular power, circular patches', '0.0006', diff(u).max())
u = q('circular_cell_phase_deg')
equal('Table 2: circular cells', 8, len(u))
rounds('Table 2: largest difference of the cell phase (deg)', '0.04', diff(u).max())
u = q('oblique_specular_power')
equal('Table 2: surfaces at oblique incidence', 12, len(u))
equal('Sec. 3.3: same decision at oblique incidence, first spectral sum', 12, int(((num(u, 'main_re') > 0.1) == (num(u, 'second_re') > 0.1)).sum()))
u = q('oblique_specular_power_finer')
equal('Sec. 3.3: same decision at oblique incidence', 12, int(((num(u, 'main_re') > 0.1) == (num(u, 'second_re') > 0.1)).sum()))
rounds('Table 2: largest difference of the specular power, oblique incidence', '0.0074', diff(u).max())
FE = [r for r in read('fem_runs.csv') if r['used_in_article'] == '1']
F44 = [r for r in FE if r['set'] == 'forty_four']
pf, pmm = num(F44, 'power_fem'), num(F44, 'power_moment_method')
same = (pf > 0.1) == (pmm > 0.1)
equal('Sec. 3.3, Table 2: surfaces solved with finite elements', 44, len(F44))
rounds('Sec. 3.3, Table 2: median difference of the specular power', '0.0023', np.median(abs(pf - pmm)))
rounds('Table 2: largest difference of the specular power', '0.0147', abs(pf - pmm).max())
equal('Sec. 3.3: same decision', 41, int(same.sum()))
v = abs(np.r_[dB(pf[~same]), dB(pmm[~same])] - 10).max()
holds('Sec. 3.3: the other three lie near the limit (dB)', '<= 0.6', '%.2f' % v, v <= 0.6)
G24 = read('fem_first_group.csv')
gf, gm = num(G24, 'power_fem'), num(G24, 'power_moment_method')
equal('Sec. 3.3, Table 2: surfaces of the first group solved with finite elements', 24, len(G24))
rounds('Table 2: median difference of the specular power, first group', '0.0014', np.median(abs(gf - gm)))
rounds('Table 2: largest difference of the specular power, first group', '0.0188', abs(gf - gm).max())
equal('Sec. 3.3: same decision in the first group', 24, int(((gf > 0.1) == (gm > 0.1)).sum()))
Q = {}
for r in read('fem_small_surfaces.csv'):
    Q.setdefault((r['cells_of'], r['n']), []).append(r)
ext = []
for rows in Q.values():  # P(order) = P_inf + c order^(-s)
    o, v, m = num(rows, 'fem_order'), num(rows, 'power_fem'), float(rows[0]['power_moment_method_L16'])
    if len(o) == 4:
        ext.append(
            abs(
                least_squares(
                    lambda t: t[0] + t[1] * (o / 3) ** -t[2] - v,
                    [v[-1], v[0] - v[-1], 3.0],
                    xtol=1e-14,
                    ftol=1e-14,
                    gtol=1e-14,
                    x_scale=[1e-2, 1e-2, 1],
                ).x[0]
                - m
            )
        )
    else:
        g = lambda s: (v[0] - v[1]) / (v[1] - v[2]) - (o[0] ** -s - o[1] ** -s) / (o[1] ** -s - o[2] ** -s)
        if g(0.2) * g(12) < 0:
            s = brentq(g, 0.2, 12)
            ext.append(abs(v[2] - (v[1] - v[2]) * o[2] ** -s / (o[1] ** -s - o[2] ** -s) - m))
equal('Sec. 3.3: cases for which the extrapolation is possible', 7, len(ext))
holds('Sec. 3.3: largest difference after the extrapolation', '< 0.001', '%.5f' % max(ext), max(ext) < 0.001)

section('Section 4.1 and Figure 2: how often does the phase rule fail')
k1 = fail & first
equal('Abstract, Sec. 1, 4.1, 6: failures in the first group', 676, int(k1.sum()))
rounds('Sec. 4.1: failures in the first group (%)', '51.4', 100 * k1.sum() / first.sum())
rate = lambda m: 100 * fail[m].mean()
rounds('Sec. 4.1: deviations within 20 deg (%)', '41', rate(first & (dev <= 20)))
rounds('Sec. 4.1: deviations within 5 deg (%)', '39', rate(first & (dev <= 5)))
order = {}
for g, f in zip(gs[first], fail[first]):
    order.setdefault(g, []).append(f)
G = np.array([(sum(v), len(v)) for v in order.values()])
i = np.random.default_rng(19).integers(0, len(G), (5000, len(G)))
lo, hi = np.percentile(100 * G[i, 0].sum(1) / G[i, 1].sum(1), [2.5, 97.5])
rounds('Sec. 4.1: 95% interval, pairs resampled, lower limit (%)', '47.7', lo)
rounds('Sec. 4.1: 95% interval, upper limit (%)', '55.1', hi)
rounds('Sec. 4.1: failures for a limit of 9 dB (%)', '40', 100 * (P[first] > 10**-0.9).mean())
rounds('Sec. 4.1: failures for a limit of 8 dB (%)', '25', 100 * (P[first] > 10**-0.8).mean())
near = dev > 2 * math.degrees(math.asin(10**-0.5))
equal('Sec. 4.1: surfaces between 36.87 and 37 deg', 4, int((near & first).sum()))
equal('Sec. 4.1: without them, failures', 674, int((k1 & ~near).sum()))
equal('Sec. 4.1: without them, surfaces', 1310, int((first & ~near).sum()))
equal('Sec. 4.1: failures of the circular patches below 1.5', 118, int((failc & (ac < 1.5)).sum()))
far = (a >= 3.5) & (a < 4)
rounds('Sec. 4.1: 37 deg window, failures between 3.5 and 4 (%)', '8', rate(far))
equal('Sec. 4.1: 20 deg window, failures above 2.5', 0, int((fail & (a >= 2.5) & (dev <= 20)).sum()))
h = {(g, l, int(r['n'])): p for g, l, r, p, f in zip(gs, loss, S, P, first) if f}
c = [(h[k], h[k[0], k[1], k[2] + 1]) for k in h if (k[0], k[1], k[2] + 1) in h]
equal('Sec. 4.1: pairs of surfaces with n and n + 1', 535, len(c))
equal('Sec. 4.1: the larger tile is better', 395, sum(y < x for x, y in c))
equal('Sec. 4.1, 5: the smaller tile meets 10 dB and the larger one fails', 31, sum(x <= 0.1 < y for x, y in c))
ex = {r['surface_id']: r for r in FE if r['set'] == 'example_pair'}
for key, size, red in (('example_n4', '1.12', '12.5'), ('example_n5', '1.40', '8.0')):
    r = ex[key]
    rounds('Sec. 4.1: example with a phase difference of 180 deg, tile size', size, float(r['tile_size']))
    rounds('Sec. 4.1: example, reduction (dB)', red, dB(float(r['power_moment_method'])))
    holds(
        'Sec. 4.1: same decision with finite elements',
        'same',
        '%.2f dB' % dB(float(r['power_fem'])),
        (float(r['power_fem']) > 0.1) == (float(r['power_moment_method']) > 0.1),
    )

section('Section 4.2 and Figure 3: envelope of the coupling error')
x = a * abs(delta)
xc = ac * abs(dc)
q95 = lambda v: np.percentile(v, 95)
rounds('Sec. 4.2: 95% level, square patches', '0.500', q95(x))
rounds('Abstract, Sec. 1, 6: constant for square patches', '0.50', q95(x))
rounds('Sec. 4.2: 95% level, circular patches', '0.506', q95(xc))
rounds('Abstract, Sec. 1, 6: constant for circular patches', '0.51', q95(xc))
rng = np.random.default_rng(20261229)
ix = [np.where(gs == v)[0] for v in np.unique(gs)]
o = np.percentile([q95(x[np.concatenate([ix[i] for i in rng.integers(len(ix), size=len(ix))])]) for _ in range(2000)], [2.5, 97.5])
rounds('Sec. 4.2: 95% interval, pairs resampled, lower limit', '0.483', o[0])
rounds('Sec. 4.2: 95% interval, upper limit', '0.512', o[1])
bins = [(1, 1.25), (1.25, 1.5), (1.5, 2), (2, 2.5), (2.5, 3), (3, 3.5), (3.5, 4.01)]
for name, aa, xx, lo, hi in (('square', a, x, '0.458', '0.540'), ('circular', ac, xc, '0.418', '0.547')):
    v = [q95(xx[(aa >= l) & (aa < u)]) for l, u in bins]
    rounds('Sec. 4.2: seven intervals, %s patches, smallest' % name, lo, min(v))
    rounds('Sec. 4.2: seven intervals, %s patches, largest' % name, hi, max(v))
rounds('Sec. 4.2: level of the lossless surfaces', '0.524', q95(x[lossless]))
rounds('Sec. 4.2: level for a loss tangent of 0.01', '0.460', q95(x[~lossless]))
m = a >= 0.5 * 10**0.5
rounds('Sec. 4.2: tiles above 1.58', '0.523', q95(x[m]))
rounds('Sec. 4.2: tiles above 1.58, lossless', '0.561', q95(x[m & lossless]))

section('Section 4.3 and Figure 4: tile edges')
Ps = num(T, 'power_with_stripes')
P0 = num(T, 'power_cells_only')
ds = cplx(T, 'delta_x') + cplx(T, 'delta_y')
holds(
    'Eq. (8): stored prediction = |R0 + delta_x + delta_y|^2',
    'equal',
    '%.1e' % abs(abs(R0 + ds) ** 2 - Ps).max(),
    abs(abs(R0 + ds) ** 2 - Ps).max() < 1e-12,
)


def balanced(prediction, m):
    t, p = fail[m], prediction[m] > 0.1
    return 50 * ((p & t).sum() / t.sum() + (~p & ~t).sum() / (~t).sum())


rounds('Sec. 4.3, 5: balanced accuracy of the stripe sum, all surfaces (%)', '85', balanced(Ps, a > 0))
rounds('Sec. 4.3: balanced accuracy for a >= 1.5 (%)', '93', balanced(Ps, a >= 1.5))
rounds('Sec. 4.3: balanced accuracy of the cell phases alone (%)', '50', balanced(P0, a > 0))
big = [r for r in E if int(r['n']) >= 6]
equal('Sec. 4.3: surfaces with n >= 6', 1103, len(big))
rounds('Sec. 4.3: net share of the edge patches, median (%)', '141', 100 * np.median(num(big, 'edge_net_share')))
rounds('Sec. 4.3: area of the edge patches, median (%)', '36', 100 * np.median(num(big, 'edge_area_share')))
v = np.median(num(big, 'edge_magnitude_share_over_area_share'))
holds('Sec. 4.3: magnitude of the disturbance almost uniform (edge share / area share)', 'about 1', '%.2f' % v, abs(v - 1) < 0.1)

section('Section 4.4 and Figure 5: oscillation with the tile size')
FA = read('wave_families.csv')
WS = read('wave_series.csv')
names = [r['family'] for r in FA]
geo = {r['family']: r for r in FA}
ser = {}
for r in WS:
    ser.setdefault((r['family'], float(r['loss_tangent'])), []).append(r)
GW = {r['family']: r for r in read('guided_waves.csv') if r['grid_intervals'] == '256'}
GW2 = {r['family']: r for r in read('guided_waves.csv') if r['grid_intervals'] == '512'}
waves = lambda f, y, t=GW: [float(v) for c in ('cell1', 'cell2') for v in t[f]['beta_over_k_%s_%s' % (c, y)].split()]
equal('Sec. 4.4: families', 35, len(names))
v = [float(r['tile_size']) for r in WS]
rounds('Sec. 4.4: tile size from', '4', min(v))
rounds('Sec. 4.4: tile size to', '16', max(v))
holds(
    'Sec. 4.4: guided waves with a twice finer search',
    'same',
    'yes',
    all(
        len(waves(f, y)) == len(waves(f, y, GW2)) and np.allclose(waves(f, y), waves(f, y, GW2), atol=1e-8, rtol=0)
        for f in names
        for y in 'xy'
    ),
)
PR = []
hit = {}
stored = {(r['family'], r['stripes']): r for r in read('wave_periods.csv')}
for y in 'xy':
    hit[y] = np.zeros((len(names), len(names)), bool)
    for i, f in enumerate(names):
        s = ser[f, float(geo[f]['original_loss_tangent'])]
        aa = num(s, 'tile_size')
        p = float(geo[f]['period'])
        peak = abs(wa.dominant_period(aa * cplx(s, 'delta_' + y), p)[0])
        half = float(geo[f]['half_resolution'])
        used = abs(peak - 1) > wa.LIGHT_LINE
        near = lambda w: used and min((abs(peak - b) for b in w), default=np.inf) <= half
        hit[y][i] = [near(waves(g, y)) for g in names]
        PR.append((y, used, near(waves(f, y)), abs(peak - float(stored[f, y]['wavelength_over_T'])), half))
holds(
    'Sec. 4.4: periods recomputed from the series = stored periods', 'equal', '%.1e' % max(r[3] for r in PR), max(r[3] for r in PR) < 1e-12
)
equal('Sec. 4.4: series', 70, len(PR))
rounds('Sec. 4.4: half of the resolution of the transform, largest', '0.042', max(r[4] for r in PR))
used = [r for r in PR if r[1]]
equal('Sec. 4.4: series at the light line', 22, len(PR) - len(used))
equal('Sec. 4.4, Fig. 5(b): other series', 48, len(used))
equal('Sec. 4.4, Fig. 5(b): agreement of lambda/T and beta/k', 43, sum(r[2] for r in used))
equal(
    'Sec. 4.4: the other five belong to the stripes along x',
    '5 of 5',
    '%d of %d' % (sum(r[0] == 'x' for r in used if not r[2]), sum(not r[2] for r in used)),
)
z = wa.random_assignment(hit['x'], hit['y'])
rounds('Sec. 4.4: random assignment, average agreement (%)', '27', 100 * z.mean() / len(used))
holds(
    'Sec. 4.4: random trials which reach 43',
    'none of 10 000',
    '%d (largest %d)' % ((z >= 43).sum(), z.max()),
    len(z) == 10000 and (z >= 43).sum() == 0,
)
fits = []
for f in names:
    s = ser[f, 0.0]
    aa = num(s, 'tile_size')
    p = float(geo[f]['period'])
    for y in 'xy':
        w = waves(f, y)
        if w:
            zz = aa * cplx(s, 'delta_' + y)
            g = max((1, -1), key=lambda t: wa.explained(aa, zz, [t * k for k in w], p)[0])
            fits.append(
                (
                    f,
                    y,
                    w,
                    aa,
                    zz,
                    p,
                    wa.explained(aa, zz, [g * k for k in w], p)[0],
                    *wa.explained(aa, zz, [g * k for k in wa.combined_frequencies(w)], p)[:2],
                )
            )
med = lambda i: 100 * np.median([r[i] for r in fits])
equal('Sec. 4.4: series whose cells support a guided wave', 55, len(fits))
rounds('Sec. 4.4: variation explained by the first-order terms, median (%)', '61', med(6))
rounds('Sec. 4.4: with the combined phases up to the fourth order (%)', '95', med(7))
rounds('Sec. 4.4: each tile size predicted from the other ones (%)', '94', med(8))
v = [
    100 * np.median([wa.explained(r[3], r[4], wa.combined_frequencies([k * c for k in r[2]]), r[5])[1] for r in fits]) for c in (0.96, 1.04)
]
rounds('Sec. 4.4: the same with beta changed by 4% (%), at most', '8', max(v))
g = np.random.default_rng(20261229)
other = []
for r in fits:
    cand = [q[2] for q in fits if q[1] == r[1] and q[0] != r[0] and len(q[2]) == len(r[2])]
    if len(cand) >= 3:
        other.append(
            np.median([wa.explained(r[3], r[4], wa.combined_frequencies(cand[j]), r[5])[1] for j in g.integers(len(cand), size=60)])
        )
holds(
    'Sec. 4.4: with the constants of another family, median explained share (%)',
    '<= 0',
    '%.0f' % (100 * np.median(other)),
    np.median(other) <= 0,
)
osc = []
for f in names:
    v = []
    for l in (0.0, 0.05):
        s = ser[f, l]
        z = num(s, 'tile_size') * (cplx(s, 'delta_x') + cplx(s, 'delta_y'))
        v += [np.sqrt(np.mean(abs(z - z.mean()) ** 2)), abs(z.mean())]
    osc.append((v[2] / v[0], v[3] / v[1]))
osc = np.array(osc)
equal('Sec. 4.4: families whose oscillation decreases with loss', 35, int((osc[:, 0] < 1).sum()))
rounds('Sec. 4.4, Fig. 5(c): oscillation, lossy / lossless, median', '0.13', np.median(osc[:, 0]))
rounds('Sec. 4.4, Fig. 5(c): mean, lossy / lossless, median', '0.80', np.median(osc[:, 1]))
t = sorted(FA, key=lambda r: float(r['oscillation_ratio']))[len(FA) // 2]
for k, v in (('period', '0.2417'), ('thickness', '0.0629'), ('permittivity', '3.034'), ('w1_over_p', '0.3356'), ('w2_over_p', '0.8342')):
    rounds('Fig. 5(a): median family %s, %s' % (t['family'], k), v, float(t[k]))

section('Section 4.5, Figure 6 and Table 3: phase margin')
for aa, v in (('2', '7.6'), ('3', '17'), ('4', '22')):
    rounds('Sec. 4.5: margin for a = %s (deg)' % aa, v, pm.phase_margin(float(aa)))
rounds('Abstract, Sec. 4.2, 4.5, 6: smallest accepted tile', '1.58', pm.smallest_tile())
rounds('Sec. 4.5: 10^(-1/2)', '0.316', 10**-0.5)
s_ = np.sin(np.radians(dev_all / 2))
acc = lambda C: s_ <= 10**-0.5 - C / a_all
A = acc(0.5)
n1 = len(S)
equal('Abstract, Sec. 4.5, 6: accepted surfaces', 562, int(A.sum()))
equal('Abstract, Sec. 4.5, 6: accepted surfaces which meet 10 dB', 560, int((A & ~f_all).sum()))
equal('Sec. 4.5: failures with square / circular patches', '1/1', '%d/%d' % ((A & f_all)[:n1].sum(), (A & f_all)[n1:].sum()))
equal('Sec. 4.5: accepted circular surfaces', 210, int(A[n1:].sum()))
m = a_all < 2.5
equal('Sec. 4.5: accepted surfaces below 2.5', 118, int((A & m).sum()))
equal('Sec. 4.5: failures below 2.5', 2, int((A & m & f_all).sum()))
equal('Sec. 4.5: accepted surfaces above 2.5', 444, int((A & ~m).sum()))
equal('Sec. 4.5: failures above 2.5', 0, int((A & ~m & f_all).sum()))
for name, m, np_, lim in (('square', slice(0, n1), 102, '4.6'), ('circular', slice(n1, None), 65, '7.1')):
    u = np.unique(g_all[m][A[m]])
    w = np.unique(g_all[m][A[m] & f_all[m]])
    equal('Sec. 4.5: accepted pairs of %s cells' % name, np_, len(u))
    equal('Sec. 4.5: pairs of %s cells which fail' % name, 1, len(w))
    rounds('Sec. 4.5: one-sided 95%% limit of the failure rate, %s (%%)' % name, lim, 100 * beta.ppf(0.95, len(w) + 1, len(u) - len(w)))
rounds(
    'Sec. 4.5: lossy square patches, largest | |R0| - sin(deviation/2) |',
    '0.045',
    abs(abs(R0) - np.sin(np.radians(dev / 2)))[~lossless].max(),
    up=True,
)
B = R0_all <= 10**-0.5 - 0.5 / a_all
equal('Sec. 4.5: accepted with |R0|', 564, int(B.sum()))
equal('Sec. 4.5: accepted with |R0|, the same two fail', 2, int((B & f_all & A).sum()) if (B & f_all).sum() == 2 else -1)
l_all = np.r_[loss, lossc] > 0
equal('Sec. 4.5: lossy surfaces among the accepted ones', 246, int((A & l_all).sum()))
equal('Sec. 4.5: failures among them', 0, int((A & l_all & f_all).sum()))
bad = np.where(A & f_all)[0]
holds(
    'Sec. 4.5: phase deviation of the two failures (deg), lossless',
    '< 1',
    ', '.join('%.2f' % v for v in dev_all[bad]),
    (dev_all[bad] < 1).all() and not l_all[bad].any(),
)
rounds('Sec. 4.5: reduction of the square failure (dB)', '9.8', dB(P_all[bad[0]]))
rounds('Sec. 4.5: reduction of the circular failure (dB)', '9.0', dB(P_all[bad[1]]))
t = 2 * a_all[bad[1]]
m = np.arange(0, 12)
r = np.hypot(m[:, None], m[None, :])[(m[:, None] + m[None, :]) % 2 == 0]
rounds('Sec. 4.5: new diffraction orders when the wavelength is decreased by (%)', '0.9', 100 * (1 - t / r[r > t].min()))
K = read('failure_sensitivity.csv')
red = lambda s, l, f: float(
    [r for r in K if r['surface'] == s and float(r['loss_tangent']) == l and float(r['frequency_ratio']) == f and r['functions_L'] != '8'][
        0
    ]['reduction_dB']
)
rounds('Sec. 4.5: circular failure, wavelength increased by 1% (dB)', '16.9', red('circular', 0, 0.99))
rounds('Sec. 4.5: circular failure, wavelength decreased by 2% (dB)', '15.5', red('circular', 0, 1.02))
rounds('Sec. 4.5: square failure with a loss tangent of 0.005 (dB)', '11.6', red('square', 0.005, 1))
rounds('Sec. 4.5: circular failure with a loss tangent of 0.005 (dB)', '10.7', red('circular', 0.005, 1))
equal('Table 3: surfaces which meet 10 dB', 1987, int((~f_all).sum()))
for C, small, n_, f_, pc in (
    ('0.36', '1.14', 952, 31, '3.3'),
    ('0.40', '1.26', 798, 7, '0.9'),
    ('0.50', '1.58', 562, 2, '0.4'),
    ('0.60', '1.90', 414, 1, '0.2'),
    ('0.70', '2.21', 294, 0, '0.0'),
):
    k = (10**-0.5 - s_) * a_all >= float(C)
    rounds('Table 3: C = %s, smallest tile' % C, small, 10**0.5 * float(C))
    equal('Table 3: C = %s, accepted' % C, n_, int(k.sum()))
    equal('Table 3: C = %s, failures' % C, f_, int((k & f_all).sum()))
    rounds('Table 3: C = %s, failures (%%)' % C, pc, 100 * (k & f_all).sum() / k.sum())
rounds('Sec. 4.5: surfaces which meet 10 dB above the curve (%)', '72', 100 * (~A & ~f_all).sum() / (~f_all).sum())
rounds('Sec. 4.5: surfaces which meet 10 dB accepted with C = 0.50 (%)', '28', 100 * (A & ~f_all).sum() / (~f_all).sum())
# comparison of the conditions: constants chosen in one half of the pairs of cells, tested in the other half
rng = np.random.default_rng(20261229)
u = np.unique(g_all)
Cs = np.arange(0.2, 1.01, 0.02)
eg = (10**-0.5 - s_) * a_all
rules = {
    'curve': [eg >= C for C in Cs],
    'window': [(dev_all <= d) & (a_all >= t) for d in np.arange(5, 38, 2.0) for t in np.arange(1, 3.8, 0.25)],
    'tile': [a_all >= t for t in np.arange(1, 3.9, 0.1)],
    'phase': [dev_all <= d for d in np.arange(1, 38, 1.0)],
}
result = {}
M = {n: np.array(v) for n, v in rules.items()}
MF = {n: v & f_all for n, v in M.items()}
for target in (0.0, 0.005, 0.01):  # 0.005 is not used in the article; it is kept for the order of the random numbers
    out = {n: [] for n in rules}
    chosen = []
    for _ in range(300):
        q = np.isin(g_all, rng.permutation(u)[: len(u) // 2])
        for n in rules:
            cnt = M[n][:, q].sum(1)
            bad_ = MF[n][:, q].sum(1)
            c = [(cnt[i], i) for i in range(len(cnt)) if cnt[i] > 0 and bad_[i] <= target * cnt[i]]
            if not c:
                out[n].append((0, 0))
                continue
            i = max(c)[1]
            m = M[n][i] & ~q
            out[n].append(((m & ~f_all).sum() / (~f_all & ~q).sum(), (m & f_all).sum() / max(1, m.sum())))
            if n == 'curve':
                chosen.append(Cs[i])
    result[target] = {n: 100 * np.mean(v, axis=0) for n, v in out.items()}
    result[target]['C'] = np.median(chosen)
r = result[0.01]
rounds('Sec. 4.5: equation (7) accepts (%)', '39', r['curve'][0])
rounds('Sec. 4.5: failures of equation (7) in the second half (%)', '0.9', r['curve'][1])
holds('Sec. 4.5: selected constant close to 0.40', '0.40', '%.2f' % r['C'], abs(r['C'] - 0.4) < 0.021)
rounds('Sec. 4.5: window with a smallest tile accepts (%)', '39', r['window'][0])
rounds('Sec. 4.5: its failures (%)', '1.1', r['window'][1])
holds(
    'Sec. 4.5: a phase window alone or a smallest tile alone accepts (%)',
    '< 1',
    '%.2f, %.2f' % (r['phase'][0], r['tile'][0]),
    max(r['phase'][0], r['tile'][0]) < 1,
)
r = result[0.0]
rounds('Sec. 4.5: no failure allowed, window with a smallest tile (%)', '34', r['window'][0])
rounds('Sec. 4.5: no failure allowed, equation (7) (%)', '21', r['curve'][0])
c = max(
    (int(m.sum()), round(t, 2))
    for d in np.arange(5, 37.1, 0.5)
    for t in np.arange(1, 3.8, 0.05)
    for m in [(dev_all <= d) & (a_all >= t)]
    if not (m & f_all).any()
)
rounds('Sec. 4.5: the largest window without a failure begins at', '2.4', c[1])
T1 = read('published_tiles.csv')
v, w = num(T1, 'tile_size_low'), num(T1, 'largest_tile_at_lower_end')
shao = np.array([r['reference'].startswith('Shao') for r in T1])
rounds('Sec. 1, Table 1: smallest tile at the lower end of the bands', '0.39', v.min())
rounds('Sec. 1, Table 1: largest tile at the lower end of the bands', '3.4', w.max())
holds('Sec. 4.5: tiles below the start of this window, except the largest of Shao et al.', 'all', 'yes', (w[~shao] < 2.4).all() and w[shao][0] > 2.4)

section('Section 4.6 and Figure 7: band of a fixed surface')
BD = read('band_designs.csv')
Z = {}
for r in read('band_scan.csv'):
    Z.setdefault((int(r['design']), int(r['tile_factor'])), {})[int(r['step'])] = (float(r['phase_deviation_deg']), float(r['power']))


def interval(ok, start_):
    lo = hi = start_
    while ok.get(lo - 1):
        lo -= 1
    while ok.get(hi + 1):
        hi += 1
    return lo, hi


equal('Sec. 4.6: pairs of cells', 60, len(BD))
ids = {r['surface_id']: r for r in G1}
holds(
    'Sec. 4.6: lossless surfaces of the first group, different pairs',
    'all',
    'yes',
    all(float(ids[r['surface_id']]['loss_tangent']) == 0 for r in BD)
    and len({gs[[q['surface_id'] for q in S].index(r['surface_id'])] for r in BD}) == 60,
)
band = [interval({j: v[0] <= 37 for j, v in Z[i, 1].items()}, 20) for i in range(60)]
ok = {c: [[Z[i, c][j][1] <= 0.1 for j in range(lo, hi + 1)] for i, (lo, hi) in enumerate(band)] for c in (1, 2)}
share = {c: np.array([np.mean(v) for v in ok[c]]) for c in ok}
pts = lambda c: 100 * sum(map(sum, ok[c])) / sum(map(len, ok[c]))
rounds('Sec. 4.6: median width of the predicted band (f0)', '0.23', np.median([0.01 * (h_ - l_) for l_, h_ in band]))
equal('Sec. 4.6: bands which reach the limits of the scan', 28, sum(l_ == 0 or h_ == 40 for l_, h_ in band))
rounds('Abstract, Sec. 4.6, 6: points which meet 10 dB, n cells (%)', '46', pts(1))
rounds('Abstract, Sec. 4.6, 6: points which meet 10 dB, 2n cells (%)', '84', pts(2))
equal('Sec. 4.6: surfaces which meet 10 dB over the complete band, n cells', 0, sum(map(all, ok[1])))
equal('Sec. 4.6: the same with 2n cells', 4, sum(map(all, ok[2])))
equal(
    'Sec. 4.6: the larger tile is better / equal / worse',
    '57/2/1',
    '%d/%d/%d' % ((share[2] > share[1]).sum(), (share[2] == share[1]).sum(), (share[2] < share[1]).sum()),
)
for half, v in ((0, '28'), (1, '65')):
    q = [
        Z[i, 1][j][1] <= 0.1
        for i, (l_, h_) in enumerate(band)
        for j in range(l_, h_ + 1)
        if j != (l_ + h_) / 2 and int(j > (l_ + h_) / 2) == half
    ]
    rounds('Sec. 4.6: %s half of the band, n cells (%%)' % ('upper' if half else 'lower'), v, 100 * np.mean(q))
q = [(Z[int(r['design']), int(r['tile_factor'])][int(r['step'])][1], float(r['power'])) for r in read('band_check_L7.csv')]
equal('Sec. 3.1: points repeated with seven functions', 220, len(q))
equal('Sec. 3.1: changed decisions', 1, sum((x > 0.1) != (y > 0.1) for x, y in q))
r = [r for r in BD if r['design'] == '29'][0]
ex = {c: [q for q in read('band_example.csv') if q['tile_factor'] == c] for c in '12'}
fr, dv = num(ex['1'], 'f_over_f0'), num(ex['1'], 'phase_deviation_deg')
l_, h_ = interval({j: v <= 37 for j, v in enumerate(dv)}, int(np.argmin(abs(fr - 1))))
p1, p2 = [num(ex[c], 'power') for c in '12']
rounds('Sec. 4.6, Fig. 7(a): lower end of the predicted band (f0)', '0.84', fr[l_])
rounds('Sec. 4.6, Fig. 7(a): upper end (f0)', '1.08', fr[h_])
rounds('Sec. 4.6: surface with n = 8 meets 10 dB in (% of the band)', '73', 100 * (p2[l_ : h_ + 1] <= 0.1).mean())
q = p1[l_ : h_ + 1] > 0.1
third = len(q) // 3
holds(
    'Sec. 4.6: the surface with n = 4 misses 10 dB at the lower end and in the middle',
    'yes',
    'yes',
    q[0] and q[third : 2 * third].any() and not q[-1],
)
for k, v in (
    ('n', '4'),
    ('tile_size', '1.22'),
    ('period', '0.3062'),
    ('thickness', '0.0382'),
    ('permittivity', '2.696'),
    ('w1_over_p', '0.7640'),
    ('w2_over_p', '0.9128'),
):
    rounds('Fig. 7(a): %s' % k, v, float(r[k]))
rounds('Fig. 7(a): tile size with 2n cells', '2.45', 2 * float(r['tile_size']))

section('Section 4.7 and Figure 8: oblique incidence and finite arrays')
O = read('oblique_surfaces.csv')
for t, pol, v in (('15', 'TE', 41), ('15', 'TM', 44), ('30', 'TE', 51), ('30', 'TM', 47)):
    q = [r for r in O if r['theta_deg'] == t and r['polarization'] == pol]
    equal('Sec. 4.7, Fig. 8(a): %s deg %s, surfaces' % (t, pol), 100, len(q))
    equal('Sec. 4.7, Fig. 8(a): %s deg %s, failures' % (t, pol), v, int((num(q, 'power') > 0.1).sum()))
v = num(O, 'tile_size')
holds(
    'Sec. 4.7: tile size and phase deviation of these surfaces',
    '1-1.5, <= 37',
    '%.3f-%.3f, %.2f' % (v.min(), v.max(), num(O, 'phase_deviation_deg').max()),
    v.min() >= 1 and v.max() <= 1.5 and num(O, 'phase_deviation_deg').max() <= 37,
)
Q = read('finite_arrays.csv')
x, y = num(Q, 'power_infinite') > 0.1, num(Q, 'power_finite') > 0.1
equal('Sec. 4.7: sample of the first group', 100, sum(r['surface_id'] in ids for r in Q))
equal('Sec. 4.7: finite arrays which miss 10 dB', 49, int(y.sum()))
equal('Sec. 4.7: infinite surfaces which miss 10 dB', 50, int(x.sum()))
equal('Sec. 4.7: same decision', 97, int((x == y).sum()))

section('Figure 1 and Section 5: the example surface')
z = np.load(os.path.join(DATA, 'figure1_surface.npz'))
r = ids[str(z['surface_id'])]
w = z['widths'] / z['period']
for name, v, x in (
    ('p', '0.26912', z['period']),
    ('h', '0.08611', z['thickness']),
    ('permittivity', '3.7136', z['permittivity']),
    ('w1/p', '0.55734', w[0]),
    ('w2/p', '0.89028', w[1]),
    ('a', '1.08', z['tile_size']),
):
    rounds('Fig. 1: %s' % name, v, float(x))
equal('Fig. 1: n', 4, int(z['n']))
rounds('Fig. 1, Sec. 5: reduction (dB)', '9.4', dB(float(r['power'])))
d_ = float(r['phase_deviation_deg'])
rounds('Sec. 5: phase deviation (deg)', '9.5', d_)
rounds('Fig. 1: phase difference of the cells (deg)', '170.5', 180 - d_)
rounds('Fig. 1: angle of the diagonal lobes (deg)', '41', math.degrees(math.asin(2**0.5 / (2 * float(z['tile_size'])))))
holds(
    'Fig. 1(b): shares of all patches in the period', '100 %', '%.6f' % z['share_percent'].sum(), abs(z['share_percent'].sum() - 100) < 1e-9
)
holds(
    'Sec. 5: the margin accepts no pair at this size',
    'none',
    str(pm.phase_margin(float(z['tile_size']))),
    pm.phase_margin(float(z['tile_size'])) is None,
)

print('\n%d of %d checks PASS, %d FAIL  (%.1f s)' % (sum(R), len(R), len(R) - sum(R), time.time() - start))
sys.exit(0 if all(R) else 1)
