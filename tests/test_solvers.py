"""Solve some of the stored surfaces again with every solver and compare them with data/.  python tests/test_solvers.py [--fem]

The tolerances are far above the measured differences (see DATA_CARD.md) and far below the discretization error of the solutions.
The finite element test needs NGSolve and takes about 20 s; it runs only with --fem.
"""

import csv
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'code')]
import numpy as np

SAME = 1e-9  # same discrete equations: only the rounding differs


def read(name):
    with open(os.path.join(ROOT, 'data', name), newline='') as f:
        return list(csv.DictReader(f))


def table(name):
    return {r['surface_id']: r for r in read(name)}


def geometry(r, w=('w1_over_p', 'w2_over_p')):
    return [float(r[k]) for k in ('period', 'thickness', 'permittivity') + tuple(w)]


def z(r, k):
    return complex(float(r[k + '_re']), float(r[k + '_im']))


def close(a, b, tolerance, text):
    d = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    print('     %-58s %.1e (limit %.0e)' % (text, d, tolerance))
    assert d <= tolerance, text


DIAMETERS = ('d1_over_p', 'd2_over_p')


def test_square_patches():
    import square_solver as s

    S = table('square_surfaces.csv')
    for i in (
        'A162_4_0',
        'A327_5_1',
        'A313_6_0',
        'B1083',
        'B1124',
        'B1304',
    ):  # figure 1, lossy, n = 6, the accepted failure, two larger tiles
        r = S[i]
        o = s.checkerboard(*geometry(r), int(r['n']), float(r['loss_tangent']))
        close(o['power'], float(r['power']), SAME, '%s, n = %s: |R|^2' % (i, r['n']))
        close(o['phase_deviation_deg'], float(r['phase_deviation_deg']), 1e-7, '%s: phase deviation (deg)' % i)
        if float(r['loss_tangent']) == 0:
            close(o['total_power'], 1, 1e-9, '%s: total power' % i)


def test_direct_and_folded_solutions():
    import square_solver as s

    r = table('square_surfaces.csv')['A313_6_0']
    a, b = [s.checkerboard(*geometry(r), 6, float(r['loss_tangent']), L=5, method=m) for m in ('direct', 'folded')]
    close(a['R'], b['R'], SAME, 'direct - folded')
    close(a['power'], float(r['power_L5']), SAME, 'five functions: |R|^2')


def test_circular_patches():
    import circular_solver as s

    C = table('circular_surfaces.csv')
    small = sorted((r for r in C.values()), key=lambda r: int(r['n']) * 1000 + float(r['tile_size']))
    for r in [next(r for r in small if (float(r['loss_tangent']) > 0) == lossy) for lossy in (False, True)]:
        o = s.checkerboard(*geometry(r, DIAMETERS), int(r['n']), float(r['loss_tangent']))
        close(o['power'], float(r['power']), SAME, '%s, n = %s: |R|^2' % (r['surface_id'], r['n']))
    r = C['D1114']
    o = s.checkerboard(*geometry(r, DIAMETERS), int(r['n']), float(r['loss_tangent']), D=7)
    assert abs(o['power'] - float(r['power'])) < 2e-3 and o['power'] > 0.1
    print('     D1114 (the accepted failure), degree 7 instead of 9: change %.1e' % (o['power'] - float(r['power'])))


def test_stripes():
    from stripe_solver import stripe_errors

    S, T = table('square_surfaces.csv'), table('stripe_errors.csv')
    for i in ('A162_4_0', 'A327_5_1', 'B1083'):
        o = stripe_errors(*geometry(S[i]), int(S[i]['n']), float(S[i]['loss_tangent']))
        close(o[:2], [z(T[i], 'delta_x'), z(T[i], 'delta_y')], SAME, '%s: delta_x, delta_y' % i)
    F = {r['family']: r for r in read('wave_families.csv')}
    r = [q for q in read('wave_series.csv') if q['family'] == 'B17' and float(q['loss_tangent']) == 0.05][-1]
    o = stripe_errors(*geometry(F['B17']), int(r['n']), 0.05)
    close(o[:2], [z(r, 'delta_x'), z(r, 'delta_y')], SAME, 'family B17, n = %s, loss tangent 0.05' % r['n'])


def test_guided_waves():
    from guided_waves import guided_waves

    F = {r['family']: r for r in read('wave_families.csv')}
    G = {r['family']: r for r in read('guided_waves.csv') if r['grid_intervals'] == '256'}
    f = 'B17'
    p, h, er, w1, w2 = geometry(F[f])
    for c, w in (('cell1', w1), ('cell2', w2)):
        o = guided_waves(p, h, er, w)
        for y in 'xy':
            v = [float(q) for q in G[f]['beta_over_k_%s_%s' % (c, y)].split()]
            assert len(v) == len(o[y])
            if v:
                close(o[y], v, 1e-8, '%s, %s, along %s: beta/k = %s' % (f, c, y, ' '.join('%.4f' % q for q in v)))


def test_oblique_incidence():
    from oblique_solver import checkerboard

    O = read('oblique_surfaces.csv')
    for t, pol in (('15', 'TE'), ('30', 'TM')):
        r = [r for r in O if r['theta_deg'] == t and r['polarization'] == pol and r['n'] == '4'][0]
        o = checkerboard(*geometry(r), 4, float(t), pol, float(r['loss_tangent']))
        close(o['power'], float(r['power']), SAME, '%s deg %s, %s: |R|^2' % (t, pol, r['surface_id']))


def test_finite_array():
    from finite_array import finite_checkerboard

    r = [r for r in read('finite_arrays.csv') if r['n'] == '4'][0]
    o = finite_checkerboard(*geometry(r), 4, float(r['loss_tangent']), L=5)
    close(o['power'], float(r['power_finite_L5']), 1e-8, '%s, 6 x 6 tiles, five functions' % r['surface_id'])


def test_patch_shares():
    from patch_shares import patch_shares

    S, E = table('square_surfaces.csv'), table('edge_shares.csv')
    for i in ('B1124', 'A313_6_0'):
        o = patch_shares(*geometry(S[i]), int(S[i]['n']), float(S[i]['loss_tangent']))
        close(o['edge_net_share'], float(E[i]['edge_net_share']), 1e-8, '%s: net share of the edge patches' % i)
        close(o['share_percent'].sum(), 100, 1e-8, '%s: sum of all shares (%%)' % i)
        close(o['identity_residual'], 0, 1e-12, '%s: equation (4)' % i)


def test_second_code():
    """The independent code: agreement of the size given in table 2, not of the rounding."""
    import second_code as sc

    S, T, C = table('square_surfaces.csv'), table('stripe_errors.csv'), table('circular_surfaces.csv')
    r = S['A266_4_1']
    p, h, er, f1, f2 = geometry(r)
    e = er * (1 + 1j * float(r['loss_tangent']))
    w = (f1 * p, f2 * p)
    R0 = sum(sc.two_cutoffs('cell', 0, p, h, e, (x,), L=6, C=(40, 80)) for x in w) / 2
    close(R0, z(T['A266_4_1'], 'R0'), 2e-3, 'A266_4_1: average of the cells')
    d = [sc.two_cutoffs(k, 4, p, h, e, w, L=5, C=(24, 36)) - R0 for k in ('stripes_x', 'stripes_y')]
    close(d, [z(T['A266_4_1'], 'delta_x'), z(T['A266_4_1'], 'delta_y')], 1e-2, 'A266_4_1: delta_x, delta_y')
    for i in ('D1069', 'D1094'):
        r = C[i]
        p, h, er, f1, f2 = geometry(r, DIAMETERS)
        e = er * (1 + 1j * float(r['loss_tangent']))
        close(
            [
                np.angle(sc.circular(0, p, h, e, f, M=3, N=2, C=40, C1=26)[0] / z(r, k), deg=True)
                for f, k in ((f1, 'gamma1'), (f2, 'gamma2'))
            ],
            0,
            0.05,
            '%s: phases of the circular cells (deg)' % i,
        )


def fem_test():
    from finite_element import solve

    r = read('fem_small_surfaces.csv')[0]
    o = solve(*geometry(r), int(r['n']), int(r['fem_order']))
    close(
        o['power'], float(r['power_fem']), 1e-7, 'finite elements, cells of %s, n = %s, order %s' % (r['cells_of'], r['n'], r['fem_order'])
    )


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_')] + (
        [('fem_test', fem_test)] if '--fem' in sys.argv else []
    )
    start = time.time()
    for name, function in tests:
        t = time.time()
        function()
        print('PASS %s (%.1f s)' % (name, time.time() - t), flush=True)
    print('%d tests passed (%.0f s)' % (len(tests), time.time() - start))
