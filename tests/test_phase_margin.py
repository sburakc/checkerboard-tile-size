"""Tests of the closed form (equations (6) and (7)) and of the stored data.  python tests/test_phase_margin.py"""

import csv
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, ROOT)
import phase_margin as pm


def read(name):
    with open(os.path.join(ROOT, 'data', name), newline='') as f:
        return list(csv.DictReader(f))


def test_large_tile_gives_the_phase_rule():
    assert abs(pm.phase_margin(1e9) - 36.8699) < 1e-4


def test_values_of_the_article():
    assert (
        [round(pm.phase_margin(a), 1) for a in (2, 3, 4)] == [7.6, 17.2, 22.0]
        and pm.phase_margin(1.58) is None
        and abs(pm.smallest_tile() - math.sqrt(10) / 2) < 1e-12
    )


def test_margin_and_smallest_tile_are_inverse():
    for a in (1.6, 2.0, 2.7, 3.9, 10.0):
        r0 = math.sin(math.radians(pm.phase_margin(a) / 2))
        assert abs(pm.smallest_tile(r0) - a) < 1e-9


def test_phase_wrapping():
    assert (
        abs(pm.phase_deviation(170, -10)) < 1e-12
        and abs(pm.phase_deviation(179, -179) - 178) < 1e-12
        and abs(pm.phase_deviation(-52, 118) - 10) < 1e-12
        and abs(pm.phase_deviation(400, 230) - 10) < 1e-12
    )


def test_average_of_the_cells():
    import cmath

    for m1, p1, m2, p2 in ((1, 20, 1, -150), (0.9, 100, 0.7, -60), (0.95, -179, 0.8, 14)):
        g = (cmath.rect(m1, math.radians(p1)) + cmath.rect(m2, math.radians(p2))) / 2
        assert abs(abs(g) - pm.average_magnitude(p1, p2, m1, m2)) < 1e-12


def test_accepted_surfaces():
    """562 surfaces are accepted and 560 of them meet 10 dB."""
    n = ok = 0
    for r in read('square_surfaces.csv') + read('circular_surfaces.csv'):
        if float(r['phase_deviation_deg']) <= (pm.phase_margin(float(r['tile_size'])) or -1):
            n += 1
            ok += float(r['power']) <= 0.1
    assert (n, ok) == (562, 560)


def test_tables_share_their_surfaces():
    S = {r['surface_id'] for r in read('square_surfaces.csv')}
    C = {r['surface_id'] for r in read('circular_surfaces.csv')}
    assert len(S) == 2314 and len(C) == 716 and not S & C
    assert {r['surface_id'] for r in read('stripe_errors.csv')} == S == {r['surface_id'] for r in read('edge_shares.csv')}
    for f in ('finite_arrays.csv', 'band_designs.csv', 'fem_runs.csv', 'fem_first_group.csv'):
        assert all(r['surface_id'] in S or r['surface_id'].startswith('example') for r in read(f)), f


def test_powers_and_tile_sizes():
    for f in ('square_surfaces.csv', 'circular_surfaces.csv'):
        for r in read(f):
            assert (
                abs(float(r['R_re']) ** 2 + float(r['R_im']) ** 2 - float(r['power'])) < 1e-12
                and abs(int(r['n']) * float(r['period']) - float(r['tile_size'])) < 1e-12
            )
            if float(r['loss_tangent']) == 0:
                assert abs(float(r['total_power']) - 1) < 1e-9


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_')]
    for name, function in tests:
        t = time.time()
        function()
        print('PASS %s (%.1f s)' % (name, time.time() - t), flush=True)
    print('%d tests passed' % len(tests))
