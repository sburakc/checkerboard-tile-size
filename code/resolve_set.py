"""Solve a complete data file again and compare every surface with the stored value.

    python code/resolve_set.py --set square --processes 4 --out square_again.csv
    python code/resolve_set.py --set finite --first 5

Sets: square (2314 surfaces), circular (716), stripes (2314 pairs of stripe surfaces), oblique (400), finite (100 arrays).  One row per surface is
written at once, and an interrupted run continues where it stopped.  Measured times are given in DATA_CARD.md.
"""

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FILES = dict(
    square='square_surfaces.csv',
    circular='circular_surfaces.csv',
    stripes='stripe_errors.csv',
    oblique='oblique_surfaces.csv',
    finite='finite_arrays.csv',
)


def read(name):
    with open(os.path.join(HERE, '..', 'data', name), newline='') as f:
        return list(csv.DictReader(f))


def difference(job):
    kind, i, r = job
    start = time.time()
    w = ('d1_over_p', 'd2_over_p') if kind == 'circular' else ('w1_over_p', 'w2_over_p')
    g = [float(r[k]) for k in ('period', 'thickness', 'permittivity') + w]
    n = int(r['n'])
    loss = float(r['loss_tangent'])
    d = 0.0
    if kind == 'square':
        import square_solver as s

        v = s.checkerboard(*g, n, loss)['power']
        d = v - float(r['power'])
    elif kind == 'circular':
        import circular_solver as s

        v = s.checkerboard(*g, n, loss)['power']
        d = v - float(r['power'])
    elif kind == 'oblique':
        import oblique_solver as s

        v = s.checkerboard(*g, n, float(r['theta_deg']), r['polarization'], loss)['power']
        d = v - float(r['power'])
    elif kind == 'finite':
        import finite_array as s

        v = s.finite_checkerboard(*g, n, loss)['power']
        d = v - float(r['power_finite'])
    else:
        import stripe_solver as s

        o = s.stripe_errors(*g, n, loss)
        z = [complex(float(r['delta_%s_re' % c]), float(r['delta_%s_im' % c])) for c in 'xy']
        e = [o[0] - z[0], o[1] - z[1]]
        v = abs(o[0] + o[1])
        d = max(map(abs, e))
    return dict(row=i, surface_id=r['surface_id'], value=repr(float(v)), difference=repr(float(d)), seconds=round(time.time() - start, 3))


if __name__ == '__main__':
    c = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    c.add_argument('--set', choices=sorted(FILES), required=True)
    c.add_argument('--processes', type=int, default=2)
    c.add_argument('--first', type=int, help='only the first N rows')
    c.add_argument('--out', default=None)
    q = c.parse_args()
    rows = read(FILES[q.set])
    if q.set == 'stripes':
        geometry = {r['surface_id']: r for r in read('square_surfaces.csv')}
        rows = [dict(geometry[r['surface_id']], **r) for r in rows]
    out = q.out or q.set + '_again.csv'
    done = set()
    if os.path.exists(out):
        with open(out, newline='') as f:
            done = {int(r['row']) for r in csv.DictReader(f)}
    jobs = [(q.set, i, r) for i, r in enumerate(rows[: q.first]) if i not in done]
    jobs.sort(key=lambda j: -int(j[2]['n']))
    start = time.time()
    with open(out, 'a', newline='') as f, Pool(q.processes) as pool:
        w = csv.DictWriter(f, ['row', 'surface_id', 'value', 'difference', 'seconds'])
        if not done:
            w.writeheader()
        for r in pool.imap_unordered(difference, jobs):
            w.writerow(r)
            f.flush()
    with open(out, newline='') as f:
        d = [(abs(float(r['difference'])), r['surface_id']) for r in csv.DictReader(f)]
    print('%s: %d surfaces, largest difference from the stored values %.1e (%s), %.0f s' % (q.set, len(d), *max(d), time.time() - start))
