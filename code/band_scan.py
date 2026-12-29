"""Band of a surface with fixed dimensions: cells, own tile (n x n) and larger tile (2n x 2n) against frequency (section 4.6).

    python code/band_scan.py --p 0.3062 --h 0.0382 --er 2.696 --w1 0.7640 --w2 0.9128 --n 4 --steps 9
    python code/band_scan.py --check 2           solves two designs of data/band_scan.csv again

p and h are divided by the wavelength at the design frequency f0.  At the frequency s f0 they become p s and h s.  The article
uses five functions (L = 5) for the scan.
"""

import argparse
import csv
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

from square_solver import checkerboard


def scan(p, h, er, w1, w2, n, ratios, loss_tangent=0.0, L=5):
    """List of (f/f0, phase deviation, power of the cells alone, power of the surface)."""
    out = []
    for s in ratios:
        o = checkerboard(p * s, h * s, er, w1, w2, n, loss_tangent, L=L)
        out.append((s, o['phase_deviation_deg'], abs(o['R0']) ** 2, o['power']))
    return out


if __name__ == '__main__':
    c = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for name in ('p', 'h', 'er', 'w1', 'w2'):
        c.add_argument('--' + name, type=float)
    c.add_argument('--n', type=int, default=4)
    c.add_argument('--loss', type=float, default=0.0)
    c.add_argument('--start', type=float, default=0.8)
    c.add_argument('--stop', type=float, default=1.2)
    c.add_argument('--steps', type=int, default=21)
    c.add_argument('--L', type=int, default=5)
    c.add_argument('--check', type=int)
    q = c.parse_args()
    if q.check:
        read = lambda f: list(csv.DictReader(open(os.path.join(HERE, '..', 'data', f), newline='')))
        B = read('band_scan.csv')
        worst = 0.0
        for r in read('band_designs.csv')[: q.check]:
            for factor in ('1', '2'):
                u = [b for b in B if b['design'] == r['design'] and b['tile_factor'] == factor]
                v = scan(
                    *[float(r[k]) for k in ('period', 'thickness', 'permittivity', 'w1_over_p', 'w2_over_p')],
                    int(r['n']) * int(factor),
                    [float(b['f_over_f0']) for b in u],
                )
                d = max(abs(x[3] - float(b['power'])) for x, b in zip(v, u))
                worst = max(worst, d)
                print(
                    'design %s, %s x %s cells: %d frequencies, largest difference of the power %.1e'
                    % (r['design'], u[0]['n'], u[0]['n'], len(u), d)
                )
        sys.exit(0 if worst < 1e-9 else 1)
    if None in (q.p, q.h, q.er, q.w1, q.w2):
        c.error('give p, h, er, w1 and w2, or --check')
    f = np.linspace(q.start, q.stop, q.steps)
    a, b = [scan(q.p, q.h, q.er, q.w1, q.w2, m, f, q.loss, q.L) for m in (q.n, 2 * q.n)]
    dB = lambda P: -10 * np.log10(max(P, 1e-12))
    print(' f/f0   phase deviation   cells alone    n = %-3d      n = %d' % (q.n, 2 * q.n))
    for x, y in zip(a, b):
        print('%5.3f      %6.1f deg     %6.1f dB   %6.1f dB   %6.1f dB' % (x[0], x[1], dB(x[2]), dB(x[3]), dB(y[3])))
    inside = [(x[3] <= 0.1, y[3] <= 0.1) for x, y in zip(a, b) if x[1] <= 37]
    if inside:
        print(
            'phase rule fulfilled at %d frequencies; 10 dB reached at %d of them with n = %d and at %d with n = %d'
            % (len(inside), sum(i for i, _ in inside), q.n, sum(j for _, j in inside), 2 * q.n)
        )
