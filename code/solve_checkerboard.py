"""Solve one checkerboard and compare it with the phase rule and with the phase margin.

    python code/solve_checkerboard.py --shape square --p 0.26912 --h 0.08611 --er 3.7136 --w1 0.55734 --w2 0.89028 --n 4
    python code/solve_checkerboard.py --shape circle --p 0.28 --h 0.06 --er 4.4 --w1 0.45 --w2 0.80 --n 7 --loss 0.01

p and h are divided by the free-space wavelength, w1 and w2 (widths or diameters) are divided by p, n x n patches form a tile and
--loss is the loss tangent of the layer.  Add --json for machine-readable output.  A solution takes less than a second for squares
and a few seconds for circles.
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')  # the matrices are small; one thread is faster
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import numpy as np

import phase_margin as pm


def solve(shape, p, h, er, w1, w2, n, loss_tangent=0.0, L=None):
    """Dictionary with the cells, the complete solution and the decision of the margin."""
    if shape == 'square':
        import square_solver as s

        o = s.checkerboard(p, h, er, w1, w2, n, loss_tangent, L=L or 7)
    elif shape == 'circle':
        import circular_solver as s

        o = s.checkerboard(p, h, er, w1, w2, n, loss_tangent, D=L or 9)
    else:
        raise ValueError('shape must be square or circle')
    a = o['tile_size']
    o['reduction_cells_only_dB'] = float(-20 * np.log10(max(abs(o['R0']), 1e-9)))
    o['delta_times_tile_size'] = float(abs(o['delta']) * a)
    o['phase_margin_deg'] = pm.phase_margin(a)
    o['accepted_by_margin'] = bool(abs(o['R0']) <= pm.limit(a))
    o['meets_10_dB'] = bool(o['power'] <= 0.1)
    return o


if __name__ == '__main__':
    c = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    c.add_argument('--shape', choices=['square', 'circle'], default='square')
    for name, text in (
        ('p', 'period / wavelength'),
        ('h', 'layer thickness / wavelength'),
        ('er', 'relative permittivity'),
        ('w1', 'width (diameter) of patch 1 / p'),
        ('w2', 'width (diameter) of patch 2 / p'),
    ):
        c.add_argument('--' + name, type=float, required=True, help=text)
    c.add_argument('--n', type=int, required=True, help='patches along one side of a tile (>= 2)')
    c.add_argument('--loss', type=float, default=0.0, help='loss tangent')
    c.add_argument(
        '--L', type=int, help='functions per direction (squares: 5, 7, 8; default 7) or degree (circles: 5, 7, 9, 11; default 9)'
    )
    c.add_argument('--json', action='store_true')
    q = c.parse_args()
    t = time.time()
    if not (0 < q.p < 0.5 and 0 < q.h and q.er >= 1 and 0 < q.w1 < 1 and 0 < q.w2 < 1 and q.n >= 2):
        c.error('use 0 < p < 0.5, h > 0, er >= 1, 0 < w1, w2 < 1 and n >= 2')
    o = solve(q.shape, q.p, q.h, q.er, q.w1, q.w2, q.n, q.loss, q.L)
    m = o['phase_margin_deg']
    if q.json:
        print(json.dumps({k: [v.real, v.imag] if isinstance(v, complex) else v for k, v in o.items()}, indent=1))
        sys.exit()
    print('tile size                      %.3f wavelengths, %d x %d patches' % (o['tile_size'], q.n, q.n))
    print('cells: phase deviation         %.2f deg (phase rule: at most 36.9 deg)' % o['phase_deviation_deg'])
    print('cells: predicted reduction     %.2f dB' % o['reduction_cells_only_dB'])
    print(
        'phase margin, equation (7)     %s' % ('none for this tile size' if m is None else '%.1f deg' % m)
        + (' -> accepted' if o['accepted_by_margin'] else ' -> complete solution needed')
    )
    print('complete solution              %.2f dB, %s 10 dB' % (round(o['reduction_dB'], 2) + 0.0, 'meets' if o['meets_10_dB'] else 'misses'))
    print('coupling error |delta| a       %.3f wavelengths (envelope 0.50)' % o['delta_times_tile_size'])
    print(
        '%s %.12f, %d unknowns, %.1f s'
        % (
            'power balance (exact: 1)      ' if q.loss == 0 else 'reflected power               ',
            o['total_power'],
            o['unknowns'],
            time.time() - t,
        )
    )
