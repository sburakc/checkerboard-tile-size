"""Phase margin of a checkerboard metasurface for a given tile size, equations (6) and (7) of the article.

    phase margin = 2 arcsin(10^(-r/20) - C lambda/a),   r = 10 dB, C = 0.50

A pair of cells is accepted if |R0| <= 10^(-r/20) - C lambda/a, where R0 = (G1 + G2)/2 is the average of the two cells.
For lossless cells this means that the phase deviation |180 - |phase1 - phase2|| is below the phase margin.

    python phase_margin.py --a 3                                       margin for a tile of three wavelengths
    python phase_margin.py --a 2.4 --phase1 -52 --phase2 118           test of one pair of cells
    python phase_margin.py --a 2.4 --phase1 -52 --phase2 118 --mag1 0.95 --mag2 0.88      lossy cells

The margin is a rule for the selection of the cells.  C = 0.50 is the 95% level of the coupling error of 2314 square-patch surfaces.
In the complete set of 3030 surfaces with square and circular patches, 560 of the 562 accepted surfaces meet 10 dB.  The final surface
must be solved once in any case; code/solve_checkerboard.py gives this solution.
"""

import argparse
import math

C_DEFAULT = 0.50


def phase_deviation(phase1_deg, phase2_deg):
    """|180 deg - |phase difference||, between 0 and 180 deg."""
    d = abs(phase1_deg - phase2_deg) % 360.0
    return abs(180.0 - min(d, 360.0 - d))


def average_magnitude(phase1_deg, phase2_deg, mag1=1.0, mag2=1.0):
    """|R0| of the two cells, equation (6)."""
    s = math.sin(math.radians(phase_deviation(phase1_deg, phase2_deg)) / 2)
    return math.sqrt(0.25 * (mag1 - mag2) ** 2 + mag1 * mag2 * s * s)


def limit(a, C=C_DEFAULT, reduction_dB=10.0):
    """Largest accepted |R0| for the tile size a (in wavelengths); negative if no pair is accepted."""
    return 10 ** (-reduction_dB / 20) - C / a


def phase_margin(a, C=C_DEFAULT, reduction_dB=10.0):
    """Largest accepted phase deviation in degrees, equation (7); None if no pair of cells is accepted."""
    x = limit(a, C, reduction_dB)
    return None if x < 0 else 2 * math.degrees(math.asin(min(x, 1.0)))


def smallest_tile(r0=0.0, C=C_DEFAULT, reduction_dB=10.0):
    """Smallest accepted tile size in wavelengths for a given |R0|; None if |R0| is already too large."""
    x = 10 ** (-reduction_dB / 20) - r0
    return None if x <= 0 else C / x


def accepts(a, phase1_deg, phase2_deg, mag1=1.0, mag2=1.0, C=C_DEFAULT, reduction_dB=10.0):
    return average_magnitude(phase1_deg, phase2_deg, mag1, mag2) <= limit(a, C, reduction_dB)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--a', type=float, required=True, help='tile size divided by the free-space wavelength')
    p.add_argument('--phase1', type=float, help='reflection phase of the uniform array of cell 1 (deg)')
    p.add_argument('--phase2', type=float, help='reflection phase of the uniform array of cell 2 (deg)')
    p.add_argument('--mag1', type=float, default=1.0, help='reflection magnitude of cell 1')
    p.add_argument('--mag2', type=float, default=1.0, help='reflection magnitude of cell 2')
    p.add_argument('--C', type=float, default=C_DEFAULT, help='envelope constant (default 0.50)')
    q = p.parse_args()
    m = phase_margin(q.a, q.C)
    print(
        'phase margin for a = %.3g wavelengths: %s'
        % (
            q.a,
            'none, no pair of cells is accepted (a must be larger than %.2f)' % smallest_tile(0.0, q.C) if m is None else '%.1f deg' % m,
        )
    )
    if q.phase1 is not None and q.phase2 is not None:
        r0 = average_magnitude(q.phase1, q.phase2, q.mag1, q.mag2)
        t = smallest_tile(r0, q.C)
        print(
            'phase deviation %.1f deg, |R0| = %.3f: reduction predicted by the cells alone %.1f dB'
            % (phase_deviation(q.phase1, q.phase2), r0, -20 * math.log10(max(r0, 1e-9)))
        )
        if accepts(q.a, q.phase1, q.phase2, q.mag1, q.mag2, q.C):
            print('ACCEPTED: the pair is below the curve of figure 6. Solve the final surface once.')
        elif t is None:
            print('NOT ACCEPTED: the pair does not obey the phase rule, the cells alone do not reach 10 dB.')
        else:
            print('NOT DECIDED by the cells: solve the complete checkerboard. The margin accepts this pair for tiles of %.2f wavelengths or more.' % t)
