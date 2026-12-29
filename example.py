"""The same pair of cells in tiles of different sizes.

The cells of figure 1 obey the phase rule (deviation 9.5 deg).  The surface is solved with its own tile (n = 4) and with larger tiles.

    python example.py            about two seconds
"""

import math
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code'))
from phase_margin import phase_margin
from square_solver import checkerboard

surface = dict(p=0.26912, h=0.08611, er=3.7136, w1=0.55734, w2=0.89028)  # lengths / wavelength, widths / p: write your own numbers here

print('   n   tile size   phase deviation   phase margin   cells alone   complete surface')
for n in (4, 6, 8, 12):
    s = checkerboard(n=n, **surface)
    a = s['tile_size']
    margin = phase_margin(a)
    alone = -20 * math.log10(abs(s['R0']))
    print(
        '%4d   %5.2f        %5.1f deg       %s       %5.1f dB       %5.1f dB   %s'
        % (
            n,
            a,
            s['phase_deviation_deg'],
            '   none  ' if margin is None else '%5.1f deg' % margin,
            alone,
            s['reduction_dB'],
            'meets 10 dB' if s['reduction_dB'] >= 10 else 'misses 10 dB',
        )
    )
