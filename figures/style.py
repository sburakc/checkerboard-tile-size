"""Common style of the figures.  The figures are drawn at their printed size."""

BLUE, RED, GREEN, ORANGE, DARK, GREY = '#0072b2', '#d55e00', '#009e73', '#e69f00', '#404040', '#a8a8a8'
DASHED = (0, (3, 2))
REFERENCE = dict(color=GREY, lw=2.2, ls='-', zorder=1, solid_capstyle='butt')
FIRST = dict(color=BLUE, lw=1.1, ls='-', zorder=3)
SECOND = dict(color=RED, lw=1.1, ls=DASHED, zorder=4)


def setup():
    import matplotlib as mpl

    mpl.use('Agg')
    mpl.rcParams.update(
        {
            'font.family': 'serif',
            'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
            'mathtext.fontset': 'stix',
            'font.size': 8.6,
            'axes.labelsize': 8.6,
            'legend.fontsize': 7.8,
            'xtick.labelsize': 7.8,
            'ytick.labelsize': 7.8,
            'axes.linewidth': 0.6,
            'lines.linewidth': 1.1,
            'lines.markersize': 3.6,
            'pdf.fonttype': 42,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.top': True,
            'ytick.right': True,
            'legend.frameon': False,
        }
    )
