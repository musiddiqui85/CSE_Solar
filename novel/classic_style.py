"""Classic scientific-plot style (Origin Pro / Veusz look) shared by the paper's figure scripts.

White background, black frame on all four sides, ticks pointing inward on every side with minor ticks, no grid,
Arial, Origin's classic colour list, solid filled markers, square black-framed legend, square-cornered boxes.
usage: from classic_style import *; apply(); ...; classic(ax)
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# Origin's classic colour list (in its default increment order; dark green instead of pure #00FF00 for print)
BLACK, RED, BLUE, GREEN, MAGENTA = '#000000', '#FF0000', '#0000FF', '#008000', '#FF00FF'
OLIVE, NAVY, ORANGE, GRAY, LIGHT = '#808000', '#000080', '#FF8000', '#808080', '#E6E6E6'
WHITE = '#FFFFFF'
INK = INK2 = BLACK          # all text black
MUTED = GRAY                # reference lines


def apply(base=8.5):
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': base, 'mathtext.fontset': 'stixsans',
        'axes.edgecolor': BLACK, 'axes.linewidth': 1.0, 'axes.labelcolor': BLACK, 'axes.facecolor': WHITE,
        'axes.titlesize': base + 0.5, 'axes.titleweight': 'normal', 'axes.titlecolor': BLACK, 'axes.grid': False,
        'axes.spines.top': True, 'axes.spines.right': True,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 4.5, 'ytick.major.size': 4.5, 'xtick.minor.size': 2.5, 'ytick.minor.size': 2.5,
        'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.minor.width': 0.8, 'ytick.minor.width': 0.8,
        'xtick.color': BLACK, 'ytick.color': BLACK, 'xtick.labelsize': base, 'ytick.labelsize': base,
        'lines.linewidth': 1.5, 'lines.markersize': 6,
        'legend.frameon': True, 'legend.fancybox': False, 'legend.edgecolor': BLACK, 'legend.framealpha': 1.0,
        'legend.fontsize': base - 0.5, 'patch.linewidth': 0.8,
        'figure.facecolor': WHITE, 'savefig.facecolor': WHITE, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


def classic(ax, minor_x=True, minor_y=True):
    """Box frame, inward ticks on all four sides, minor ticks on linear axes."""
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(BLACK); s.set_linewidth(1.0)
    if minor_x and ax.get_xscale() == 'linear': ax.xaxis.set_minor_locator(AutoMinorLocator())
    if minor_y and ax.get_yscale() == 'linear': ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.grid(False)
