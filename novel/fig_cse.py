"""Schematic of the cold-start ensemble (CSE, E2), drawn top to bottom: inputs, shared zero-shot predictions and
closed-form history fits, the three components, the average and the plant-level conformal interval. Arrows are black
and orthogonal (horizontal and vertical segments with elbows). Facts follow novel/tabpfn_curve.py, novel/icl_model.py,
novel/posthoc_ensemble.py and novel/fuse.py (see the methods section of the paper).
Style as novel/paper_figs2.py (two-column width 6.69 in).
usage: python novel/fig_cse.py   -> paper/figures/fig_cse.{png,pdf}
"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
FIG = f'{ROOT}/paper/figures'; os.makedirs(FIG, exist_ok=True)
INK, INK2, SURF, BLACK = '#0b0b0b', '#52514e', '#fcfcfb', '#000000'
BLUE, ORANGE, GREEN, GOLD, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6f6e69'
plt.rcParams.update({'font.size': 7.6, 'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans',
                     'figure.facecolor': SURF, 'savefig.facecolor': SURF})

XMAX, YMAX = 100.0, 88.0
fig = plt.figure(figsize=(6.69, 6.69 * YMAX / XMAX))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, XMAX); ax.set_ylim(0, YMAX); ax.axis('off')
LFS, TFS, GAP = 7.6, 8.2, 2.85


PAD = 0.2   # FancyBboxPatch pad: the drawn border lies PAD outside the nominal box, so connectors start/end there


def box(x0, x1, y0, y1, title, lines, col, gap=GAP, ls='-'):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f'round,pad={PAD},rounding_size=0.8',
                                fc=col + '18', ec=col, lw=1.0, ls=ls, zorder=2))
    ax.text(x0 + 0.9, y1 - 0.8, title, fontsize=TFS, fontweight='bold', color=INK, va='top', zorder=3)
    for i, l in enumerate(lines):
        ax.text(x0 + 0.9, y1 - 3.9 - gap * i, l, fontsize=LFS, color=INK, va='top', zorder=3)


def line(*pts):
    """black polyline without a head (connector)."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=BLACK, lw=0.9, solid_capstyle='butt', solid_joinstyle='miter', zorder=1)


def arrow(*pts):
    """black orthogonal polyline whose last segment ends in an arrowhead."""
    if len(pts) > 2:
        line(*pts[:-1])
    ax.annotate('', xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle='-|>', color=BLACK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7))


# ---------------------------------------------------------------- row 1: inputs (y 74-86)
R1 = (74.0, 86.0)
box(0.6, 32.2, *R1, 'Other plants', ['training plants of the fold:', 'base models and', 'TabPFN other-plant rows'], GRAY)
box(34.2, 65.8, *R1, 'Target plant: inputs', ['hourly weather, sun geometry', '$x_t$ (25 features)',
                                             'tilt, azimuth, location'], GRAY)
box(67.8, 99.4, *R1, 'First $L$ days of power', ['$y_t$, $t \\in [T-L,\\,T)$, as share of $C$',
                                                 '$L$ = 0, 1, 3, 7, 14, 30, 90 d, all'], GRAY)

# ---------------------------------------------------------------- row 2: shared (y 52-69)
R2 = (52.0, 69.0)
box(0.6, 45.0, *R2, 'Zero-shot predictions', ['$b_t$: tuned XGBoost of the fold',
                                              '$p^{0}_t$: zero-shot PHOEBUS',
                                              '$p_t$: untrained physical model',
                                              'no target-plant power used'], GOLD)
box(51.0, 99.4, *R2, 'Closed-form history fits', ['on the latest $n \\leq 2000$ history hours:',
                                                  'energy ratio $r = \\mathrm{clip}(\\Sigma y / \\Sigma b,\\ 0.5,\\ 1.5)$',
                                                  'ridge fits $y \\approx b\\,\\phi^{\\top} c$, $y \\approx p^{0} \\phi^{\\top} c\'$',
                                                  '$\\phi$: hour angle, cell temp., $k_t$, cos AOI'], GOLD)

# row 1 -> row 2: every vertical runs on a component column (x = 16.4, 50, 83.6), except the one elbow
X1, X2, X3 = 16.4, 50.0, 83.6
arrow((X1, R1[0] - PAD), (X1, R2[1] + PAD))                                    # other plants -> zero-shot
arrow((X2, R1[0] - PAD), (X2, 71.5), (36.0, 71.5), (36.0, R2[1] + PAD))        # target inputs -> zero-shot
arrow((X3, R1[0] - PAD), (X3, R2[1] + PAD))                                    # first L days -> fits
arrow((45.0 + PAD, 60.5), (51.0 - PAD, 60.5))                                  # zero-shot -> fits (b, p0)

# ---------------------------------------------------------------- row 3: components (y 23-46)
R3 = (23.0, 46.0)
C1, C2, C3 = (0.6, 32.2), (34.2, 65.8), (67.8, 99.4)
box(*C1, *R3, '(1) TabPFN v2', ['in-context regression',
                                'context: $\\leq$1,000 target hours',
                                '+ 1,500 other-plant rows',
                                'features: $x$, $b$, $p$, $r b$, $b\\,\\phi^{\\top} c$',
                                'mean of 8 estimators',
                                'used as released'], BLUE)
box(*C2, *R3, '(2) PV-ICL', ['physics-structured',
                             'in-context network',
                             'set attention $\\rightarrow$ plant code $z$',
                             '$\\hat y \\approx b\\,\\exp[\\phi^{\\top}\\theta(z)]$',
                             'pretrained on synthetic',
                             'plants, fine-tuned on real ones'], ORANGE)
box(*C3, *R3, '(3) Shape correction', ['$\\hat y = p^{0}\\,\\phi^{\\top} c\'$ (6 parameters)',
                                       'closed-form ridge fit',
                                       'of PHOEBUS to the history',
                                       '< 4 history hours: $\\hat y = p^{0}$'], GREEN)

# row 2 -> bus -> row 3: the two shared boxes drop on the outer columns, so lines run straight through the bus
BUS1 = 49.0
line((X1, R2[0] - PAD), (X1, BUS1)); line((X3, R2[0] - PAD), (X3, BUS1))
line((X1, BUS1), (X3, BUS1))
for xc in (X1, X2, X3):
    arrow((xc, BUS1), (xc, R3[1] + PAD))

# ---------------------------------------------------------------- row 4: output (y 2-17), on the same column grid
R4 = (2.0, 17.0)
box(0.6, 32.2, *R4, 'Trained offline, per fold', ['XGBoost and PHOEBUS',
                                                 'PV-ICL: pretraining',
                                                 'and fine-tuning'], GRAY, ls='--')
box(34.2, 63.8, *R4, 'CSE prediction', [r'mean of (1)-(3), clipped',
                                        'no fitted weights,',
                                        'no gradient step'], INK)
box(69.8, 99.4, *R4, 'Plant-level 90 % interval', [r'$\hat y \pm q\, \hat\sigma(\hat y)$',
                                                   "$q$ from calibration plants'",
                                                   '90 % quantiles (Sec. 3.6)'], INK)

# row 3 -> merge bus -> CSE (straight down the middle column); CSE -> interval
BUS2 = 20.0
for xc in (X1, X2, X3):
    line((xc, R3[0] - PAD), (xc, BUS2))
line((X1, BUS2), (X3, BUS2))
arrow((X2, BUS2), (X2, R4[1] + PAD))
arrow((63.8 + PAD, 9.5), (69.8 - PAD, 9.5))

for ext in ('png', 'pdf'):
    fig.savefig(f'{FIG}/fig_cse.{ext}', dpi=300)
print('wrote paper/figures/fig_cse.{png,pdf}')
