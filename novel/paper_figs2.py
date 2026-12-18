"""Remaining paper figures (PAPER_PLAN.md section 2.3): F1 protocol and timeline, F2 zero-shot ceiling, F3 one energy reading,
F6 decision guide. JRSE format: 6.69 in (two columns) wide, labels at least 8 pt.
Inputs: paper/tables/zero_shot.csv, learning_curve_{loso,lodo}.csv, novel/results/study3/*, study9/9_1_models.csv,
e2_ifs/per_plant.csv, data/_split.json, sites/_site_meta.json.
Style: classic Origin/Veusz look (novel/classic_style.py), as in novel/paper_figs.py.
usage: python novel/paper_figs2.py   -> paper/figures/fig_{protocol,zero_shot,energy_reading,decision_guide}.{png,pdf}
"""
import os, json, textwrap
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from classic_style import apply, classic, BLACK, RED, BLUE, GREEN, MAGENTA, GRAY, LIGHT, WHITE
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
FIG, TAB = f'{ROOT}/paper/figures', f'{ROOT}/paper/tables'; os.makedirs(FIG, exist_ok=True)
INK = INK2 = BLACK; MUTED, SURF = GRAY, WHITE
ORANGE, GOLD = RED, MAGENTA          # second and fourth series take Origin's red and magenta
W = 6.69
W3 = 5.7          # 2+1 square figures: drawn 5.7 in wide and set at 0.85 of the text width, so labels keep their size
apply(8.5)

def clean(ax, grid=None, minor_x=True, minor_y=True):
    """classic frame: box, inward ticks on all sides, minor ticks, no grid (grid argument kept for old calls)."""
    classic(ax, minor_x=minor_x, minor_y=minor_y)

def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(f'{FIG}/{name}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)

# ───────────────────────────────────────── F1: plants, protocols and the learning-curve timeline
def three_axes():
    """Three axes for a 2+1 layout; place3() sets their final square positions once the content is drawn."""
    fig = plt.figure(figsize=(W, 6))
    return fig, [fig.add_axes([0.1 + 0.3 * k, 0.4, 0.25, 0.25]) for k in range(3)]

def place3(fig, axs, sep=0.3, vsep=0.3, bottom=0.0, width=W3):
    """Equal square panels: (a) and (b) side by side in row 1, (c) centred under them in row 2.
    The panel size fills the width W once tick labels, axis labels and titles (measured after drawing) are allowed for.
    Returns the centre line of the layout and the lowest ink edges of rows 1 and 2 (figure fractions), for legends below them."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); dpi = fig.dpi
    ext = []                                                  # label space beyond the square: left, right, bottom, top (inches)
    for ax in axs:
        p = ax.get_window_extent(r); t = ax.get_tightbbox(r)
        ext.append(((p.x0 - t.x0) / dpi, (t.x1 - p.x1) / dpi, (p.y0 - t.y0) / dpi, (t.y1 - p.y1) / dpi))
    (la, ra, ba, ta), (lb, rb, bb, tb), (lc, rc, bc, tc) = ext
    S = (width - 0.05 - la - ra - sep - lb - rb) / 2               # side of every square
    top1, bot1 = max(ta, tb), max(ba, bb)
    H = top1 + S + bot1 + vsep + tc + S + bc + bottom
    xa = la; xb = xa + S + ra + sep + lb; row_w = xb + S + rb
    axis = (xa + xb + S) / 2                                   # midpoint between the (a) and (b) squares
    xc = axis - S / 2                                          # the (c) square is centred on it, and so is any legend below
    y1 = H - top1 - S; y2 = y1 - bot1 - vsep - tc - S
    fig.set_size_inches(width, H)
    for ax, x, y in zip(axs, (xa, xb, xc), (y1, y1, y2)):
        ax.set_position([x / width, y / H, S / width, S / H]); ax.set_box_aspect(1)
    return axis / width, (y1 - bot1) / H, (y2 - bc) / H

def fig_protocol():
    split = json.load(open(f'{ROOT}/novel/data/_split.json')); dev = set(split['DEV'])
    meta = [m for m in json.load(open(f'{ROOT}/sites/_site_meta.json')) if m['group'] == 'CORE']
    ds = lambda m: m['dataset'].replace('-2013', '').replace('-2019', '')
    order = ['DKASC', 'PVDAQ', 'PVOD', 'SOLETE', 'StateGrid', 'Yulin']
    country = {d: next(m['country'] for m in meta if ds(m) == d) for d in order}
    # each row: confirmation plants first (the unscorable one last among them), then development plants
    rows = {d: sorted([m['site'] for m in meta if ds(m) == d], key=lambda s_: (s_ in dev, s_ == 'PVOD05', s_)) for d in order}
    fig = plt.figure(figsize=(W, 3.5))
    # (a) plants: one square per plant; hollow = development, filled = confirmation
    ax = fig.add_axes([0.005, 0.02, 0.47, 0.84]); ax.set_xlim(-5.9, 10.4); ax.set_ylim(-8.4, 5.8)
    ax.set_aspect('equal', adjustable='datalim'); ax.set_anchor('N'); ax.axis('off')
    fig.text(0.012, 0.93, '(a) 30 plants, 6 datasets', fontsize=9, color=INK, va='center')
    sq = 0.8
    def box(x, y, filled, cross=False):
        ax.add_patch(Rectangle((x - sq/2, y - sq/2), sq, sq, facecolor=BLUE if filled else WHITE, edgecolor=BLUE, lw=1.0))
        if cross:
            for dy in (1, -1): ax.plot([x - 0.22, x + 0.22], [y - 0.22*dy, y + 0.22*dy], color=WHITE, lw=1.3)
    for i, d in enumerate(order):
        y = 5 - i
        ax.text(-0.7, y, f'{d}, {country[d]}', ha='right', va='center', fontsize=8, color=INK2)
        for j, s_ in enumerate(rows[d]):
            box(j, y, s_ not in dev, s_ == 'PVOD05')
            if s_ == 'SG7': ax.add_patch(Rectangle((j - 0.5, y - 0.5), 1.0, 1.0, fill=False, edgecolor=ORANGE, lw=1.8))
    yl = 5 - order.index('Yulin')
    ax.add_patch(Rectangle((-0.58, yl - 0.58), len(rows['Yulin']) + 0.16, 1.16, fill=False, edgecolor=ORANGE, lw=1.4, ls=(0, (3, 2))))
    # legend in two titled groups: what the squares are, and what the red outlines are
    head = lambda y, t: ax.text(-5.1, y, t, va='center', fontsize=8, weight='bold', color=INK)
    head(-1.35, 'Plant role')
    keys = [(-2.35, lambda x, y: box(x, y, True), 'confirmation (20): scored once'),
            (-3.4, lambda x, y: box(x, y, False), 'development (10): design choices'),
            (-4.45, lambda x, y: box(x, y, True, True), 'no scorable month in the learning curve'),
            (-6.5, lambda x, y: ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, fill=False, edgecolor=ORANGE, lw=1.8)),
             'LOSO: test one plant, train on the other 29'),
            (-7.8, lambda x, y: ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, fill=False, edgecolor=ORANGE, lw=1.4, ls=(0, (3, 2)))),
             'LODO: test one dataset, train on the other 5')]
    head(-5.5, 'Test folds (one example each)')
    for y, draw, lab in keys:
        draw(-4.6, y); ax.text(-3.6, y, lab, va='center', fontsize=8, color=INK2)
    # (b) timeline: context windows on a log axis of days before T, target month on its own linear axis
    fig.text(0.515, 0.93, '(b) Learning-curve protocol', fontsize=9, color=INK, va='center')
    axc = fig.add_axes([0.515, 0.27, 0.33, 0.56]); axt = fig.add_axes([0.86, 0.27, 0.095, 0.56], sharey=axc)
    Ls = [1, 3, 7, 14, 30, 90]; ys = np.arange(len(Ls) + 1)[::-1]
    for y, Lv in zip(ys, Ls + ['all']):
        left = 420 if Lv == 'all' else Lv
        axc.barh(y, left - 0.55, left=0.55, height=0.58, facecolor=GREEN if Lv != 'all' else WHITE, edgecolor=BLACK, lw=0.7,
                 hatch='////' if Lv == 'all' else None)
        if Lv == 'all': axc.text(160, y, 'L = all history', ha='left', va='center', fontsize=8, color=INK,
                                  bbox=dict(facecolor=WHITE, edgecolor='none', pad=1.2))
        else: axc.text(Lv*1.18, y, f'L = {Lv} d', ha='right', va='center', fontsize=8, color=INK2)
    axc.set_xscale('log'); axc.set_xlim(500, 0.55); axc.set_ylim(-0.6, len(Ls) + 0.6); axc.set_yticks([])
    axc.set_xticks([300, 90, 30, 7, 1]); axc.set_xticklabels(['300', '90', '30', '7', '1']); axc.minorticks_off()
    axc.tick_params(direction='in', top=False, right=False); axt.tick_params(direction='in', top=False, right=False)
    axc.set_xlabel('Days before the cut-off T (log scale)')
    axc.axvline(0.55, color=INK, lw=1.2)
    for s_ in ('top', 'right', 'left'): axc.spines[s_].set_visible(False)
    axt.barh(ys, 31, height=0.58, facecolor=RED, edgecolor=BLACK, lw=0.7); axt.set_xlim(0, 31); axt.set_xticks([0, 31]); axt.set_xticklabels(['T', '1 mo'])
    for s_ in ('top', 'right', 'left'): axt.spines[s_].set_visible(False)
    axt.tick_params(axis='y', left=False, labelleft=False)
    fig.text(0.68, 0.865, 'context: own hours in [T − L, T)', ha='center', fontsize=8, color=INK)
    fig.text(0.912, 0.865, 'scoring month', ha='center', fontsize=8, color=INK)
    fig.text(0.515, 0.02, 'Example: for a July scoring month, L = 7 d is the\nlast 7 days of June and L = 30 d the 30 days before\n'
             '1 July. Both are scored on the same July hours. T steps\nmonth by month, and no other test plant\'s data are used.',
             fontsize=8, color=INK2, va='bottom', linespacing=1.25)
    save(fig, 'fig_protocol')

# ───────────────────────────────────────── F2: the zero-shot ceiling
def fig_zero_shot():
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    Z = pd.read_csv(f'{TAB}/zero_shot.csv')
    keep = {'PHOEBUS': 'PHOEBUS (seed 0)', 'XGBoost': 'XGBoost (tuned)', 'CatBoost': 'CatBoost', 'LightGBM': 'LightGBM',
            'Mean(trees)': 'Mean of the trees', 'Learned physics': 'Learned physics', 'Physical, 2-parameter': 'Physical, 2 parameters',
            'Physical, untrained': 'Physical, untrained'}
    seeds = {'LOSO': [8.78, 9.05, 8.99], 'LODO': [9.72, 9.52, 9.72]}
    order = Z[(Z.protocol == 'LOSO') & Z.model.isin(keep)].sort_values('mean').model.tolist()[::-1]
    fig, axs = three_axes()
    for ax, proto in zip(axs[:2], ('LOSO', 'LODO')):
        g = Z[(Z.protocol == proto) & Z.model.isin(keep)].set_index('model').reindex(order); y = np.arange(len(order))
        best = g['mean'].min()
        ax.axvspan(best, best + 0.4, color=LIGHT, lw=0, zorder=0)
        for yi, (a_, b_) in enumerate(zip(g['mean'], g['mean_available_days'])): ax.plot([b_, a_], [yi, yi], color=BLUE, lw=0.8, zorder=2)
        ax.plot(g['mean'], y, 'o', color=BLUE, ms=6, mec=BLUE, zorder=3)
        ax.plot(g['mean_available_days'], y, 'o', mfc=WHITE, mec=BLUE, mew=1.2, ms=6, zorder=3)
        yp = order.index('PHOEBUS'); ax.plot([min(seeds[proto]), max(seeds[proto])], [yp + 0.35] * 2, color=BLACK, lw=1.2, solid_capstyle='butt')
        for v in (min(seeds[proto]), max(seeds[proto])): ax.plot([v, v], [yp + 0.25, yp + 0.45], color=BLACK, lw=1.0)
        ax.set_yticks(y); ax.set_yticklabels([keep[m] for m in order] if proto == 'LOSO' else [])
        ax.set_ylim(-0.6, len(order) - 0.15)
        ax.set_xlim(7.6, 12.4); ax.set_xlabel('nRMSE (% of capacity)'); ax.set_title(f'({"ab"[proto == "LODO"]}) Zero-shot, {proto}', loc='left')
        clean(ax, minor_y=False)
    M = pd.read_csv(f'{R}/study9/9_1_models.csv'); M = M[(M.protocol == 'LODO') & (M.set == 'IFS')]
    mods = ['PHOEBUS', 'XGBoost', 'Mean(trees)', 'Physical, untrained']
    inp = [('measured', 'on-site sensors', BLUE, 'o'), ('era5', 'ERA5 reanalysis', RED, 's'), ('ifs', 'IFS forecast', GREEN, '^')]
    ax = axs[2]; y = np.arange(len(mods))[::-1]
    for k, (src, lab, c, mk) in enumerate(inp):
        v = [M[(M.model == m) & (M.input == src)].nRMSE_mean.iat[0] for m in mods]
        ax.plot(v, y + (1 - k) * 0.22, mk, color=c, ms=6, mec=c, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(['PHOEBUS', 'XGBoost', 'Mean of\nthe trees', 'Physical,\nuntrained'])
    ax.set_xlim(8, 20); ax.set_ylim(-0.6, len(mods) - 0.1); ax.set_xlabel('nRMSE (% of capacity)')
    ax.set_title('(c) Weather source', loc='left'); clean(ax, minor_y=False)
    ax.text(0.95, 0.955, 'LODO, 26 plants', transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK2)
    h = [Line2D([], [], marker='o', ls='', color=BLUE, mec=BLUE, ms=6, label='all hours'),
         Line2D([], [], marker='o', ls='', mfc=WHITE, mec=BLUE, mew=1.2, ms=6, label='available days only'),
         Patch(facecolor=LIGHT, edgecolor='none', label='within 0.4 points of the best'),
         Line2D([], [], color=BLACK, lw=1.2, label='PHOEBUS, range of 3 seeds'),
         Line2D([], [], marker='o', ls='', color=BLUE, mec=BLUE, ms=6, label='on-site sensors'),
         Line2D([], [], marker='s', ls='', color=RED, mec=RED, ms=6, label='ERA5 reanalysis'),
         Line2D([], [], marker='^', ls='', color=GREEN, mec=GREEN, ms=6, label='IFS forecast')]
    cx, yb1, yb2 = place3(fig, axs, sep=0.12, vsep=0.72, bottom=0.36)
    d = 0.06 / fig.get_figheight()                             # each legend sits under its own row, centred on the layout's centre line
    fig.legend(handles=h[:4], loc='upper center', bbox_to_anchor=(cx, yb1 - d), ncol=2, handletextpad=0.4, columnspacing=1.5)
    fig.legend(handles=h[4:], loc='upper center', bbox_to_anchor=(cx, yb2 - d), ncol=3, handletextpad=0.4, columnspacing=1.5)
    save(fig, 'fig_zero_shot')

# ───────────────────────────────────────── F3: one energy reading
def fig_energy_reading():
    fig, axs = three_axes()
    ax = axs[0]
    rows = {}
    for proto in ('LOSO', 'LODO'):
        P = pd.read_csv(f'{R}/study3/phoebus_{proto}_summary.csv') if os.path.exists(f'{R}/study3/phoebus_{proto}_summary.csv') else None
        r = P[(P.rung == 'week') & (P.lag == 1)].iloc[0]; rows[('PHOEBUS', proto)] = (r.zero_shot, r.anchored_oob_w)
        Mo = pd.read_csv(f'{R}/study3/models_{proto}.csv')
        for m in ('XGBoost', 'Mean(trees)', 'Physical, untrained'):
            r = Mo[(Mo.model == m) & (Mo.rung == 'week')].iloc[0]; rows[(m, proto)] = (r.zero_shot, r.anchored)
    mods = ['PHOEBUS', 'XGBoost', 'Mean(trees)', 'Physical, untrained']; y = np.arange(len(mods))[::-1]
    for k, (proto, c) in enumerate((('LOSO', BLUE), ('LODO', RED))):
        for yi, m in zip(y, mods):
            zs, an = rows[(m, proto)]; yy = yi + (0.17 if k == 0 else -0.17)
            # shrinkA = marker radius + half its edge (points): the shaft starts on the circle's edge; shrinkB = 0: the tip sits on the value
            ax.annotate('', xy=(an, yy), xytext=(zs, yy), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.4, mutation_scale=9,
                                                                         shrinkA=5.5 / 2 + 1.2 / 2, shrinkB=0))
            ax.plot(zs, yy, 'o', mfc=WHITE, mec=c, mew=1.2, ms=5.5, zorder=3)
        ax.plot([], [], color=c, lw=1.6, label=proto)
    ax.set_yticks(y); ax.set_yticklabels(['PHOEBUS', 'XGBoost', 'Mean of\nthe trees', 'Physical,\nuntrained'])
    ax.set_xlabel('nRMSE (% of capacity)'); ax.set_xlim(6.8, 12.2)
    ax.set_title('(a) Add last week\'s energy', loc='left'); ax.legend(loc='upper right', borderaxespad=0.9); clean(ax, minor_y=False)
    # (b) anchor age
    ax = axs[1]
    for proto, c, mk in (('LOSO', BLUE, 'o'), ('LODO', RED, 's')):
        P = pd.read_csv(f'{R}/study3/phoebus_{proto}_summary.csv'); g = P[P.rung == 'month'].sort_values('lag')
        gain = g.zero_shot - g.anchored_oob_w
        ax.plot(g.lag, gain, color=c, marker=mk, ms=5.5, mec=c, lw=1.5, label=proto)
        for lg, gv, p in zip(g.lag, gain, g.p): ax.text(lg + 0.07, gv + 0.06, 'n.s.' if p > 0.05 else '', fontsize=8, color=INK2)
    ax.axhline(0.3, color=BLACK, lw=1.0, ls='--'); ax.text(0.95, 0.25, 'minimum effect', ha='left', va='top', fontsize=8, color=INK2)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(['1', '2', '3']); ax.set_xlim(0.7, 3.8); ax.set_ylim(0, 2.1); ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel('Age of a monthly reading (months)'); ax.set_ylabel('Error reduction (points)')
    ax.set_title('(b) Reading age', loc='left'); clean(ax, minor_x=False)
    # (c) per plant, LODO, week
    ax = axs[2]
    S = pd.read_csv(f'{R}/study3/phoebus_LODO_per_site.csv'); S = S[(S.rung == 'week') & (S.lag == 1)]
    lim = (2, 22); ax.plot(lim, lim, color=BLACK, lw=1.0, ls='--')
    ax.scatter(S.base, S.oob, s=24, marker='s', color=RED, edgecolor=RED, lw=0.6, zorder=3)
    w = S.loc[S.base.idxmax()]; ax.annotate(f'{w.site}:\n{w.base:.1f} → {w.oob:.1f}%', xy=(w.base, w.oob), xytext=(lim[1] - 1.6, lim[0] + 1.6), ha='right', va='bottom', fontsize=8,
                                              color=INK, arrowprops=dict(arrowstyle='-', color=BLACK, lw=0.8))
    ax.text(0.09, 0.93, f'better at {int((S.oob < S.base).sum())}/{len(S)} plants', transform=ax.transAxes, va='top', fontsize=8, color=INK)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect('equal'); ax.set_xticks([5, 10, 15, 20]); ax.set_yticks([5, 10, 15, 20])
    ax.set_xlabel('Zero-shot PHOEBUS (%)'); ax.set_ylabel('With the reading (%)')
    ax.set_title('(c) Per plant (LODO)', loc='left'); clean(ax)
    place3(fig, axs)
    save(fig, 'fig_energy_reading')

# ───────────────────────────────────────── F6: decision guide
def fig_decision_guide():
    """Decision guide drawn as two paths: A = energy totals only (meter), B = hourly power telemetry."""
    lo = pd.read_csv(f'{TAB}/learning_curve_loso.csv').set_index('L'); lo.index = lo.index.astype(str)
    I = pd.read_csv(f'{R}/e2_ifs/per_plant.csv'); I['L'] = I.L.astype(str)
    ifs7 = I[I.L == '7']; base_cols = ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']
    b7 = ifs7[base_cols].mean().idxmin(); ifs_gain = (ifs7.E2 - ifs7[b7]).mean(); ifs_rel = ifs_gain / ifs7[b7].mean()
    S3 = pd.read_csv(f'{R}/study3/phoebus_LOSO_summary.csv'); wk = S3[(S3.rung == 'week') & (S3.lag == 1)].iloc[0]
    best7 = lo.loc["7", lo.loc["7", "best_baseline"]]; rel7 = 100*-lo.loc["7", "CSE_minus_best"]/best7
    fig = plt.figure(figsize=(W, 3.7)); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98]); ax.set_xlim(0, 100); ax.set_ylim(-0.5, 76); ax.axis('off')

    def card(x0, x1, y0, y1, when, what, name, num, num_y=None, ls='-'):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=WHITE, edgecolor=BLACK, lw=0.9, ls=ls))
        ax.add_patch(Rectangle((x0, y1 - 5.2), x1 - x0, 5.2, facecolor=LIGHT, edgecolor=BLACK, lw=0.9, ls=ls))
        xc = (x0 + x1) / 2
        ax.text(xc, y1 - 2.6, when, ha='center', va='center', fontsize=8.5, color=INK)
        if what: ax.text(xc, y1 - 8.6, what, ha='center', va='center', fontsize=8, color=INK2, style='italic')
        if name: ax.text(xc, y1 - 13.2, name, ha='center', va='center', fontsize=8.5, weight='bold', color=INK)
        ax.text(xc, num_y if num_y is not None else y1 - 20.0, num, ha='center', va='center', fontsize=8, color=INK2, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        # shrinkA/B = 0: the line starts on one box edge and the arrowhead tip touches the next
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=BLACK, lw=1.0, mutation_scale=10,
                                                                     shrinkA=0, shrinkB=0))

    yA0, yA1, yB0, yB1 = 49, 75, 16, 42                      # energy-total row (top) and hourly-power row (bottom)
    yAm, yBm = (yA0 + yA1) / 2, (yB0 + yB1) / 2
    card(1, 21, yB0, yA1, 'Day 0', 'metadata and weather', 'Zero-shot model',
         f'PHOEBUS or\ntuned XGBoost\nabout {lo.loc["0", "phoebus"]:.0f}%\n(similar accuracy)', num_y=yA1 - 23.5)
    card(28, 58, yA0, yA1, 'After one week', 'only energy totals measured', 'Energy anchor',
         f'one scalar correction\n{wk.zero_shot:.1f} → {wk.anchored_oob_w:.1f}% (−{100*(1-wk.anchored_oob_w/wk.zero_shot):.0f}%)\nbenefit fades in 2–3 months')
    card(28, 58, yB0, yB1, '3 days to 1 month', 'hourly power logged', 'Cold-start ensemble',
         f'7 days: {lo.loc["7", "CSE"]:.2f}%, best baseline\n{best7:.2f}% (−{rel7:.0f}%), with 90% intervals')
    card(66, 98, yB0, yB1, '3 months or more', 'hourly power logged', 'Residual LightGBM',
         f'90 days: {lo.loc["90", "lgbm_resid"]:.2f}% vs CSE {lo.loc["90", "CSE"]:.2f}%\n(gap below 0.3 points)')
    arrow(21, yAm, 28, yAm); arrow(21, yBm, 28, yBm); arrow(58, yBm, 66, yBm)
    arrow(43, yA0, 43, yB1)                                  # from the anchor to the ensemble once hourly power is logged
    # the same guide with archived forecasts: one dashed box, three cells
    ax.add_patch(Rectangle((1, 0), 97, 13.5, facecolor=WHITE, edgecolor=BLACK, lw=0.9, ls='--'))
    ax.add_patch(Rectangle((1, 8.3), 97, 5.2, facecolor=LIGHT, edgecolor=BLACK, lw=0.9, ls='--'))
    ax.text(49.5, 10.9, 'With archived weather forecasts instead of on-site sensors: same sequence', ha='center', va='center', fontsize=8.5, color=INK)
    cells = ['errors about 5–6 points\nhigher than with sensors',
             f'7 days: CSE {abs(ifs_gain):.2f} points ({abs(100*ifs_rel):.1f}%)\nbelow the best baseline',
             'CSE remains best\nbeyond 90 days']
    for k, (c0, c1) in enumerate(((1, 33.3), (33.3, 65.7), (65.7, 98))):
        if k: ax.plot([c0, c0], [0, 8.3], color=BLACK, lw=0.9, ls='--')
        ax.text((c0 + c1) / 2, 4.15, cells[k], ha='center', va='center', fontsize=8, color=INK2, linespacing=1.3)
    save(fig, 'fig_decision_guide')

if __name__ == '__main__':
    fig_protocol(); fig_zero_shot(); fig_energy_reading(); fig_decision_guide(); print('written to', FIG)
