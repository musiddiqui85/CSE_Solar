"""Stage A3 of ARCHITECTURE_PLAN.md: the in-context plant model (PV-ICL), its training and its evaluation.

Every hour is a token  f = (standardised features X, base prediction b, untrained physical model p, and the base corrected by
the context's energy ratio and by its ridge shape fit).
Context tokens (the plant's own past hours before the cutoff) add (y, y - b, age in log days).
  encoder   learned null token + context  ->  2 ISAB blocks (32 inducing points)  ->  attention pooling, plus an MLP of
            closed-form context summaries (energy ratios over all / 7 / 1 days, ridge shape coefficients, residual stats)  ->  z
  decoder   query MLP(f)  +  cross-attention to the encoded context (similar hours)  +  z
  output    mean  m = b * exp(clamp(theta(z) . phi)) + 0.2 tanh(h),  phi = (1, ha_sin, ha_cos, dT, kt_poa, cos_aoi)
            quantiles (5, 10, 25, 50, 75, 90, 95 %) = m + monotone offsets
  loss      MSE of m  +  0.1 x pinball loss of the quantiles, over target hours
Episodes  a plant, a cutoff T, a history length L (0 with p = 0.15, all history with p = 0.10, else log-uniform 1-180 days);
          context = the plant's hours in [T - L, T), most recent CMAX kept; targets = Q hours from [T, T + 30 days).
Stages    pre   synthetic plants whose weather source is not a development plant (base = b_pre_syn)
          ft    per fold S: the 29 other real plants (cross-fitted b) mixed 50/50 with synthetic plants not sourced from S
          eval  per fold S: the A1 protocol (month starts with >= 90 days of history, next calendar month, L = 0 ... all)
Base predictions come from novel/icl_prep.py.  Checkpoints are written every 250 steps; every stage resumes.
usage: python novel/icl_model.py --protocol lodo --folds ALL [--seed k] --out DIR      (LODO: one fold per dataset)
       python novel/icl_model.py --stage all --folds DEV [--out DIR] [--steps-pre 3000 --steps-ft 1000] [--tiny]
       python novel/icl_model.py --stage summary --folds DEV
"""
import os, sys, json, time, math, argparse
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fn
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import variant as V   # input variant (PV_INPUT)
IDX = json.load(open(f'{ROOT}/novel/data/_index.json')); FEATURES, CORE = IDX['FEATURES'], IDX['CORE']
FI = {f: i for i, f in enumerate(FEATURES)}
SPLIT = json.load(open(f'{ROOT}/novel/data/_split.json'))
TAUS = torch.tensor([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
LS = [0, 1, 3, 7, 14, 30, 90, 'all']
DAY = 86400

# ───────────────────────────── data
def plant(X, y, ts, b):
    o = np.argsort(ts, kind='stable'); X, y, ts, b = X[o], y[o].astype(np.float32), ts[o].astype(np.int64), b[o].astype(np.float32)
    p = np.clip(X[:, FI['poa_global']]/1000*(1 - 0.004*(X[:, FI['temp_cell']] - 25)), 0, 1).astype(np.float32)
    phi = np.column_stack([np.ones(len(y)), X[:, FI['ha_sin']], X[:, FI['ha_cos']], (X[:, FI['temp_cell']] - 25)/25,
                           X[:, FI['kt_poa']], X[:, FI['cos_aoi']]]).astype(np.float32)
    return dict(X=X.astype(np.float32), y=y, ts=ts, b=b, p=p, phi=phi)

def load_real(s, b): z = np.load(f'{V.DATA}/{s}.npz'); return plant(z['X'], z['y'], z['ts'], b)
def load_syn(i, b): z = np.load(f'{ROOT}/novel/data_syn/{i}.npz'); return plant(z['X'], z['y'], z['ts'], b)

class Norm:
    def __init__(self, plants=None, state=None):
        if state is not None: self.mu, self.sd = np.array(state['mu'], np.float32), np.array(state['sd'], np.float32); return
        X = np.vstack([p['X'][::7] for p in plants]); self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
    def state(self): return dict(mu=self.mu.tolist(), sd=self.sd.tolist())
    def feats(self, P, idx): return np.column_stack([(P['X'][idx] - self.mu)/self.sd, P['b'][idx], P['p'][idx]]).astype(np.float32)

def sample_L(rs):
    u = rs.rand()
    if u < 0.15: return 0.0
    if u < 0.25: return float('inf')
    return float(np.exp(rs.uniform(0, np.log(180))))

def episode(P, rs, norm, cmax, q):
    ts = P['ts']; t0, t1 = ts[0], ts[-1]
    if t1 - t0 < 32*DAY: return None
    T = int(rs.uniform(t0 + DAY, t1 - 7*DAY))
    tgt = np.flatnonzero((ts >= T) & (ts < T + 30*DAY))
    if len(tgt) < 24: return None
    L = sample_L(rs)
    ctx = np.flatnonzero((ts < T) & (ts >= T - L*DAY)) if L > 0 else np.zeros(0, int)
    if len(ctx) > cmax: ctx = ctx[-cmax:]
    if len(tgt) > q: tgt = np.sort(rs.choice(tgt, q, replace=False))
    return make(P, norm, ctx, tgt, T)

def ratio(y, b): return float(np.clip(y.sum()/b.sum(), 0.5, 1.5)) - 1 if len(y) >= 4 and b.sum() > 0.5 else 0.0
def ctx_stats(P, ctx, T):
    """closed-form summaries of the context (what the A1 baselines compute): energy ratios over all / last 7 / last 1 day,
    the ridge shape coefficients (lambda 0.1, shrunk to the zero-shot prediction), residual mean and spread"""
    y, b, ts = P['y'][ctx], P['b'][ctx], P['ts'][ctx]; n = len(ctx)
    c = np.zeros(6)
    if n >= 4:
        B = b[:, None]*P['phi'][ctx]; c0 = np.r_[1.0, np.zeros(5)]; lam = 0.1*n
        c = np.linalg.solve(B.T @ B + lam*np.eye(6), B.T @ y + lam*c0) - c0
    r = ratio(y, b); w7, w1 = ts >= T - 7*DAY, ts >= T - DAY
    res = y - (1 + r)*b
    st = np.r_[np.log1p(n)/np.log1p(4000), float(n > 0), r, ratio(y[w7], b[w7]), ratio(y[w1], b[w1]), np.clip(c, -2, 2),
               float(np.mean(y - b)) if n else 0.0, float(np.sqrt(np.mean(res**2))) if n else 0.0]
    return st.astype(np.float32), r, c

def make(P, norm, ctx, tgt, T):
    fc = norm.feats(P, ctx); age = np.log1p((T - P['ts'][ctx])/DAY)/np.log(181)
    c = np.column_stack([fc, P['y'][ctx], P['y'][ctx] - P['b'][ctx], age]).astype(np.float32)
    st, r, cf = ctx_stats(P, ctx, T); bt = P['b'][tgt]
    extra = np.column_stack([(1 + r)*bt, np.clip(bt*(P['phi'][tgt] @ (cf + np.r_[1.0, np.zeros(5)])), 0, 1.5)]).astype(np.float32)
    return dict(c=c, f=np.column_stack([norm.feats(P, tgt), extra]), phi=P['phi'][tgt], b=bt, y=P['y'][tgt], s=st)

def collate(eps, device):
    B = len(eps); nc = max(1, max(len(e['c']) for e in eps)); nq = max(len(e['f']) for e in eps)
    C = np.zeros((B, nc, 30), np.float32); cm = np.ones((B, nc), bool)
    Fq = np.zeros((B, nq, 29), np.float32); ST = np.stack([e['s'] for e in eps]); PH = np.zeros((B, nq, 6), np.float32); Bq = np.zeros((B, nq), np.float32)
    Y = np.zeros((B, nq), np.float32); qm = np.zeros((B, nq), bool)
    for i, e in enumerate(eps):
        n = len(e['c']);  k = len(e['f'])
        if n: C[i, :n] = e['c']; cm[i, :n] = False
        Fq[i, :k], PH[i, :k], Bq[i, :k], Y[i, :k], qm[i, :k] = e['f'], e['phi'], e['b'], e['y'], True
    t = lambda a: torch.from_numpy(a).to(device)
    return t(C), t(cm), t(Fq), t(PH), t(Bq), t(ST), t(Y), t(qm)

# ───────────────────────────── model
class MAB(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.att = nn.MultiheadAttention(d, h, batch_first=True); s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
    def forward(s, q, k, mask=None):
        h = q + s.att(s.n1(q), k, k, key_padding_mask=mask, need_weights=False)[0]
        return h + s.ff(s.n2(h))
class ISAB(nn.Module):
    def __init__(s, d, h, m):
        super().__init__(); s.I = nn.Parameter(torch.randn(1, m, d)*0.02); s.m1, s.m2 = MAB(d, h), MAB(d, h)
    def forward(s, x, mask): return s.m2(x, s.m1(s.I.expand(x.size(0), -1, -1), x, mask))

class PVICL(nn.Module):
    def __init__(s, d=128, h=4, m=32, nblk=2, fin=29, cin=30, nst=13):
        super().__init__()
        s.se = nn.Sequential(nn.Linear(nst, d), nn.GELU(), nn.Linear(d, d))
        s.ce = nn.Sequential(nn.Linear(cin, d), nn.GELU(), nn.Linear(d, d)); s.null = nn.Parameter(torch.zeros(1, 1, d))
        s.enc = nn.ModuleList([ISAB(d, h, m) for _ in range(nblk)])
        s.seed = nn.Parameter(torch.randn(1, 1, d)*0.02); s.pool = MAB(d, h)
        s.qe = nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d)); s.cross = MAB(d, h)
        s.theta = nn.Linear(d, 6); nn.init.zeros_(s.theta.weight); nn.init.zeros_(s.theta.bias)
        s.head = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 8))
        nn.init.zeros_(s.head[-1].weight); nn.init.zeros_(s.head[-1].bias)
    def forward(s, C, cm, Fq, PH, Bq, ST):
        B = C.size(0)
        x = torch.cat([s.null.expand(B, -1, -1), s.ce(C)], 1)
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=C.device), cm], 1)
        for blk in s.enc: x = blk(x, mask)
        z = s.pool(s.seed.expand(B, -1, -1), x, mask) + s.se(ST).unsqueeze(1)   # (B, 1, d) plant latent: learned + closed-form summaries
        q = s.qe(Fq) + z
        a = s.cross(q, x, mask)                                              # query attends to similar context hours
        out = s.head(torch.cat([a, z.expand_as(a)], -1)).float()
        lf = (PH*s.theta(z).float()).sum(-1).clamp(-1.0, 1.0)
        m = Bq*torch.exp(lf) + 0.2*torch.tanh(out[..., 0])
        d0 = out[..., 1:2]*0.1; sp = Fn.softplus(out[..., 2:5]) * 0.05 + 1e-3; su = Fn.softplus(out[..., 5:8])*0.05 + 1e-3
        lower = d0 - torch.cumsum(sp, -1); upper = d0 + torch.cumsum(su, -1)
        qs = torch.cat([lower.flip(-1), d0, upper], -1) + m.unsqueeze(-1)    # 7 ordered quantiles
        return m, qs

def loss_fn(m, qs, Y, qm):
    w = qm.float(); n = w.sum().clamp(min=1)
    mse = (((m - Y)**2)*w).sum()/n
    e = Y.unsqueeze(-1) - qs; t = TAUS.to(Y.device)
    pin = ((torch.maximum(t*e, (t - 1)*e)).mean(-1)*w).sum()/n
    return mse + 0.1*pin, mse

# ───────────────────────────── training
def train(model, pools, norm, steps, lr, out_f, a, device, log):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = lambda k: min(1.0, (k + 1)/200)*0.5*(1 + math.cos(math.pi*min(k, steps)/steps))
    use_amp = device == 'cuda'; scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    k0 = 0
    if os.path.exists(out_f + '.part'):
        ck = torch.load(out_f + '.part', map_location=device, weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); k0 = ck['step']
        log(f'  resumed at step {k0}')
    rs = np.random.RandomState(a.seed + k0); names = list(pools); probs = np.array([pools[n][1] for n in names]); probs = probs/probs.sum()
    model.train(); t0 = time.time(); run = []
    for k in range(k0, steps):
        for g in opt.param_groups: g['lr'] = lr*sched(k)
        eps = []
        while len(eps) < a.batch:
            pl = pools[names[rs.choice(len(names), p=probs)]][0]; e = episode(pl[rs.randint(len(pl))], rs, norm, a.cmax, a.q)
            if e is not None: eps.append(e)
        C, cm, Fq, PH, Bq, ST, Y, qm = collate(eps, device)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
            m, qs = model(C, cm, Fq, PH, Bq, ST)
        l, mse = loss_fn(m, qs, Y, qm)
        opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        run.append(float(mse))
        if (k + 1) % 50 == 0: log(f'  step {k + 1}/{steps}  rmse {100*np.sqrt(np.mean(run[-50:])):.2f}  {time.time() - t0:.0f}s')
        if (k + 1) % 250 == 0 or k + 1 == steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=k + 1), out_f + '.part')
    torch.save(dict(model=model.state_dict(), norm=norm.state(), cfg=vars(a)), out_f)
    if os.path.exists(out_f + '.part'): os.remove(out_f + '.part')

# ───────────────────────────── evaluation (identical targets to novel/a1_curve.py)
@torch.no_grad()
def evaluate(model, P, norm, S, device, cmax, preds=None):
    model.eval(); t = pd.to_datetime(P['ts'], unit='s'); start = t.min(); rows = []
    cut = [T for T in pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), t.max(), freq='MS') if (T - start).days >= 90]
    for T in cut:
        tgt = np.flatnonzero((t >= T) & (t < T + pd.offsets.MonthBegin(1)))
        if len(tgt) < 48: continue
        Ts = int(T.value//10**9)
        if preds is not None: preds[f'idx|{T.date()}'] = tgt.astype(np.int32)
        for Lv in LS:
            if Lv == 'all': ctx = np.flatnonzero(P['ts'] < Ts)
            elif Lv == 0: ctx = np.zeros(0, int)
            else: ctx = np.flatnonzero((P['ts'] < Ts) & (P['ts'] >= Ts - Lv*DAY))
            if len(ctx) > cmax: ctx = ctx[-cmax:]
            chunks = []
            for ch in np.array_split(tgt, max(1, len(tgt)//512)):
                m, qs = model(*collate([make(P, norm, ctx, ch, Ts)], device)[:6])
                chunks.append(np.c_[m[0].cpu().numpy(), qs[0].cpu().numpy()])
            pr = np.vstack(chunks); yt = P['y'][tgt]; mm = np.clip(pr[:, 0], 0, 1.2)
            if preds is not None: preds[f'{T.date()}|{Lv}|icl'] = mm.astype(np.float32)
            cov = float(np.mean((yt >= pr[:, 1]) & (yt <= pr[:, 7])))
            rows.append(dict(site=S, T=str(T.date()), L=str(Lv), method='icl', sse=float(np.sum((mm - yt)**2)), n=len(tgt), cov90=cov,
                             width90=float(np.mean(pr[:, 7] - pr[:, 1])), nctx=len(ctx)))
            rows.append(dict(site=S, T=str(T.date()), L=str(Lv), method='base_xgb', sse=float(np.sum((P['b'][tgt] - yt)**2)), n=len(tgt)))
    return pd.DataFrame(rows)

def summary(folds, out):
    E = pd.concat([pd.read_csv(f'{out}/eval_{S}.csv') for S in folds if os.path.exists(f'{out}/eval_{S}.csv')])
    E['L'] = E.L.astype(str)
    P = E.groupby(['site', 'L', 'method']).agg(sse=('sse', 'sum'), n=('n', 'sum')).reset_index(); P['nrmse'] = 100*np.sqrt(P.sse/P.n)
    icl = P.pivot_table(index='site', columns=['method', 'L'], values='nrmse')
    A = pd.read_csv(f'{V.A1}/loso_per_plant.csv'); A['L'] = A.L.astype(str)
    sites = sorted(set(E.site))
    rows = []
    for Lv in [str(x) for x in LS]:
        a1 = A[(A.L == Lv) & A.site.isin(sites)].pivot_table(index='site', columns='family', values='nrmse')
        r = dict(L=Lv, plants=len(sites), icl=icl[('icl', Lv)].reindex(sites).mean(), base_xgb=icl[('base_xgb', Lv)].reindex(sites).mean())
        for f in a1.columns: r[f] = a1[f].reindex(sites).mean()
        bl = [f for f in a1.columns if f not in ('phoebus', 'xgb')] or list(a1.columns)
        best = a1[bl].mean().idxmin() if Lv != '0' else a1[['phoebus', 'xgb']].mean().idxmin()
        r['best_baseline'] = best; r['best'] = a1[best].mean(); r['icl_minus_best'] = r['icl'] - r['best']
        r['icl_better_at'] = int((icl[('icl', Lv)].reindex(sites) < a1[best].reindex(sites)).sum())
        c = E[(E.method == 'icl') & (E.L == Lv)]; r['cov90'] = float(np.average(c.cov90, weights=c.n)); r['width90'] = float(np.average(c.width90, weights=c.n))
        rows.append(r)
    T = pd.DataFrame(rows)
    gate = {Lv: float(T.loc[T.L == Lv, 'icl_minus_best'].iat[0]) for Lv in ('7', '30')}
    txt = (f'# Stage A3: in-context model on {len(sites)} development plants, LOSO (mean nRMSE; A1 targets)\n\n' + T.to_markdown(index=False, floatfmt='.3f') +
           f'\n\nGate (ICL at least 0.3 better than the best baseline at L = 7 or 30 days): '
           f'{"PASS" if min(gate.values()) <= -0.3 else "FAIL"}  (differences: 7 d {gate["7"]:+.3f}, 30 d {gate["30"]:+.3f})\n')
    print(txt); open(f'{out}/summary.md', 'w', encoding='utf-8').write(txt)

# ───────────────────────────── main
def run_lodo(a, log):
    """LODO: per held-out dataset, pretrain on its synthetic set (none built from the dataset's weather), fine-tune on the real plants of
    the other datasets plus that synthetic set, then evaluate and save hourly predictions for every scorable plant of the dataset."""
    import glob as _g
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    B = V.A3
    dsets = sorted(os.path.basename(f)[7:-4] for f in _g.glob(f'{B}/b_lodo_*.npz')) if a.folds in ('ALL', 'DEV', 'CONF') else a.folds.split(',')
    log(f'{time.strftime("%Y-%m-%d %H:%M")} device {device}  LODO  datasets {dsets}  cfg {vars(a)}')
    for ds in dsets:
        bf = np.load(f'{B}/b_lodo_{ds}.npz'); tests = sorted(k[5:] for k in bf.files if k.startswith('test_'))
        tests = [S for S in tests if S != 'PVOD05']                         # no target month
        if V.TSCALE: tests = [S for S in tests if S in V.np_sites()]         # nameplate scale: plants with a nameplate only
        if not tests: continue
        if all(os.path.exists(f'{a.out}/preds_{S}.npz') for S in tests): continue
        sids = sorted(k[4:] for k in bf.files if k.startswith('syn_'))[:a.max_syn or None]
        cd = a.ckpt or a.out                                                # --ckpt: saved LODO models of another run (review runs)
        pre_f, ft_f = f'{cd}/pre_{ds}.pt', f'{cd}/ft_{ds}.pt'
        syn = [] if os.path.exists(pre_f) and os.path.exists(ft_f) else [load_syn(i, bf[f'syn_{i}']) for i in sids]   # only needed to train
        if not os.path.exists(pre_f):
            norm = Norm(syn); log(f'{ds}: pretraining on {len(syn)} synthetic plants')
            model = PVICL(d=a.d).to(device); train(model, {'syn': (syn, 1.0)}, norm, a.steps_pre, a.lr, pre_f, a, device, log)
        ck = torch.load(pre_f, map_location=device, weights_only=False); norm = Norm(state=ck['norm'])
        model = PVICL(d=a.d).to(device)
        if not os.path.exists(ft_f):
            model.load_state_dict(ck['model'])
            real = [load_real(j, bf[f'real_{j}']) for j in sorted(k[5:] for k in bf.files if k.startswith('real_'))]
            log(f'{ds}: fine-tuning on {len(real)} real + {len(syn)} synthetic plants')
            train(model, {'real': (real, 0.5), 'syn': (syn, 0.5)}, norm, a.steps_ft, a.lr/3, ft_f, a, device, log)
        model.load_state_dict(torch.load(ft_f, map_location=device, weights_only=False)['model'])
        for S in tests:
            if os.path.exists(f'{a.out}/preds_{S}.npz'): continue
            ky, kp = V.tscale(S, 'lodo'); P_ = load_real(S, bf[f'test_{S}']*kp); P_['y'] = (P_['y']*ky).astype(np.float32)   # PV_TSCALE=nameplate
            pr = {}; E = evaluate(model, P_, norm, S, device, a.cmax, pr)
            E.to_csv(f'{a.out}/eval_{S}.csv', index=False); np.savez_compressed(f'{a.out}/preds_{S}.npz', **pr)
            g = E[E.method == 'icl'].groupby('L')[['sse', 'n']].sum(); log(f'{ds} {S}: ' + '  '.join(f'L={k}: {v:.2f}' for k, v in (100*np.sqrt(g.sse/g.n)).items()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None); ap.add_argument('--stage', default='all'); ap.add_argument('--folds', default='DEV'); ap.add_argument('--out', default=f'{ROOT}/novel/results/a3')
    ap.add_argument('--steps-pre', type=int, default=3000); ap.add_argument('--steps-ft', type=int, default=1000)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--cmax', type=int, default=2048); ap.add_argument('--q', type=int, default=256)
    ap.add_argument('--d', type=int, default=128); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto'); ap.add_argument('--tiny', action='store_true'); ap.add_argument('--max-syn', type=int, default=0)
    ap.add_argument('--protocol', default='loso', help='lodo: one fold per dataset (novel/results/a3/b_lodo_<dataset>.npz); --folds ALL or dataset names')
    ap.add_argument('--no-syn', action='store_true', help='A5 ablation: no synthetic plants; train each fold from scratch on its real plants for steps-pre + steps-ft steps')
    ap.add_argument('--bpre', default='b_pre_syn.npz', help='pretraining base file in novel/results/a3 (b_pre_syn_conf.npz for the confirmation run)')
    a = ap.parse_args()
    if a.tiny: a.steps_pre, a.steps_ft, a.batch, a.cmax, a.q, a.d, a.max_syn = 20, 10, 4, 256, 64, 32, 40
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    folds = SPLIT['DEV'] if a.folds == 'DEV' else ([x for x in SPLIT['CONF'] if x != 'PVOD05'] if a.folds == 'CONF' else (CORE if a.folds == 'ALL' else a.folds.split(',')))
    logf = open(f'{a.out}/train.log', 'a', encoding='utf-8')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    if a.stage == 'summary': return summary(folds, a.out)
    if a.protocol == 'lodo': return run_lodo(a, log)
    if a.stage == 'preds':                                 # hourly predictions from the saved fine-tuned models (post-hoc P1)
        dev_ = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
        cd = a.ckpt or a.out                                # --ckpt: read the fine-tuned models from another run folder
        pre = torch.load(f'{cd}/pre.pt', map_location=dev_, weights_only=False) if os.path.exists(f'{cd}/pre.pt') else None
        for S in folds:
            pf = f'{a.out}/preds_{S}.npz'
            if os.path.exists(pf): continue
            ckf = torch.load(f'{cd}/ft_{S}.pt', map_location=dev_, weights_only=False)
            ck = pre if pre is not None else ckf                # without pretraining (--no-syn) the fold file holds norm and cfg
            norm = Norm(state=ck['norm'])
            model = PVICL(d=ck['cfg']['d']).to(dev_); model.load_state_dict(ckf['model'])
            bf = np.load(f"{V.A3}/b_fold_{S}.npz"); pr = {}
            ky, kp = V.tscale(S); P_ = load_real(S, bf['test']*kp); P_['y'] = (P_['y']*ky).astype(np.float32)
            E = evaluate(model, P_, norm, S, dev_, ck['cfg']['cmax'], pr); np.savez_compressed(pf, **pr)
            g = E[E.method == 'icl'].groupby('L')[['sse', 'n']].sum(); log(f'preds {S}: ' + '  '.join(f'L={k}: {v:.2f}' for k, v in (100*np.sqrt(g.sse/g.n)).items()))
        return
    B = V.A3
    log(f'{time.strftime("%Y-%m-%d %H:%M")} device {device}  stage {a.stage}  folds {folds}  cfg {vars(a)}')
    pre_f = f'{a.out}/pre.pt'
    if a.stage in ('pre', 'all') and not os.path.exists(pre_f) and not a.no_syn:
        bp = np.load(f'{B}/{a.bpre}'); ids = sorted(bp.files)[:a.max_syn or None]
        syn = [load_syn(i, bp[i]) for i in ids]; norm = Norm(syn); log(f'pretraining on {len(syn)} synthetic plants')
        model = PVICL(d=a.d).to(device); log(f'  {sum(p.numel() for p in model.parameters())/1e6:.2f} M parameters')
        train(model, {'syn': (syn, 1.0)}, norm, a.steps_pre, a.lr, pre_f, a, device, log)
    if a.stage in ('ft', 'eval', 'all'):
        if not a.no_syn: ck = torch.load(pre_f, map_location=device, weights_only=False); norm = Norm(state=ck['norm'])
        for S in folds:
            ft_f, ev_f = f'{a.out}/ft_{S}.pt', f'{a.out}/eval_{S}.csv'
            if os.path.exists(ev_f): continue
            bf = np.load(f'{B}/b_fold_{S}.npz')
            model = PVICL(d=a.d).to(device)
            if not os.path.exists(ft_f) and a.no_syn:          # A5: real plants only, from scratch, same total steps
                real = [load_real(j, bf[f'real_{j}']) for j in CORE if j != S]; norm = Norm(real)
                log(f'fold {S}: training from scratch on {len(real)} real plants, no synthetic plants')
                train(model, {'real': (real, 1.0)}, norm, a.steps_pre + a.steps_ft, a.lr, ft_f, a, device, log)
            elif not os.path.exists(ft_f):
                model.load_state_dict(ck['model'])
                real = [load_real(j, bf[f'real_{j}']) for j in CORE if j != S]
                sids = sorted(k[4:] for k in bf.files if k.startswith('syn_'))[:a.max_syn or None]
                syn = [load_syn(i, bf[f'syn_{i}']) for i in sids]
                log(f'fold {S}: fine-tuning on {len(real)} real + {len(syn)} synthetic plants')
                train(model, {'real': (real, 0.5), 'syn': (syn, 0.5)}, norm, a.steps_ft, a.lr/3, ft_f, a, device, log)
            ckf = torch.load(ft_f, map_location=device, weights_only=False); model.load_state_dict(ckf['model'])
            if a.no_syn: norm = Norm(state=ckf['norm'])
            E = evaluate(model, load_real(S, bf['test']), norm, S, device, a.cmax); E.to_csv(ev_f, index=False)
            g = E[E.method == 'icl'].groupby('L')[['sse', 'n']].sum(); e = 100*np.sqrt(g.sse/g.n)
            log(f'fold {S}: ' + '  '.join(f'L={k}: {v:.2f}' for k, v in e.items()))
        summary(folds, a.out)

if __name__ == '__main__': main()
