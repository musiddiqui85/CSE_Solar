import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""PhysCtx-ZS: a physics-structured, context-conditioned network for zero-shot PV power prediction.

For a plant never seen in training, the prediction uses only
  * the plant's weather / irradiance inputs and its geometry (tilt, azimuth), and
  * a "fingerprint" of the plant computed from a sample of its own weather inputs (never its power).

Architecture (all parts trained end-to-end on the training plants):
  1. Context encoder (DeepSets): fingerprint c = rho( [mean, std]_t phi(x_t, meta) ) over unlabeled hours of the plant.
  2. Hyper-network: plant-specific physical parameters theta = theta_global + Delta(c) (bounded).
  3. Differentiable PV chain: incidence-angle loss (Martin-Ruiz), inter-row beam shading with learnable ground-
     coverage ratio and electrical mismatch factor, diffuse transposition factor, Faiman cell temperature, low-light
     efficiency, temperature coefficient, DC/AC-type derate and smooth inverter clipping.
  4. Residual corrector: multiplicative and additive bounded corrections from the features and the fingerprint.
  5. Plant-bagged ensemble: each member trains on a random subset of the training plants and is early-stopped
     on its out-of-bag (OOB) plants; OOB plants then act as pseudo-unseen plants to calibrate how far to trust
     the residual over the learned physics, and to calibrate prediction intervals.
"""
import os, sys, json, time, math, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import torch, torch.nn as nn, pickle
from sklearn.neighbors import NearestNeighbors
torch.set_num_threads(1)

ROOT = _R; NOV = f'{ROOT}/novel'
IDX = json.load(open(f'{NOV}/data/_index.json')); SPLIT = json.load(open(f'{NOV}/data/_split.json'))
CORE, EXT, FEATURES = IDX['CORE'], IDX['EXT'], IDX['FEATURES']
DATA = os.environ.get('ZS_DATA', f'{NOV}/data')                      # alternative inputs (e.g. NWP) via environment
if os.environ.get('ZS_CORE'): CORE = os.environ['ZS_CORE'].split(',')
NF = len(FEATURES)

# ───────────────────────────────────────── data
def day_mask(day, cap, seed=0):
    n = len(day)
    if n <= cap: return np.ones(n, bool)
    days = np.unique(day); m = int(np.ceil(n/cap))
    rs = np.random.RandomState(seed); off = rs.randint(m)
    keep = set(days[off::m]); return np.isin(day, list(keep))

FI = {f: i for i, f in enumerate(FEATURES)}
def load(s):
    z = np.load(f'{DATA}/{s}.npz')
    d = {k: z[k] for k in z.files}
    d['site'] = s
    # Study 2d: optionally drop availability-flagged days from TRAINING labels (env ZS_AVAIL_LO, e.g. 0.5; unset = off).
    # 'ok' only restricts which rows a model fits or early-stops on; every hour is still predicted and scored.
    _lo = float(os.environ.get('ZS_AVAIL_LO', '0') or 0)
    if _lo > 0:
        from availability import flags as _flags
        d['ok'] = ~_flags(d['X'], d['y'], d['day'], lo=_lo)
    else:
        d['ok'] = np.ones(len(d['y']), bool)
    # self-referenced irradiance envelope of the plant, from its unlabeled weather inputs only (never power)
    X = d['X']; up = X[:, FI['elev']] > 10
    G999 = float(np.quantile(X[up, FI['poa_global']], 0.999)); H999 = float(np.quantile(X[up, FI['ghi']], 0.999))
    K99 = float(np.quantile(X[X[:, FI['elev']] > 25, FI['kt_poa']], 0.99))
    d['env'] = np.array([G999, H999, K99], np.float32)
    n = len(d['y'])
    d['Xe'] = np.column_stack([X[:, FI['poa_global']]/G999, X[:, FI['ghi']]/H999, np.full(n, np.log(G999/1000)),
                               np.full(n, np.log(H999/1000)), np.full(n, K99 - 1.15)]).astype(np.float32)
    d['phys9'] = np.column_stack([d['phys'][:, :8], np.full(n, G999)]).astype(np.float32)
    return d

def xin(d, k, sc, cfg):
    x = sc(d['X'][k])
    return np.concatenate([x, d['Xe'][k]], 1) if cfg.get('env') else x

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); e = p - y
    r2 = 1 - np.sum(e**2)/np.sum((y - y.mean())**2)
    big = y > 0.1
    return dict(R2=float(r2), nRMSE=float(np.sqrt(np.mean(e**2))*100), nMAE=float(np.mean(np.abs(e))*100),
                nMBE=float(np.mean(e)*100), MAPE=float(np.mean(np.abs(e[big])/y[big])*100) if big.any() else float('nan'), n=int(len(y)))

class Scaler:
    def fit(self, X):
        self.m = X.mean(0); self.s = X.std(0) + 1e-6; return self
    def __call__(self, X): return ((X - self.m)/self.s).astype(np.float32)

def meta_vec(d, n):
    tilt, az, lat = d['meta']
    # array orientation only (no coordinates): tilt and the azimuth measured from the equator-facing direction
    eq = 180.0 if lat >= 0 else 0.0
    dev = np.deg2rad(((az - eq + 180) % 360) - 180)
    return np.tile(np.array([tilt/90.0, np.sin(dev), np.cos(dev)], np.float32), (n, 1))

# ───────────────────────────────────────── model
def rng(lo, hi, init):
    """bounded parameter: value = lo + (hi-lo)*sigmoid(raw); returns the raw value giving `init`."""
    p = (init - lo)/(hi - lo); return lo, hi, math.log(p/(1 - p))

PARAMS = {'k': rng(0.5, 1.5, 0.95), 'gamma': rng(-0.008, 0.0, -0.004), 'a_r': rng(0.05, 0.4, 0.16), 'gcr': rng(0.05, 0.9, 0.35),
          'kappa': rng(1.0, 4.0, 1.5), 'U0': rng(10.0, 45.0, 25.0), 'U1': rng(0.0, 10.0, 6.84), 'fd': rng(0.6, 1.2, 0.95),
          'k1': rng(-0.1, 0.1, 0.0), 'k2': rng(-0.1, 0.1, 0.0), 'rho': rng(0.8, 1.25, 1.0),
          'beta': rng(0.0, 1.0, 0.2), 'cenv': rng(0.7, 1.4, 1.05)}
PNAMES = list(PARAMS)

def mlp(i, h, o, n=2, drop=0.0):
    L, d = [], i
    for _ in range(n): L += [nn.Linear(d, h), nn.GELU()] + ([nn.Dropout(drop)] if drop else []); d = h
    return nn.Sequential(*L, nn.Linear(d, o))

class PhysCtxNet(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.cfg = cfg
        cd = cfg['ctx_dim']
        self.phi = mlp(NF + 3, 64, 64, n=2)
        self.rho = mlp(128, 64, cd, n=1)
        self.raw0 = nn.Parameter(torch.tensor([PARAMS[k][2] for k in PNAMES], dtype=torch.float32))
        self.hyper = nn.Linear(cd, len(PNAMES)); nn.init.zeros_(self.hyper.weight); nn.init.zeros_(self.hyper.bias)
        self.lo = torch.tensor([PARAMS[k][0] for k in PNAMES]); self.hi = torch.tensor([PARAMS[k][1] for k in PNAMES])
        rin = NF + (5 if cfg.get('env') else 0) + 3 + (cd if cfg['use_ctx'] else 0) + 3
        self.res = mlp(rin, cfg['hid'], 2, n=cfg['res_layers'], drop=cfg['drop'])
        nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)

    def context(self, U):                       # U: (P, K, NF+3) unlabeled hours of each plant
        h = self.phi(U)
        return self.rho(torch.cat([h.mean(1), h.std(1)], -1))

    def theta(self, c):                          # c: (n, cd) -> dict of (n,) physical parameters
        raw = self.raw0 + (self.cfg['hyper_scale']*torch.tanh(self.hyper(c)) if self.cfg['use_ctx'] and self.cfg['use_hyper'] else 0.0*c[:, :1])
        val = self.lo + (self.hi - self.lo)*torch.sigmoid(raw)
        return {k: val[:, i] for i, k in enumerate(PNAMES)}

    def physics(self, ph, th):
        Gb, Gd, cosa, elev, rel, tilt, Ta, ws = [ph[:, i] for i in range(8)]
        a_r = th['a_r']
        iam = (1 - torch.exp(-cosa.clamp(0, 1)/a_r))/(1 - torch.exp(-1/a_r))
        if self.cfg['use_shading']:
            e = torch.deg2rad(elev.clamp(0.5, 89.5)); b = torch.deg2rad(tilt)
            cr = torch.cos(torch.deg2rad(rel)).clamp(min=0.05)
            ap = torch.atan2(torch.tan(e), cr)
            fs = (1 - torch.sin(ap)/(th['gcr']*torch.sin(ap + b).clamp(min=1e-3))).clamp(0, 1)
            sh = (th['kappa']*fs).clamp(0, 1)
        else:
            sh = torch.zeros_like(Gb)
        geff = (Gb*iam*(1 - sh) + th['fd']*Gd)/1000.0
        if self.cfg.get('env_phys') and ph.shape[1] > 8:      # self-calibrating irradiance normalisation
            geff = (1 - th['beta'])*geff + th['beta']*th['cenv']*geff*1000.0/ph[:, 8]
        tc = Ta + (Gb + Gd)/(th['U0'] + th['U1']*ws)
        lg = torch.log(geff.clamp(min=0.02))
        eta = 1 + th['k1']*lg + th['k2']*lg**2
        pdc = th['k']*geff*eta*(1 + th['gamma']*(tc - 25))
        tau = 0.02
        p = -tau*torch.logsumexp(torch.stack([-pdc/tau, -th['rho']/tau], 0), 0)
        return p, geff, sh, tc

    def forward(self, x, m, ph, c):
        th = self.theta(c)
        p_phys, geff, sh, tc = self.physics(ph, th)
        if self.cfg.get('no_phys'):        # ablation: same network and training, but no physics chain (direct regression)
            z0 = torch.zeros_like(p_phys)[:, None]
            z = [x, m] + ([c] if self.cfg['use_ctx'] else []) + [z0, z0, z0]
            u = self.res(torch.cat(z, -1)); p = 1.2*torch.sigmoid(u[:, 0] - 1.0)
            return p, p
        if not self.cfg['use_res']: return p_phys, p_phys
        z = [x, m] + ([c] if self.cfg['use_ctx'] else []) + [p_phys[:, None], geff[:, None], sh[:, None]]
        u = self.res(torch.cat(z, -1))
        mult = torch.exp(self.cfg['mult_scale']*torch.tanh(u[:, 0])); add = self.cfg['add_scale']*torch.tanh(u[:, 1])
        return p_phys*mult + add, p_phys

DEFAULT = dict(ctx_dim=8, hid=128, res_layers=2, drop=0.1, use_ctx=True, use_hyper=True, use_res=True, use_shading=True,
               hyper_scale=1.5, mult_scale=0.5, add_scale=0.1, lr=3e-3, wd=1e-4, batch=1024, epochs=40, patience=6,
               cap=3000, K=256, B=1, bag_frac=0.8, seed=0, phys_aux=0.0, mix=['ctx'])

# ───────────────────────────────────────── training one member
ENV_ON = [False]
def tensors(D, sites, sc, cap, seed=0):
    xs, ms, ps, ys, pid = [], [], [], [], []
    for i, s in enumerate(sites):
        d = D[s]; k = day_mask(d['day'], cap, seed) & d['ok']
        xs.append(xin(d, k, sc, {'env': ENV_ON[0]})); ms.append(meta_vec(d, k.sum())); ps.append(d['phys9'][k]); ys.append(d['y'][k]); pid.append(np.full(k.sum(), i))
    f = lambda a: torch.from_numpy(np.concatenate(a))
    return f(xs), f(ms), f(ps).float(), f(ys).float(), f(pid).long()

def ctx_bank(D, sites, sc, K, seed=0):
    U = []
    for s in sites:
        d = D[s]; rs = np.random.RandomState(seed + 7); j = rs.choice(len(d['y']), size=K, replace=len(d['y']) < K)
        U.append(np.concatenate([sc(d['X'][j]), meta_vec(d, K)], 1))
    return torch.from_numpy(np.stack(U))

def predict(net, D, s, sc, cfg):
    d = D[s]; U = ctx_bank(D, [s], sc, cfg['K'])
    with torch.no_grad():
        c = net.context(U)
        x = torch.from_numpy(xin(d, slice(None), sc, cfg)); m = torch.from_numpy(meta_vec(d, len(d['y']))); ph = torch.from_numpy(d['phys9']).float()
        cc = c.expand(len(x), -1)
        p, pp = net(x, m, ph, cc)
    return p.numpy().clip(0, 1.2), pp.numpy().clip(0, 1.2), c.numpy()[0]

def val_sets(D, sites, sc, cfg, cap=800):
    out = []
    for s in sites:
        d = D[s]; k = day_mask(d['day'], cap) & d['ok']
        out.append((torch.from_numpy(xin(d, k, sc, cfg)), torch.from_numpy(meta_vec(d, k.sum())), torch.from_numpy(d['phys9'][k]).float(),
                    d['y'][k], ctx_bank(D, [s], sc, cfg['K'])))
    return out

def site_mse(net, V):
    out = []
    with torch.no_grad():
        for x, m, ph, y, U in V:
            c = net.context(U); p, _ = net(x, m, ph, c.expand(len(x), -1))
            out.append(float(np.mean((p.numpy().clip(0, 1.2) - y)**2)))
    return float(np.mean(out))

def train_member(D, fit_sites, val_sites, sc, cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = PhysCtxNet(cfg); ENV_ON[0] = bool(cfg.get('env'))
    x, m, ph, y, pid = tensors(D, fit_sites, sc, cfg['cap'], seed)
    U = ctx_bank(D, fit_sites, sc, cfg['K'], seed)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    V = val_sets(D, val_sites, sc, cfg); q = torch.full((len(fit_sites),), 1.0/len(fit_sites))
    best, best_state, bad, n = 1e9, None, 0, len(y)
    for ep in range(cfg['epochs']):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, cfg['batch']):
            b = perm[i:i + cfg['batch']]
            c = net.context(U)                                   # contexts of all fitting plants (cheap)
            p, pp = net(x[b], m[b], ph[b], c[pid[b]])
            if cfg.get('dro_eta', 0) > 0:     # group-DRO over plants (Sagawa et al. 2020): up-weight the worst plants
                e = (p - y[b])**2 + cfg['phys_aux']*(pp - y[b])**2
                cnt = torch.bincount(pid[b], minlength=len(q)).float(); lp = torch.zeros(len(q)).index_add_(0, pid[b], e)/cnt.clamp(min=1)
                with torch.no_grad():
                    q.mul_(torch.exp(cfg['dro_eta']*lp.detach()*(cnt > 0))); q.div_(q.sum())
                loss = torch.sum(q*lp)*len(q)/max(1, int((cnt > 0).sum()))
            else:
                loss = torch.mean((p - y[b])**2) + cfg['phys_aux']*torch.mean((pp - y[b])**2)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        v = site_mse(net, V)
        sch.step(v)
        if v < best - 1e-7: best, bad, best_state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg['patience']: break
    net.load_state_dict(best_state); net.eval()
    return net, dict(epochs=ep + 1, val_mse=best)

# ───────────────────────────────────────── one LOSO fold
def novelty(D, s, ref_sites, sc, n_ref=200, n_q=1500, seed=0):
    """median 1-NN distance from the plant's (unlabeled) hours to the hours of the reference plants (standardized inputs)."""
    rs = np.random.RandomState(seed)
    R = np.concatenate([sc(D[r]['X'][rs.choice(len(D[r]['y']), size=min(n_ref, len(D[r]['y'])), replace=False)]) for r in ref_sites])
    q = D[s]['X'][rs.choice(len(D[s]['y']), size=min(n_q, len(D[s]['y'])), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=1).fit(R).kneighbors(sc(q))
    return float(np.median(d[:, 0]))

META_ALL = {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
def dataset_of(s): return META_ALL[s]['dataset'].replace('-2013', '').replace('-2019', '')
GENERIC_XGB = dict(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0)

def run_fold_multi(tests, tr, D, cfg, key):
    """train the bagged experts on plants `tr` and predict every plant in `tests` (none of them is in `tr`)."""
    t0 = time.time()
    Xall = np.concatenate([D[s]['X'][day_mask(D[s]['day'], cfg['cap'])] for s in tr]); sc = Scaler().fit(Xall)
    members = []
    for b in range(cfg['B']):
        kind = cfg['mix'][b % len(cfg['mix'])]
        mcfg = dict(cfg); mcfg['use_ctx'] = (kind == 'ctx')
        rs = np.random.RandomState(1000*cfg['seed'] + 17*b + sum(map(ord, key)))
        if cfg.get('bag_unit', 'plant') == 'logo':           # leave-one-dataset-out bags: every (expert kind, dataset) pair is OOB once
            groups = sorted({dataset_of(s) for s in tr}); kind = cfg['mix'][b % len(cfg['mix'])]
            gout = groups[(b // len(cfg['mix'])) % len(groups)]
            fit = [s for s in tr if dataset_of(s) != gout]; oob = [s for s in tr if dataset_of(s) == gout]
            mcfg = dict(cfg); mcfg['use_ctx'] = (kind == 'ctx')
        elif cfg.get('bag_unit', 'plant') == 'group':          # bag over datasets: OOB plants come from unseen datasets
            groups = sorted({dataset_of(s) for s in tr}); g = list(rs.permutation(groups))
            ng = max(1, min(len(groups) - 1, int(round(cfg['bag_frac']*len(groups)))))
            fit = [s for s in tr if dataset_of(s) in g[:ng]]; oob = [s for s in tr if dataset_of(s) not in g[:ng]]
        else:
            perm = list(rs.permutation(tr)); nfit = int(round(cfg['bag_frac']*len(tr))); fit, oob = perm[:nfit], perm[nfit:]
        if kind == 'gbdt':       # gradient-boosted expert on the same bag
            sys.path.insert(0, f'{ROOT}/code'); from loso32 import fit_tree
            prm = (json.load(open(f'{ROOT}/results/main/fold_{key}.json'))['chosen']['xgb']['params']
                   if cfg.get('gbdt_params', 'fold') == 'fold' else dict(GENERIC_XGB))
            ks = {s_: day_mask(D[s_]['day'], cfg['cap'], b) & D[s_]['ok'] for s_ in fit}
            Xf = np.concatenate([xin(D[s_], ks[s_], sc, cfg) for s_ in fit]); yf = np.concatenate([D[s_]['y'][ks[s_]] for s_ in fit])
            gm = fit_tree('xgb', prm, Xf, yf, seed=b)
            gp = lambda s_: np.clip(gm.predict(xin(D[s_], slice(None), sc, cfg)), 0, 1.2).astype(np.float32)
            oob_pred = {o: (gp(o), None, novelty(D, o, fit, sc)) for o in oob}
            members.append(dict(kind=kind, p={S: gp(S) for S in tests}, pp={S: None for S in tests},
                                nu={S: novelty(D, S, fit, sc) for S in tests}, theta={}, fit=fit, oob=oob, oob_pred=oob_pred,
                                info=dict(epochs=int(getattr(gm, 'best_iteration', 0) or 0), val_mse=float('nan')), ctx=None))
            continue
        net, info = train_member(D, fit, oob, sc, mcfg, seed=1000*cfg['seed'] + b)
        P, PP, TH = {}, {}, {}
        for S in tests:
            p, pp, c = predict(net, D, S, sc, mcfg); P[S], PP[S] = p.astype(np.float32), pp.astype(np.float32)
            TH[S] = {k: float(v[0]) for k, v in net.theta(torch.from_numpy(c[None])).items()}
        oob_pred = {}
        for o in oob:
            po, ppo, _ = predict(net, D, o, sc, mcfg)
            oob_pred[o] = (po.astype(np.float32), ppo.astype(np.float32), novelty(D, o, fit, sc))
        members.append(dict(kind=kind, p=P, pp=PP, nu={S: novelty(D, S, fit, sc) for S in tests}, theta=TH,
                            fit=fit, oob=oob, oob_pred=oob_pred, info=info, ctx=None))
    return members, sc, time.time() - t0

def for_site(members, S):
    return [dict(mm, p=mm['p'][S], pp=mm['pp'][S], nu=mm['nu'][S], theta=mm['theta'].get(S, {}) if mm['theta'] else {}) for mm in members]

def run_fold(S, D, cfg, out):
    members, sc, secs = run_fold_multi([S], [s for s in CORE if s != S], D, cfg, S)
    return for_site(members, S), sc, secs

def summarize(S, D, members, cfg):
    y = D[S]['y']
    P = np.stack([mm['p'] for mm in members]); PP = np.stack([mm['pp'] for mm in members if mm['pp'] is not None])
    res = {'zs_mean': metrics(y, P.mean(0)), 'zs_phys': metrics(y, PP.mean(0))}
    for kind in sorted(set(mm['kind'] for mm in members)):
        sel = [i for i, mm in enumerate(members) if mm['kind'] == kind]
        if len(sel) < len(members): res[f'zs_{kind}'] = metrics(y, P[sel].mean(0))
    return res, P, PP

def save_site(S, D, members, secs, out):
    res, P, PP = summarize(S, D, members, None)
    np.savez_compressed(f'{out}/pred_{S}.npz', P=P.astype(np.float32), PP=PP.astype(np.float32), y=D[S]['y'])
    pickle.dump(dict(site=S, members=members), open(f'{out}/members_{S}.pkl', 'wb'))
    json.dump(dict(site=S, metrics=res, secs=round(secs, 1), members=[dict(kind=mm['kind'], theta=mm['theta'], oob=mm['oob'], info=mm['info'],
                   oob_metrics={o: metrics(D[o]['y'], v[0])['nRMSE'] for o, v in mm['oob_pred'].items()}) for mm in members]),
              open(f'{out}/fold_{S}.json', 'w'), indent=1, default=float)
    print(f"[{S:9s}] {secs:5.0f}s  " + ' '.join(f"{k}={v['nRMSE']:.2f}" for k, v in res.items()), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--sites', default='DEV'); ap.add_argument('--protocol', default='loso')
    ap.add_argument('--cfg', default='{}'); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n-workers', type=int, default=1)
    a = ap.parse_args()
    cfg = dict(DEFAULT); cfg.update(json.loads(a.cfg))
    out = f'{NOV}/results/{a.tag}'; os.makedirs(out, exist_ok=True)
    json.dump(dict(cfg, protocol=a.protocol), open(f'{out}/cfg.json', 'w'), indent=1)
    D = {s: load(s) for s in CORE + (EXT if a.protocol == 'external' else [])}
    if a.protocol == 'external':          # train on all core plants, apply once to the external plants
        members, sc, secs = run_fold_multi(EXT, CORE, D, cfg, 'EXTERNAL')
        for S in EXT: save_site(S, D, for_site(members, S), secs, out)
    elif a.protocol == 'lodo':
        groups = sorted({dataset_of(s) for s in CORE})
        for i, g in enumerate(groups):
            if i % a.n_workers != a.worker: continue
            tests = [s for s in CORE if dataset_of(s) == g]
            if all(os.path.exists(f'{out}/fold_{S}.json') for S in tests): continue
            members, sc, secs = run_fold_multi(tests, [s for s in CORE if dataset_of(s) != g], D, cfg, g)
            for S in tests: save_site(S, D, for_site(members, S), secs, out)
    else:
        sites = SPLIT['DEV'] if a.sites == 'DEV' else CORE if a.sites == 'ALL' else a.sites.split(',')
        sites = [s for i, s in enumerate(sites) if i % a.n_workers == a.worker]
        for S in sites:
            if os.path.exists(f'{out}/fold_{S}.json'): continue
            members, sc, secs = run_fold(S, D, cfg, out)
            save_site(S, D, members, secs, out)
