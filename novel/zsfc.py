import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Zero-shot intra-day forecasting (h = 1..3 h ahead) with the physics-structured network.

At issue time t the model sees only: the plant's weather of hours t, t-1, t-2 (no power, ever), the geometry and
clear-sky irradiance of the target hour t+h (known in advance), and the array orientation.
A cloud-state module turns the persisted clear-sky indices into forecasts of plane-of-array beam and diffuse
irradiance at t+h (trained with auxiliary irradiance targets from the training plants' own sensors), which are passed
through the same differentiable PV chain and residual corrector as the nowcasting model.
"""
import os, sys, json, time, pickle, argparse, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from zsnet import (PhysCtxNet, Scaler, day_mask, load, metrics, meta_vec, ctx_bank, novelty, mlp, CORE, NF, FEATURES, NOV, DEFAULT, dataset_of, GENERIC_XGB)
import torch, torch.nn as nn
H = 3
KT = FEATURES.index('kt_poa')

def prev_index(run):
    n = len(run); i = np.arange(n)
    p1 = np.where((i > 0) & (np.r_[-1, run[:-1]] == run), i - 1, i)
    p2 = np.where(run[p1] == run, np.where((p1 > 0) & (np.r_[-1, run[:-1]][p1] == run), p1 - 1, p1), p1)
    return p1, p2

def fc_arrays(d, sc, rows=None):
    """inputs for all (t, h) pairs with an available target; rows = boolean mask of allowed issue times."""
    n = len(d['y']); p1, p2 = prev_index(d['run'])
    rows = np.ones(n, bool) if rows is None else rows
    T, Hh, J = [], [], []
    for h in range(H):
        j = d['fut_idx'][:, h]; ok = rows & (j >= 0)
        T.append(np.where(ok)[0]); Hh.append(np.full(ok.sum(), h)); J.append(j[ok])
    t = np.concatenate(T); hh = np.concatenate(Hh); j = np.concatenate(J)
    Xs = sc(d['X'])
    xp = np.concatenate([Xs[t], Xs[p1[t]], Xs[p2[t]]], 1)
    ph = d['phys']
    kb = np.clip(ph[t, 0]/np.maximum(ph[t, 9], 20.0), 0, 1.3)
    per = np.column_stack([d['X'][t, KT], kb, ph[t, 6], ph[t, 7]]).astype(np.float32)
    fg = d['fut_geo'][t, hh]
    fut = np.column_stack([fg[:, 0]/1000, fg[:, 1]/1000, fg[:, 2]/1000, fg[:, 3]/90, fg[:, 4], fg[:, 5]/180, fg[:, 6], fg[:, 7]]).astype(np.float32)
    hot = np.eye(H, dtype=np.float32)[hh]
    geo = np.column_stack([fg[:, 4], fg[:, 3], fg[:, 5], np.full(len(t), d['meta'][0])]).astype(np.float32)
    tg = np.column_stack([d['y'][j], (ph[j, 0] + ph[j, 1])/1000, ph[j, 0]/1000]).astype(np.float32)
    m = meta_vec(d, len(t))
    f = torch.from_numpy
    return dict(xp=f(xp.astype(np.float32)), per=f(per), fut=f(fut), hot=f(hot), geo=f(geo), m=f(m), tg=f(tg), t=t, h=hh, j=j)

class FcNet(PhysCtxNet):
    def __init__(self, cfg):
        super().__init__(cfg)
        cd = cfg['ctx_dim'] if cfg['use_ctx'] else 0
        din = 3*NF + 4 + 8 + H + 3 + cd
        self.cloud = mlp(din, cfg['hid'], 3, n=2, drop=cfg['drop']); nn.init.zeros_(self.cloud[-1].weight); nn.init.zeros_(self.cloud[-1].bias)
        self.res = mlp(din + 3, cfg['hid'], 2, n=cfg['res_layers'], drop=cfg['drop'])
        nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)

    def forward(self, a, c):
        z = [a['xp'], a['per'], a['fut'], a['hot'], a['m']] + ([c] if self.cfg['use_ctx'] else [])
        z = torch.cat(z, -1)
        u = self.cloud(z)
        k = (a['per'][:, 0] + 0.6*torch.tanh(u[:, 0])).clamp(0, 1.4)
        kb = (a['per'][:, 1] + 0.6*torch.tanh(u[:, 1])).clamp(0, 1.3)
        ta = a['per'][:, 2] + 6.0*torch.tanh(u[:, 2])
        G = k*a['fut'][:, 0]*1000; Gb = torch.minimum(kb*a['fut'][:, 1]*1000, G); Gd = G - Gb
        ph = torch.stack([Gb, Gd, a['geo'][:, 0], a['geo'][:, 1], a['geo'][:, 2], a['geo'][:, 3], ta, a['per'][:, 3]], 1)
        th = self.theta(c)
        p_phys, geff, sh, tc = self.physics(ph, th)
        if not self.cfg['use_res']: return p_phys, p_phys, G/1000, Gb/1000
        r = self.res(torch.cat([z, p_phys[:, None], geff[:, None], sh[:, None]], -1))
        mult = torch.exp(self.cfg['mult_scale']*torch.tanh(r[:, 0])); add = self.cfg['add_scale']*torch.tanh(r[:, 1])
        return p_phys*mult + add, p_phys, G/1000, Gb/1000

def sub(a, b): return {k: (v[b] if torch.is_tensor(v) else v) for k, v in a.items()}

def train_member(D, fit, val, sc, cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = FcNet(cfg)
    parts = [fc_arrays(D[s], sc, day_mask(D[s]['day'], cfg['cap'], seed)) for s in fit]
    A = {k: torch.cat([p[k] for p in parts]) for k in ['xp', 'per', 'fut', 'hot', 'geo', 'm', 'tg']}
    pid = torch.cat([torch.full((len(p['t']),), i, dtype=torch.long) for i, p in enumerate(parts)])
    U = ctx_bank(D, fit, sc, cfg['K'], seed)
    V = [(fc_arrays(D[s], sc, day_mask(D[s]['day'], 600)), ctx_bank(D, [s], sc, cfg['K'])) for s in val]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, best_state, bad, n = 1e9, None, 0, len(pid)
    for ep in range(cfg['epochs']):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, cfg['batch']):
            b = perm[i:i + cfg['batch']]; c = net.context(U)
            p, pp, G, Gb = net(sub(A, b), c[pid[b]])
            tg = A['tg'][b]
            loss = (torch.mean((p - tg[:, 0])**2) + cfg['phys_aux']*torch.mean((pp - tg[:, 0])**2)
                    + cfg['irr_aux']*(torch.mean((G - tg[:, 1])**2) + torch.mean((Gb - tg[:, 2])**2)))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval(); v = []
        with torch.no_grad():
            for a, Uv in V:
                c = net.context(Uv); p, *_ = net(a, c.expand(len(a['t']), -1))
                v.append(float(torch.mean((p.clamp(0, 1.2) - a['tg'][:, 0])**2)))
        v = float(np.mean(v)); sch.step(v)
        if v < best - 1e-7: best, bad, best_state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg['patience']: break
    net.load_state_dict(best_state); net.eval()
    return net, dict(epochs=ep + 1, val_mse=best)

def predict(net, D, s, sc, cfg):
    a = fc_arrays(D[s], sc); U = ctx_bank(D, [s], sc, cfg['K'])
    with torch.no_grad():
        c = net.context(U); p, pp, G, Gb = net(a, c.expand(len(a['t']), -1))
    return p.numpy().clip(0, 1.2).astype(np.float32), pp.numpy().clip(0, 1.2).astype(np.float32), a['h'], a['tg'][:, 0].numpy()

def run_fold_multi(tests, tr, D, cfg, key):
    t0 = time.time()
    sc = Scaler().fit(np.concatenate([D[s]['X'][day_mask(D[s]['day'], cfg['cap'])] for s in tr]))
    members = []; info_t = {}
    for b in range(cfg['B']):
        kind = cfg['mix'][b % len(cfg['mix'])]; mcfg = dict(cfg); mcfg['use_ctx'] = (kind == 'ctx')
        rs = np.random.RandomState(1000*cfg['seed'] + 17*b + sum(map(ord, key)))
        if cfg.get('bag_unit', 'plant') == 'logo':           # leave-one-dataset-out bags: every (expert kind, dataset) pair is OOB once
            groups = sorted({dataset_of(s) for s in tr}); kind = cfg['mix'][b % len(cfg['mix'])]
            gout = groups[(b // len(cfg['mix'])) % len(groups)]
            fit = [s for s in tr if dataset_of(s) != gout]; oob = [s for s in tr if dataset_of(s) == gout]
            mcfg = dict(cfg); mcfg['use_ctx'] = (kind == 'ctx')
        elif cfg.get('bag_unit', 'plant') == 'group':
            groups = sorted({dataset_of(s) for s in tr}); g = list(rs.permutation(groups))
            ng = max(1, min(len(groups) - 1, int(round(cfg['bag_frac']*len(groups)))))
            fit = [s for s in tr if dataset_of(s) in g[:ng]]; oob = [s for s in tr if dataset_of(s) not in g[:ng]]
        else:
            perm = list(rs.permutation(tr)); nfit = int(round(cfg['bag_frac']*len(tr))); fit, oob = perm[:nfit], perm[nfit:]
        if kind == 'gbdt':
            sys.path.insert(0, f'{_R}/code'); from loso32 import fit_tree
            from fcbase import pairs, direct_X
            XX, YY = [], []
            for s_ in fit:
                ts, hs, js = pairs(D[s_], day_mask(D[s_]['day'], cfg['cap'], b)); XX.append(direct_X(D[s_], ts, hs)); YY.append(D[s_]['y'][js])
            gm = fit_tree('xgb', dict(GENERIC_XGB), np.concatenate(XX), np.concatenate(YY), seed=b)
            def gp(s_):
                ts, hs, js = pairs(D[s_]); return np.clip(gm.predict(direct_X(D[s_], ts, hs)), 0, 1.2).astype(np.float32)
            members.append(dict(kind=kind, p={S: gp(S) for S in tests}, pp={S: None for S in tests}, nu={S: novelty(D, S, fit, sc) for S in tests},
                                fit=fit, oob=oob, oob_pred={o: (gp(o), None, novelty(D, o, fit, sc)) for o in oob}, info={}))
            continue
        net, info = train_member(D, fit, oob, sc, mcfg, seed=1000*cfg['seed'] + b)
        P, PP = {}, {}
        for S in tests:
            p, pp, hh, y = predict(net, D, S, sc, mcfg); P[S], PP[S] = p, pp; info_t[S] = (hh, y)
        oob_pred = {}
        for o in oob:
            po, ppo, _, _ = predict(net, D, o, sc, mcfg); oob_pred[o] = (po, ppo, novelty(D, o, fit, sc))
        members.append(dict(kind=kind, p=P, pp=PP, nu={S: novelty(D, S, fit, sc) for S in tests}, fit=fit, oob=oob, oob_pred=oob_pred, info=info))
    if not info_t:
        from fcbase import pairs
        for S in tests:
            ts, hs, js = pairs(D[S]); info_t[S] = (hs, D[S]['y'][js])
    return members, info_t, time.time() - t0

def for_site(members, S):
    return [dict(mm, p=mm['p'][S], pp=mm['pp'][S], nu=mm['nu'][S]) for mm in members]

def run_fold(S, D, cfg):
    members, info_t, secs = run_fold_multi([S], [s for s in CORE if s != S], D, cfg, S)
    hh, y = info_t[S]; return for_site(members, S), hh, y, secs

FC_DEFAULT = dict(DEFAULT); FC_DEFAULT.update(B=12, bag_frac=0.7, use_hyper=False, phys_aux=0.3, irr_aux=0.5, mix=['ctx', 'free'], cap=2000)

def save_site(S, members, hh, y, secs, out):
    pickle.dump(dict(site=S, h=hh, y=y, members=members), open(f'{out}/members_{S}.pkl', 'wb'))
    P = np.mean([m['p'] for m in members], 0)
    print(f"[{S:9s}] {secs:5.0f}s " + ' '.join(f"h{h+1}: R2={metrics(y[hh == h], P[hh == h])['R2']:.3f}" for h in range(H)), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--sites', default='DEV'); ap.add_argument('--cfg', default='{}')
    ap.add_argument('--protocol', default='loso'); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n-workers', type=int, default=1)
    a = ap.parse_args(); cfg = dict(FC_DEFAULT); cfg.update(json.loads(a.cfg))
    from zsnet import SPLIT
    out = f'{NOV}/results/{a.tag}'; os.makedirs(out, exist_ok=True); json.dump(dict(cfg, protocol=a.protocol), open(f'{out}/cfg.json', 'w'), indent=1)
    D = {s: load(s) for s in CORE}
    if a.protocol == 'lodo':
        groups = sorted({dataset_of(s) for s in CORE})
        for i, g in enumerate(groups):
            if i % a.n_workers != a.worker: continue
            tests = [s for s in CORE if dataset_of(s) == g]
            if all(os.path.exists(f'{out}/members_{S}.pkl') for S in tests): continue
            members, info_t, secs = run_fold_multi(tests, [s for s in CORE if dataset_of(s) != g], D, cfg, g)
            for S in tests: save_site(S, for_site(members, S), *info_t[S], secs, out)
    else:
        sites = SPLIT['DEV'] if a.sites == 'DEV' else CORE if a.sites == 'ALL' else a.sites.split(',')
        sites = [s for i, s in enumerate(sites) if i % a.n_workers == a.worker]
        for S in sites:
            if os.path.exists(f'{out}/members_{S}.pkl'): continue
            members, hh, y, secs = run_fold(S, D, cfg)
            save_site(S, members, hh, y, secs, out)
