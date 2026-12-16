"""Review control C2 (2026-12-11): a conventional neural transfer-learning baseline on the A1 targets.

Per fold (LOSO: the test plant held out; LODO: its dataset held out) a multilayer perceptron (MLP) is pretrained on the training
plants' hours (whole days thinned to at most 3,000 hours per plant, as the fold's XGBoost base), with inputs = the standardised
features X and the untrained physical model p.  At every target month T and history length L of novel/a1_curve.py the pretrained
network is copied and fine-tuned on the plant's hours in [T - L days, T), minibatches of up to 256 hours, in two ways:
  mlp_ft_k<k>    all layers, Adam, learning rate 1e-4          mlp_head_k<k>   output layer only, Adam, learning rate 1e-3
with predictions saved after k = 10, 25, 50, 100 and 200 steps (k = 0: the zero-shot network).  The variant (way and k) is chosen
per plant by leaving the plant (LOSO) or its dataset (LODO) out (novel/review_controls.py), as for xgb_ft.
Fewer than 4 context hours -> the zero-shot network.
usage: python novel/transfer_mlp.py --protocol loso|lodo [--folds ALL|DEV|CONF|A,B] [--out DIR] [--seed 0]
output: DIR/sse_<protocol>_<S>.csv (site, T, L, method, sse, n) and DIR/preds_<protocol>_<S>.npz (keys '<T>|<L>|<method>', 'idx|<T>')
"""
import os, sys, json, time, argparse, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import variant as V
IDX = json.load(open(f'{ROOT}/novel/data/_index.json')); FEATURES, CORE = IDX['FEATURES'], IDX['CORE']
FI = {f: i for i, f in enumerate(FEATURES)}; SPLIT = json.load(open(f'{ROOT}/novel/data/_split.json'))
DSMAP = {m['site']: m['dataset'].replace('-2013', '').replace('-2019', '') for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
LS = [0, 1, 3, 7, 14, 30, 90, 'all']; KS = [0, 10, 25, 50, 100, 200]; MODES = {'ft': 1e-4, 'head': 1e-3}; DAY = 86400; CAP = 3000

def load(s):
    z = np.load(f'{V.DATA}/{s}.npz'); o = np.argsort(z['ts'], kind='stable'); X = z['X'][o].astype(np.float32)
    p = np.clip(X[:, FI['poa_global']]/1000*(1 - 0.004*(X[:, FI['temp_cell']] - 25)), 0, 1).astype(np.float32)
    return dict(X=np.column_stack([X, p]).astype(np.float32), y=z['y'][o].astype(np.float32), ts=z['ts'][o].astype(np.int64))

def thin(P, seed=0):
    """whole days, every m-th day, so the plant contributes at most CAP hours (as code/loso32.py day_mask)"""
    n = len(P['y'])
    if n <= CAP: return np.arange(n)
    day = P['ts']//DAY; days = np.unique(day); m = int(np.ceil(n/CAP))
    return np.flatnonzero(np.isin(day, days[(seed % m)::m]))

class Net(nn.Module):
    def __init__(s, d_in, h=128):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)

def pretrain(Xtr, ytr, dev, seed, epochs=60):
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    net = Net(Xtr.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(ytr); nv = n//10; perm = rs.permutation(n); va, tr = perm[:nv], perm[nv:]   # 10 % of hours for early stopping
    Xt, yt = torch.from_numpy(Xtr).to(dev), torch.from_numpy(ytr).to(dev); best, state, bad = 1e9, None, 0
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rs.permutation(tr), max(1, len(tr)//512)):
            bi = torch.from_numpy(b).to(dev); l = ((net(Xt[bi]) - yt[bi])**2).mean()
            opt.zero_grad(); l.backward(); opt.step()
        sched.step(); net.eval()
        with torch.no_grad(): v = float(((net(Xt[va]) - yt[va])**2).mean())
        if v < best - 1e-6: best, state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= 8: break
    net.load_state_dict(state); return net, best

def run_plant(S, a, dev):
    others = [s for s in CORE if (s != S if a.protocol == 'loso' else DSMAP[s] != DSMAP[S])]
    Ptr = [load(j) for j in others]; k = [thin(P) for P in Ptr]
    Xtr = np.vstack([P['X'][i] for P, i in zip(Ptr, k)]); ytr = np.concatenate([P['y'][i] for P, i in zip(Ptr, k)])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    P = load(S); ky, kp = V.tscale(S, a.protocol); P['y'] = P['y']*ky              # PV_TSCALE=nameplate
    t0 = time.time(); net0, vloss = pretrain((Xtr - mu)/sd, ytr, dev, a.seed)
    Xs = torch.from_numpy((P['X'] - mu)/sd).float().to(dev); y = torch.from_numpy(P['y']).to(dev)
    with torch.no_grad(): z0 = (kp*net0(Xs)).clamp(0, 1.2).cpu().numpy()
    t = pd.to_datetime(P['ts'], unit='s'); start = t.min(); rows, preds = [], {}
    cut = [T for T in pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), t.max(), freq='MS') if (T - start).days >= 90]
    rs = np.random.RandomState(a.seed)
    for T in cut:
        tgt = np.flatnonzero((t >= T) & (t < T + pd.offsets.MonthBegin(1)))
        if len(tgt) < 48: continue
        Ts = int(T.value//10**9); yt = P['y'][tgt]; preds[f'idx|{T.date()}'] = tgt.astype(np.int32)
        def add(Lv, meth, pr):
            pr = np.clip(pr, 0, 1.2); preds[f'{T.date()}|{Lv}|{meth}'] = pr.astype(np.float32)
            rows.append(dict(site=S, T=str(T.date()), L=str(Lv), method=meth, sse=float(np.sum((pr - yt)**2)), n=len(tgt)))
        for Lv in LS:
            ctx = np.flatnonzero(P['ts'] < Ts) if Lv == 'all' else (np.zeros(0, int) if Lv == 0 else np.flatnonzero((P['ts'] < Ts) & (P['ts'] >= Ts - Lv*DAY)))
            add(Lv, 'mlp_ft_k0', z0[tgt])
            if len(ctx) < 4:
                for mode in MODES:
                    for kk in KS[1:]: add(Lv, f'mlp_{mode}_k{kk}', z0[tgt])
                continue
            ci = torch.from_numpy(ctx).to(dev); tg = torch.from_numpy(tgt).to(dev)
            for mode, lr in MODES.items():
                net = copy.deepcopy(net0); net.train(); done = 0
                opt = torch.optim.Adam(net.parameters() if mode == 'ft' else net.f[-1].parameters(), lr=lr)
                for kk in KS[1:]:
                    for _ in range(kk - done):
                        b = ci[torch.from_numpy(rs.choice(len(ctx), min(256, len(ctx)), replace=False)).to(dev)]
                        l = ((kp*net(Xs[b]) - y[b])**2).mean(); opt.zero_grad(); l.backward(); opt.step()
                    done = kk; net.eval()
                    with torch.no_grad(): add(Lv, f'mlp_{mode}_k{kk}', (kp*net(Xs[tg])).cpu().numpy())
                    net.train()
    print(f'{S}: pretrain val rmse {100*np.sqrt(vloss):.2f}, {len(cut)} months, {time.time() - t0:.0f} s', flush=True)
    np.savez_compressed(f'{a.out}/preds_{a.protocol}_{S}.npz', **preds)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--protocol', default='loso'); ap.add_argument('--folds', default='ALL')
    ap.add_argument('--out', default=f'{ROOT}/novel/results/transfer_mlp'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    folds = SPLIT['DEV'] if a.folds == 'DEV' else [x for x in SPLIT['CONF'] if x != 'PVOD05'] if a.folds == 'CONF' else \
        ([x for x in CORE if x != 'PVOD05'] if a.folds == 'ALL' else a.folds.split(','))
    if V.TSCALE: folds = [s for s in folds if s in V.np_sites()]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev, flush=True)
    for S in folds:
        f = f'{a.out}/sse_{a.protocol}_{S}.csv'
        if os.path.exists(f): continue
        run_plant(S, a, dev).to_csv(f, index=False)
    D = pd.concat([pd.read_csv(f'{a.out}/sse_{a.protocol}_{S}.csv') for S in folds if os.path.exists(f'{a.out}/sse_{a.protocol}_{S}.csv')])
    D['L'] = D.L.astype(str); g = D.groupby(['L', 'method'])[['sse', 'n']].sum(); print((100*np.sqrt(g.sse/g.n)).unstack().round(2).to_string())
