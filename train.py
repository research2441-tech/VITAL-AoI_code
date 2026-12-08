"""Patient-grouped splits and training of the TCN forecaster."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
import model as M

WIN, RF = 512, 64


def make_splits(S, seed=0, frac=(0.6, 0.2, 0.2)):
    """eICU split by hospital, VitalDB by subject (60/20/20); MIMIC-IV demo is held out entirely."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in ('eICU', 'VitalDB'):
        groups = sorted(set(s['group'] for s in S[c]))
        rng.shuffle(groups)
        n = len(groups)
        a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
        gs = {'train': set(groups[:a]), 'val': set(groups[a:b]), 'test': set(groups[b:])}
        out[c] = {k: [s for s in S[c] if s['group'] in g] for k, g in gs.items()}
    out['MIMIC-IV'] = {'train': [], 'val': [], 'test': list(S['MIMIC-IV'])}
    return out


def windows(stays, stride=448):
    X, Y, W = [], [], []
    for s in stays:
        f = M.features(s); y, m = M.targets(s)
        T = len(y)
        starts = range(0, max(T - WIN, 0) + 1, stride) if T >= WIN else [0]
        for a in starts:
            b = min(a + WIN, T)
            x = np.zeros((WIN, f.shape[1]), np.float32); yy = np.zeros(WIN, np.float32); mm = np.zeros(WIN, np.float32)
            x[:b - a] = f[a:b]; yy[:b - a] = y[a:b]; mm[:b - a] = m[a:b]
            if a > 0:
                mm[:RF] = 0          # positions without a full receptive field inside the window were trained before
            X.append(x.T); Y.append(yy); W.append(mm)
    return np.stack(X), np.stack(Y), np.stack(W)


def evaluate(probs, stays):
    ys, ps = [], []
    for p, s in zip(probs, stays):
        y, m = M.targets(s)
        ys.append(y[m > 0]); ps.append(p[m > 0])
    y = np.concatenate(ys); p = np.concatenate(ps)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), prev=y.mean(),
                brier=float(np.mean((p - y) ** 2)), n=len(y))


def fit(train_stays, val_stays, seed, epochs=10, lr=2e-3, bs=64, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y, W = windows(train_stays)
    pos = (Y * W).sum(); neg = ((1 - Y) * W).sum()
    pw = torch.tensor(float(neg / max(pos, 1)))
    net = M.TCN(cin=X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt, Wt = map(torch.from_numpy, (X, Y, W))
    best, best_state, hist = -1, None, []
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(Xt))
        tot = 0.0
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            logit = net(Xt[j])
            l = F.binary_cross_entropy_with_logits(logit, Yt[j], pos_weight=pw, reduction='none')
            loss = (l * Wt[j]).sum() / Wt[j].sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(j)
        sched.step()
        v = evaluate(M.predict(net, val_stays), val_stays)
        hist.append((ep, tot / len(perm), v['auprc'], v['auroc']))
        log('seed %d epoch %d loss %.4f val AUPRC %.4f AUROC %.4f' % (seed, ep, tot / len(perm), v['auprc'], v['auroc']))
        if v['auprc'] > best:
            best = v['auprc']; best_state = {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, hist, float(pos / (pos + neg))
