"""Stage 3c: effect of the forecast horizon H on the forecaster and on VITAL-AoI (eICU, BLE, seed 0).
Retrains the TCN for H = 15 and 60 minutes; H = 30 reuses the stage-1 model. Writes out/horizon.json.
Usage: python run_horizon.py <cache_dir> <out_dir>
"""
import os, sys, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
import data, sim, radio, policies as P, model as M, train as T

cache, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(max(1, os.cpu_count() or 1))
S = pickle.load(open(os.path.join(cache, 'streams_full.pkl'), 'rb'))
ids = pickle.load(open(os.path.join(out, 'splits.pkl'), 'rb'))
byid = {c: {s['id']: s for s in S[c]} for c in S}
sp = {c: {k: [byid[c][i] for i in v] for k, v in d.items()} for c, d in ids.items()}
TB = radio.tables()
G_W = [1, 2, 4, 6, 9, 14, 20, 30, 45, 70, 100, 150, 220]
Rv = sim.Replay(sp['eICU']['val'], data.sustained_onsets)
Rt = sim.Replay(sp['eICU']['test'], data.sustained_onsets)
Rt.w_true = P.weights(np.concatenate([M.targets(s, 30)[0] for s in Rt.stays]), Rt.urgent)   # 30-min outcome for all H


def run(R, g, w):
    eb, el, tl = TB
    ref = eb[sim.HDR + sim.OBS]
    res, tx, A, age, wa = R.run(4, P.V_DEFAULT, g, 0, w=w, tables=(eb / ref, el / ref, tl))
    res = res.copy(); res[:, 0] *= ref
    return P.summarise(R, res, tx, A, age, wa, w)


def disc(p, stays, H):
    ys, ps = [], []
    for q, s in zip(p, stays):
        y, m = M.targets(s, H)
        ys.append(y[m > 0]); ps.append(np.asarray(q)[m > 0])
    y = np.concatenate(ys); q = np.concatenate(ps)
    return float(roc_auc_score(y, q)), float(average_precision_score(y, q)), float(y.mean())


res = []
t0 = time.time()
for H in (15, 30, 60):
    M.targets.__defaults__ = (H,)
    if H == 30:
        pk = pickle.load(open(os.path.join(out, 'pred_seed0.pkl'), 'rb'))
        pv, pt, prev = pk['preds'][('eICU', 'val')][1], pk['preds'][('eICU', 'test')][1], pk['prev']
    else:
        tr = sp['eICU']['train'] + sp['VitalDB']['train']
        va = sp['eICU']['val'] + sp['VitalDB']['val']
        net, hist, prev = T.fit(tr, va, 0, epochs=10, log=lambda *a: None)
        Xc, _, _ = T.windows(tr[::10])
        calib = [torch.from_numpy(Xc[i:i + 64]) for i in range(0, min(len(Xc), 640), 64)]
        qnet, _ = M.quantise_weights(net)
        fq = M.calibrate(qnet, calib)
        pv = M.predict(qnet, sp['eICU']['val'], fq=fq); pt = M.predict(qnet, sp['eICU']['test'], fq=fq)
    auroc, auprc, prv = disc(pt, sp['eICU']['test'], H)
    wv = P.weights(M.prior_correct(np.concatenate(pv), prev), Rv.urgent)
    wt = P.weights(M.prior_correct(np.concatenate(pt), prev), Rt.urgent)
    rows = []
    for g in G_W:
        o = run(Rv, g, wv); o['g'] = g; rows.append(o)
    ok = [o for o in rows if o['miss'] <= 0.01]
    best = min(ok, key=lambda o: o['E_day']) if ok else min(rows, key=lambda o: o['miss'])
    o = run(Rt, best['g'], wt)
    res.append(dict(H=H, auroc=auroc, auprc=auprc, prev=prv, gamma=best['g'], E_day=o['E_day'], tx_day=o['tx_day'],
                    delay_mean=o['delay_mean'], miss=o['miss'], pre_aoii=o['pre_aoii'], true_rw=o['true_rw']))
    print(res[-1], '%.0f s' % (time.time() - t0), flush=True)
M.targets.__defaults__ = (30,)
json.dump(res, open(os.path.join(out, 'horizon.json'), 'w'), indent=1)
print('finished')
