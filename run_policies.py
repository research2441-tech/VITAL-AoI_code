"""Stage 2: replay every transmission policy on the validation and test splits of all cohorts, over BLE and LoRa.
Operating points are chosen on validation data only and then applied unchanged to the test data
(MIMIC-IV demo uses the eICU validation choice, as an external cohort).
Usage: python run_policies.py <cache_dir> <out_dir>
"""
import os, sys, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import data, sim, radio, policies as P, model as M

cache, out = sys.argv[1], sys.argv[2]
S = pickle.load(open(os.path.join(cache, 'streams_full.pkl'), 'rb'))
ids = pickle.load(open(os.path.join(out, 'splits.pkl'), 'rb'))
byid = {c: {s['id']: s for s in S[c]} for c in S}
split = {c: {k: [byid[c][i] for i in v] for k, v in d.items()} for c, d in ids.items()}
TB = radio.tables()
SEEDS = range(5)
_pk = [pickle.load(open(os.path.join(out, 'pred_seed%d.pkl' % s), 'rb')) for s in range(5)]
preds = [k['preds'] for k in _pk]
prevs = [k['prev'] for k in _pk]
LINKS = {0: 'BLE', 1: 'LoRa'}

WEIGHT_VARIANTS = ['w=1', 'current score', 'TCN fp32', 'TCN int8', 'oracle']
G_W1 = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0]
G_W = [1, 2, 4, 6, 9, 14, 20, 30, 45, 70, 100, 150, 220]


def weight(kind, R, c, k, seed):
    if kind == 'w=1':
        return np.ones(R.N)
    if kind == 'current score':
        return P.weights(np.minimum(R.score.sum(1) / 7.0, 1.0), R.urgent)
    if kind == 'oracle':
        return P.weights(np.concatenate([M.targets(s)[0] for s in R.stays]), R.urgent)
    p32, p8 = preds[seed][(c, k)]
    p = np.concatenate(p32 if kind == 'TCN fp32' else p8)
    return P.weights(M.prior_correct(p, prevs[seed]), R.urgent)


def sweep(R, c, k, link):
    rows = []
    for fam in ('Periodic', 'Send-on-delta', 'AoI-Lyapunov', 'Score trigger'):
        for g in P.FAMILIES[fam]['grid']:
            o = P.run_point(R, fam, g, link, TB)
            rows.append(dict(family=fam, variant='-', seed=-1, param=g, **slim(o)))
    for kind in WEIGHT_VARIANTS:
        seeds = SEEDS if kind.startswith('TCN') else [-1]
        for sd in seeds:
            w = weight(kind, R, c, k, max(sd, 0))
            for g in (G_W1 if kind == 'w=1' else G_W):
                o = P.run_point(R, 'VITAL-AoI', g, link, TB, w=w)
                fam = 'VITAL-AoI' if kind == 'TCN int8' else ('AoII-Lyapunov' if kind == 'w=1' else 'Weight ablation')
                rows.append(dict(family=fam, variant=kind, seed=sd, param=g, **slim(o)))
    return rows


def slim(o):
    return {k: v for k, v in o.items() if not isinstance(v, np.ndarray)}


if __name__ == '__main__':
    allrows = []
    t0 = time.time()
    for c in ('eICU', 'VitalDB', 'MIMIC-IV'):
        for k in ('val', 'test'):
            if not split[c][k]:
                continue
            R = sim.Replay(split[c][k], data.sustained_onsets)
            R.w_true = P.weights(np.concatenate([M.targets(s)[0] for s in R.stays]), R.urgent)
            for link in LINKS:
                for r in sweep(R, c, k, link):
                    r.update(cohort=c, split=k, link=LINKS[link]); allrows.append(r)
                print(c, k, LINKS[link], 'rows', len(allrows), '%.0f s' % (time.time() - t0), flush=True)
    pickle.dump(allrows, open(os.path.join(out, 'sweeps.pkl'), 'wb'))
    print('finished')
