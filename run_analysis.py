"""Stage 3: choose operating points on validation data, re-run them on test data with per-stay outputs, paired
statistics, V sweep against Theorem 1, battery projections and data for the figures.
Usage: python run_analysis.py <cache_dir> <out_dir>
"""
import os, sys, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import data, sim, radio, policies as P, model as M

cache, out = sys.argv[1], sys.argv[2]
S = pickle.load(open(os.path.join(cache, 'streams_full.pkl'), 'rb'))
ids = pickle.load(open(os.path.join(out, 'splits.pkl'), 'rb'))
byid = {c: {s['id']: s for s in S[c]} for c in S}
split = {c: {k: [byid[c][i] for i in v] for k, v in d.items()} for c, d in ids.items()}
TB = radio.tables()
_pk = [pickle.load(open(os.path.join(out, 'pred_seed%d.pkl' % s), 'rb')) for s in range(5)]
preds = [k['preds'] for k in _pk]
prevs = [k['prev'] for k in _pk]
SW = pd.DataFrame(pickle.load(open(os.path.join(out, 'sweeps.pkl'), 'rb')))
LINKS = {'BLE': 0, 'LoRa': 1}
FAMS = ['Periodic', 'Send-on-delta', 'AoI-Lyapunov', 'Score trigger', 'AoII-Lyapunov', 'VITAL-AoI']
ABL = ['w=1', 'current score', 'TCN fp32', 'TCN int8', 'oracle']
rng = np.random.default_rng(0)


def fam_rows(df, fam, variant=None, seed=None):
    q = df[df.family == fam] if fam in FAMS and fam != 'Weight ablation' else df
    if variant is not None:
        q = df[df.variant == variant]
    if seed is not None:
        q = q[q.seed == seed]
    return q


def select(val, rule, ref_energy=None):
    """Pick a parameter on validation rows: least energy with miss <= 1 % (reliability) or closest below a budget."""
    if rule == 'reliability':
        ok = val[val.miss <= 0.01]
        if len(ok) == 0:
            return val.sort_values('miss').iloc[0]
        return ok.sort_values('E_day').iloc[0]
    ok = val[val.E_day <= ref_energy]
    if len(ok) == 0:
        return val.sort_values('E_day').iloc[0]
    return ok.sort_values('E_day').iloc[-1]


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


def run_full(R, fam, param, link, w):
    code = P.FAMILIES['VITAL-AoI']['code'] if fam not in P.FAMILIES else P.FAMILIES[fam]['code']
    eb, el, tl = TB
    ref = eb[sim.HDR + sim.OBS] if link == 0 else el[sim.HDR + sim.OBS]
    tabs = (eb / ref, el / ref, tl)
    p1, p2 = (param, 0) if code in (0, 1) else ((P.V_DEFAULT, param) if code in (2, 4) else (0, 0))
    res, tx, A, age, wa = R.run(code, p1, p2, link, w=w if code == 4 else None, tables=tabs)
    res = res.copy(); res[:, 0] *= ref
    o = P.summarise(R, res, tx, A, age, wa, w)
    o['stay_delay'] = P.per_stay_delay(R, tx)
    o['stay_pre'] = P.per_stay_pre(R, A)
    o['tx'] = tx
    o['A'] = A
    return o


def cliff(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.mean(np.sign(a[:, None] - b[None, :])))


def boot_ci(x, n=2000):
    x = np.asarray(x); x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    m = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


results = {'selected': [], 'test': [], 'stats': [], 'ablation': [], 'vsweep': [], 'battery': [], 'tx_traces': {}}
t0 = time.time()
for rule in ('reliability', 'energy'):
    for link_name, link in LINKS.items():
        for c in ('eICU', 'VitalDB', 'MIMIC-IV'):
            vc = 'eICU' if c == 'MIMIC-IV' else c
            val = SW[(SW.cohort == vc) & (SW.split == 'val') & (SW.link == link_name)]
            score_E = val[val.family == 'Score trigger'].E_day.iloc[0]
            R = sim.Replay(split[c]['test'], data.sustained_onsets)
            R.w_true = P.weights(np.concatenate([M.targets(s)[0] for s in R.stays]), R.urgent)
            outs = {}
            for fam in FAMS:
                if fam == 'VITAL-AoI':
                    seeds = range(5)
                else:
                    seeds = [-1]
                per_seed = []
                for sd in seeds:
                    v = val[(val.family == fam) & (val.seed == sd)] if fam == 'VITAL-AoI' else val[val.family == fam]
                    pick = select(v, rule, 0.5 * score_E)
                    variant = {'AoII-Lyapunov': 'w=1', 'VITAL-AoI': 'TCN int8'}.get(fam)
                    w = weight(variant, R, c, 'test', max(sd, 0)) if variant else None
                    o = run_full(R, fam, pick.param, link, w)
                    per_seed.append(o)
                    results['selected'].append(dict(rule=rule, link=link_name, cohort=c, family=fam, seed=sd,
                                                    param=float(pick.param), val_E=float(pick.E_day), val_miss=float(pick.miss)))
                outs[fam] = per_seed
                agg = {k: float(np.mean([o[k] for o in per_seed])) for k in
                       ('E_day', 'tx_day', 'aoii', 'score_err', 'delay_med', 'delay_mean', 'delay_p90', 'miss', 'defer', 'true_rw', 'pre_aoii')}
                agg.update({k + '_sd': float(np.std([o[k] for o in per_seed])) for k in ('E_day', 'delay_mean', 'miss')})
                agg.update(rule=rule, link=link_name, cohort=c, family=fam, n_events=int(per_seed[0]['n_events']),
                           E_ci=boot_ci(per_seed[0]['stay_E_day']))
                for pnr in (0.0, 50e-6):
                    life = radio.V_BAT * 0.5 * 3600 / (pnr + agg['E_day'] / 86400)
                    agg['life_days_%d' % int(pnr * 1e6)] = float(life / 86400)
                results['test'].append(agg)
            # paired statistics: VITAL-AoI (seed 0) vs each baseline, per stay
            vit = outs['VITAL-AoI'][0]
            for fam in FAMS[:-1]:
                b = outs[fam][0]
                for metric, key in (('energy', 'stay_E_day'), ('delay', 'stay_delay'), ('pre', 'stay_pre')):
                    a_, b_ = np.asarray(vit[key]), np.asarray(b[key])
                    m = ~(np.isnan(a_) | np.isnan(b_))
                    a_, b_ = a_[m], b_[m]
                    diff = a_ - b_
                    try:
                        p = float(wilcoxon(a_, b_, zero_method='wilcox').pvalue) if np.any(diff != 0) else 1.0
                    except ValueError:
                        p = 1.0
                    results['stats'].append(dict(rule=rule, link=link_name, cohort=c, baseline=fam, metric=metric, n=int(m.sum()),
                                                 mean_diff=float(diff.mean()), rel=float(diff.mean() / max(b_.mean(), 1e-12)),
                                                 ci=boot_ci(diff), p=p, delta=cliff(a_, b_)))
            if rule == 'reliability' and link_name == 'BLE':
                results['tx_traces'][c] = {f: outs[f][0]['tx'] for f in FAMS}
        print(rule, link_name, 'done %.0f s' % (time.time() - t0), flush=True)

# Holm correction within each (rule, link, cohort, metric) family of 5 comparisons
st = pd.DataFrame(results['stats'])
st['p_holm'] = np.nan
for key, g in st.groupby(['rule', 'link', 'cohort', 'metric']):
    order = g.p.sort_values().index
    m = len(order); prev = 0
    for i, ix in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * st.at[ix, 'p']))
        st.at[ix, 'p_holm'] = adj; prev = adj
results['stats'] = st.to_dict('records')

# weight ablation at equal reliability (validation-selected), BLE, every cohort
for c in ('eICU', 'VitalDB', 'MIMIC-IV'):
    vc = 'eICU' if c == 'MIMIC-IV' else c
    R = sim.Replay(split[c]['test'], data.sustained_onsets)
    w_or = weight('oracle', R, c, 'test', 0)
    R.w_true = w_or
    for kind in ABL:
        seeds = range(5) if kind.startswith('TCN') else [-1]
        os_ = []
        for sd in seeds:
            v = SW[(SW.cohort == vc) & (SW.split == 'val') & (SW.link == 'BLE') & (SW.variant == kind) & (SW.seed == sd)]
            pick = select(v, 'reliability')
            o = run_full(R, 'VITAL-AoI', pick.param, 0, weight(kind, R, c, 'test', max(sd, 0)))
            os_.append(o)
        results['ablation'].append(dict(cohort=c, variant=kind, **{k: float(np.mean([o[k] for o in os_])) for k in
                                         ('E_day', 'tx_day', 'aoii', 'delay_mean', 'delay_p90', 'miss', 'score_err', 'true_rw', 'pre_aoii')},
                                        E_sd=float(np.std([o['E_day'] for o in os_]))))
print('ablation done %.0f s' % (time.time() - t0), flush=True)

# V sweep for Theorem 1 on eICU test, BLE, TCN int8 seed 0, fixed Gamma
R = sim.Replay(split['eICU']['test'], data.sustained_onsets)
w = weight('TCN int8', R, 'eICU', 'test', 0)
eb, el, tl = TB
ref = eb[sim.HDR + sim.OBS]
Emax = float((eb / ref).max())
for G in (10.0, 30.0):
    for Vv in (1, 3, 10, 30, 100, 300, 1000):
        res, tx, A, age, wa = R.run(4, Vv, G, 0, w=w, tables=(eb / ref, el / ref, tl))
        lens = res[:, 6]
        rw = res[:, 3]                                   # per-stay time-average risk-weighted AoII
        zmax = Vv * Emax + (1 + P.KAPPA) * sim.K_ALIVE
        bound = G + zmax / lens
        results['vsweep'].append(dict(Gamma=G, V=Vv, E_day=float(res[:, 0].sum() * ref / (R.N / 1440)),
                                      rw_mean=float(np.average(rw, weights=lens)), frac_within=float(np.mean(rw <= bound + 1e-9)),
                                      max_excess=float(np.max(rw - bound)), Zend_max=float(res[:, 7].max()), Zmax=zmax,
                                      delay_mean=float(np.mean(np.minimum(R.event_delays(tx), 60)))))
print('vsweep done %.0f s' % (time.time() - t0), flush=True)
# discrimination of the current-score proxy used in the ablation, on the same minutes as the forecaster
from sklearn.metrics import roc_auc_score, average_precision_score
results['proxy'] = {}
for c in ('eICU', 'VitalDB', 'MIMIC-IV'):
    ys, ps = [], []
    for s_ in split[c]['test']:
        y, m = M.targets(s_)
        ys.append(y[m > 0]); ps.append(np.minimum(s_['score'].sum(1) / 7.0, 1.0)[m > 0])
    y = np.concatenate(ys); p = np.concatenate(ps)
    results['proxy'][c] = dict(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)))
print('proxy', results['proxy'], flush=True)
pickle.dump(results, open(os.path.join(out, 'analysis.pkl'), 'wb'))
print('finished')
