"""Stage 3b: sensitivity of VITAL-AoI to its design constants, subgroup results on eICU, forecast calibration and the
NEWS2 components behind each update. Writes out/extra.json.
Usage: python run_extra.py <cache_dir> <out_dir>
"""
import os, sys, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import data, sim, radio, policies as P, model as M

cache, out = sys.argv[1], sys.argv[2]
S = pickle.load(open(os.path.join(cache, 'streams_full.pkl'), 'rb'))
ids = pickle.load(open(os.path.join(out, 'splits.pkl'), 'rb'))
byid = {c: {s['id']: s for s in S[c]} for c in S}
split = {c: {k: [byid[c][i] for i in v] for k, v in d.items()} for c, d in ids.items()}
TB = radio.tables()
pk = pickle.load(open(os.path.join(out, 'pred_seed0.pkl'), 'rb'))
A = pickle.load(open(os.path.join(out, 'analysis.pkl'), 'rb'))
SEL = pd.DataFrame(A['selected'])
G_W = np.array([1, 2, 4, 6, 9, 14, 20, 30, 45, 70, 100, 150, 220], float)
t0 = time.time()


def tcn_p(c, k, calibrated=True):
    p = np.concatenate(pk['preds'][(c, k)][1])
    return M.prior_correct(p, pk['prev']) if calibrated else p


def run(R, gamma, w, k_alive=sim.K_ALIVE, link=0, code=4, p1=P.V_DEFAULT):
    eb, el, tl = TB
    ref = eb[sim.HDR + sim.OBS] if link == 0 else el[sim.HDR + sim.OBS]
    res, tx, Aa, age, wa = R.run(code, p1, gamma, link, w=w, tables=(eb / ref, el / ref, tl), k_alive=k_alive)
    res = res.copy(); res[:, 0] *= ref
    o = P.summarise(R, res, tx, Aa, age, wa, w)
    o['tx'] = tx
    return o


def pick(rows, d_miss=15):
    ok = [r for r in rows if np.mean(r['delays'] > d_miss) <= 0.01]
    return min(ok, key=lambda r: r['E_day']) if ok else min(rows, key=lambda r: np.mean(r['delays'] > d_miss))


# ------------------------------------------------------------------ sensitivity (eICU, BLE, reliability rule, seed 0)
Rv = sim.Replay(split['eICU']['val'], data.sustained_onsets)
Rt = sim.Replay(split['eICU']['test'], data.sustained_onsets)
Rt.w_true = P.weights(np.concatenate([M.targets(s)[0] for s in Rt.stays]), Rt.urgent)
configs = [('Base ($\\kappa=9$, $K=60$, $D=15$)', 9.0, 60, 15, True),
           ('$\\kappa=3$', 3.0, 60, 15, True), ('$\\kappa=19$', 19.0, 60, 15, True),
           ('$K=30$ min', 9.0, 30, 15, True), ('$K=120$ min', 9.0, 120, 15, True),
           ('Selection at $D=10$ min', 9.0, 60, 10, True), ('Selection at $D=20$ min', 9.0, 60, 20, True),
           ('Uncalibrated $\\hat{p}_t$', 9.0, 60, 15, False)]
sens = []
for name, kappa, K, D, cal in configs:
    wv = P.weights(tcn_p('eICU', 'val', cal), Rv.urgent, kappa)
    wt = P.weights(tcn_p('eICU', 'test', cal), Rt.urgent, kappa)
    grid = G_W * (1 + kappa) / 10.0
    rows = []
    for g in grid:
        o = run(Rv, g, wv, K)
        o['gamma'] = g
        rows.append(o)
    best = pick(rows, D)
    o = run(Rt, best['gamma'], wt, K)
    sens.append(dict(name=name, gamma=float(best['gamma']), E_day=o['E_day'], tx_day=o['tx_day'],
                     delay_mean=o['delay_mean'], delay_p90=o['delay_p90'], miss=o['miss'],
                     miss_D=float(np.mean(o['delays'] > D)), pre_aoii=o['pre_aoii'], true_rw=o['true_rw']))
print('sensitivity done %.0f s' % (time.time() - t0), flush=True)

# ------------------------------------------------------------------ subgroups on eICU test (reliability, BLE)
pat = pd.read_csv(os.path.join(cache, 'eicu', 'patient.csv.gz'), usecols=['patientunitstayid', 'age', 'gender', 'unittype'])
pat['patientunitstayid'] = pat.patientunitstayid.astype(str)
meta = pat.set_index('patientunitstayid')


def age_band(a):
    try:
        a = 90 if str(a).startswith('>') else float(a)
    except ValueError:
        return 'unknown'
    return '<65' if a < 65 else '>=65'


def onset_delays(R, tx):
    txi = np.flatnonzero(tx)
    per = []
    for i, on in enumerate(R.onsets):
        end = R.off[i + 1]
        dd = []
        for t in on:
            k = np.searchsorted(txi, t)
            dd.append(txi[k] - t if k < len(txi) and txi[k] < end else np.inf)
        per.append(np.array(dd, float))
    return per


groups = {}
for i, s in enumerate(Rt.stays):
    m = meta.loc[str(s['id'])] if str(s['id']) in meta.index else None
    if m is None:
        continue
    groups.setdefault(('Age', age_band(m.age)), []).append(i)
    groups.setdefault(('Sex', str(m.gender)), []).append(i)
    u = str(m.unittype)
    u = 'Cardiac ICU' if ('Card' in u or 'CCU' in u or 'CSICU' in u or 'CTICU' in u) else ('Med-surg ICU' if 'Med-Surg' in u else 'Other ICU')
    groups.setdefault(('Unit', u), []).append(i)
sub = []
for fam in ('Periodic', 'AoII-Lyapunov', 'VITAL-AoI'):
    r = SEL[(SEL.rule == 'reliability') & (SEL.link == 'BLE') & (SEL.cohort == 'eICU') & (SEL.family == fam)]
    r = r[r.seed == 0] if fam == 'VITAL-AoI' else r
    if fam == 'Periodic':
        o = run(Rt, 0, None, code=0, p1=float(r.param.iloc[0]))
    else:
        w = np.ones(Rt.N) if fam == 'AoII-Lyapunov' else P.weights(tcn_p('eICU', 'test'), Rt.urgent)
        o = run(Rt, float(r.param.iloc[0]), w)
    per = onset_delays(Rt, o['tx'])
    lens = np.diff(Rt.off)
    for (kind, lab), idx in groups.items():
        e = o['stay_E_day'][idx]
        d = np.concatenate([per[i] for i in idx]) if idx else np.array([])
        sub.append(dict(family=fam, kind=kind, group=lab, stays=len(idx), onsets=int(len(d)),
                        E_day=float(np.sum(e * lens[idx]) / np.sum(lens[idx])), delay_mean=float(np.mean(np.minimum(d, 60))) if len(d) else np.nan,
                        miss=float(np.mean(d > 15)) if len(d) else np.nan))
print('subgroups done %.0f s' % (time.time() - t0), flush=True)

# ------------------------------------------------------------------ calibration of the forecast (non-urgent test minutes)
calib = {}
for c in ('eICU', 'MIMIC-IV', 'VitalDB'):
    ys, ps = [], []
    for s_, p in zip(split[c]['test'], pk['preds'][(c, 'test')][1]):
        y, m = M.targets(s_)
        ys.append(y[m > 0]); ps.append(np.asarray(p)[m > 0])
    y = np.concatenate(ys); p = np.concatenate(ps); pt = M.prior_correct(p, pk['prev'])
    calib[c] = {}
    for name, q in (('raw', p), ('calibrated', pt)):
        edges = np.quantile(q, np.linspace(0, 1, 11)); edges[-1] += 1e-9
        b = np.clip(np.searchsorted(edges, q, side='right') - 1, 0, 9)
        mp = [float(q[b == k].mean()) for k in range(10)]; fy = [float(y[b == k].mean()) for k in range(10)]
        nk = np.bincount(b, minlength=10)
        ece = float(np.sum(nk * np.abs(np.array(mp) - np.array(fy))) / len(q))
        calib[c][name] = dict(mean_pred=mp, frac_pos=fy, ece=ece, brier=float(np.mean((q - y) ** 2)), mean=float(q.mean()))
    calib[c]['prevalence'] = float(y.mean())
print('calibration done %.0f s' % (time.time() - t0), flush=True)

# ------------------------------------------------------------------ which components were wrong when an update was sent
trig = {}
for fam in ('Periodic', 'AoII-Lyapunov', 'VITAL-AoI'):
    tx = A['tx_traces']['eICU'][fam]
    counts = np.zeros(5); keep = 0; n = 0
    for i in range(len(Rt.stays)):
        a, b = Rt.off[i], Rt.off[i + 1]
        idx = np.flatnonzero(tx[a:b]) + a
        last = a
        for t in idx:
            n += 1
            if t == a:
                last = t; continue
            diff = Rt.score[t] != Rt.score[last]
            if diff.any():
                counts += diff
            else:
                keep += 1
            last = t
    trig[fam] = dict(n=int(n), share_nochange=keep / n, share_component=(counts / n).tolist())
print('triggers done %.0f s' % (time.time() - t0), flush=True)

# ------------------------------------------------------------------ Proposition 1: urgent-state delay bound, checked on test
def d_star(gamma, kappa, V, e_max, K=sim.K_ALIVE):
    w = 1 + kappa
    for d in range(1, K + 1):
        if w * d * sum(max(w * k - gamma, 0) for k in range(1, d)) >= V * e_max:
            return d
    return K


eb, el, tl = TB
b_max = sim.HDR + 5 * sim.K_ALIVE * sim.OBS                         # five readings per minute for K minutes
e_max = float((eb / eb[sim.HDR + sim.OBS])[:b_max + 1].max())
bound = {}
for c in ('eICU', 'VitalDB', 'MIMIC-IV'):
    R = Rt if c == 'eICU' else sim.Replay(split[c]['test'], data.sustained_onsets)
    g = float(SEL[(SEL.rule == 'reliability') & (SEL.link == 'BLE') & (SEL.cohort == c) & (SEL.family == 'VITAL-AoI') & (SEL.seed == 0)].param.iloc[0])
    ds = d_star(g, P.KAPPA, P.V_DEFAULT, e_max)
    txi = np.flatnonzero(A['tx_traces'][c]['VITAL-AoI'])
    dl, wrong = [], []
    for i, on in enumerate(R.onsets):
        a, b = R.off[i], R.off[i + 1]
        for t in on:
            k = np.searchsorted(txi, t)
            dl.append(txi[k] - t if k < len(txi) and txi[k] < b else np.inf)
            last = max(txi[k - 1], a) if k > 0 else a
            wrong.append(bool((R.score[t] != R.score[last]).any()))
    dl = np.array(dl); wrong = np.array(wrong)
    bound[c] = dict(gamma=g, e_max=e_max, d_star=ds, onsets=int(len(dl)), wrong=int(wrong.sum()),
                    within=int(np.sum(dl[wrong] <= ds - 1)), max_delay_wrong=float(dl[wrong].max()) if wrong.any() else None,
                    delays_correct=dl[~wrong].tolist())
print('bound', bound, flush=True)

# ------------------------------------------------------------------ payload and energy per update (eICU test, equal reliability)
payload = []
for link_name, link in (('BLE', 0), ('LoRa', 1)):
    ref = (eb if link == 0 else el)[sim.HDR + sim.OBS]
    for fam in ('Periodic', 'Send-on-delta', 'AoI-Lyapunov', 'Score trigger', 'AoII-Lyapunov', 'VITAL-AoI'):
        r = SEL[(SEL.rule == 'reliability') & (SEL.link == link_name) & (SEL.cohort == 'eICU') & (SEL.family == fam)]
        r = r[r.seed == 0] if fam == 'VITAL-AoI' else r
        code = P.FAMILIES[fam]['code']
        par = float(r.param.iloc[0])
        p1, p2 = (par, 0) if code in (0, 1) else ((P.V_DEFAULT, par) if code in (2, 4) else (0, 0))
        w = None
        if fam == 'AoII-Lyapunov':
            w = np.ones(Rt.N)
        elif fam == 'VITAL-AoI':
            w = P.weights(tcn_p('eICU', 'test'), Rt.urgent)
        res_, tx_, _, _, _ = Rt.run(code, p1, p2, link, w=w, tables=(eb / ref, el / ref, tl))
        ntx = res_[:, 1].sum(); nb = res_[:, 5].sum(); E = res_[:, 0].sum() * ref
        payload.append(dict(link=link_name, family=fam, tx=float(ntx), bytes_per_update=float(nb / ntx),
                            energy_per_update=float(E / ntx), min_update=float(ref),
                            overhead=float(E / ntx / ref - 1)))
print('payload', payload, flush=True)

# ------------------------------------------------------------------ per-hospital results (eICU test, equal reliability, BLE)
lens = np.diff(Rt.off)
hosp = np.array([s_['group'] for s_ in Rt.stays])
per_h = {}
for fam in ('Periodic', 'AoII-Lyapunov', 'VITAL-AoI'):
    r = SEL[(SEL.rule == 'reliability') & (SEL.link == 'BLE') & (SEL.cohort == 'eICU') & (SEL.family == fam)]
    r = r[r.seed == 0] if fam == 'VITAL-AoI' else r
    if fam == 'Periodic':
        o = run(Rt, 0, None, code=0, p1=float(r.param.iloc[0]))
    else:
        w = np.ones(Rt.N) if fam == 'AoII-Lyapunov' else P.weights(tcn_p('eICU', 'test'), Rt.urgent)
        o = run(Rt, float(r.param.iloc[0]), w)
    per = onset_delays(Rt, o['tx'])
    for h in sorted(set(hosp)):
        idx = np.flatnonzero(hosp == h)
        d = np.concatenate([per[i] for i in idx])
        per_h.setdefault(str(h), {})[fam] = dict(stays=int(len(idx)), days=float(lens[idx].sum() / 1440),
                                                E_day=float(np.sum(o['stay_E_day'][idx] * lens[idx]) / lens[idx].sum()),
                                                onsets=int(len(d)), delay_mean=float(np.mean(np.minimum(d, 60))) if len(d) else None)
print('hospitals', len(per_h), flush=True)
json.dump(dict(hospitals=per_h, sensitivity=sens, subgroups=sub, calibration=calib, triggers=trig, delay_bound=bound, payload=payload), open(os.path.join(out, 'extra.json'), 'w'),
          indent=1, default=float)
print('finished')
