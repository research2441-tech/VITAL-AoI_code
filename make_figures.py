"""Stage 4: draw the manuscript figures from the outputs of stages 1-3.
Usage: python make_figures.py <cache_dir> <out_dir>
"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
import data, sim, radio, policies as P, model as M, figures as F


def load(cache, out):
    S = pickle.load(open(os.path.join(cache, 'streams_full.pkl'), 'rb'))
    ids = pickle.load(open(os.path.join(out, 'splits.pkl'), 'rb'))
    byid = {c: {s['id']: s for s in S[c]} for c in S}
    split = {c: {k: [byid[c][i] for i in v] for k, v in d.items()} for c, d in ids.items()}
    pk = pickle.load(open(os.path.join(out, 'pred_seed0.pkl'), 'rb'))
    A = pickle.load(open(os.path.join(out, 'analysis.pkl'), 'rb'))
    SW = pd.DataFrame(pickle.load(open(os.path.join(out, 'sweeps.pkl'), 'rb')))
    return split, pk, A, SW


def pr_curves(split, pk):
    curves = {}
    for c in ('eICU', 'VitalDB', 'MIMIC-IV'):
        ys, pt, pc = [], [], []
        p8 = pk['preds'][(c, 'test')][1]
        for s, p in zip(split[c]['test'], p8):
            y, m = M.targets(s)
            ys.append(y[m > 0]); pt.append(np.asarray(p)[m > 0])
            pc.append(np.minimum(s['score'].sum(1) / 7.0, 1.0)[m > 0])
        y = np.concatenate(ys)
        curves[c] = dict(prev=float(y.mean()))
        for k, p in (('tcn', np.concatenate(pt)), ('cur', np.concatenate(pc))):
            pr, rc, _ = precision_recall_curve(y, p)
            keep = np.unique(np.linspace(0, len(rc) - 1, 3000).astype(int))
            curves[c][k] = (rc[keep], pr[keep], float(average_precision_score(y, p)))
    return curves


def trace(split, pk, A, cohort='eICU', before=240, after=60):
    R = sim.Replay(split[cohort]['test'], data.sustained_onsets)
    p8 = pk['preds'][(cohort, 'test')][1]
    ptil = M.prior_correct(np.concatenate(p8), pk['prev'])
    txs = A['tx_traces'][cohort]
    best = None
    for i, on in enumerate(R.onsets):       # first onset with a full window and a quick VITAL-AoI report
        a, b = R.off[i], R.off[i + 1]
        for t0 in on:
            if t0 - before >= a and t0 + after <= b:
                nxt = np.flatnonzero(txs['VITAL-AoI'][t0:t0 + 30])
                if len(nxt) and nxt[0] <= 8 and R.score[t0 - before:t0].sum(1).max() >= 3:
                    best = (i, t0); break
        if best:
            break
    i, t0 = best
    a = R.off[i]
    sl = slice(t0 - before, t0 + after)
    news = R.score[sl].sum(1)
    tx = txs['VITAL-AoI']
    disp = np.empty(before + after)
    last = None
    for k, t in enumerate(range(t0 - before, t0 + after)):
        if tx[t] or last is None:
            last = t if tx[t] else max(np.flatnonzero(tx[a:t + 1]) + a, default=a)
        disp[k] = R.score[last].sum()
    out = dict(t=np.arange(-before, after), news=news, disp=disp, p=ptil[sl], urgent=R.urgent[sl].astype(bool),
               tx={f: np.flatnonzero(txs[f][sl]) - before for f in ('Periodic', 'AoII-Lyapunov', 'VITAL-AoI')})
    return out, R.stays[i]['id']


def delay_sets(split, pk, A):
    TB = radio.tables()
    sel = pd.DataFrame(A['selected'])
    dl = {}
    for c in ('eICU', 'MIMIC-IV'):
        R = sim.Replay(split[c]['test'], data.sustained_onsets)
        dl[c] = {}
        for fam in ('Periodic', 'Send-on-delta', 'AoI-Lyapunov', 'AoII-Lyapunov', 'VITAL-AoI'):
            r = sel[(sel.rule == 'energy') & (sel.link == 'BLE') & (sel.cohort == c) & (sel.family == fam)]
            r = r[r.seed == 0] if fam == 'VITAL-AoI' else r
            w = None
            if fam == 'AoII-Lyapunov':
                w = np.ones(R.N)
            elif fam == 'VITAL-AoI':
                w = P.weights(M.prior_correct(np.concatenate(pk['preds'][(c, 'test')][1]), pk['prev']), R.urgent)
            fam_run = 'VITAL-AoI' if fam == 'AoII-Lyapunov' else fam
            o = P.run_point(R, fam_run, float(r.param.iloc[0]), 0, TB, w=w)
            dl[c][fam] = o['delays']
    return dl


def build_all(cache, out):
    split, pk, A, SW = load(cache, out)
    T = pd.DataFrame(A['test'])
    figs = {}
    figs['fig1_system'] = F.fig_system('figures/fig1_system.png')
    curves = pr_curves(split, pk)
    figs['fig2_forecaster'] = F.fig_forecaster(curves, 'figures/fig2_forecaster.png')
    figs['fig3_frontier'] = F.fig_frontier(SW, 'figures/fig3_frontier.png', 'BLE')
    figs['fig9_frontier_lora'] = F.fig_frontier(SW, 'figures/fig9_frontier_lora.png', 'LoRa')
    figs['fig4_vsweep'] = F.fig_vsweep(A['vsweep'], 'figures/fig4_vsweep.png')
    tr, sid = trace(split, pk, A)
    figs['fig5_trace'] = F.fig_trace(tr, 'figures/fig5_trace.png')
    dl = delay_sets(split, pk, A)
    figs['fig6_delay_cdf'] = F.fig_delay_cdf(dl, 'figures/fig6_delay_cdf.png')
    q = T[(T.rule == 'reliability') & (T.cohort == 'eICU')]
    E = {lk: {f: float(q[(q.link == lk) & (q.family == f)].E_day.iloc[0]) for f in F.FAM_STYLE} for lk in ('BLE', 'LoRa')}
    figs['fig7_battery'] = F.fig_battery(E, 'figures/fig7_battery.png')
    import json
    X = json.load(open(os.path.join(out, 'extra.json')))
    figs['fig8_calib_triggers'] = F.fig_calib_triggers(X, 'figures/fig8_calib_triggers.png')
    figs['fig10_hospitals'] = F.fig_hospitals(X['hospitals'], 'figures/fig10_hospitals.png')
    info = dict(curves={c: {k: v[2] if isinstance(v, tuple) else v for k, v in d.items()} for c, d in curves.items()},
                trace_stay=sid, delays={c: {f: dict(n=len(v), med=float(np.median(v)), within15=float(np.mean(v <= 15)))
                                            for f, v in d.items()} for c, d in dl.items()})
    return figs, info


if __name__ == '__main__':
    figs, info = build_all(sys.argv[1], sys.argv[2])
    for f in figs.values():
        plt.close(f)
    print(info)
