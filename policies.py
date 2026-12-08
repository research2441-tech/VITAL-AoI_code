"""Policy families, risk weights and metric summaries built on the compiled replay in sim.py."""
import numpy as np
import sim

KAPPA = 9.0            # weight range: 1 (no risk) to 1 + KAPPA (urgent now)
V_DEFAULT = 50.0       # drift-plus-penalty trade-off (energy normalised by one minimal update)
D_MISS = 15            # an onset reported later than this many minutes counts as missed

FAMILIES = {
    'Periodic': dict(code=0, grid=[2, 3, 5, 7, 10, 15, 20, 30, 45, 60]),
    'Send-on-delta': dict(code=1, grid=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]),
    'AoI-Lyapunov': dict(code=2, grid=[1, 2, 3, 5, 8, 12, 18, 25, 35]),
    'Score trigger': dict(code=3, grid=[0]),
    'AoII-Lyapunov': dict(code=4, grid=[0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 4.0]),
    'VITAL-AoI': dict(code=4, grid=[0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0]),
}


def weights(p_hat, urgent, kappa=KAPPA):
    """Risk weight: 1 + kappa * forecast probability when not urgent, 1 + kappa while the urgent state holds."""
    w = 1.0 + kappa * np.asarray(p_hat, float)
    w[urgent] = 1.0 + kappa
    return w


def run_point(R, fam, param, link, tables, w=None, V=V_DEFAULT):
    code = FAMILIES[fam]['code'] if fam in FAMILIES else fam
    eb, el, tl = tables
    ref = eb[sim.HDR + sim.OBS] if link == 0 else el[sim.HDR + sim.OBS]
    tabs = (eb / ref, el / ref, tl)                       # energy in units of one minimal update
    if code == 0:
        p1, p2 = param, 0
    elif code == 1:
        p1, p2 = param, 0
    elif code in (2, 4):
        p1, p2 = V, param
    else:
        p1, p2 = 0, 0
    res, tx, A, age, wa = R.run(code, p1, p2, link, w=w if code == 4 else None, tables=tabs)
    res = res.copy(); res[:, 0] *= ref                    # back to joules
    return summarise(R, res, tx, A, age, wa, w)


def summarise(R, res, tx, A, age, wa, w):
    days = R.N / 1440.0
    d = R.event_delays(tx)
    stay_days = res[:, 6] / 1440.0
    out = dict(E_day=res[:, 0].sum() / days, tx_day=res[:, 1].sum() / days, defer=res[:, 2].sum(),
               aoii=float(A.mean()), age=float(age.mean()),
               score_err=float(res[:, 4] @ res[:, 6] / res[:, 6].sum()),
               n_events=len(d), delay_med=float(np.median(d)) if len(d) else np.nan,
               delay_mean=float(np.mean(np.minimum(d, 60))) if len(d) else np.nan,
               delay_p90=float(np.percentile(d, 90)) if len(d) else np.nan,
               miss=float(np.mean(d > D_MISS)) if len(d) else np.nan,
               pre_age=float(R.pre_event_age(age).mean()) if len(d) else np.nan,
               stay_E_day=res[:, 0] / stay_days, stay_tx=res[:, 1], Zend=res[:, 7], delays=d)
    if w is not None:
        out['rw_aoii'] = float(np.mean(w * A))
    if hasattr(R, 'w_true'):
        out['true_rw'] = float(np.mean(R.w_true * A))          # staleness weighted by the realised 30-min outcome
        pre = [A[t0 - 30:t0].mean() for on in R.onsets for t0 in on]
        out['pre_aoii'] = float(np.mean(pre)) if pre else np.nan
    return out


def per_stay_delay(R, tx, cap=60):
    """Mean onset-reporting delay per stay (capped at `cap` min); NaN for stays without onsets."""
    txi = np.flatnonzero(tx)
    out = np.full(len(R.onsets), np.nan)
    for i, on in enumerate(R.onsets):
        if len(on) == 0:
            continue
        end = R.off[i + 1]
        k = np.searchsorted(txi, on)
        dd = [min(txi[kk] - t0, cap) if kk < len(txi) and txi[kk] < end else cap for kk, t0 in zip(k, on)]
        out[i] = np.mean(dd)
    return out


def per_stay_pre(R, A, window=30):
    """Mean AoII over the 30 minutes before each sustained onset, per stay (NaN without onsets)."""
    out = np.full(len(R.onsets), np.nan)
    for i, on in enumerate(R.onsets):
        if len(on):
            out[i] = np.mean([A[t0 - window:t0].mean() for t0 in on])
    return out
