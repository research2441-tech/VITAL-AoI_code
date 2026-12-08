"""Trace-driven replay of transmission policies for a wearable that buffers vital-sign samples.

Every policy sees the same minute-by-minute stream. A transmission sends every buffered observation, so the
server's view of the NEWS2 component scores becomes exact at that minute. Policies:
  0 PERIODIC(T)          send every T minutes
  1 DELTA(s)             send when any carried-forward vital moves more than s x base threshold from the server copy
  2 AOI_LYAP(V, G)       drift-plus-penalty on plain age of information
  3 SCORE_TRIGGER        send as soon as any NEWS2 component score differs from the server copy
  4 RW_AOII_LYAP(V, G)   drift-plus-penalty on risk-weighted age of incorrect information (VITAL-AoI when the
                         weights come from the on-device forecaster; other weights give the ablations)
All policies share a keep-alive: no gap between transmissions exceeds K_ALIVE minutes.
"""
import numpy as np
from numba import njit

K_ALIVE = 60
DELTA_BASE = np.array([3.0, 2.0, 10.0, 10.0, 0.5])    # RR /min, SpO2 %, SBP mmHg, HR /min, temperature C
HDR, OBS = 4, 2


@njit(cache=True)
def _run(off, nobs, score, ff, w, code, p1, p2, link, eb, el, tl, k_alive, tx_out, a_out, age_out, wa_out):
    nst = off.shape[0] - 1
    res = np.zeros((nst, 8))
    maxb = eb.shape[0] - 1
    for i in range(nst):
        a0, a1 = off[i], off[i + 1]
        srv = score[a0].copy() * 0 - 1          # server holds nothing yet
        srv_ff = np.full(5, np.nan)
        A = 0; age = 0; buf = 0; Z = 0.0; bucket = 36.0
        energy = 0.0; ntx = 0; ndefer = 0; sum_wa = 0.0; sum_err = 0.0; nbytes = 0.0
        for t in range(a0, a1):
            buf += nobs[t]
            mism = False
            for j in range(5):
                if score[t, j] != srv[j]:
                    mism = True
            A0 = A + 1 if mism else 0
            age0 = age + 1
            b = HDR + OBS * buf
            if b > maxb:
                b = maxb
            e_tx = eb[b] if link == 0 else el[b]
            u = False
            if code == 0:
                u = age0 >= p1
            elif code == 1:
                for j in range(5):
                    x = ff[t, j]
                    if not np.isnan(x):
                        if np.isnan(srv_ff[j]) or abs(x - srv_ff[j]) > p1 * DELTA_BASE[j]:
                            u = True
            elif code == 2:
                u = Z * age0 >= p1 * e_tx
            elif code == 3:
                u = mism
            else:
                u = Z * w[t] * A0 >= p1 * e_tx and A0 > 0
            if age0 >= k_alive:
                u = True
            if u and link == 1:
                bucket = min(36.0, bucket)
                if tl[b] > bucket:
                    u = False
                    ndefer += 1
            if u:
                energy += e_tx; ntx += 1; nbytes += b
                if link == 1:
                    bucket -= tl[b]
                for j in range(5):
                    srv[j] = score[t, j]
                    srv_ff[j] = ff[t, j]
                buf = 0; A = 0; age = 0
                tx_out[t] = 1
            else:
                A = A0; age = age0
            if link == 1:
                bucket = min(36.0, bucket + 0.6)        # 1 % of 60 s refills per minute
            if code == 2:
                Z = max(Z + age - p2, 0.0)
            elif code == 4:
                Z = max(Z + w[t] * A - p2, 0.0)
            err = 0.0
            for j in range(5):
                err += abs(score[t, j] - max(srv[j], 0))
            sum_err += err
            sum_wa += w[t] * A
            a_out[t] = A; age_out[t] = age; wa_out[t] = w[t] * A
        n = a1 - a0
        res[i, 0] = energy; res[i, 1] = ntx; res[i, 2] = ndefer; res[i, 3] = sum_wa / n
        res[i, 4] = sum_err / n; res[i, 5] = nbytes; res[i, 6] = n; res[i, 7] = Z
    return res


class Replay:
    """Flattened cohort ready for the compiled replay."""

    def __init__(self, stays, onset_fn):
        self.stays = stays
        lens = np.array([len(s['urgent']) for s in stays])
        self.off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.nobs = np.concatenate([(~np.isnan(s['raw'])).sum(1) for s in stays]).astype(np.int64)
        self.score = np.concatenate([s['score'] for s in stays]).astype(np.int64)
        self.ff = np.concatenate([s['ff'] for s in stays]).astype(np.float64)
        self.urgent = np.concatenate([s['urgent'] for s in stays])
        self.onsets = [onset_fn(s['urgent']) + self.off[i] for i, s in enumerate(stays)]
        self.N = int(self.off[-1])

    def run(self, code, p1=0.0, p2=0.0, link=0, w=None, tables=None, k_alive=K_ALIVE):
        eb, el, tl = tables
        w = np.ones(self.N) if w is None else np.asarray(w, np.float64)
        tx = np.zeros(self.N, np.uint8); A = np.zeros(self.N, np.int32)
        age = np.zeros(self.N, np.int32); wa = np.zeros(self.N)
        res = _run(self.off, self.nobs, self.score, self.ff, w, code, float(p1), float(p2), link, eb, el, tl,
                   k_alive, tx, A, age, wa)
        return res, tx, A, age, wa

    def event_delays(self, tx, horizon=K_ALIVE):
        """Minutes from each urgent onset to the first transmission at or after it (np.inf if none)."""
        txi = np.flatnonzero(tx)
        out = []
        for i, on in enumerate(self.onsets):
            end = self.off[i + 1]
            for t0 in on:
                k = np.searchsorted(txi, t0)
                out.append(txi[k] - t0 if k < len(txi) and txi[k] < end else np.inf)
        return np.array(out, float)

    def pre_event_age(self, age, window=30):
        vals = []
        for on in self.onsets:
            for t0 in on:
                vals.append(age[t0 - window:t0].mean())
        return np.array(vals)
