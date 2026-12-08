"""Harmonised 1-min vital-sign streams and NEWS2 physiological sub-scores for three open cohorts.

Cohorts (all open access):
  eICU-CRD Demo v2.0.1 (ODbL)          Pollard et al., Sci. Data 5, 180178 (2018)
  MIMIC-IV Clinical Database Demo v2.2 (ODbL)  Johnson et al., Sci. Data 10, 1 (2023)
  VitalDB v1.0.0 spinal/sedation cases (CC BY 4.0)  Lee et al., Sci. Data 9, 279 (2022)

Each stay becomes a dict with
  t        minutes since the first observation (0..T-1)
  raw      (T, 5) float32, value observed in that minute or NaN   [RR, SpO2, SBP, HR, Temp]
  ff       (T, 5) float32, value carried forward up to a parameter-specific hold, else NaN
  score    (T, 5) int8, NEWS2 component scores (0 when the parameter is unavailable)
  urgent   (T,) bool, aggregate of the five components >= 5 or any single component == 3
"""
import os
import numpy as np
import pandas as pd

VITALS = ['rr', 'spo2', 'sbp', 'hr', 'temp']
HOLD_MIN = np.array([15, 15, 120, 15, 360])   # forward-fill limits (min) for 1-5 min monitor data
HOLD_CHARTED = np.array([90, 90, 120, 90, 360])  # MIMIC-IV demo vitals are charted about hourly
MAX_HOURS = 72                                # each stay truncated to its first 72 h
MIN_HOURS = 6

# plausibility ranges used to drop artefacts before scoring
LIMITS = {'rr': (2, 70), 'spo2': (50, 100), 'sbp': (40, 280), 'hr': (20, 250), 'temp': (30, 43)}


def news2_scores(ff):
    """NEWS2 component scores (Royal College of Physicians, 2017) for RR, SpO2 (scale 1), SBP, HR, temperature.
    Level of consciousness and supplemental oxygen are not available in all cohorts and are omitted."""
    rr, sp, sbp, hr, tp = [ff[:, i] for i in range(5)]
    s = np.zeros(ff.shape, np.int8)
    s[:, 0] = np.select([rr <= 8, rr <= 11, rr <= 20, rr <= 24, rr >= 25], [3, 1, 0, 2, 3], 0)
    s[:, 1] = np.select([sp <= 91, sp <= 93, sp <= 95, sp >= 96], [3, 2, 1, 0], 0)
    s[:, 2] = np.select([sbp <= 90, sbp <= 100, sbp <= 110, sbp <= 219, sbp >= 220], [3, 2, 1, 0, 3], 0)
    s[:, 3] = np.select([hr <= 40, hr <= 50, hr <= 90, hr <= 110, hr <= 130, hr >= 131], [3, 1, 0, 1, 2, 3], 0)
    s[:, 4] = np.select([tp <= 35.0, tp <= 36.0, tp <= 38.0, tp <= 39.0, tp >= 39.1], [3, 1, 0, 1, 2], 0)
    s[np.isnan(ff)] = 0
    return s


def forward_fill(raw, hold=HOLD_MIN):
    T = raw.shape[0]
    ff = np.full_like(raw, np.nan)
    for j in range(raw.shape[1]):
        last, age = np.nan, 10 ** 9
        col = raw[:, j]
        out = ff[:, j]
        for t in range(T):
            if not np.isnan(col[t]):
                last, age = col[t], 0
            else:
                age += 1
            out[t] = last if age <= hold[j] else np.nan
    return ff


def finish(sid, cohort, raw, group, hold=HOLD_MIN):
    for j, v in enumerate(VITALS):
        lo, hi = LIMITS[v]
        bad = (raw[:, j] < lo) | (raw[:, j] > hi)
        raw[bad, j] = np.nan
    ff = forward_fill(raw, hold)
    sc = news2_scores(ff)
    urgent = (sc.sum(1) >= 5) | (sc.max(1) == 3)
    return dict(id=str(sid), cohort=cohort, group=str(group), raw=raw.astype(np.float32),
                ff=ff.astype(np.float32), score=sc, urgent=urgent)


def to_grid(df, sid_col, t_col, cols):
    """df rows: one stay id, minute offset, vital columns -> dict sid -> (T,5) raw grid."""
    out = {}
    for sid, g in df.groupby(sid_col):
        t = g[t_col].to_numpy().astype(int)
        t = t - t.min()
        keep = t < MAX_HOURS * 60
        g, t = g[keep], t[keep]
        T = int(t.max()) + 1 if len(t) else 0
        if T < MIN_HOURS * 60:
            continue
        raw = np.full((T, 5), np.nan, np.float32)
        for j, c in enumerate(cols):
            v = g[c].to_numpy(float)
            m = ~np.isnan(v)
            raw[t[m], j] = v[m]
        out[sid] = raw
    return out


def load_eicu(cache):
    d = os.path.join(cache, 'eicu')
    vp = pd.read_csv(os.path.join(d, 'vitalPeriodic.csv.gz'),
                     usecols=['patientunitstayid', 'observationoffset', 'temperature', 'sao2', 'heartrate',
                              'respiration', 'systemicsystolic'])
    va = pd.read_csv(os.path.join(d, 'vitalAperiodic.csv.gz'),
                     usecols=['patientunitstayid', 'observationoffset', 'noninvasivesystolic'])
    nc = pd.read_csv(os.path.join(d, 'nurseCharting.csv.gz'),
                     usecols=['patientunitstayid', 'nursingchartoffset', 'nursingchartcelltypevalname',
                              'nursingchartvalue'])
    nc = nc[nc.nursingchartcelltypevalname == 'Temperature (C)'].copy()
    nc['temp_nc'] = pd.to_numeric(nc.nursingchartvalue, errors='coerce')
    nc = nc.rename(columns={'nursingchartoffset': 'observationoffset'})[['patientunitstayid', 'observationoffset', 'temp_nc']]
    df = pd.concat([vp, va, nc], ignore_index=True)
    df = df.groupby(['patientunitstayid', 'observationoffset'], as_index=False).first()
    df['sbp'] = df.systemicsystolic.where(df.systemicsystolic.notna(), df.noninvasivesystolic)
    df['temp'] = df.temperature.where(df.temperature.notna(), df.temp_nc)
    df = df.rename(columns={'respiration': 'rr', 'sao2': 'spo2', 'heartrate': 'hr'})
    pat = pd.read_csv(os.path.join(d, 'patient.csv.gz'), usecols=['patientunitstayid', 'hospitalid'])
    hosp = dict(zip(pat.patientunitstayid, pat.hospitalid))
    # offsets before unit admission are kept only from the first non-negative offset
    df = df[df.observationoffset >= 0]
    grids = to_grid(df, 'patientunitstayid', 'observationoffset', VITALS)
    return [finish(s, 'eICU', r, hosp.get(s, -1)) for s, r in grids.items()]


def load_mimic(cache):
    d = os.path.join(cache, 'mimic')
    ch = pd.read_csv(os.path.join(d, 'chartevents.csv.gz'), usecols=['subject_id', 'stay_id', 'itemid', 'charttime', 'valuenum'])
    items = {220045: 'hr', 220210: 'rr', 224690: 'rr', 220277: 'spo2', 220179: 'sbp_ni', 220050: 'sbp_a',
             223762: 'temp', 223761: 'temp_f'}
    ch = ch[ch.itemid.isin(items)].copy()
    ch['var'] = ch.itemid.map(items)
    ch.loc[ch['var'] == 'temp_f', 'valuenum'] = (ch.loc[ch['var'] == 'temp_f', 'valuenum'] - 32) * 5 / 9
    ch.loc[ch['var'] == 'temp_f', 'var'] = 'temp'
    ch['ts'] = pd.to_datetime(ch.charttime)
    st = pd.read_csv(os.path.join(d, 'icustays.csv.gz'), usecols=['stay_id', 'subject_id', 'intime'])
    ch = ch.merge(st[['stay_id', 'intime']], on='stay_id')
    ch['minute'] = ((ch.ts - pd.to_datetime(ch.intime)).dt.total_seconds() // 60).astype(int)
    ch = ch[ch.minute >= 0]
    wide = ch.pivot_table(index=['stay_id', 'minute'], columns='var', values='valuenum', aggfunc='mean').reset_index()
    for c in ['sbp_a', 'sbp_ni', 'rr', 'spo2', 'hr', 'temp']:
        if c not in wide:
            wide[c] = np.nan
    wide['sbp'] = wide.sbp_a.where(wide.sbp_a.notna(), wide.sbp_ni)
    subj = dict(zip(st.stay_id, st.subject_id))
    grids = to_grid(wide, 'stay_id', 'minute', VITALS)
    return [finish(s, 'MIMIC-IV', r, subj.get(s, -1), HOLD_CHARTED) for s, r in grids.items()]


def cid_of(f):
    return int(os.path.basename(f)[:4])


def load_vitaldb(cache):
    d = os.path.join(cache, 'vdb', 'npz')
    cd = pd.read_csv(os.path.join(cache, 'vdb', 'clinical_data.csv'), usecols=['caseid', 'subjectid', 'ane_type'])
    subj = dict(zip(cd.caseid, cd.subjectid))
    general = set(cd.caseid[cd.ane_type == 'General'])
    out = []
    for f in sorted(os.listdir(d)):
        if not f.endswith('.npz'):
            continue
        try:
            x = np.load(os.path.join(d, f))['x']  # HR, SpO2, RR, RR_CO2, NIBP_SBP, ART_SBP, BT
        except Exception:                          # incomplete file from an interrupted download
            continue
        rr = np.where(np.isnan(x[:, 2]), x[:, 3], x[:, 2])
        sbp = np.where(np.isnan(x[:, 5]), x[:, 4], x[:, 5])
        if cid_of(f) in general:
            rr = np.full_like(rr, np.nan)       # mechanically ventilated: respiratory rate is not physiological
        raw = np.stack([rr, x[:, 1], sbp, x[:, 0], x[:, 6]], 1).astype(np.float32)
        # trim leading/trailing minutes without heart rate
        ok = np.where(~np.isnan(raw[:, 3]))[0]
        if len(ok) < 30:
            continue
        raw = raw[ok[0]:ok[-1] + 1]
        if raw.shape[0] < 30:
            continue
        cid = int(f[:4])
        out.append(finish(cid, 'VitalDB', raw, subj.get(cid, cid)))
    return out


def onsets(urgent, quiet=30):
    """Urgent-threshold onsets: minutes where the urgent state starts after >= `quiet` non-urgent minutes."""
    u = urgent.astype(np.int8)
    idx = []
    last_u = -10 ** 9
    for t in range(len(u)):
        if u[t]:
            if t - last_u > quiet and (t == 0 or not u[t - 1]):
                if t >= quiet:  # require a full observed quiet window
                    idx.append(t)
            last_u = t
    return np.array(idx, int)


def sustained_onsets(urgent, quiet=30, min_len=10):
    """Onsets (as in `onsets`) whose urgent state lasts at least `min_len` consecutive minutes."""
    out = []
    T = len(urgent)
    for t0 in onsets(urgent, quiet):
        t1 = t0
        while t1 < T and urgent[t1]:
            t1 += 1
        if t1 - t0 >= min_len:
            out.append(t0)
    return np.array(out, int)
