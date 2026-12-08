"""Download and condense VitalDB cases: all spinal and sedation-analgesia cases (spontaneous breathing) plus a
random sample of general-anaesthesia cases (seed 0).

Source: VitalDB open dataset v1.0.0 (CC BY 4.0), Lee et al., Sci. Data 9, 279 (2022), mirrored on the
Hugging Face Hub (tenzer0/vitaldb-1.0.0). Each case is reduced to a 1-min grid of five vital signs and the
raw .vital file is deleted after reading.
Usage: python prep_vitaldb.py <cache_dir> [n_workers] [n_general]
"""
import os, sys, subprocess, concurrent.futures as cf
import numpy as np, pandas as pd
import vitaldb

URL = 'https://huggingface.co/datasets/tenzer0/vitaldb-1.0.0/resolve/main/original/vital_files/%04d.vital'
TRACKS = ['Solar8000/HR', 'Solar8000/PLETH_SPO2', 'Solar8000/RR', 'Solar8000/RR_CO2',
          'Solar8000/NIBP_SBP', 'Solar8000/ART_SBP', 'Solar8000/BT']


def one(case, out):
    dst = os.path.join(out, '%04d.npz' % case)
    if os.path.exists(dst):
        return case, 'cached'
    tmp = os.path.join(out, '%04d.vital' % case)
    r = subprocess.run(['curl', '-sSL', '--max-time', '600', '-o', tmp, URL % case])
    if r.returncode != 0 or not os.path.exists(tmp):
        return case, 'download-failed'
    try:
        vf = vitaldb.VitalFile(tmp, TRACKS)
        # 60-s grid; for numeric tracks the library places each recorded value in its interval
        x = vf.to_numpy(TRACKS, 60)
        np.savez_compressed(dst, x=x.astype(np.float32), tracks=np.array(TRACKS))
        msg = 'ok %d' % len(x)
    except Exception as e:  # unreadable file
        msg = 'read-failed ' + repr(e)[:80]
    finally:
        os.remove(tmp)
    return case, msg


if __name__ == '__main__':
    cache = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    cd = pd.read_csv(os.path.join(cache, 'clinical_data.csv'))
    n_ga = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    cases = cd.loc[cd.ane_type.isin(['Spinal', 'Sedationalgesia']), 'caseid'].astype(int).tolist()
    ga = cd.loc[cd.ane_type == 'General', 'caseid'].astype(int).to_numpy()
    cases += sorted(np.random.default_rng(0).choice(ga, n_ga, replace=False).tolist()) if n_ga else []
    out = os.path.join(cache, 'npz'); os.makedirs(out, exist_ok=True)
    with cf.ThreadPoolExecutor(nw) as ex:
        for case, msg in ex.map(lambda c: one(c, out), cases):
            print(case, msg, flush=True)
