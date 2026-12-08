"""Stage 1: build streams, split, train the TCN forecaster with five seeds, emulate int8, store forecasts.
Usage: python run_forecaster.py <cache_dir> <out_dir> [epochs]
"""
import os, sys, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import data, model as M, train as T

cache, out = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
os.makedirs(out, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))

S = {'eICU': data.load_eicu(cache), 'MIMIC-IV': data.load_mimic(cache), 'VitalDB': data.load_vitaldb(cache)}
pickle.dump(S, open(os.path.join(cache, 'streams_full.pkl'), 'wb'))
sp = T.make_splits(S, seed=0)
pickle.dump({c: {k: [s['id'] for s in v] for k, v in d.items()} for c, d in sp.items()},
            open(os.path.join(out, 'splits.pkl'), 'wb'))

summary = {}
for c in S:
    L = S[c]
    lens = np.array([len(s['urgent']) for s in L])
    summary[c] = dict(stays=len(L), groups=len(set(s['group'] for s in L)), patient_days=float(lens.sum() / 1440),
                      median_hours=float(np.median(lens) / 60),
                      onsets=int(sum(len(data.onsets(s['urgent'])) for s in L)),
                      sustained=int(sum(len(data.sustained_onsets(s['urgent'])) for s in L)),
                      urgent_frac=float(np.mean(np.concatenate([s['urgent'] for s in L]))),
                      obs_per_min=float(np.mean([np.sum(~np.isnan(s['raw'])) / len(s['urgent']) for s in L])),
                      availability=np.nanmean(np.concatenate([~np.isnan(s['ff']) for s in L]), 0).round(3).tolist(),
                      split={k: len(v) for k, v in sp[c].items()})
    if c == 'VitalDB':
        cd = __import__('pandas').read_csv(os.path.join(cache, 'vdb', 'clinical_data.csv'), usecols=['caseid', 'ane_type'])
        at = dict(zip(cd.caseid.astype(str), cd.ane_type))
        summary[c]['anaesthesia'] = {k: int(sum(at.get(s['id']) == k for s in L)) for k in ('General', 'Spinal', 'Sedationalgesia')}
json.dump(summary, open(os.path.join(out, 'cohorts.json'), 'w'), indent=1)
print(json.dumps(summary, indent=1), flush=True)

train_stays = sp['eICU']['train'] + sp['VitalDB']['train']
val_stays = sp['eICU']['val'] + sp['VitalDB']['val']
fmet = []
for seed in range(5):
    t0 = time.time()
    net, hist, prev = T.fit(train_stays, val_stays, seed, epochs=epochs)
    torch.save(net.state_dict(), os.path.join(out, 'tcn_seed%d.pt' % seed))
    Xc, _, _ = T.windows(train_stays[::10])
    calib = [torch.from_numpy(Xc[i:i + 64]) for i in range(0, min(len(Xc), 640), 64)]
    qnet, nbytes = M.quantise_weights(net)
    fq = M.calibrate(qnet, calib)
    preds = {}
    for c in S:
        for k in ('val', 'test'):
            st = sp[c][k]
            if not st:
                continue
            p32 = M.predict(net, st); p8 = M.predict(qnet, st, fq=fq)
            preds[(c, k)] = (p32, p8)
            if k == 'test':
                e32 = T.evaluate(p32, st); e8 = T.evaluate(p8, st)
                d = float(np.mean(np.abs(np.concatenate(p32) - np.concatenate(p8))))
                fmet.append(dict(seed=seed, cohort=c, fp32=e32, int8=e8, mean_abs_diff=d))
                print(seed, c, 'fp32', {a: round(float(b), 4) for a, b in e32.items()},
                      'int8 AUROC %.4f AUPRC %.4f |dp| %.4f' % (e8['auroc'], e8['auprc'], d), flush=True)
    pickle.dump(dict(preds=preds, hist=hist, prev=prev, fq=fq, nbytes=nbytes), open(os.path.join(out, 'pred_seed%d.pkl' % seed), 'wb'))
    print('seed', seed, 'done in %.0f s' % (time.time() - t0), flush=True)
json.dump(dict(metrics=fmet, params=M.n_params(net), stream_macs=M.streaming_macs(net), int8_bytes=nbytes),
          open(os.path.join(out, 'forecaster.json'), 'w'), indent=1, default=float)
print('finished')
