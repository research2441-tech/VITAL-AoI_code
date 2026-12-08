# VITAL-AoI

Code for the paper *VITAL-AoI: Deterioration-Aware Semantic Transmission with Risk-Weighted Age-of-Incorrect-Information Guarantees for Energy-Constrained Wearable Patient Monitoring*.

VITAL-AoI is a transmission policy for wearable vital-sign monitors. Once a minute the wearable:

1. computes the five physiological NEWS2 component scores (respiratory rate, SpO2 scale 1, systolic blood pressure, pulse, temperature);
2. tracks the age of incorrect information (AoII) of the scores shown at the monitoring station;
3. weights that AoII by the current urgent state and by an int8 temporal convolutional network (TCN) that forecasts the urgent state 30 minutes ahead;
4. sends an update when a drift-plus-penalty rule finds that the weighted staleness outweighs the BLE or LoRa energy of the update, including its buffered payload.

The time-average risk-weighted AoII obeys a sample-path bound on every trace (Theorem 1 in the paper).

## Files

All files sit in one folder.

| File | Purpose |
|---|---|
| `prep_vitaldb.py` | Downloads VitalDB cases and resamples the monitor tracks to a 60-s grid |
| `data.py` | Loaders for the eICU demo, MIMIC-IV demo and VitalDB; NEWS2 scoring; urgent-state onsets |
| `radio.py` | BLE (nRF52840) and LoRa (SX126x, SF9, EU868 duty cycle) update-energy models |
| `sim.py` | Numba-compiled minute-by-minute replay of all policies |
| `model.py` | TCN forecaster, int8 fake quantisation, prior-shift correction |
| `train.py` | Grouped splits and training |
| `policies.py` | Policy families, risk weights, metric summaries |
| `run_forecaster.py` | Stage 1: streams, splits, five-seed training, int8 emulation, forecasts |
| `run_policies.py` | Stage 2: parameter sweeps of every policy on validation and test splits |
| `run_analysis.py` | Stage 3: validation-based selection, test runs, paired statistics, V sweep |
| `run_extra.py` | Stage 3b: sensitivity, subgroups, calibration, update triggers |
| `run_horizon.py` | Stage 3c: forecast horizons of 15, 30 and 60 minutes |
| `figures.py`, `make_figures.py` | Stage 4: grayscale figures |
| `results_summary.json`, `extra.json`, `horizon.json`, `cohorts.json`, `forecaster.json` | Numerical results reported in the paper |

## Data

* eICU Collaborative Research Database demo v2.0.1 (PhysioNet, Open Database License): `vitalPeriodic`, `vitalAperiodic`, `nurseCharting`, `patient`.
* MIMIC-IV clinical database demo v2.2 (PhysioNet, Open Database License): `icu/chartevents`, `icu/d_items`, `icu/icustays`, `hosp/patients`, `hosp/admissions`.
* VitalDB v1.0.0 (CC BY 4.0): `clinical_data.csv`, `track_names.csv` and the `.vital` case files.

Place the files under one cache folder:

```
<cache>/eicu/      vitalPeriodic.csv.gz  vitalAperiodic.csv.gz  nurseCharting.csv.gz  patient.csv.gz
<cache>/mimic/     chartevents.csv.gz  d_items.csv.gz  icustays.csv.gz  patients.csv.gz  admissions.csv.gz
<cache>/vdb/       clinical_data.csv  track_names.csv
```

## Run

```
pip install -r requirements.txt
python prep_vitaldb.py <cache> 8 520        # VitalDB: all spinal/sedation cases + 520 random general-anaesthesia cases
python run_forecaster.py <cache> out 10     # ~10 min on CPU
python run_policies.py   <cache> out
python run_analysis.py   <cache> out
python run_extra.py      <cache> out
python run_horizon.py    <cache> out
python make_figures.py   <cache> out
```

All seeds are fixed. Operating points are chosen on validation data only; MIMIC-IV demo is an external test cohort.

## Notes

* The int8 deployment is emulated (fake quantisation); latency and energy of inference are analytical estimates.
* Only the public demonstration subsets of eICU and MIMIC-IV are used.

## License

MIT
