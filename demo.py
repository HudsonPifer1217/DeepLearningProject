"""Live demo: score one test ECG with the trained CNNs for all three lead sets.

    python demo.py            # the inferior MI example from 07_error_analysis (ecg_id 21691)
    python demo.py 12345      # any other test ecg_id
    python demo.py random     # a random test recording

Loads the 5 fold models per lead set from models/, averages their P(abnormal), and compares it with
the cutoff for 95% specificity (set on out-of-fold dev predictions). Uses the waveform cache from
Checkpoint1_PTBXL.ipynb if it exists; otherwise (e.g. a fresh Colab runtime) downloads just this one
recording. Runs in a few seconds on a CPU.
"""
import os, sys
import cnn                                   # import torch before sklearn/scipy (Windows DLL order)
import numpy as np
import wfdb
from common import load_labels, load_predictions, fetch_ptbxl, DATA_DIR, LEADS, LEAD_SETS, SUPER
from evaluate import cutoff_at_specificity

df = load_labels()
test = df[df.fold < 0]
arg = sys.argv[1] if len(sys.argv) > 1 else "21691"
ecg_id = int(np.random.default_rng().choice(test.index)) if arg == "random" else int(arg)
assert ecg_id in test.index, f"{ecg_id} is not a test recording"
row = test.loc[ecg_id]

print(f"\nTest recording {ecg_id}: patient age {row.age:.0f}, {'male' if row.sex == 0 else 'female'}")
print(f"Cardiologist labels: {', '.join(c for c in SUPER if row[c]) }  ->  truth: "
      f"{'ABNORMAL' if row.abnormal else 'normal'}")
print(f"SCP codes: {row.scp_codes}\n")

if os.path.exists(os.path.join(DATA_DIR, "X100_float32.npy")):
    X = cnn.load_waveforms(test.loc[[ecg_id]])            # raw mV, (1, 1000, 12)
else:                                                     # fresh Colab runtime: download just this record
    rec = row.filename_lr
    fetch_ptbxl([rec + ".hea", rec + ".dat"])
    sig, meta = wfdb.rdsamp(os.path.join(DATA_DIR, rec))
    assert [n.upper() for n in meta["sig_name"]] == LEADS
    X = sig.astype(np.float32)[None]
dev = (df.fold >= 0).values
print(f"{'lead set':<12}{'leads':>6}{'P(abnormal)':>14}{'cutoff':>9}   decision")
for cfg, leads in LEAD_SETS.items():
    p_saved, _ = load_predictions(f"cnn_{cfg}", df)
    cutoff = cutoff_at_specificity(df.abnormal.values[dev], p_saved.values[dev])
    p, per_fold = cnn.predict_ensemble(cnn.load_cv_models(cfg), X, cfg)
    flag = "ABNORMAL" if p[0] > cutoff else "normal"
    ok = "correct" if (p[0] > cutoff) == bool(row.abnormal) else "WRONG"
    print(f"{cfg:<12}{len(leads):>6}{p[0]:>14.3f}{cutoff:>9.3f}   {flag:<9} ({ok})"
          f"   folds: {' '.join(f'{v:.2f}' for v in per_fold[0])}")
