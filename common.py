"""Shared data definitions so every notebook builds labels and splits the same way."""
import os, ast, time
import numpy as np
import pandas as pd
import requests

DATA_DIR = os.path.join("data", "ptb-xl")
BASE_URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"
SPLIT_FILE = os.path.join("data", "splits.csv")
RESULTS_DIR = "results"

SUPER, ABN = ["NORM", "MI", "STTC", "CD", "HYP"], ["MI", "STTC", "CD", "HYP"]
SPLITS = ["dev", "test"]          # dev = 85% used for 5-fold cross-validation, test = 15% held out
N_FOLDS = 5
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_SETS = {"A_12lead": LEADS, "B_limb": LEADS[:6], "C_leadI": ["I"]}
CONFIGS = list(LEAD_SETS)


def fetch_ptbxl(rel_paths, data_dir=DATA_DIR, retries=5):
    """Download individual PTB-XL files (paths relative to the dataset root) that aren't on disk yet.
    Lets a fresh Colab runtime get just the label CSVs or a single record without the full 1.6 GB."""
    for rel in rel_paths:
        dest = os.path.join(data_dir, rel)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        for attempt in range(retries):
            try:
                r = requests.get(BASE_URL + rel, timeout=(10, 30))
                r.raise_for_status()
                with open(dest + ".part", "wb") as fh:
                    fh.write(r.content)
                os.replace(dest + ".part", dest)
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)


def load_labels(data_dir=DATA_DIR):
    """One row per usable recording (indexed by ecg_id): patient_id, filename_lr, scp_codes,
    the 5 superclass columns, `abnormal`, `split` ("dev"/"test") and `fold` (0-4 for dev, -1 for test),
    both from data/splits.csv."""
    fetch_ptbxl(["ptbxl_database.csv", "scp_statements.csv"], data_dir)
    db = pd.read_csv(os.path.join(data_dir, "ptbxl_database.csv"), index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(os.path.join(data_dir, "scp_statements.csv"), index_col=0)
    diag_map = scp.loc[scp.diagnostic == 1, "diagnostic_class"].to_dict()
    supers = db.scp_codes.apply(lambda codes: {diag_map[c] for c in codes if c in diag_map})
    for c in SUPER:
        db[c] = supers.apply(lambda s: int(c in s))
    db["abnormal"] = (db[ABN].sum(axis=1) > 0).astype(int)
    df = db.loc[db[SUPER].sum(axis=1) > 0].copy()

    assert os.path.exists(SPLIT_FILE), "data/splits.csv missing: run 02_baselines.ipynb first"
    sp = pd.read_csv(SPLIT_FILE, index_col="ecg_id").loc[df.index]
    df["split"], df["fold"] = sp["split"], sp["fold"]
    return df


def load_predictions(name, df):
    """Load results/<name>.npz and align it to df's row order. Returns (p, p_folds):
      p        Series: for dev recordings the out-of-fold prediction (from the one fold model that did not
               train on it); for test recordings the average of the 5 fold models.
      p_folds  DataFrame (recordings x 5): each fold model's own prediction for every recording."""
    z = np.load(os.path.join(RESULTS_DIR, f"{name}.npz"), allow_pickle=False)
    idx = pd.Index(z["ecg_id"])
    assert (pd.Series(z["fold"], index=idx).loc[df.index] == df.fold).all(), \
        f"{name}: folds in predictions file do not match data/splits.csv"
    p = pd.Series(z["p"], index=idx).loc[df.index]
    p_folds = pd.DataFrame(z["p_folds"], index=idx).loc[df.index]
    return p, p_folds


def save_predictions(name, df, p_folds, **extra):
    """Save each fold model's predictions for every recording (array recordings x 5) and the combined
    `p` (out-of-fold on dev, average of the 5 fold models on test) to results/<name>.npz. Returns p."""
    p_folds = np.asarray(p_folds, dtype=np.float64)
    fold = df.fold.values
    p = p_folds.mean(axis=1)
    dev = np.flatnonzero(fold >= 0)
    p[dev] = p_folds[dev, fold[dev]]
    path = os.path.join(RESULTS_DIR, f"{name}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, ecg_id=df.index.values, split=df.split.values.astype(str), fold=fold,
             y=df.abnormal.values, p=p, p_folds=p_folds, **extra)
    return p
