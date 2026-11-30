"""Train the 1D ResNet with 5-fold cross-validation on the dev set (Phases 3 and 4).

    python train_cnn.py tune    # config A only: every candidate setting x 5 folds, pick the best by CV AUROC
    python train_cnn.py final   # configs B and C with the frozen setting (A reuses the winning tuning runs)
    python train_cnn.py all     # both, in order

A fold whose checkpoint already exists is loaded instead of retrained, so an interrupted run can resume.
Outputs:
    models/[tune/<candidate>/]cnn_<cfg>_fold<k>.pt   best weights of each fold model (+ _stats.npz: lead mean/sd)
    results/cnn_<cfg>.npz                           predictions, same format as the baselines (common.save_predictions)
    results/cnn_history_<cfg>.csv                   per-epoch training curves of every fold
    results/cnn_tuning.csv                          CV AUROC of every candidate on config A
"""
import cnn  # torch first (Windows DLL load order)
import os, sys, json, shutil, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from common import load_labels, save_predictions, CONFIGS, N_FOLDS, RESULTS_DIR

torch.set_num_threads(int(os.environ.get("CNN_THREADS", "8")))
TUNE_CFG = "A_12lead"
CANDIDATES = {                      # changes relative to cnn.BASE_HP
    "lr1e-3":          {},
    "lr1e-3_drop0.3":  {"dropout": 0.3},
    "lr3e-3":          {"lr": 3e-3},
}
os.makedirs("logs", exist_ok=True)
LOG = open(os.path.join("logs", "train_cnn.log"), "a", encoding="utf-8")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def run_cv(df, X, cfg, hp, tag):
    """All 5 folds for one config and one setting. Returns (p_folds, history, fold AUROCs)."""
    Y = df[cnn.TARGETS].values.astype(np.float32)
    fold = df.fold.values
    p_folds, hists, aucs = np.zeros((len(df), N_FOLDS)), [], []
    for k in range(N_FOLDS):
        tr, va = np.flatnonzero((fold >= 0) & (fold != k)), np.flatnonzero(fold == k)
        path, spath = cnn.ckpt_path(cfg, k, tag), cnn.fold_stats_path(cfg, k, tag)
        hpath = path.replace(".pt", "_history.csv")
        mu, sd = cnn.lead_stats(X, tr)                  # normalization from this fold's training rows only
        Xc = cnn.to_model_input(X, cfg, mu, sd)
        if os.path.exists(path):
            log(f"  {cfg} [{tag or 'final'}] fold {k}: loading existing checkpoint")
            model, _ = cnn.load_fold_model(path, Xc.shape[1])
            hist = pd.read_csv(hpath)
        else:
            log(f"  {cfg} [{tag or 'final'}] fold {k}: training on {len(tr):,}, early stopping on {len(va):,}")
            model, hist = cnn.train_one_fold(Xc, Y, tr, va, hp, seed=k, ckpt_path=path, log=log)
            hist.to_csv(hpath, index=False)
            np.savez(spath, mu=mu, sd=sd)
        p_folds[:, k] = cnn.predict(model, Xc)
        aucs.append(roc_auc_score(Y[va, 0], p_folds[va, k]))
        hists.append(hist.assign(fold=k))
        log(f"  {cfg} [{tag or 'final'}] fold {k}: held-out AUROC {aucs[-1]:.4f}  "
            f"(best epoch {int(hist.loc[hist.val_auroc.idxmax(), 'epoch'])})")
        del Xc
    return p_folds, pd.concat(hists, ignore_index=True), aucs


def tune(df, X):
    rows = []
    for name, change in CANDIDATES.items():
        hp = {**cnn.BASE_HP, **change}
        log(f"TUNING candidate {name}: {change or 'base settings'}")
        p_folds, hist, aucs = run_cv(df, X, TUNE_CFG, hp, os.path.join("tune", name))
        save_predictions(f"tuning/cnn_{TUNE_CFG}_{name}", df, p_folds, hp=json.dumps(hp))
        hist.to_csv(os.path.join(RESULTS_DIR, "tuning", f"cnn_history_{TUNE_CFG}_{name}.csv"), index=False)
        rows.append({"candidate": name, "change": json.dumps(change), "cv_auroc_mean": np.mean(aucs),
                     "cv_auroc_sd": np.std(aucs, ddof=1), **{f"fold{k}": a for k, a in enumerate(aucs)},
                     "mean_best_epoch": hist.loc[hist.groupby("fold").val_auroc.idxmax(), "epoch"].mean()})
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "cnn_tuning.csv"), index=False)
    res = pd.DataFrame(rows)
    best = res.loc[res.cv_auroc_mean.idxmax(), "candidate"]
    log(f"TUNING done. Best candidate by mean CV AUROC: {best}\n{res.round(4).to_string()}")

    # config A's final runs are the winning candidate's runs: copy them instead of retraining
    for k in range(N_FOLDS):
        src = cnn.ckpt_path(TUNE_CFG, k, os.path.join("tune", best))
        for suffix in ["", "_stats.npz", "_history.csv"]:
            s = src if not suffix else src.replace(".pt", suffix)
            d = cnn.ckpt_path(TUNE_CFG, k) if not suffix else cnn.ckpt_path(TUNE_CFG, k).replace(".pt", suffix)
            os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copyfile(s, d)
    with open(MODEL_HP_FILE, "w") as fh:
        json.dump({"candidate": best, "hp": {**cnn.BASE_HP, **CANDIDATES[best]}}, fh, indent=2)
    return best


MODEL_HP_FILE = os.path.join(RESULTS_DIR, "cnn_final_hp.json")


def final(df, X):
    with open(MODEL_HP_FILE) as fh:
        hp = json.load(fh)["hp"]
    hp["widths"] = tuple(hp["widths"])
    log(f"FINAL settings (frozen from tuning on {TUNE_CFG}): {hp}")
    for cfg in CONFIGS:
        p_folds, hist, aucs = run_cv(df, X, cfg, hp, "")
        save_predictions(f"cnn_{cfg}", df, p_folds, hp=json.dumps(hp))
        hist.to_csv(os.path.join(RESULTS_DIR, f"cnn_history_{cfg}.csv"), index=False)
        log(f"{cfg}: CV AUROC {np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f}  folds {np.round(aucs, 4).tolist()}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(os.path.join(RESULTS_DIR, "tuning"), exist_ok=True)
    df = load_labels()
    X = cnn.load_waveforms(df)
    log(f"=== train_cnn.py {what}: {len(df):,} recordings, waveforms {X.shape}, threads {torch.get_num_threads()}")
    if what in ("tune", "all"):
        tune(df, X)
    if what in ("final", "all"):
        final(df, X)
    log("=== done")
