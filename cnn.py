"""1D ResNet for 10-second PTB-XL ECGs, plus the cross-validated training loop.

Shared by train_cnn.py (runs every fold), 04_cnn.ipynb (shows the model and the training curves),
06_noise.ipynb and 07_error_analysis.ipynb (reload the trained fold models).
Import this module before sklearn/scipy: on Windows, torch fails to load (WinError 1114) otherwise.
"""
import os, json, time, random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DATA_DIR, LEADS, LEAD_SETS, SUPER

TARGETS = ["abnormal"] + SUPER          # 6 outputs; only output 0 (abnormal) is evaluated
MODEL_DIR = "models"

# Base training settings: the starting point for tuning in train_cnn.py. The winning settings (this plus
# dropout 0.3, chosen by 5-fold CV on config A, then frozen for B and C) are in results/cnn_final_hp.json.
BASE_HP = dict(widths=(32, 64, 96, 128), stem_kernel=15, kernel=7, dropout=0.0,
               lr=1e-3, batch=128, max_epochs=30, patience=5, lr_patience=2)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ---------------------------------------------------------------- data
def load_waveforms(df):
    """Raw waveforms (mV) for the recordings in df, in df's row order: float32 array (n, 1000, 12).
    Reads the cache data/ptb-xl/X100_float32.npy built by Checkpoint1_PTBXL.ipynb (all 21,799 recordings,
    in ptbxl_database.csv order)."""
    all_ids = pd.read_csv(os.path.join(DATA_DIR, "ptbxl_database.csv"), usecols=["ecg_id"]).ecg_id
    row = pd.Series(np.arange(len(all_ids)), index=all_ids.values)
    X_all = np.load(os.path.join(DATA_DIR, "X100_float32.npy"), mmap_mode="r")
    return np.asarray(X_all[row.loc[df.index].values])


def lead_stats(X, train_rows):
    """Per-lead mean and standard deviation over the training recordings only."""
    Xt = X[train_rows]
    mu = Xt.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd = Xt.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    return mu, sd


def to_model_input(X, cfg, mu, sd):
    """(n, 1000, 12) raw mV -> (n, C, 1000) standardized float32, C = number of leads in the config."""
    k = [LEADS.index(l) for l in LEAD_SETS[cfg]]
    return np.ascontiguousarray(((X[:, :, k] - mu[k]) / sd[k]).transpose(0, 2, 1), dtype=np.float32)


class ECGDataset(torch.utils.data.Dataset):
    """Standardized waveform (C x 1000) and the 6-value target [abnormal, NORM, MI, STTC, CD, HYP]."""
    def __init__(self, X, Y):
        self.X, self.Y = torch.from_numpy(X), torch.from_numpy(np.asarray(Y, dtype=np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


# ---------------------------------------------------------------- model
class ResBlock(nn.Module):
    """Two convolutions with a skip connection; the first halves the time length (stride 2)."""
    def __init__(self, c_in, c_out, kernel, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=2, padding=kernel // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=kernel // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=2, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(self.drop(h)))
        return torch.relu(h + self.skip(x))


class ResNet1d(nn.Module):
    """Stem conv (wide kernel, stride 2) -> 4 residual stages (channels widen, time halves)
    -> global average pooling -> linear layer with 6 outputs (logits)."""
    def __init__(self, c_in, widths=(32, 64, 96, 128), stem_kernel=15, kernel=7, dropout=0.0, n_out=6, **_):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c_in, widths[0], stem_kernel, stride=2, padding=stem_kernel // 2,
                                            bias=False), nn.BatchNorm1d(widths[0]), nn.ReLU())
        stages, prev = [], widths[0]
        for w in widths:
            stages.append(ResBlock(prev, w, kernel, dropout)); prev = w
        self.stages = nn.Sequential(*stages)
        self.head = nn.Linear(prev, n_out)

    def forward(self, x):
        return self.head(self.stages(self.stem(x)).mean(dim=-1))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict(model, X, batch=512):
    """P(abnormal) for standardized inputs X (n, C, 1000)."""
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))[:, 0]) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy().astype(np.float64)


# ---------------------------------------------------------------- training
def train_one_fold(Xc, Y, train_rows, val_rows, hp, seed, ckpt_path=None, log=print):
    """Train on train_rows, early-stop on the held-out fold (val_rows) by AUROC of the abnormal output.
    Returns (model with the best weights, history DataFrame)."""
    set_seed(seed)
    model = ResNet1d(Xc.shape[1], **hp)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=hp["lr_patience"])
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(ECGDataset(Xc[train_rows], Y[train_rows]), batch_size=hp["batch"],
                                         shuffle=True, drop_last=True, generator=g)
    Xv, yv = Xc[val_rows], Y[val_rows, 0]
    Yv = torch.from_numpy(Y[val_rows].astype(np.float32))

    best_auc, best_state, best_epoch, hist, wait = -1, None, 0, [], 0
    for epoch in range(1, hp["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb); n += len(xb)
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(torch.from_numpy(Xv[i:i + 512])) for i in range(0, len(Xv), 512)])
            val_loss = loss_fn(logits, Yv).item()
        auc = roc_auc_score(yv, torch.sigmoid(logits[:, 0]).numpy())
        hist.append({"epoch": epoch, "train_loss": tot / n, "val_loss": val_loss, "val_auroc": auc,
                     "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        log(f"    epoch {epoch:2d}  train loss {tot / n:.4f}  val loss {val_loss:.4f}  val AUROC {auc:.4f}  "
            f"lr {opt.param_groups[0]['lr']:.0e}  ({time.time() - t0:.0f}s)")
        sched.step(auc)
        if auc > best_auc:
            best_auc, best_epoch, wait = auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({"state_dict": best_state, "hp": hp, "best_epoch": best_epoch, "val_auroc": best_auc}, ckpt_path)
    return model, pd.DataFrame(hist)


def load_fold_model(ckpt_path, c_in):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ResNet1d(c_in, **ck["hp"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def ckpt_path(cfg, fold, tag=""):
    return os.path.join(MODEL_DIR, tag, f"cnn_{cfg}_fold{fold}.pt")


def fold_stats_path(cfg, fold, tag=""):
    return os.path.join(MODEL_DIR, tag, f"cnn_{cfg}_fold{fold}_stats.npz")


def load_cv_models(cfg, n_folds=5, tag=""):
    """The 5 trained fold models of a config, each with the lead mean/sd of its own training folds."""
    out = []
    for k in range(n_folds):
        st = np.load(fold_stats_path(cfg, k, tag))
        model, _ = load_fold_model(ckpt_path(cfg, k, tag), len(LEAD_SETS[cfg]))
        out.append((model, st["mu"], st["sd"]))
    return out


def predict_ensemble(models, X_raw, cfg):
    """Average P(abnormal) of the fold models for raw (n, 1000, 12) waveforms in mV.
    Each fold model standardizes with its own training statistics. Returns (mean, per-fold array)."""
    pf = np.column_stack([predict(m, to_model_input(X_raw, cfg, mu, sd)) for m, mu, sd in models])
    return pf.mean(axis=1), pf
