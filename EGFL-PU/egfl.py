# -*- coding: utf-8 -*-
"""Data, folds, observation weights and the EGFL predictors."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path(__file__).resolve().parent / "data"

LABELS = ["acid_tolerance", "bile_tolerance", "adhesion",
          "antimicrobial", "immune_modulation"]
WIDTH = {"probiosml": 1072, "core": 7999}
K_FOLDS, REPEATS = 3, 10
THRESHOLD = 0.5


@dataclass(frozen=True)
class Model:
    """One phenotype-specific predictor and its training settings."""
    view: str
    feats: str
    model: str
    hidden: int = 128
    n_seeds: int = 3
    trees: int = 500
    min_leaf: int = 6
    max_features: float = 0.6
    rf_jobs: int = 4
    dropout: float = 0.3
    lr: float = 0.05
    epochs: int = 300


MODELS = {
    "acid_tolerance": Model("probiosml", "presence", "rf"),
    "bile_tolerance": Model("probiosml", "presence", "rf"),
    "adhesion": Model("probiosml", "soft", "rf"),
    "antimicrobial": Model("probiosml", "presence", "mlp",
                           hidden=128, n_seeds=3),
    "immune_modulation": Model("probiosml", "presence", "fusionm",
                               hidden=512, n_seeds=8),
}

MODEL_NAMES = {"rf": "RF", "mlp": "MLP", "fusionm": "RF-MLP fusion"}
FEATURE_NAMES = {"presence": "ProbioSML presence", "soft": "ProbioSML soft"}


# ----------------------------------------------------------------------- data
def load_data(view="probiosml", soft=False):
    f = DATA / ("X_core_soft_v1_2_654.npz" if soft else
                "X_core_presence_v1_2_654.npz")
    X = sparse.load_npz(f).tocsr()[:, : WIDTH[view]].toarray().astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.load(DATA / "y_v1_2_654.npy").astype(int)          # (654, 5)
    known = np.load(DATA / "label_mask_v1_2_654.npy").astype(bool)
    _grp = np.loadtxt(DATA / "v1_2_loss_eligible_group_assignments_654.csv",
                      delimiter=",", skiprows=1, usecols=(4, 12), dtype=str)
    groups = _grp[:, 1]
    tiers = np.loadtxt(DATA / "evidence_tier_v1_2_654.csv", delimiter=",",
                       skiprows=1, usecols=(3,), dtype=str)
    return X, y, known, groups, tiers


# -------------------------------------------------------------------- splits
def grouped_folds(groups, k, repeats, seed0, y, known):
    """Stratified group K-fold x repeats: a biological group never straddles
    folds and each fold keeps a class ratio close to the labelled population.
    Unlabelled rows follow the fold of their group."""
    idx_known = np.where(known)[0]
    y_bin = (y[idx_known] > 0.5).astype(int)
    g_known = groups[idx_known]
    folds = []
    for r in range(repeats):
        seed = seed0 + r
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        fold_of_row = np.full(len(groups), -1, dtype=int)
        group_fold = {}
        for j, (_, te) in enumerate(sgkf.split(np.zeros((len(idx_known), 1)),
                                               y_bin, g_known)):
            for i in te:
                fold_of_row[idx_known[i]] = j
                group_fold[g_known[i]] = j
        counts = np.bincount(fold_of_row[fold_of_row >= 0], minlength=k)
        for i in np.where(~known)[0]:
            g = groups[i]
            if g in group_fold:
                fold_of_row[i] = group_fold[g]
            else:
                j = int(np.argmin(counts))
                fold_of_row[i] = j
                counts[j] += 1
        for j in range(k):
            folds.append({"repeat": r + 1, "fold": j,
                          "train": np.where(fold_of_row != j)[0],
                          "test": np.where(fold_of_row == j)[0],
                          "seed": int(seed)})
    return folds


# ------------------------------------------------------------------- weights
def fold_weights(train_idx, y, known, groups, tiers, label_idx):
    """class balance x inverse group size x tier weight (A=1.0, B=0.5)."""
    yv = y[train_idx, label_idx]
    kn = known[train_idx, label_idx]
    keep = kn
    idx = train_idx[keep]
    yv = yv[keep]
    g = groups[idx]
    t = tiers[idx]
    n = len(idx)
    w = np.ones(n, dtype=np.float32)
    for c in (0, 1):
        k = max(1, int((yv == c).sum()))
        w[yv == c] = n / (2.0 * k)
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    w *= 1.0 / cnt[inv]
    w *= np.where(t == "A_HIGH_CONFIDENCE", 1.0, 0.5).astype(np.float32)
    return idx, yv.astype(np.float32), w


# --------------------------------------------------------------- batch assembly
def pad_batch(X, idx_list, y_list=None, w_list=None):
    K = len(idx_list)
    N = max(len(i) for i in idx_list)
    D = X.shape[1]
    Xb = torch.zeros(K, N, D)
    yb = torch.zeros(K, N)
    wb = torch.zeros(K, N)
    mb = torch.zeros(K, N)
    for k, idx in enumerate(idx_list):
        n = len(idx)
        Xb[k, :n] = torch.from_numpy(X[idx])
        mb[k, :n] = 1.0
        if y_list is not None:
            yb[k, :n] = torch.from_numpy(y_list[k])
        if w_list is not None:
            wb[k, :n] = torch.from_numpy(w_list[k])
    return Xb, yb, wb, mb


def maxabs_per_fold(Xb, mb):
    return (Xb.abs() * mb.unsqueeze(-1)).amax(dim=1).clamp_min(1e-12)


# -------------------------------------------------------------------- models
def train_lr(Xn, y, w, m, *, steps, lr, wd):
    K, N, D = Xn.shape
    W = torch.zeros(K, D, device=Xn.device, requires_grad=True)
    b = torch.zeros(K, 1, device=Xn.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    wsum = (w * m).sum().clamp_min(1.0)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        lg = (Xn * W.unsqueeze(1)).sum(-1) + b
        loss = (F.binary_cross_entropy_with_logits(lg, y, reduction="none")
                * w * m).sum() / wsum
        loss.backward()
        opt.step()
    return W, b


class GroupedMLP(torch.nn.Module):
    def __init__(self, K, D, h1=128, h2=64, dev="cuda", dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.W1 = torch.nn.Parameter(torch.zeros(K, D, h1, device=dev))
        self.b1 = torch.nn.Parameter(torch.zeros(K, 1, h1, device=dev))
        self.W2 = torch.nn.Parameter(torch.zeros(K, h1, h2, device=dev))
        self.b2 = torch.nn.Parameter(torch.zeros(K, 1, h2, device=dev))
        self.W3 = torch.nn.Parameter(torch.zeros(K, h2, 1, device=dev))
        self.b3 = torch.nn.Parameter(torch.zeros(K, 1, 1, device=dev))
        for W in (self.W1, self.W2, self.W3):
            torch.nn.init.kaiming_uniform_(W, a=5 ** 0.5)

    def forward(self, X):
        h = F.gelu(torch.einsum("knd,kdh->knh", X, self.W1) + self.b1)
        if self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.gelu(torch.einsum("knh,khl->knl", h, self.W2) + self.b2)
        if self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        return torch.einsum("knl,klm->knm", h, self.W3).squeeze(-1) + self.b3.squeeze(-1)


def train_mlp(Xn, y, w, m, *, epochs, lr, wd, h1=128, h2=64, dropout=0.0):
    K, N, D = Xn.shape
    net = GroupedMLP(K, D, h1, h2, dev=str(Xn.device), dropout=dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    wsum = (w * m).sum().clamp_min(1.0)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        lg = net(Xn)
        loss = (F.binary_cross_entropy_with_logits(lg, y, reduction="none")
                * w * m).sum() / wsum
        loss.backward()
        opt.step()
    return net


# ---------------------------------------------------------------- predictors
def rf_fit_predict(Xtr, ytr, wtr, Xte, cfg, seed):
    mf = cfg.max_features
    if mf not in ("sqrt", "log2"):
        mf = float(mf)
    clf = RandomForestClassifier(n_estimators=cfg.trees, max_features=mf,
                                 min_samples_leaf=cfg.min_leaf,
                                 n_jobs=cfg.rf_jobs, class_weight=None,
                                 random_state=seed)
    clf.fit(Xtr, ytr.astype(int), sample_weight=wtr)
    if len(clf.classes_) == 1:                      # degraded fold: all one class
        return np.full(len(Xte), float(clf.classes_[0]))
    return clf.predict_proba(Xte)[:, 1]


def mlp_fit_predict(Xtr, ytr, wtr, Xte, cfg, seed, dev, hidden=128):
    tr = torch.from_numpy(Xtr).to(dev).unsqueeze(0)
    yb = torch.from_numpy(ytr.astype(np.float32)).to(dev).unsqueeze(0)
    wb = torch.from_numpy(wtr.astype(np.float32)).to(dev).unsqueeze(0)
    mb = torch.ones_like(yb)
    sc = maxabs_per_fold(tr, mb)
    Xn = tr / sc.unsqueeze(1)
    torch.manual_seed(seed)
    net = train_mlp(Xn, yb, wb, mb, epochs=cfg.epochs, lr=cfg.lr, wd=1e-3,
                    h1=hidden, h2=max(8, hidden // 2), dropout=cfg.dropout)
    te = (torch.from_numpy(Xte).to(dev).unsqueeze(0) / sc.unsqueeze(1))
    with torch.no_grad():
        return torch.sigmoid(net(te))[0].cpu().numpy()


def predict(model, X, idx, yv, wv, Xte, cfg, seed, dev, hidden, n_seeds):
    """Probability of the positive class for the rows of ``Xte``.

    seed scheme: RF ``seed``; MLP ``seed + 7 s``; in the fusion the RF uses
    ``seed`` and MLP member ``s`` uses ``seed + 500 + 7 s``.
    """
    if model == "rf":
        return rf_fit_predict(X[idx], yv, wv, Xte, cfg, seed)
    if model == "mlp":
        return np.mean([mlp_fit_predict(X[idx], yv, wv, Xte, cfg, seed + 7 * s,
                                        dev, hidden=hidden)
                        for s in range(n_seeds)], axis=0)
    if model == "fusionm":
        pr = rf_fit_predict(X[idx], yv, wv, Xte, cfg, seed)
        pm = np.mean([mlp_fit_predict(X[idx], yv, wv, Xte, cfg,
                                      seed + 500 + 7 * s, dev, hidden=hidden)
                      for s in range(n_seeds)], axis=0)
        return 0.5 * (pr + pm)
    raise ValueError(model)


# --------------------------------------------------------------- evaluation
def evaluate(label, dev, augment=None):
    """3x10 stratified group cross-validation for one phenotype.

    Returns the balanced accuracy of every accepted fold (test rows: labelled
    A-tier observations of the test group). ``augment`` receives the training
    rows of each fold and may replace them before fitting.
    """
    cfg = MODELS[label]
    li = LABELS.index(label)
    X, y_all, known, groups, tiers = load_data(cfg.view, soft=(cfg.feats == "soft"))
    y = y_all[:, li].astype(np.float32)
    kn = known[:, li]
    folds = grouped_folds(groups, k=K_FOLDS, repeats=REPEATS, seed0=0, y=y, known=kn)
    bas = []
    for k, f in enumerate(folds):
        idx, yv, wv = fold_weights(f["train"], y_all, known, groups, tiers, li)
        te = f["test"]
        te = te[kn[te] & (tiers[te] == "A_HIGH_CONFIDENCE")]
        if len(te) == 0 or len(np.unique(y[te])) < 2:
            continue
        if augment is not None:
            idx, yv, wv = augment(X, f, idx, yv, wv, known, groups, li, dev, cfg, k)
        p = predict(cfg.model, X, idx, yv, wv, X[te], cfg, 1000 + k, dev,
                    cfg.hidden, cfg.n_seeds)
        yt = y[te].astype(int)
        bas.append(balanced_accuracy_score(yt, (p >= THRESHOLD).astype(int)))
    return np.asarray(bas, dtype=float)
