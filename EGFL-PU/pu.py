# -*- coding: utf-8 -*-
"""Two-stage spy-based positive-unlabeled learning and the paired statistics."""
from __future__ import annotations

import numpy as np
import torch

import egfl

GAMMA = 0.25                              # weight factor of a mined negative
STAGE1_SEED = 0
BOOTSTRAP_B, BOOTSTRAP_SEED = 20_000, 20261120

# spy fraction rho and spy-score quantile q (percent) of each phenotype
PU_PARAMS = {
    "acid_tolerance": (0.10, 8.0),
    "bile_tolerance": (0.275, 11.0),
    "adhesion": (0.07, 0.1),
    "antimicrobial": (0.125, 25.0),
    "immune_modulation": (0.14, 0.25),
}


def mine_reliable_negatives(X, fold, train_idx, y_tr, w_tr, known, groups,
                            label_idx, dev, cfg, spy_frac, tau_pct):
    """Return the training rows of one fold with reliable negatives appended.

    Stage 1: a share ``spy_frac`` of the training positives is labelled 0 as
    spies, a linear scorer is fitted on the training rows, and the unlabelled
    strains scoring below the ``tau_pct`` percentile of the spy scores become
    reliable negatives (label 0, weight gamma * c_neg / group size).
    """
    Xb, yb, wb, mb = egfl.pad_batch(X, [train_idx], [y_tr], [w_tr])
    Xb, yb, wb, mb = Xb.to(dev), yb.to(dev), wb.to(dev), mb.to(dev)
    sc = egfl.maxabs_per_fold(Xb, mb)
    Xn = Xb / sc.unsqueeze(1)
    K, N = yb.shape

    G = torch.Generator(device=dev).manual_seed(STAGE1_SEED)
    spy = torch.zeros(K, N, device=dev)
    for k in range(K):
        pos = torch.nonzero(yb[k] > 0.5, as_tuple=False).squeeze(-1)
        if len(pos) < 2:
            continue
        n_spy = max(1, int(round(spy_frac * len(pos))))
        pick = torch.randperm(len(pos), generator=G, device=dev)[:n_spy]
        spy[k, pos[pick]] = 1.0

    W, b = egfl.train_lr(Xn, yb * (1.0 - spy), wb, mb, steps=cfg.epochs,
                         lr=cfg.lr, wd=0.0)
    with torch.no_grad():
        s_known = torch.sigmoid((Xn * W.unsqueeze(1)).sum(-1) + b)
    del Xn, Xb

    tr = np.asarray(train_idx)
    yv = np.asarray(y_tr)
    wv = np.asarray(w_tr)
    te = np.asarray(fold["test"])
    test_groups = set(groups[te].tolist())
    trset, teset = set(tr.tolist()), set(te.tolist())
    pool = np.array([i for i in range(X.shape[0])
                     if not known[i, label_idx] and i not in trset
                     and i not in teset and groups[i] not in test_groups],
                    dtype=np.int64)
    if len(pool):
        Zp = torch.from_numpy(X[pool]).to(dev) / sc[0]
        with torch.no_grad():
            s_pool = torch.sigmoid((Zp * W[0]).sum(-1) + b[0, 0])
    else:
        s_pool = torch.zeros(0, device=dev)
    sm = spy[0] > 0.5
    spy_scores = s_known[0][sm].detach().clone()

    if len(pool):
        if spy_scores.numel():
            tau = torch.quantile(spy_scores, tau_pct / 100.0)
        else:
            tau = torch.tensor(0.5, device=s_pool.device)
        rn = pool[(s_pool < tau).cpu().numpy()]
    else:
        rn = np.zeros(0, dtype=np.int64)
    new_idx = np.concatenate([tr, rn])
    new_y = np.concatenate([yv, np.zeros(len(rn), dtype=np.float32)])
    if len(rn) == 0:
        return new_idx, new_y, wv
    g_all = np.concatenate([groups[tr], groups[rn]])
    _, inv, gcnt = np.unique(g_all, return_inverse=True, return_counts=True)
    gsize = gcnt[inv].astype(np.float32)
    n_known = len(yv)
    n_neg = max(1, int((yv <= 0.5).sum()))
    c_neg = n_known / (2.0 * n_neg)
    w_rn = GAMMA * c_neg / gsize[len(tr):]
    w_new = np.concatenate([wv, w_rn.astype(np.float32)])
    return new_idx, new_y, w_new


def bootstrap(deltas, rng):
    """Percentile-bootstrap 95% CI of the mean and P(mean > 0)."""
    n = len(deltas)
    idx = rng.integers(0, n, size=(BOOTSTRAP_B, n))
    means = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi), float((means > 0).mean())


def tier(p):
    if p >= 0.90:
        return "Significant"
    if p >= 0.75:
        return "Effective"
    if p > 0.50:
        return "Non-inferior"
    return "No benefit"


def paired_stats(rows):
    """Paired fold-level statistics for each phenotype and the mean row.

    ``rows`` is updated in place; the bootstrap generator is consumed once per
    phenotype in list order and then once for the five phenotype means.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    label_means = []
    for r in rows:
        d = np.asarray(r["pu_per_fold"]) - np.asarray(r["baseline_per_fold"])
        lo, hi, p = bootstrap(d, rng)
        mean = float(d.mean())
        label_means.append(mean)
        r.update({"mean_delta": mean, "sd": float(d.std(ddof=1)),
                  "ci_low": lo, "ci_high": hi, "p_gt0": p, "tier": tier(p),
                  "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                  "ties": int((d == 0).sum())})
    macro = np.asarray(label_means, dtype=float)
    lo, hi, p = bootstrap(macro, rng)
    return {"baseline": float(np.mean([r["baseline_ba"] for r in rows])),
            "pu": float(np.mean([r["pu_ba"] for r in rows])),
            "mean_delta": float(macro.mean()),
            "sd": float(macro.std(ddof=1)),
            "ci_low": lo, "ci_high": hi, "p_gt0": p, "tier": tier(p)}
