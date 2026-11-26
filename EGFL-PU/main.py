# -*- coding: utf-8 -*-
"""EGFL with positive-unlabeled learning: the no-PU baseline and the +PU
predictor of each phenotype on the same 3x10 stratified group folds."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

import egfl
import pu

HERE = Path(__file__).resolve().parent


def pick_labels(spec):
    if spec == "all":
        return list(egfl.LABELS)
    labels = [x for x in spec.split(",") if x]
    unknown = [x for x in labels if x not in egfl.MODELS]
    if unknown:
        sys.exit(f"unknown phenotype(s): {', '.join(unknown)}; "
                 f"choose from {', '.join(egfl.LABELS)}")
    return labels


def predictor_name(cfg):
    if cfg.model == "rf":
        return "RF"
    if cfg.model == "mlp":
        return f"MLP{cfg.hidden} ({cfg.n_seeds}-seed mean)"
    return f"RF-MLP{cfg.hidden} fusion (x{cfg.n_seeds})"


def fmt_p(p):
    return ">0.999" if p >= 0.9995 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser(description="EGFL-PU ablation")
    ap.add_argument("--labels", default="all",
                    help="comma-separated phenotypes (default: all five)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--out", default=str(HERE / "results" / "results.json"))
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available())
                       else "cpu")
    print(f"device: {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

    rows = []
    for label in pick_labels(args.labels):
        rho, q = pu.PU_PARAMS[label]
        cfg = egfl.MODELS[label]

        def augment(X, fold, idx, yv, wv, known, groups, li, dev_, cfg_, k):
            return pu.mine_reliable_negatives(
                X, fold, idx, yv, wv, known, groups, li, dev_, cfg_, rho, q)

        t0 = time.perf_counter()
        base = egfl.evaluate(label, dev)
        plus = egfl.evaluate(label, dev, augment=augment)
        rows.append({"label": label, "predictor": predictor_name(cfg),
                     "features": egfl.FEATURE_NAMES[cfg.feats],
                     "rho": rho, "q": q, "folds": int(len(base)),
                     "baseline_ba": float(base.mean()),
                     "pu_ba": float(plus.mean()),
                     "baseline_per_fold": base.tolist(),
                     "pu_per_fold": plus.tolist(),
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(f"{label}: rho={rho} q={q}%  baseline {rows[-1]['baseline_ba']:.4f}"
              f"  +PU {rows[-1]['pu_ba']:.4f} ({rows[-1]['folds']} folds, "
              f"{rows[-1]['seconds']} s)", flush=True)

    total = pu.paired_stats(rows)

    print(f"\n{'Phenotype':20s} {'Baseline':>8s} {'+PU':>7s} {'Mean diff':>9s} "
          f"{'SD':>7s} {'95% CI':>22s} {'P(diff>0)':>9s}  Tier")
    for r in rows:
        ci = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        print(f"{r['label']:20s} {r['baseline_ba']:8.4f} {r['pu_ba']:7.4f} "
              f"{r['mean_delta']:+9.4f} {r['sd']:7.4f} {ci:>22s} "
              f"{fmt_p(r['p_gt0']):>9s}  {r['tier']}")
    ci = f"[{total['ci_low']:+.4f}, {total['ci_high']:+.4f}]"
    print(f"{'Mean':20s} {total['baseline']:8.4f} {total['pu']:7.4f} "
          f"{total['mean_delta']:+9.4f} {total['sd']:7.4f} {ci:>22s} "
          f"{fmt_p(total['p_gt0']):>9s}  {total['tier']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(dev),
                               "folds": [egfl.K_FOLDS, egfl.REPEATS],
                               "threshold": egfl.THRESHOLD, "gamma": pu.GAMMA,
                               "labels": rows, "mean": total},
                              indent=2), encoding="utf-8")
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
