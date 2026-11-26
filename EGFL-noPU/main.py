# -*- coding: utf-8 -*-
"""EGFL without positive-unlabeled learning: 3x10 stratified group
cross-validation of the five phenotype-specific predictors."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import egfl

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


def main():
    ap = argparse.ArgumentParser(description="EGFL (no-PU) evaluation")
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
        cfg = egfl.MODELS[label]
        t0 = time.perf_counter()
        ba = egfl.evaluate(label, dev)
        rows.append({"label": label,
                     "predictor": predictor_name(cfg),
                     "features": egfl.FEATURE_NAMES[cfg.feats],
                     "folds": int(len(ba)),
                     "ba": float(ba.mean()),
                     "ba_per_fold": ba.tolist(),
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(f"{label}: BA {rows[-1]['ba']:.4f} ({rows[-1]['folds']} folds, "
              f"{rows[-1]['seconds']} s)", flush=True)

    print(f"\n{'Phenotype':20s} {'Predictor':<24s} {'Feature view':<20s} "
          f"{'Folds':>5s} {'BA':>7s}")
    for r in rows:
        print(f"{r['label']:20s} {r['predictor']:<24s} {r['features']:<20s} "
              f"{r['folds']:5d} {r['ba']:7.4f}")
    print(f"{'Mean':20s} {'':<24s} {'':<20s} {'':5s} "
          f"{np.mean([r['ba'] for r in rows]):7.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(dev),
                               "folds": [egfl.K_FOLDS, egfl.REPEATS],
                               "threshold": egfl.THRESHOLD, "labels": rows},
                              indent=2), encoding="utf-8")
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
