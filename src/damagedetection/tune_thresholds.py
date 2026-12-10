"""
tune_thresholds.py
Picks a confidence cutoff per damage type on the VALIDATION set, instead of one cutoff
(0.5) for everything.

Objective: F-beta on validation (default F1, balanced). F0.5 (precision-weighted) was
tried first: it cut false alarms ~85% on the test sets but left 50 of 120 everyday
damaged-car photos with no damage found at all (a $0 estimate), so balanced is the default.

Needs cached validation detections, produced by:
    python -m src.damagedetection.evaluate_map --data-root data/damage_unified --img-dir-pattern ".." \
        --split val --checkpoint <checkpoint>

Usage (from repo root):
    python -m src.damagedetection.tune_thresholds --checkpoint models/damage_detector/maskrcnn_unified_v3_best.pth
Writes <checkpoint>.thresholds.json next to the checkpoint; predict_damage() then uses it.
"""

import argparse
import contextlib
import io
import json
import os

import numpy as np
from pycocotools.coco import COCO

from src.damagedetection.evaluate_map import precision_recall_at_threshold

GRID = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]
MIN_TP = 5  # classes with fewer validation hits keep the default cutoff
# Cutoffs only ever go UP from the default: the goal is fewer false alarms, and a lower
# cutoff on a weak class (e.g. paint damage, 12% precision at 0.30) just adds wrong lines.


def f_beta(p, r, beta=0.5):
    if not p or not r or np.isnan(p) or np.isnan(r):
        return 0.0
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data/damage_unified")
    parser.add_argument("--default", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=1.0,
                        help="F-beta objective: 1 = balanced (default), 0.5 = favor precision")
    args = parser.parse_args()

    stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
    dets_path = f"results/damage_dets_val_{stem}.json"
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(os.path.join(args.data_root, "annotations", "instances_val2017.json"))
    bbox_results, _ = json.load(open(dets_path))

    by_thresh = {t: precision_recall_at_threshold(gt, bbox_results, t) for t in GRID}
    classes = list(by_thresh[GRID[0]].keys())

    thresholds = {}
    fname = f"F{args.beta:g}"
    print(f"{'class':<14} {'cutoff':>7} {'P':>6} {'R':>6} {fname:>6}   (at {args.default}: P / R / {fname})")
    for c in classes:
        base = by_thresh[0.5][c]
        best_t, best_f = args.default, f_beta(base["precision"], base["recall"], args.beta)
        for t in [g for g in GRID if g >= args.default]:
            s = by_thresh[t][c]
            if s["tp"] >= MIN_TP and f_beta(s["precision"], s["recall"], args.beta) > best_f:
                best_t, best_f = t, f_beta(s["precision"], s["recall"], args.beta)
        thresholds[c] = best_t
        s = by_thresh[best_t][c]
        print(f"{c:<14} {best_t:>7.2f} {s['precision']:>6.2f} {s['recall']:>6.2f} {best_f:>6.2f}   "
              f"({base['precision']:.2f} / {base['recall']:.2f} / {f_beta(base['precision'], base['recall'], args.beta):.2f})")

    out = os.path.splitext(args.checkpoint)[0] + ".thresholds.json"
    with open(out, "w") as f:
        json.dump({"objective": f"F{args.beta:g} on validation", "default": args.default, "per_class": thresholds},
                  f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
