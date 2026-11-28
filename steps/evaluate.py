#!/usr/bin/env python3
"""evaluate.py -- stage 6: held-out test evaluation.

Reports, on the test split only:
  - accuracy, ECE, Brier (with the stage-5 temperature applied, and
    uncalibrated alongside for comparison)
  - the same per task type (noul vs choice)
  - a risk-coverage table: accuracy when the model answers only its
    most confident 100/90/80/70% of items and abstains on the rest --
    selective prediction, the reading list's other central theme.

Writes results.json (machine-readable) and results.md (the table a
human reads).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics  # noqa: E402
from decision_head import load_head, predict_probs  # noqa: E402


def block(probs, labels):
    return {
        "n": int(len(labels)),
        "accuracy": metrics.accuracy(probs, labels),
        "ece": metrics.ece_score(probs, labels),
        "brier": metrics.brier_score(probs, labels),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="exp/build/features")
    ap.add_argument("--head", default="exp/build/head/head.pt")
    ap.add_argument("--calibration", default="exp/build/calibration.json")
    ap.add_argument("--out-dir", default="exp/build")
    args = ap.parse_args()

    feats = torch.from_numpy(np.load(os.path.join(args.features_dir, "features_test.npy")))
    labels = np.load(os.path.join(args.features_dir, "labels_test.npy"))
    nopts = torch.from_numpy(np.load(os.path.join(args.features_dir, "nopts_test.npy")))
    with open(os.path.join(args.features_dir, "types_test.json")) as f:
        types = json.load(f)

    with open(args.calibration) as f:
        temperature = json.load(f)["temperature"]

    model, meta = load_head(args.head)
    probs_cal = predict_probs(model, feats, nopts, temperature=temperature)
    probs_raw = predict_probs(model, feats, nopts, temperature=1.0)

    results = {
        "backbone": json.load(open(os.path.join(args.features_dir, "meta.json")))["backbone"],
        "head_type": meta["head_type"],
        "temperature": temperature,
        "test": block(probs_cal, labels),
        "test_uncalibrated": block(probs_raw, labels),
        "risk_coverage": [
            {"coverage": c, "accuracy": a, "min_confidence": t}
            for c, a, t in metrics.risk_coverage(probs_cal, labels)
        ],
        "by_type": {},
    }
    for t in sorted(set(types)):
        idx = np.array([i for i, x in enumerate(types) if x == t])
        results["by_type"][t] = block(probs_cal[idx], labels[idx])

    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    t = results["test"]
    u = results["test_uncalibrated"]
    lines = [
        "# Decision model -- test results",
        "",
        f"Backbone: `{results['backbone']}` (frozen)  |  Head: {results['head_type']}  |  "
        f"Temperature: {temperature:.3f}",
        "",
        "## Overall (test split)",
        "",
        "| metric | calibrated | uncalibrated |",
        "|---|---|---|",
        f"| accuracy | {t['accuracy']:.3f} | {u['accuracy']:.3f} |",
        f"| ECE | {t['ece']:.4f} | {u['ece']:.4f} |",
        f"| Brier | {t['brier']:.4f} | {u['brier']:.4f} |",
        "",
        f"n = {t['n']} held-out items.",
        "",
        "## By type (calibrated)",
        "",
        "| type | n | accuracy | ECE | Brier |",
        "|---|---|---|---|---|",
    ]
    for name, b in results["by_type"].items():
        lines.append(f"| {name} | {b['n']} | {b['accuracy']:.3f} | {b['ece']:.4f} | {b['brier']:.4f} |")
    lines += [
        "",
        "## Risk-coverage (abstention, calibrated)",
        "",
        "| coverage | accuracy on answered | min confidence |",
        "|---|---|---|",
    ]
    for row in results["risk_coverage"]:
        lines.append(
            f"| {row['coverage']:.0%} | {row['accuracy']:.3f} | {row['min_confidence']:.3f} |"
        )
    lines += [
        "",
        "Coverage below 100% means the model abstains on its least",
        "confident items; the accuracy column is what a downstream system",
        "that acts only on answered questions would see.",
        "",
    ]
    with open(os.path.join(args.out_dir, "results.md"), "w") as f:
        f.write("\n".join(lines))
    print(
        f"evaluate: test acc {t['accuracy']:.3f} ECE {t['ece']:.4f} Brier {t['brier']:.4f} "
        f"(n={t['n']}) -> {os.path.join(args.out_dir, 'results.md')}"
    )


if __name__ == "__main__":
    main()
