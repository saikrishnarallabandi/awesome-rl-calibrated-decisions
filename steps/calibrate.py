#!/usr/bin/env python3
"""calibrate.py -- stage 5: temperature scaling on the dev split.

One parameter, fitted by minimizing dev NLL (the log scoring rule
again): divide the logits by T before the softmax. Temperature scaling
is the simplest calibration fix in the literature (Guo et al. 2017,
README Part 1) and the right first move before anything fancier: it
cannot change the ranking, only the honesty of the probabilities.

Reports ECE and Brier before/after on dev and saves T for stage 6/7.
Set temperature=false in conf/build.conf to keep T=1.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics  # noqa: E402
from decision_head import load_head, masked_logits, predict_probs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="exp/build/features")
    ap.add_argument("--head", default="exp/build/head/head.pt")
    ap.add_argument("--out", default="exp/build/calibration.json")
    args = ap.parse_args()

    feats = torch.from_numpy(np.load(os.path.join(args.features_dir, "features_dev.npy")))
    labels = np.load(os.path.join(args.features_dir, "labels_dev.npy"))
    nopts = torch.from_numpy(np.load(os.path.join(args.features_dir, "nopts_dev.npy")))

    model, _ = load_head(args.head)
    enabled = os.environ.get("temperature", "true") == "true"

    probs_before = predict_probs(model, feats, nopts, temperature=1.0)
    result = {
        "temperature": 1.0,
        "dev_ece_before": metrics.ece_score(probs_before, labels),
        "dev_brier_before": metrics.brier_score(probs_before, labels),
        "dev_acc": metrics.accuracy(probs_before, labels),
    }

    if enabled:
        with torch.no_grad():
            logits = masked_logits(model, feats, nopts)
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(logits / torch.exp(log_t), torch.from_numpy(labels))
            loss.backward()
            return loss

        opt.step()
        result["temperature"] = float(torch.exp(log_t).item())
    else:
        print("calibrate: temperature=false in conf; keeping T=1")

    probs_after = predict_probs(model, feats, nopts, temperature=result["temperature"])
    result["dev_ece_after"] = metrics.ece_score(probs_after, labels)
    result["dev_brier_after"] = metrics.brier_score(probs_after, labels)

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"calibrate: T={result['temperature']:.3f}  "
        f"ECE {result['dev_ece_before']:.4f} -> {result['dev_ece_after']:.4f}  "
        f"Brier {result['dev_brier_before']:.4f} -> {result['dev_brier_after']:.4f}  "
        f"(dev, n={len(labels)})"
    )


if __name__ == "__main__":
    main()
