#!/usr/bin/env python3
"""train_head.py -- stage 4: train the readout head on frozen features.

The training loss is plain cross-entropy over the valid options. That
choice is the point of the recipe: cross-entropy is the log scoring
rule, a strictly proper scoring rule -- the only way to minimize the
expected loss is to report your true belief. A head trained this way
is trained to be calibrated, not just accurate (the thesis of the
reading list this recipe ships with; see README Parts 3 and 10).

Invalid (padding) options are masked to -inf before the loss, so a
2-option noul item and a 4-option choice item train in one batch.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decision_head import build_head, masked_logits  # noqa: E402


def load_split(features_dir, split):
    feats = torch.from_numpy(np.load(os.path.join(features_dir, f"features_{split}.npy")))
    labels = torch.from_numpy(np.load(os.path.join(features_dir, f"labels_{split}.npy")))
    nopts = torch.from_numpy(np.load(os.path.join(features_dir, f"nopts_{split}.npy")))
    return feats, labels, nopts


def accuracy(model, feats, labels, nopts):
    with torch.no_grad():
        pred = masked_logits(model, feats, nopts).argmax(dim=-1)
    return float((pred == labels).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="exp/build/features")
    ap.add_argument("--out-dir", default="exp/build/head")
    ap.add_argument("--head-type", default=os.environ.get("head_type", "cosine"))
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("epochs", 50)))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("lr", 0.01)))
    ap.add_argument(
        "--weight-decay", type=float, default=float(os.environ.get("weight_decay", 0.0001))
    )
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=int(os.environ.get("seed", 1337)))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    feats, labels, nopts = load_split(args.features_dir, "train")
    dev_feats, dev_labels, dev_nopts = load_split(args.features_dir, "dev")
    hidden = feats.size(1)
    print(f"train_head: {len(labels)} train items, hidden={hidden}, head={args.head_type}")

    model = build_head(args.head_type, hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(feats, labels, nopts),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    history = []
    for epoch in range(args.epochs):
        model.train()
        total_loss, total_n = 0.0, 0
        for xb, yb, nb in loader:
            logits = masked_logits(model, xb, nb)
            loss = F.cross_entropy(logits, yb)  # log scoring rule: proper
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(yb)
            total_n += len(yb)
        model.eval()
        rec = {
            "epoch": epoch + 1,
            "train_loss": total_loss / total_n,
            "train_acc": accuracy(model, feats, labels, nopts),
            "dev_acc": accuracy(model, dev_feats, dev_labels, dev_nopts),
        }
        history.append(rec)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"train_head: epoch {epoch + 1}/{args.epochs} "
                f"loss {rec['train_loss']:.4f} train_acc {rec['train_acc']:.3f} "
                f"dev_acc {rec['dev_acc']:.3f}"
            )

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "head.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "head_type": args.head_type,
            "hidden_size": hidden,
        },
        out_path,
    )
    metrics = {
        "head_type": args.head_type,
        "epochs": args.epochs,
        "final_train_acc": history[-1]["train_acc"],
        "final_dev_acc": history[-1]["dev_acc"],
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(
        f"train_head: done. final train_acc {history[-1]['train_acc']:.3f} "
        f"dev_acc {history[-1]['dev_acc']:.3f} -> {out_path}"
    )


if __name__ == "__main__":
    main()
