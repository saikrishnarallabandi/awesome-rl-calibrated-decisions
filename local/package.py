#!/usr/bin/env python3
"""package.py -- stage 7: write exp/build/MODEL_CARD.md from the build's
own result files. No numbers are typed by hand; everything is read from
calibration.json, results.json and the features meta, so the card
cannot drift from the run that produced it.
"""

import argparse
import json
import os
from datetime import date


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="exp/build")
    args = ap.parse_args()
    b = args.build_dir

    with open(os.path.join(b, "results.json")) as f:
        results = json.load(f)
    with open(os.path.join(b, "calibration.json")) as f:
        cal = json.load(f)
    with open(os.path.join(b, "features", "meta.json")) as f:
        meta = json.load(f)
    info_path = os.path.join("data", "dataset_info.json")
    counts = json.load(open(info_path))["counts"] if os.path.exists(info_path) else {}

    t = results["test"]
    rc = {row["coverage"]: row["accuracy"] for row in results["risk_coverage"]}
    card = f"""# Model card -- small typed decision model

Built {date.today().isoformat()} by the recipe in this repository
(`./run.sh`, stages 0-7).

## What it is

A frozen backbone with a minimal trained readout head that answers
typed questions (Choice/Noul/Score) with a probability distribution
over caller-supplied options, in one forward pass, generating no text.

- Base model: `{results['backbone']}` (Apache-2.0), frozen
- Head: {results['head_type']} readout over mean-pooled last hidden
  states (features: {meta.get('prompt_template', '')!r} prompt)
- Temperature scaling: T = {results['temperature']:.3f}, fitted on dev

## Training data

Typed decision items derived from SST-2 (binary sentiment as `noul`)
and AG News (4-way topic as `choice`); see `data/README.md` for the
data card. Split sizes: {counts}. The head is trained with
cross-entropy -- the log scoring rule, a strictly proper scoring rule,
so minimizing the loss means reporting honest probabilities.

## Calibration and accuracy (held-out test, n = {t['n']})

| metric | value |
|---|---|
| accuracy | {t['accuracy']:.3f} |
| ECE | {t['ece']:.4f} |
| Brier | {t['brier']:.4f} |

Dev ECE before/after temperature scaling:
{cal['dev_ece_before']:.4f} -> {cal['dev_ece_after']:.4f}.

## Abstention

Accuracy when answering only the most confident items:
100% coverage {rc.get(1.0, float('nan')):.3f},
90% {rc.get(0.9, float('nan')):.3f},
80% {rc.get(0.8, float('nan')):.3f},
70% {rc.get(0.7, float('nan')):.3f}.
Full tables in `results.md`.

## Intended use and limits

A teaching artifact and a baseline: it demonstrates the pipeline from
the reading list (proper-scoring-rule training, temperature scaling,
risk-coverage evaluation) end to end on two benchmark tasks. It is not
validated for any production decision; probabilities are calibrated on
these two distributions and will drift off-distribution.

## Licenses

Recipe code: MIT. Repository content: CC BY 4.0 (matching the host
repository). Base model: Apache-2.0 (Qwen). Upstream datasets keep
their own licenses (SST-2 via GLUE; AG News).
"""
    out = os.path.join(b, "MODEL_CARD.md")
    with open(out, "w") as f:
        f.write(card)
    print(f"package: wrote {out}")


if __name__ == "__main__":
    main()
