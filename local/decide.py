#!/usr/bin/env python3
"""decide.py -- ask the built decision model one typed question.

    python local/decide.py \
        --state "A dazzling, funny and altogether winning comedy." \
        --question "Is the sentiment of this text positive?" \
        --options "no,yes"

Prints the calibrated probability distribution over the options. The
model answers in one forward pass and generates no text -- that is
the Choice/Noul/Score interface: state + typed question in, a
probability distribution out.

Expects a completed ./run.sh build (stages 2, 4, 5). Paths default to
the standard exp/build/ layout and can be overridden.
"""

import argparse
import json
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "steps"))

from decision_head import load_head, predict_probs  # noqa: E402
from extract_features import encode_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Ask the decision model one typed question.")
    ap.add_argument("--state", required=True, help="the text/state to judge")
    ap.add_argument("--question", required=True, help="the typed question")
    ap.add_argument("--options", required=True, help='comma-separated, e.g. "yes,no"')
    ap.add_argument("--backbone", default=os.path.join(REPO_ROOT, "exp/build/backbone"))
    ap.add_argument("--head", default=os.path.join(REPO_ROOT, "exp/build/head/head.pt"))
    ap.add_argument(
        "--calibration", default=os.path.join(REPO_ROOT, "exp/build/calibration.json")
    )
    ap.add_argument("--max-len", type=int, default=int(os.environ.get("max_len", 256)))
    args = ap.parse_args()

    options = [o.strip() for o in args.options.split(",") if o.strip()]
    if not 2 <= len(options) <= 4:
        sys.exit(f"decide: need 2-4 options, got {len(options)}")

    for path, stage in ((args.backbone, 2), (args.head, 4), (args.calibration, 5)):
        if not os.path.exists(path):
            sys.exit(f"decide: {path} not found -- run ./run.sh through stage {stage} first.")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    with open(args.calibration) as f:
        temperature = json.load(f)["temperature"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.backbone, torch_dtype=torch.float32)
    model.to(device).eval()

    record = {"state": args.state, "question": args.question, "options": options}
    enc = tokenizer(
        [encode_text(record)],
        padding=True,
        truncation=True,
        max_length=args.max_len,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
        hidden = out.hidden_states[-1]
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        feat = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    head, _ = load_head(args.head, device=device)
    nopts = torch.tensor([len(options)], device=device)
    probs = predict_probs(head, feat.to(device), nopts, temperature=temperature)[0]

    print(f"question: {args.question}")
    for opt, p in sorted(zip(options, probs), key=lambda kv: -kv[1]):
        print(f"  {opt:<30} {p:.3f}")
    print(f"decision: {options[int(probs.argmax())]} (p={probs.max():.3f}, T={temperature:.3f})")


if __name__ == "__main__":
    main()
