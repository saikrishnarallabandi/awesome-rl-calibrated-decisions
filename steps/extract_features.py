#!/usr/bin/env python3
"""extract_features.py -- stage 3: frozen-backbone feature extraction.

For each item, the state and question are encoded ONCE as a single
prompt and the last hidden states are mean-pooled (over non-padding
tokens) into one feature vector. Design notes:

- One forward pass per item, not one per option: at 0.8B the pooled
  representation carries the decision-relevant signal, and scoring is
  then a tiny head on top (cf. readout-head designs in the reading
  list). It also keeps stage 3 CPU-feasible at the capped data sizes.
- Pooling the state+question (without the option strings) means the
  same feature serves any option set of up to MAX_OPTIONS entries; the
  head owns the options side. The options are recorded in the features
  meta so evaluation can group by task.
- The backbone is frozen (eval mode, no grads): nothing in this stage
  can change the representations the head will see at demo time.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decision_head import MAX_OPTIONS  # noqa: E402

PROMPT_TEMPLATE = "{state}\n\nQuestion: {question}"


class JsonlDataset(Dataset):
    def __init__(self, path):
        with open(path) as f:
            self.records = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return self.records[i]


def encode_text(record):
    return PROMPT_TEMPLATE.format(state=record["state"], question=record["question"])


@torch.no_grad()
def extract(model, tokenizer, records, batch_size, max_len, device):
    loader = DataLoader(
        records,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda batch: batch,
    )
    feats, labels, nopts, types = [], [], [], []
    for batch in loader:
        texts = [encode_text(r) for r in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        out = model(**enc, output_hidden_states=True)
        hidden = out.hidden_states[-1]  # (B, T, H)
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        feats.append(pooled.cpu().numpy().astype(np.float32))
        for r in batch:
            labels.append(int(r["label"]))
            nopts.append(len(r["options"]))
            types.append(r["type"])
    return (
        np.concatenate(feats),
        np.array(labels, dtype=np.int64),
        np.array(nopts, dtype=np.int64),
        types,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--backbone", default="exp/build/backbone")
    ap.add_argument("--out-dir", default="exp/build/features")
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("batch_size", 32)))
    ap.add_argument("--max-len", type=int, default=int(os.environ.get("max_len", 256)))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"extract_features: device={device} backbone={args.backbone}")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.backbone, torch_dtype=torch.float32)
    model.to(device).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    meta = {"backbone": args.backbone, "prompt_template": PROMPT_TEMPLATE, "max_options": MAX_OPTIONS}
    for split in ("train", "dev", "test"):
        ds = JsonlDataset(os.path.join(args.data_dir, f"{split}.jsonl"))
        feats, labels, nopts, types = extract(
            model, tokenizer, ds, args.batch_size, args.max_len, device
        )
        np.save(os.path.join(args.out_dir, f"features_{split}.npy"), feats)
        np.save(os.path.join(args.out_dir, f"labels_{split}.npy"), labels)
        np.save(os.path.join(args.out_dir, f"nopts_{split}.npy"), nopts)
        with open(os.path.join(args.out_dir, f"types_{split}.json"), "w") as f:
            json.dump(types, f)
        meta[f"hidden_size_{split}"] = int(feats.shape[1])
        print(f"extract_features: {split}: {feats.shape[0]} items x {feats.shape[1]} dims")
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
