#!/usr/bin/env python3
"""prepare_data.py -- stage 1: build the typed decision dataset.

Two tasks in the repo's Choice/Noul/Score format
({"state", "question", "options", "label"} per line of JSONL):

  SST-2   -> noul:   "Is the sentiment of this text positive?"
                     options [no, yes]
  AG News -> choice: "Which category does this news text belong to?"
                     options [world, sports, business, science and technology]

Sizes, seed: conf/build.conf (train/dev/test_per_task), via environment.
Splits: train from each dataset's train split; dev and test carved out
of SST-2's validation split (872 items -- the caps shrink to fit) and
AG News's test split. Items are shuffled with the fixed seed before
capping, so the subsets are reproducible.
"""

import argparse
import json
import os
import random
import sys
from datetime import date

SST2_NAMES = ["stanfordnlp/sst2", "sst2"]
AGNEWS_NAMES = ["fancyzhx/ag_news", "ag_news"]

NOUL_QUESTION = "Is the sentiment of this text positive?"
CHOICE_QUESTION = "Which category does this news text belong to?"
AGNEWS_OPTIONS = ["world", "sports", "business", "science and technology"]


def env_int(name, default):
    return int(os.environ.get(name, default))


def load_first(names, **kwargs):
    """Try dataset names in order; exit with a clear error if all fail."""
    errors = []
    for name in names:
        try:
            from datasets import load_dataset

            return load_dataset(name, **kwargs), name
        except Exception as e:  # download/offline/auth failures land here
            errors.append(f"{name}: {type(e).__name__}: {e}")
    sys.exit(
        "prepare_data: could not download any of "
        + ", ".join(names)
        + " from Hugging Face.\nCheck network access (or unset HF_HUB_OFFLINE), then re-run stage 1.\n"
        + "\n".join(errors)
    )


def shuffled(items, rng):
    items = list(items)
    rng.shuffle(items)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    seed = env_int("seed", 1337)
    n_train = env_int("train_per_task", 4000)
    n_dev = env_int("dev_per_task", 500)
    n_test = env_int("test_per_task", 500)
    rng = random.Random(seed)
    os.makedirs(args.out_dir, exist_ok=True)

    sst2, sst2_name = load_first(SST2_NAMES)
    agnews, agnews_name = load_first(AGNEWS_NAMES)

    def sst2_record(split, i, ex):
        # SST-2 label: 0 = negative, 1 = positive. Options are [no, yes],
        # so the label index is the sentiment value itself.
        return {
            "id": f"sst2-{split}-{i}",
            "type": "noul",
            "task": "sst2",
            "state": ex["sentence"].strip(),
            "question": NOUL_QUESTION,
            "options": ["no", "yes"],
            "label": int(ex["label"]),
        }

    def agnews_record(split, i, ex):
        return {
            "id": f"agnews-{split}-{i}",
            "type": "choice",
            "task": "ag_news",
            "state": (ex["text"] or "").strip(),
            "question": CHOICE_QUESTION,
            "options": AGNEWS_OPTIONS,
            "label": int(ex["label"]),
        }

    splits = {"train": [], "dev": [], "test": []}

    # Train: from the train splits.
    for split_name, ds, make in (
        ("sst2", sst2["train"], sst2_record),
        ("agnews", agnews["train"], agnews_record),
    ):
        idx = shuffled(range(len(ds)), rng)[:n_train]
        for j, i in enumerate(idx):
            splits["train"].append(make("train", j, ds[i]))

    # Dev/test: SST-2 validation (small) split in half; AG News test
    # split shuffled once and cut into dev then test.
    sst2_val = shuffled(range(len(sst2["validation"])), rng)
    half = len(sst2_val) // 2
    for split, idxs in (("dev", sst2_val[:half]), ("test", sst2_val[half:])):
        for j, i in enumerate(idxs[: (n_dev if split == "dev" else n_test)]):
            splits[split].append(sst2_record(split, j, sst2["validation"][i]))

    ag_test = shuffled(range(len(agnews["test"])), rng)
    for split, idxs in (("dev", ag_test[:n_dev]), ("test", ag_test[n_dev : n_dev + n_test])):
        for j, i in enumerate(idxs):
            splits[split].append(agnews_record(split, j, agnews["test"][i]))

    counts = {}
    for split, records in splits.items():
        rng.shuffle(records)  # interleave the two tasks
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        counts[split] = len(records)
        print(f"prepare_data: {split}: {len(records)} items -> {path}")

    card = f"""# Data card -- typed decision dataset (built by local/prepare_data.py)

Built: {date.today().isoformat()}  Seed: {seed}

## Sources

- SST-2 (via `{sst2_name}` on Hugging Face; GLUE benchmark, Stanford
  Sentiment Treebank sentences). Binary sentiment, recast as `noul`.
- AG News (via `{agnews_name}` on Hugging Face; Zhang et al. 2015
  character-level CNN benchmark corpus). 4-way topic, recast as `choice`.

## Format

One JSON object per line: `id`, `type` (`noul`|`choice`), `task`,
`state` (the text judged), `question`, `options`, `label` (index into
`options`). This is the Choice/Noul/Score interface used across the
reading list: the model returns a probability distribution over
`options` in a single forward pass, it does not generate text.

## Sizes (items, both tasks combined)

| split | items |
|---|---|
| train | {counts['train']} |
| dev   | {counts['dev']} |
| test  | {counts['test']} |

Caps are per task from conf/build.conf; the SST-2 dev/test caps shrink
to fit its 872-item validation split, which is halved between dev and
test. AG News dev/test come from its test split.

## Notes

Dev is used only for temperature scaling (stage 5); test is touched
only by stage 6. Dataset licenses remain those of the upstream
datasets; this card covers the derived JSONL only.
"""
    with open(os.path.join(args.out_dir, "README.md"), "w") as f:
        f.write(card)
    with open(os.path.join(args.out_dir, "dataset_info.json"), "w") as f:
        json.dump({"seed": seed, "counts": counts, "sources": [sst2_name, agnews_name]}, f, indent=2)
    print("prepare_data: wrote data card -> " + os.path.join(args.out_dir, "README.md"))


if __name__ == "__main__":
    main()
