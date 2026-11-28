#!/usr/bin/env python3
"""fetch_backbone.py -- stage 2: download the backbone into a local dir.

The backbone name is the `backbone` tunable in conf/build.conf (via the
environment). Default Qwen/Qwen3.5-0.8B (Apache-2.0); the documented
upgrade is Qwen/Qwen3.5-4B. Downloading to a local directory (rather
than relying on the HF cache) makes stages 3 and 7 reproducible and
lets the whole exp/ tree be inspected or moved as one artifact.
"""

import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="exp/build/backbone")
    ap.add_argument("--repo", default=os.environ.get("backbone", "Qwen/Qwen3.5-0.8B"))
    args = ap.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("fetch_backbone: huggingface_hub not installed -- run stage 0 first.")

    print(f"fetch_backbone: {args.repo} -> {args.out_dir}")
    try:
        path = snapshot_download(repo_id=args.repo, local_dir=args.out_dir)
    except Exception as e:
        sys.exit(
            f"fetch_backbone: download of {args.repo} failed "
            f"({type(e).__name__}: {e}).\n"
            "Check network access and that the repo id in conf/build.conf is correct."
        )
    files = [f for f in os.listdir(path) if not f.startswith(".")]
    total = sum(os.path.getsize(os.path.join(path, f)) for f in files)
    print(f"fetch_backbone: {len(files)} files, {total / 1e9:.2f} GB at {path}")


if __name__ == "__main__":
    main()
