#!/bin/bash
# run.sh -- build a small typed decision model, Kaldi-style.
#
# One command:  ./run.sh
# Resume:       ./run.sh --stage 3        (skip stages 0-2)
# Stop early:   ./run.sh --stop-stage 4
#
# The recipe trains a minimal readout head on a frozen backbone, using a
# proper scoring rule (cross-entropy = log score) so the model's stated
# probabilities are trained to be honest, then temperature-scales them on
# dev and evaluates abstention (risk-coverage) on test. See
# the README section Build your own decision model, for the design notes.
#
# Every stage writes a done-marker under exp/build/.done/ and is skipped
# on re-runs; delete the marker to force a stage to redo its work.

set -euo pipefail
cd "$(dirname "$0")"

stage=0
stop_stage=7
help=false

. utils/parse_options.sh

if [ "$help" == "true" ]; then
  cat <<'EOF'
Usage: ./run.sh [--stage N] [--stop-stage N]

Builds a small typed decision model (Choice/Noul/Score) in stages:

  Stage 0: Sanity checks; create venv; install dependencies
  Stage 1: Prepare data (SST-2 as noul, AG News as choice) -> data/
  Stage 2: Fetch backbone model -> exp/build/backbone/
  Stage 3: Extract frozen-backbone features -> exp/build/features/
  Stage 4: Train the decision head -> exp/build/head/
  Stage 5: Fit temperature scaling on dev -> exp/build/calibration.json
  Stage 6: Evaluate on test (accuracy, ECE, Brier, risk-coverage)
           -> exp/build/results.md
  Stage 7: Write model card -> exp/build/MODEL_CARD.md; run demo

Tunables live in conf/build.conf. Stages are idempotent: a stage whose
done-marker exists under exp/build/.done/ is skipped.
EOF
  exit 0
fi

. path.sh
. cmd.sh
set -a; . conf/build.conf; set +a

build_dir=exp/build
log_dir=$build_dir/log
done_dir=$build_dir/.done
mkdir -p "$log_dir" "$done_dir" data

current_stage=-1
trap 'echo "run.sh: FAILED at stage $current_stage -- see $log_dir" >&2' ERR

# stage_guard N "name" -- returns 0 if stage N should run, 1 if the
# --stage/--stop-stage window excludes it or its done-marker exists.
stage_guard() {
  local n=$1 name=$2
  if [ $stage -gt $n ] || [ $stop_stage -lt $n ]; then
    return 1
  fi
  echo "Stage $n: $name"
  if [ -f "$done_dir/stage_$n.done" ]; then
    echo "  ... already done, skipping (rm $done_dir/stage_$n.done to redo)"
    return 1
  fi
  current_stage=$n
  return 0
}

stage_done() { touch "$done_dir/stage_$1.done"; }

# ---------------------------------------------------------------- Stage 0
if stage_guard 0 "Check environment and install dependencies"; then
  log=$log_dir/stage0_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  command -v python3 >/dev/null || { echo "run.sh: python3 not found" >&2; exit 1; }
  python3 --version
  if [ ! -x venv/bin/python ]; then
    echo "  creating venv at ./venv"
    python3 -m venv venv
  fi
  venv/bin/pip install --quiet --upgrade pip
  if [ -n "${torch_index_url:-}" ]; then
    echo "  installing torch (CPU wheel from $torch_index_url)"
    venv/bin/pip install --quiet torch --index-url "$torch_index_url"
  else
    venv/bin/pip install --quiet torch
  fi
  venv/bin/pip install --quiet -r requirements.txt
  venv/bin/python -c "import torch, transformers, datasets, sklearn; print('  deps ok: torch', torch.__version__)"
  stage_done 0
fi

# Re-source path.sh: if stage 0 just created the venv, PYTHON_BIN must
# now point into it for the remaining stages of this same invocation.
. path.sh

# ---------------------------------------------------------------- Stage 1
if stage_guard 1 "Prepare typed decision data (SST-2 noul, AG News choice)"; then
  log=$log_dir/stage1_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  $PYTHON_BIN local/prepare_data.py --out-dir data
  stage_done 1
fi

# ---------------------------------------------------------------- Stage 2
if stage_guard 2 "Fetch backbone ($backbone)"; then
  log=$log_dir/stage2_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  $PYTHON_BIN local/fetch_backbone.py --out-dir "$build_dir/backbone"
  stage_done 2
fi

# ---------------------------------------------------------------- Stage 3
if stage_guard 3 "Extract frozen-backbone features"; then
  log=$log_dir/stage3_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  $PYTHON_BIN steps/extract_features.py \
    --data-dir data --backbone "$build_dir/backbone" --out-dir "$build_dir/features"
  stage_done 3
fi

# ---------------------------------------------------------------- Stage 4
if stage_guard 4 "Train decision head ($head_type)"; then
  log=$log_dir/stage4_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  job_log=$log_dir/train_head.log
  echo "  job log: $job_log"
  $train_cmd "$job_log" $PYTHON_BIN steps/train_head.py \
    --features-dir "$build_dir/features" --out-dir "$build_dir/head"
  tail -n 3 "$job_log"
  stage_done 4
fi

# ---------------------------------------------------------------- Stage 5
if stage_guard 5 "Fit temperature scaling on dev"; then
  log=$log_dir/stage5_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  $PYTHON_BIN steps/calibrate.py \
    --features-dir "$build_dir/features" --head "$build_dir/head/head.pt" \
    --out "$build_dir/calibration.json"
  stage_done 5
fi

# ---------------------------------------------------------------- Stage 6
if stage_guard 6 "Evaluate on held-out test"; then
  log=$log_dir/stage6_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  $PYTHON_BIN steps/evaluate.py \
    --features-dir "$build_dir/features" --head "$build_dir/head/head.pt" \
    --calibration "$build_dir/calibration.json" --out-dir "$build_dir"
  stage_done 6
fi

# ---------------------------------------------------------------- Stage 7
if stage_guard 7 "Package model card and demo"; then
  log=$log_dir/stage7_$(date +%Y%m%d_%H%M%S).log
  exec > >(tee -a "$log") 2>&1
  echo "  log: $log"
  $PYTHON_BIN local/package.py --build-dir "$build_dir"
  echo "  demo:"
  $PYTHON_BIN local/decide.py \
    --state "A dazzling, funny and altogether winning comedy." \
    --question "Is the sentiment of this text positive?" \
    --options "no,yes"
  stage_done 7
fi

if [ $stage -gt $stop_stage ] || [ $stage -gt 7 ]; then
  echo "run.sh: no stages selected (stage=$stage stop_stage=$stop_stage); nothing to do."
else
  echo "run.sh: done. Results: $build_dir/results.md  Model card: $build_dir/MODEL_CARD.md"
fi
