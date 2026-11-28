# path.sh -- environment setup, sourced by run.sh (Kaldi convention).
# Puts the recipe's own directories on PYTHONPATH so steps/ and local/
# scripts can import each other, and prefers the recipe venv's python
# once stage 0 has created it.

export RECIPE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${RECIPE_ROOT}:${RECIPE_ROOT}/steps:${RECIPE_ROOT}/local${PYTHONPATH:+:$PYTHONPATH}"

if [ -x "${RECIPE_ROOT}/venv/bin/python" ]; then
  export PATH="${RECIPE_ROOT}/venv/bin:$PATH"
  export PYTHON_BIN="${RECIPE_ROOT}/venv/bin/python"
else
  export PYTHON_BIN="$(command -v python3)"
fi

# Deterministic data order etc.; the exact seed is a conf/build.conf tunable.
export PYTHONHASHSEED="${seed:-1337}"
