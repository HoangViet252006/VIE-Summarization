#!/usr/bin/env bash
# Entry point. Keeps the venv outside the repo and off sys.path, and forces the
# arm64 slice on Apple Silicon.
#
# Setup:
#   python3 -m venv ~/.venvs/nlp-btl
#   ~/.venvs/nlp-btl/bin/python -m pip install -r requirements.txt
#   ~/.venvs/nlp-btl/bin/python -m pip install -e .
#
# Usage:
#   ./run.sh -m src.train --config configs/B@wikilingua.yaml --smoke
#   ./run.sh -m app.server
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONSAFEPATH=1
export HF_HUB_DISABLE_PROGRESS_BARS=1

PY="${VI_SUM_PYTHON:-$HOME/.venvs/nlp-btl/bin/python}"
if [[ ! -x "$PY" ]]; then
  echo "error: interpreter not found at $PY" >&2
  echo "run the setup commands above, or set VI_SUM_PYTHON." >&2
  exit 1
fi

if [[ "$(uname -s)" == "Darwin" ]] && [[ "$(sysctl -n hw.optional.arm64 2>/dev/null)" == "1" ]]; then
  exec arch -arm64 "$PY" "$@"
fi
exec "$PY" "$@"
