#!/usr/bin/env bash
# The IndicTrans2 side environment for baseline B5 (DECISIONS D-036).
#
#   bash scripts/setup_translate_env.sh [venv_dir (default .venv-it2)]
#
# A virtual environment on top of the platform's Python packages (torch included), with the
# transformers 4.x pins of envs/indictrans2.txt shadowing the main environment's
# transformers 5. Idempotent: an existing environment is only re-checked.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${1:-.venv-it2}"
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null || PY=python
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/python" -m pip install -q -r envs/indictrans2.txt
"$VENV/bin/python" - <<'PY'
import transformers
from IndicTransToolkit.processor import IndicProcessor

assert transformers.__version__.startswith("4."), transformers.__version__
IndicProcessor(inference=True)
print("translate env ready: transformers", transformers.__version__)
PY
