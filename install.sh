#!/bin/bash
# Creates ./venv with Python 3.13 and installs the requirements. Usage: ./install.sh [python3.13 path]
set -euo pipefail
cd "$(dirname "$0")"
PY="${1:-$(command -v python3.13 || true)}"
if [ -z "$PY" ]; then
  echo "python3.13 not found. Install it (e.g. 'brew install python@3.13' or python.org) or pass its path: ./install.sh /path/to/python3.13" >&2
  exit 1
fi
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "This needs an Apple silicon Mac (macOS, arm64)." >&2
  exit 1
fi
"$PY" -m venv venv
venv/bin/pip install --upgrade pip >/dev/null
venv/bin/pip install -r requirements.txt
echo
echo "Installed. Next:"
echo "  venv/bin/python generate.py                 # chat (first run downloads the model, 18.7 GB)"
echo "  venv/bin/python server.py --port 8080       # OpenAI-compatible server"
echo "  venv/bin/python bench.py                    # speed benchmark -> results/summary.md"
