#!/bin/sh
# Read-only runtime verification. No system package installation or upgrades.
set -eu
cd "$(dirname "$0")"
PYTHON="${1:-$(command -v python3)}"
if [ "$#" -eq 0 ] && ! "$PYTHON" -c 'import udi_interface' >/dev/null 2>&1 && [ -x .venv/bin/python3 ]; then
    PYTHON=.venv/bin/python3
fi
"$PYTHON" dependency_check.py
