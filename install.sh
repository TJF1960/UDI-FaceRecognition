#!/bin/sh
# eisy-ui integrated plugin installer; system packages are managed by UDI.
set -eu
cd "$(dirname "$0")"
PYTHON="$(command -v python3)"
if ! "$PYTHON" -c 'import udi_interface' >/dev/null 2>&1; then
    if [ -x .venv/bin/python3 ]; then PYTHON=.venv/bin/python3; fi
fi
"$PYTHON" -m pip install -r requirements.txt
# Keep installation successful so startup can display actionable dependency notices.
sh ./install_deps.sh "$PYTHON" || echo 'Runtime verification incomplete; see plugin startup notices.'
