"""Process entry point (server_entry.executable). Hand-maintained.

Why this exists: PG3 hands the plugin its saved configuration -- including camera passwords entered in the
configuration form -- in messages that udi_interface writes to the debug log as soon as it starts. The plugin's own
start() runs later, so a filter installed there is too late. This launcher installs the credential-masking log
filter FIRST (importing udi_interface creates the log handlers; the filter is attached before anything is logged),
then runs the generated main.py exactly as if it had been started directly.

It must never stop the plugin from starting: if the filter cannot be installed, main.py runs anyway.
"""
import os
import runpy
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

try:
    import runtime_check

    runtime_check.install_redaction()
except Exception:  # pragma: no cover - e.g. udi_interface not importable yet (main.py re-execs into the venv)
    pass

if __name__ == "__main__":
    runpy.run_path(os.path.join(_DIR, "main.py"), run_name="__main__")
