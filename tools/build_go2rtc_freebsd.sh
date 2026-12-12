#!/bin/sh
set -e
# Run ONLY on an eISY development system where UDI has explicitly approved
# enabling the FreeBSD repository and installing Go.
# Michel/UDI supplied this development procedure.

echo "This helper does not modify pkg repositories automatically."
echo "After UDI approval and Go is installed, run:"
echo "  git clone https://github.com/AlexxIT/go2rtc.git"
echo "  cd go2rtc"
echo "  go build -o go2rtc ."
echo "Then copy the resulting binary to this plugin's bin/go2rtc."
