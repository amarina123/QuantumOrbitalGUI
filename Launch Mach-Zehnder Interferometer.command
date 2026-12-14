#!/bin/zsh

set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

for PYTHON in \
    "$ROOT/.venv/bin/python" \
    "/opt/anaconda3/envs/quantum/bin/python" \
    "$(command -v python3 2>/dev/null)"
do
    if [[ -n "$PYTHON" && -x "$PYTHON" ]] && \
        "$PYTHON" -c "import PyQt6, numpy, scipy, thewalrus, pyqtgraph, matplotlib" 2>/dev/null
    then
        exec "$PYTHON" src/main.py
    fi
done

echo "The simulator dependencies are not installed yet."
echo "Double-click Setup Mach-Zehnder Interferometer.command once, then launch again."
read "?Press Return to close."
exit 1
