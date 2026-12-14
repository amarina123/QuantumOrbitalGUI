#!/bin/zsh

set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

python3 -m venv .venv
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install -r requirements.txt -r requirements-dev.txt

echo
echo "Setup complete. You can now launch the Mach-Zehnder Interferometer."
read "?Press Return to close."
