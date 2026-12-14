from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CAVITY = ROOT / "cavity_pr_opt_package" / "cavity_pr_opt"
SHARED_WAVE = ROOT / "shared_wave"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(CAVITY) not in sys.path:
    sys.path.insert(0, str(CAVITY))
if str(SHARED_WAVE) not in sys.path:
    sys.path.insert(0, str(SHARED_WAVE))
