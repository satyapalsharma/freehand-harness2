"""FreeHand (Frontier Orchestrator) x Harness² (Qwen4-35B-A3B Coding Worker) Bridge."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = PACKAGE_DIR.parent
BUNDLED_VENDOR = PACKAGE_DIR / "_vendor"
VENDOR_HARNESS2 = PACKAGE_ROOT / "vendor" / "harness2"
VENDOR_FREEHAND_SRC = PACKAGE_ROOT / "vendor" / "FreeHand" / "src"

for _vendor_path in (VENDOR_FREEHAND_SRC, VENDOR_HARNESS2, BUNDLED_VENDOR):
    _s = str(_vendor_path)
    if _vendor_path.is_dir() and _s not in sys.path:
        sys.path.insert(0, _s)

__version__ = "1.1.0"
