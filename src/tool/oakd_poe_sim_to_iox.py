#!/usr/bin/env python3
"""OAK-D PoE-like simulator -> iceoryx2 SHM publisher CLI."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oakd_iox_publisher import main


if __name__ == "__main__":
    raise SystemExit(main())
