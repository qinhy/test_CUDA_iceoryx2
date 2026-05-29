#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from encoded_feeder import Iox2EncodedByteFeeder

__all__ = ["Iox2EncodedByteFeeder"]
