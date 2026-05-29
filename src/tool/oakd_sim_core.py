#!/usr/bin/env python3
"""Compatibility wrapper for the OAK-D simulator library.

New code should import from `oakd_sim` or `src.oakd_sim`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oakd_sim import *  # noqa: F401,F403
