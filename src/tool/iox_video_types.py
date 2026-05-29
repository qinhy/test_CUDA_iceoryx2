#!/usr/bin/env python3
"""Compatibility wrapper for encoded video payload helpers.

New code should import from `msg` or `src.msg`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from encoded_video import *  # noqa: F401,F403
