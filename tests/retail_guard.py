"""Shared guard for tests that require gitignored local retail level imports or ROM extractions.

When `MARIO_RL_REQUIRE_REPLAYS=1` is set (e.g. a dedicated local replay-verification job),
missing files fail strictly with `FileNotFoundError`. In clean repository checkouts without
retail ROMs/ISOs, these tests skip cleanly with an explicit reason instead of crashing CI.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest


def require_local_asset(*paths: str | Path, require_env: str = "MARIO_RL_REQUIRE_REPLAYS") -> None:
    missing = [Path(p) for p in paths if not Path(p).exists()]
    if not missing:
        return
    names = ", ".join(p.name for p in missing)
    if os.environ.get(require_env) == "1":
        raise FileNotFoundError(f"Required local retail asset(s) missing: {names}")
    raise unittest.SkipTest(f"Local retail asset(s) not present in clean checkout: {names}")
