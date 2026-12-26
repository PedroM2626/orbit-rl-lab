import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "tools")]

from clean_route import windows  # noqa: E402


def test_a_window_begins_and_ends_standing_and_holds_the_hit():
    health, grounded = np.full(400, 8), np.ones(400, bool)
    health[200:] = 6
    grounded[70:90] = grounded[195:240] = False
    (first, last), = windows(health, grounded, before=120, after=20)
    assert first == 69 and last == 245


def test_hits_close_to_each_other_share_a_window_and_healing_opens_none():
    health, grounded = np.full(900, 8), np.ones(900, bool)
    health[200:260], health[260:500], health[500:] = 6, 4, 5
    assert windows(health, grounded) == [(80, 280)]
    health[700:] = 3
    assert windows(health, grounded) == [(80, 280), (580, 720)]


def test_a_route_that_never_stands_after_the_hit_is_refused():
    health, grounded = np.full(300, 8), np.ones(300, bool)
    health[200:], grounded[200:] = 6, False
    with pytest.raises(ValueError, match="never stands"):
        windows(health, grounded)
