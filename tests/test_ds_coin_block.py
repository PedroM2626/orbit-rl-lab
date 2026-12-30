"""A DS coin block breaks when hit from below or pounded from above, not when stood on."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from escalate_difficulty import _box_to_mesh
from mario_rl import BatchEnv


SIZE = [1.44, 1.54, 1.44]  # as the importer writes it, with a solid mesh a little smaller


def broken(tmp_path, spawn_y, actions, attack="head_hit", profile="mario64_ds", spawn_x=0.0):
    solid = _box_to_mesh({"id": "solid", "position": [0, 3.2, 0], "size": [v - 0.04 for v in SIZE]})
    level = {
        "schema_version": 1, "id": "block", "name": "Block", "physics_profile": profile, "max_steps": 300,
        "spawn": {"position": [spawn_x, spawn_y, 0], "yaw": 0}, "default_variant": "main",
        "variants": [{"id": "main", "name": "Star", "goal_star": "star"}],
        "bounds": {"min": [-30, -10, -30], "max": [30, 30, 30]}, "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [40, 1, 40]}],
        "breakables": [{"id": "block", "kind": "box", "position": [0, 3.2, 0], "size": SIZE, "attack": attack,
                        "break_signal": "gone"}],
        "meshes": [{**solid, "block_signal": "gone"}],
        "collectibles": [{"id": "star", "kind": "star", "position": [15, 1, 0], "radius": 0.65}],
        "waypoints": [], "enemies": [], "hazards": []}
    path = tmp_path / "level.json"
    path.write_text(json.dumps(level), encoding="utf-8")
    with BatchEnv(path, num_envs=1) as env:
        for jump, crouch, count in actions:
            for _ in range(count):
                env.step(np.array([[-1 if spawn_x and jump else 0, 0, jump, crouch, 0]], np.float32))
        return env.state(0)["broken_breakables"] == ["block"]


WAIT, JUMP, POUND = (0, 0, 20), (1, 0, 12), (0, 1, 45)


def test_head_hit_from_below(tmp_path):
    assert broken(tmp_path, 1.0, [WAIT, JUMP, WAIT])


def test_ground_pound_from_above(tmp_path):
    assert broken(tmp_path, 4.6, [WAIT, (1, 0, 8), (0, 0, 2), POUND])


def test_a_jump_against_its_side_does_not_break_it(tmp_path):
    # From a ledge level with the block's lower half, jumping into the side: the centre is above the underside.
    assert not broken(tmp_path, 3.2, [JUMP], spawn_x=1.6)


def test_standing_and_jumping_on_it_do_not_break_it(tmp_path):
    assert not broken(tmp_path, 4.6, [WAIT, JUMP, WAIT, WAIT])


@pytest.mark.parametrize("profile", ["galaxy", "sunshine"])
def test_a_pound_breaks_such_a_block_only_in_the_ds_game(tmp_path, profile):
    assert not broken(tmp_path, 4.6, [WAIT, (1, 0, 8), (0, 0, 2), POUND], profile=profile)
