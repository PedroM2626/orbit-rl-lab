"""One section of a generated course is replaced; everything else keeps its shape."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from escalate_difficulty import escalate_level
from gravity_courses import MODULE_KINDS, SECTION_GROUPS, generate_gravity_course
from mario_rl import BatchEnv
from regenerate_section import regenerate


def objects(level):
    return {o["id"]: o for group in SECTION_GROUPS for o in level[group]}


def place(item):
    return np.array(item.get("position") or item["center"])


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("kind", MODULE_KINDS)
def test_only_the_section_changes(index, kind, tmp_path):
    level = generate_gravity_course(3, 0.7, segments=4)
    before = copy.deepcopy(level)
    made = regenerate(level, index, seed=99, kind=kind, difficulty=0.2)
    assert level == before
    old, new = objects(level), objects(made)
    assert len(new) == sum(len(made[g]) for g in SECTION_GROUPS)  # names stay unique
    sections = made["metadata"]["sections"]
    offset = np.subtract(sections[index]["exit"], level["metadata"]["sections"][index]["exit"])
    for i, section in enumerate(level["metadata"]["sections"]):
        for name in section["ids"]:
            if i < index:
                assert new[name] == old[name]
            elif i > index:
                np.testing.assert_allclose(place(new[name]) - place(old[name]), offset, atol=2e-4)
                assert new[name].get("size") == old[name].get("size") and new[name].get("motion") == old[name].get("motion")
    for name in ("goal_arena", "main_star", "grav_goal_arena"):
        np.testing.assert_allclose(place(new[name]) - place(old[name]), offset, atol=2e-4)
    # The route still goes through the sections in order, and later gravity still wins.
    owner = {name: i for i, s in enumerate(sections) for name in s["ids"]}
    order = [owner[w["id"]] for w in made["waypoints"] if w["id"] in owner]
    assert order == sorted(order) and set(order) == {0, 1, 2, 3}
    priorities = [f["priority"] for f in made["gravity_fields"]]
    assert len(set(priorities)) == len(priorities)
    assert max(made["gravity_fields"], key=lambda f: f["priority"])["id"] == "grav_goal_arena"
    path = tmp_path / "level.json"
    path.write_text(json.dumps(made), encoding="utf-8")
    with BatchEnv(path, num_envs=1) as env:
        for _ in range(20):
            obs, *_ = env.step(np.array([[0.7, 0, 0, 0, 0]], np.float32))
        assert np.isfinite(obs).all()


def test_same_seed_and_settings_give_back_the_same_section():
    level = generate_gravity_course(5, 0.4, segments=5)
    once = regenerate(level, 2, seed=8)
    assert regenerate(level, 2, seed=8) == once
    # Making it again over itself changes nothing, so nothing drifts or piles up.
    assert regenerate(once, 2, seed=8) == once
    # Going back to another seed does not depend on what was there in between.
    assert regenerate(regenerate(once, 2, seed=9), 2, seed=8) == once


def test_edits_and_added_objects_elsewhere_stay():
    level = generate_gravity_course(5, 0.4, segments=4)
    sections = level["metadata"]["sections"]
    far, near = sections[1]["exit"][0] + 3, sections[1]["entry"][0] - 3
    moved = next(p for p in level["platforms"] if p["id"] in sections[3]["ids"])
    moved["position"][2] += 2
    level["platforms"] += [{"id": "mine_far", "shape": "box", "position": [far, 5, 0], "size": [1, 1, 1]},
                           {"id": "mine_near", "shape": "box", "position": [near, 5, 0], "size": [1, 1, 1]}]
    level["meshes"] = [{"id": "mesh_far", "position": [far, 0, 0], "vertices": [[0, 0, 0], [1, 0, 0], [0, 0, 1]], "triangles": [[0, 2, 1]]}]
    made = regenerate(level, 1, seed=4)
    offset = np.subtract(made["metadata"]["sections"][1]["exit"], sections[1]["exit"])
    now = objects(made)
    np.testing.assert_allclose(place(now["mine_far"]), np.add([far, 5, 0], offset), atol=2e-4)
    assert now["mine_near"]["position"] == [near, 5, 0]
    np.testing.assert_allclose(place(now[moved["id"]]), np.add(moved["position"], offset), atol=2e-4)
    np.testing.assert_allclose(made["meshes"][0]["position"], np.add([far, 0, 0], offset), atol=2e-4)
    assert made["meshes"][0]["vertices"] == level["meshes"][0]["vertices"]


def test_boxes_turned_into_meshes_still_belong_to_their_section():
    level = generate_gravity_course(2, 0.3, segments=4)
    harder = escalate_level(level, 0.5, seed=0, boxes_to_meshes=True)
    old = set(harder["metadata"]["sections"][1]["ids"])
    assert old & {m["id"] for m in harder["meshes"]}
    made = regenerate(harder, 1, seed=9, kind="planetoid")
    assert not old & {o["id"] for g in ("platforms", "meshes") for o in made[g]}


def test_bad_requests_are_refused():
    level = generate_gravity_course(1, 0.3, segments=3)
    for arguments in ((3, 1), (-1, 1), (0, 1, "x"), (0, 1, None, 2.0)):
        with pytest.raises(ValueError):
            regenerate(level, *arguments)
    with pytest.raises(ValueError, match="no recorded sections"):
        regenerate(json.loads((ROOT / "levels/tutorial.json").read_text(encoding="utf-8")), 0, 1)
