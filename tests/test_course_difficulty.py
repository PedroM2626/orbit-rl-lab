"""The measured difficulty and the editor's background course tool."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "tests")]

from course_difficulty import _presses, measure, replay, targets, unsupported
from editor_courses import build, outline
from test_editor_server import Served, load_server

TUTORIAL = json.loads((ROOT / "levels/tutorial.json").read_text(encoding="utf-8"))


def gaps(width, count=3):
    """A straight course whose only challenge is `count` gaps of one width."""
    boxes, x = [], 0.0
    for i in range(count + 1):
        boxes.append({"id": f"p{i}", "position": [x, -0.5, 0], "size": [8, 1, 5], "material": "stone"})
        x += 8 + width
    return {"schema_version": 1, "id": "gaps", "name": "Gaps", "physics_profile": "galaxy",
            "spawn": {"position": [-2, 0.7, 0], "yaw": 0}, "max_steps": 1800, "default_variant": "main",
            "bounds": {"min": [-20, -12, -20], "max": [x + 20, 20, 20]},
            "variants": [{"id": "main", "name": "Star", "goal_star": "star"}],
            "gravity": {"mode": "uniform", "vector": [0, -25, 0]}, "platforms": boxes, "waypoints": [],
            "collectibles": [{"id": "star", "kind": "star", "position": [boxes[-1]["position"][0] + 1, 1, 0], "radius": 0.65}],
            "enemies": [], "hazards": []}


def saved(tmp_path, level):
    path = tmp_path / "level.json"
    path.write_text(json.dumps(level), encoding="utf-8")
    return path


def test_route_is_replayed_and_the_measure_repeats(tmp_path):
    path = saved(tmp_path, TUTORIAL)
    report = measure(TUTORIAL, path, seconds=60, routes=1)
    assert report["status"] == "completed" and report["follower_exact"]
    assert replay(path, "", report["_actions"])["clean"]
    again = measure(TUTORIAL, path, seconds=60, routes=1)
    assert again["difficulty"] == report["difficulty"]


def test_wider_gaps_measure_harder(tmp_path):
    scores = []
    for width in (1.0, 6.0):
        level = gaps(width)
        report = measure(level, saved(tmp_path, level), seconds=60, routes=2)
        assert report["status"] == "completed"
        scores.append(report["difficulty"])
    assert scores[1] > scores[0] + 0.05, scores


def test_out_of_reach_is_not_found_and_says_where_it_stopped(tmp_path):
    level = gaps(40.0, 1)
    report = measure(level, saved(tmp_path, level), seconds=2)
    assert report["status"] == "not_found" and report["difficulty"] is None
    assert report["stopped_at"][0] < 6 and 0 <= report["covered"] < 0.5


def test_missions_the_search_cannot_judge_are_named():
    level = gaps(2.0)
    assert unsupported(level) == ""
    level["collectibles"][0]["requires"] = {"coins": 3}
    assert unsupported(level) == ""
    level["collectibles"][0]["requires"] = {"keys": 1}
    assert "keys" in unsupported(level)
    level["collectibles"][0].update(requires={}, spawn={"trigger": "breakable", "source": "box"})
    assert "event" in unsupported(level)
    level["collectibles"] = []
    assert "no star" in unsupported(level)
    with pytest.raises(ValueError):
        targets(level)


def test_a_change_of_buttons_starts_a_new_press():
    actions = np.zeros((8, 5))
    actions[1:4, 2] = 1
    actions[4:6, 4] = 1
    assert _presses(actions) == [(1, 4), (4, 6)]


def test_candidates_repeat_and_refuse_bad_requests():
    request = {"kind": "gravity", "seed": 5, "difficulty": 0.3, "modules": ["enemy_bridge"]}
    level, seed = build(request, 2)
    assert seed == 7 and build(request, 2)[0] == level
    # The generator fixes its first two sections; the chosen kind fills the rest.
    assert set(level["metadata"]["modules"][2:]) == {"enemy_bridge"}
    assert outline(level)["star"] and any(box[5] for box in outline(level)["boxes"])
    base = copy.deepcopy(TUTORIAL)
    assert build({"kind": "escalate", "difficulty": 0.6, "level": base}, 0)[0] != base and base == TUTORIAL
    for bad in ({"kind": "other"}, {"kind": "gravity", "difficulty": 3}, {"kind": "gravity", "modules": ["x"]}, {"kind": "escalate"}):
        with pytest.raises(ValueError):
            build(bad, 0)


def test_archive_files_courses_by_measured_difficulty(tmp_path):
    from poet_map_elites import replay_verify, run_poet_loop

    summary = run_poet_loop(source="escalate", seed_level_path=ROOT / "levels/tutorial.json", iterations=2,
                            out_dir=tmp_path, seed=1, measure_seconds=8)
    assert summary["accepted"] >= 1
    for entry in summary["archive"].values():
        metrics = entry["metrics"]
        assert entry["cell"].startswith(f"d{min(4, int(metrics['difficulty'] * 5))}_") and "requested_difficulty" in metrics
        saved_route = json.loads(Path(entry["replay_path"]).read_text(encoding="utf-8"))
        assert replay_verify(Path(entry["level_path"]), saved_route["actions"], saved_route["macro_steps"])["verified"]


def finish(server, route, body):
    status, job = server.call(route, body)
    assert status == 200, job
    deadline = time.time() + 60
    while job["running"] and time.time() < deadline:
        time.sleep(0.1)
        job = server.call(route)[1]
    assert not job["running"]
    return job


def test_editor_server_generates_measures_and_stops():
    module = load_server()
    with Served(module) as server:
        job = finish(server, "/api/generate", {"kind": "coins", "count": 1, "difficulty": 0.2, "seed": 3, "seconds": 3})
        assert not job["error"], job["error"]
        card, measured = job["events"]
        assert "level" not in card and measured["report"]["status"] in ("completed", "not_found")
        assert server.call("/api/generate/0")[1]["id"] == "coin_course_3"
        assert server.call("/api/generate/9")[0] == 404
        assert "kind" in finish(server, "/api/generate", {"kind": "x"})["error"]

        course = build({"kind": "gravity", "seed": 2, "segments": 3}, 0)[0]
        job = finish(server, "/api/section", {"level": course, "section": 1, "kind": "enemy_bridge", "difficulty": 0.1, "seed": 4})
        assert not job["error"], job["error"]
        assert [s["kind"] for s in job["events"][0]["level"]["metadata"]["sections"]][1] == "enemy_bridge"
        assert "no recorded sections" in finish(server, "/api/section", {"level": gaps(1.0), "section": 0})["error"]

        level = gaps(1.0, 1)
        job = finish(server, "/api/measure", {"level": level, "variant": "main", "seconds": 20})
        assert not job["error"], job["error"]
        event = job["events"][0]
        assert event["report"]["status"] == "completed"
        assert event["frames"][0]["type"] == "start" and event["frames"][-1]["state"]["success"]

        assert server.call("/api/measure", {"level": gaps(40.0, 1), "seconds": 60})[1]["running"]
        server.call("/api/measure/stop", {})
        module.COURSES["/api/measure"].job["process"].wait(timeout=10)
        assert server.call("/api/measure")[1]["stopped"]
