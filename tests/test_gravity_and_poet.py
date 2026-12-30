"""Tests for tools/gravity_courses.py and tools/poet_map_elites.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "python"), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gravity_courses import generate_gravity_course, validate_with_sim
from poet_map_elites import replay_verify, run_poet_loop, solve_level_beam


def test_gravity_course_determinism_and_richness(tmp_path: Path):
    a = generate_gravity_course(seed=7, difficulty=0.65, segments=5)
    b = generate_gravity_course(seed=7, difficulty=0.65, segments=5)
    assert a == b

    counts = a["metadata"]["counts"]
    assert counts["gravity_fields"] >= 3
    assert counts["moving_platforms"] >= 2
    assert counts["enemies"] >= 1
    assert counts["hazards"] >= 1
    assert counts["coins"] >= 4

    out_path = tmp_path / "grav_7.json"
    out_path.write_text(json.dumps(a), encoding="utf-8")
    res = validate_with_sim(out_path, steps=40)
    assert res["ok"] is True


def test_beam_solver_solves_tutorial():
    lvl_path = ROOT / "levels" / "tutorial.json"
    lvl = json.loads(lvl_path.read_text(encoding="utf-8"))
    res = solve_level_beam(lvl, lvl_path, beam_width=6, horizon=22, macro_steps=10, seed=0)
    assert res["solved"] is True
    assert res["replay_verified"] is True
    assert res["steps"] > 0
    assert res["actions"] is not None

    ver = replay_verify(lvl_path, res["actions"], res["macro_steps"], seed=0)
    assert ver["verified"] is True


def test_beam_solver_rejects_impossible_level(tmp_path: Path):
    lvl = json.loads((ROOT / "levels" / "tutorial.json").read_text(encoding="utf-8"))
    for c in lvl["collectibles"]:
        if c.get("kind") == "star":
            c["position"] = [500.0, 1.0, 0.0]
    lvl_path = tmp_path / "impossible.json"
    lvl_path.write_text(json.dumps(lvl), encoding="utf-8")
    res = solve_level_beam(lvl, lvl_path, beam_width=4, horizon=6, macro_steps=10, seed=0)
    assert res["solved"] is False
    assert res["replay_verified"] is False


def test_poet_map_elites_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "poet_out"
    summary = run_poet_loop(
        source="escalate",
        seed_level_path=ROOT / "levels" / "tutorial.json",
        iterations=4,
        out_dir=out_dir,
        beam_width=6,
        horizon=22,
        macro_steps=10,
        bins=5,
        seed=1,
    )
    archive_file = out_dir / "archive.json"
    assert archive_file.exists()
    assert summary["accepted"] + summary["rejected_unsolvable"] == 4
    assert summary["filled_cells"] >= 1
    for entry in summary["archive"].values():
        assert Path(entry["level_path"]).exists()
        assert Path(entry["replay_path"]).exists()


if __name__ == "__main__":
    for name, fn in [
        ("test_gravity_course_determinism_and_richness", test_gravity_course_determinism_and_richness),
        ("test_beam_solver_solves_tutorial", lambda _d: test_beam_solver_solves_tutorial()),
        ("test_beam_solver_rejects_impossible_level", test_beam_solver_rejects_impossible_level),
        ("test_poet_map_elites_end_to_end", test_poet_map_elites_end_to_end),
    ]:
        with tempfile.TemporaryDirectory() as td:
            fn(Path(td))
        print("PASS:", name)
