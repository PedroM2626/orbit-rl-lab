"""Tests for tools/escalate_difficulty.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from escalate_difficulty import escalate_level, validate_with_sim


def _sample_mesh_level() -> dict:
    """Minimal in-memory mesh course for unit testing mesh-specific mutations."""
    def quad(x: float, width: float = 4.0) -> list[list[float]]:
        h = width / 2.0
        return [[x - h, 0.0, -h], [x + h, 0.0, -h], [x + h, 0.0, h], [x - h, 0.0, h]]

    return {
        "schema_version": 1,
        "id": "mesh_unit",
        "name": "Mesh Unit",
        "physics_profile": "mario64",
        "spawn": {"position": [0.0, 0.6, 0.0], "yaw": 0.0},
        "bounds": {"min": [-10, -10, -10], "max": [40, 20, 10]},
        "max_steps": 1800,
        "default_variant": "main",
        "variants": [{"id": "main", "name": "Main", "time_scale": 1.0, "goal_star": "star"}],
        "gravity": {"mode": "uniform", "vector": [0.0, -25.0, 0.0]},
        "platforms": [],
        "meshes": [
            {"id": "spawn_tile", "position": [0.0, 0.0, 0.0], "vertices": quad(0.0), "triangles": [[0, 1, 2], [0, 2, 3]]},
            {"id": "mid_tile_1", "position": [0.0, 0.0, 0.0], "vertices": quad(8.0), "triangles": [[0, 1, 2], [0, 2, 3]], "surfaces": ["SURFACE_DEFAULT", "SURFACE_BURNING"]},
            {"id": "mid_tile_2", "position": [0.0, 0.0, 0.0], "vertices": quad(16.0), "triangles": [[0, 1, 2], [0, 2, 3]]},
            {"id": "moving_tile", "position": [0.0, 0.0, 0.0], "vertices": quad(24.0), "triangles": [[0, 1, 2], [0, 2, 3]], "motion": {"kind": "ping_pong", "axis": [0, 0, 1], "amplitude": 1.5, "speed": 1.0}},
            {"id": "goal_tile", "position": [0.0, 0.0, 0.0], "vertices": quad(32.0), "triangles": [[0, 1, 2], [0, 2, 3]]},
        ],
        "collectibles": [
            {"id": "star", "kind": "star", "position": [32.0, 1.0, 0.0], "radius": 0.6, "value": 1, "variants": ["main"]},
        ],
        "enemies": [],
        "hazards": [],
        "waypoints": [],
    }


def test_zero_difficulty_preserves_level():
    raw = json.loads((ROOT / "levels" / "tutorial.json").read_text(encoding="utf-8"))
    out = escalate_level(raw, 0.0, seed=42)
    assert out["max_steps"] == raw["max_steps"]
    assert out["platforms"] == raw["platforms"]
    assert out["variants"] == raw["variants"]
    assert out["metadata"]["escalation"]["difficulty"] == 0.0


def test_determinism_same_seed():
    raw = json.loads((ROOT / "levels" / "sweet_sweet.json").read_text(encoding="utf-8"))
    a = escalate_level(raw, 0.75, seed=123)
    b = escalate_level(raw, 0.75, seed=123)
    assert a == b


def test_tutorial_protected_spawn_and_goal(tmp_path: Path):
    raw = json.loads((ROOT / "levels" / "tutorial.json").read_text(encoding="utf-8"))
    out = escalate_level(raw, 0.85, seed=7, strip_checkpoints=True)
    by_id = {p["id"]: p for p in out["platforms"]}
    raw_by_id = {p["id"]: p for p in raw["platforms"]}

    # 'start' contains spawn, 'finish' contains main_star, 'jump_landing' contains route_landing spawn waypoint.
    assert by_id["start"]["size"] == raw_by_id["start"]["size"]
    assert by_id["finish"]["size"] == raw_by_id["finish"]["size"]
    assert by_id["jump_landing"]["size"] == raw_by_id["jump_landing"]["size"]
    assert "motion" not in by_id["start"]
    assert "motion" not in by_id["finish"]

    # Moving shuttle should be faster and slightly narrower.
    assert by_id["shuttle"]["motion"]["speed"] > raw_by_id["shuttle"]["motion"]["speed"]
    assert by_id["shuttle"]["size"][0] < raw_by_id["shuttle"]["size"][0]

    # Clones and time pressure applied.
    assert len(out.get("clones", [])) == 2
    assert out["max_steps"] < raw["max_steps"]
    assert out["metadata"]["escalation"]["checkpoints_stripped"] > 0

    out_path = tmp_path / "tutorial_esc.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    res = validate_with_sim(out_path, steps=30)
    assert res["ok"] is True


def test_sweet_sweet_sim_validation(tmp_path: Path):
    raw = json.loads((ROOT / "levels" / "sweet_sweet.json").read_text(encoding="utf-8"))
    out = escalate_level(raw, 0.65, seed=11, enable_gravity=True)
    stats = out["metadata"]["escalation"]
    assert stats["enemies_accelerated"] == len(raw["enemies"])
    assert stats["platforms_shrunk"] > 0
    assert stats["gravity_multiplier"] > 1.0

    out_path = tmp_path / "sweet_esc.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    res = validate_with_sim(out_path, steps=30)
    assert res["ok"] is True


def test_mesh_collapse_ice_and_lethal_preservation(tmp_path: Path):
    raw = _sample_mesh_level()
    out = escalate_level(raw, 0.9, seed=3, enable_ice=True)
    by_id = {m["id"]: m for m in out["meshes"]}

    # Protected tiles stay solid and non-icy.
    assert "collapse" not in by_id["spawn_tile"]
    assert "collapse" not in by_id["goal_tile"]
    assert "surfaces" not in by_id["spawn_tile"]

    # Moving mesh never receives collapse, only speeds up.
    assert "collapse" not in by_id["moving_tile"]
    assert by_id["moving_tile"]["motion"]["speed"] > 1.0

    # Lethal surface label must never be overwritten by ice.
    assert by_id["mid_tile_1"]["surfaces"][1] == "SURFACE_BURNING"
    assert by_id["mid_tile_1"]["surfaces"][0] == "SURFACE_VERY_SLIPPERY"

    out_path = tmp_path / "mesh_esc.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    res = validate_with_sim(out_path, steps=30)
    assert res["ok"] is True


def test_cli_ladder_mode(tmp_path: Path):
    out_dir = tmp_path / "ladder"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "escalate_difficulty.py"),
            str(ROOT / "levels" / "tutorial.json"),
            "--ladder",
            "0.25,0.6,1.0",
            "--out-dir",
            str(out_dir),
            "--validate",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "manifest.json" or proc.returncode == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["levels"]) == 3
    for entry in manifest["levels"]:
        assert Path(entry["path"]).exists()
        assert entry["validation"]["ok"] is True
