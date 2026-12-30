"""Tests for boxes-to-meshes escalation, coin-gated difficulty measurement, and PLR PPO."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "python"), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from course_difficulty import measure, unsupported
from escalate_difficulty import escalate_level, validate_with_sim
from train_poet_plr import compute_plr_probs, train_poet_plr


def test_boxes_to_meshes_escalation(tmp_path: Path):
    raw = json.loads((ROOT / "levels" / "sweet_sweet.json").read_text(encoding="utf-8"))
    out = escalate_level(raw, 0.7, seed=0, boxes_to_meshes=True, enable_ice=True)
    stats = out["metadata"]["escalation"]
    assert stats["boxes_converted_to_meshes"] > 0
    assert stats["meshes_collapsed"] > 0
    assert stats["meshes_iced"] > 0

    out_path = tmp_path / "sweet_mesh.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    assert validate_with_sim(out_path, steps=20)["ok"] is True


def test_coin_gated_course_difficulty():
    tut_path = ROOT / "levels" / "tutorial.json"
    tut = json.loads(tut_path.read_text(encoding="utf-8"))
    assert unsupported(tut, "coin_route") == ""

    res = measure(tut, tut_path, "coin_route", seconds=12.0, seed=0)
    assert res["status"] == "completed"
    assert res["difficulty"] is not None
    assert 0.0 <= res["difficulty"] <= 1.0


def test_plr_probs_peak_at_frontier():
    entries = [
        {"ema_success": 0.0, "episodes": 10, "last_seen": 5},
        {"ema_success": 0.5, "episodes": 10, "last_seen": 5},
        {"ema_success": 1.0, "episodes": 10, "last_seen": 5},
    ]
    probs = compute_plr_probs(entries, update_idx=6, beta=0.0)
    assert probs[1] > probs[0] and probs[1] > probs[2]
    assert abs(float(probs.sum()) - 1.0) < 1e-6


def archive_of(tmp_path: Path, levels: dict) -> Path:
    folder = tmp_path / "archive"
    folder.mkdir()
    entries = {}
    for cell, level in levels.items():
        path = folder / f"{cell}.json"
        path.write_text(json.dumps(level), encoding="utf-8")
        entries[cell] = {"cell": cell, "level_id": cell, "level_path": str(path), "metrics": {"difficulty": 0.1}}
    (folder / "archive.json").write_text(json.dumps({"archive": entries}), encoding="utf-8")
    return folder


def flat(star_x: float, max_steps: int) -> dict:
    return {"schema_version": 1, "id": "flat", "name": "Flat", "physics_profile": "galaxy", "max_steps": max_steps,
            "spawn": {"position": [0, 0.7, 0], "yaw": 0}, "default_variant": "main",
            "variants": [{"id": "main", "name": "Star", "goal_star": "star"}],
            "bounds": {"min": [-40, -12, -40], "max": [40, 20, 40]}, "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
            "platforms": [{"id": "floor", "position": [0, -0.5, 0], "size": [60, 1, 60]}], "waypoints": [],
            "collectibles": [{"id": "star", "kind": "star", "position": [star_x, 1, 0], "radius": 0.65}],
            "enemies": [], "hazards": []}


def test_plr_counts_episodes_longer_than_one_update(tmp_path: Path):
    # Rollouts of 16 steps, episodes of up to 100: the results only appear if episodes go on between updates.
    archive = archive_of(tmp_path, {"easy": flat(1.2, 100), "far": flat(28.0, 100)})
    summary = train_poet_plr(archive, tmp_path / "out", updates=16, num_envs=8, steps=16, device_name="cpu", seed=0)
    levels = {level["cell"]: level for level in summary["levels"]}
    assert levels["easy"]["episodes"] >= 4 and levels["easy"]["ema_success"] > 0
    assert levels["far"]["episodes"] >= 4 and levels["far"]["ema_success"] == 0
    # A level is left only after each of its four environments ended an episode.
    assert all(level["episodes"] % 4 == 0 for level in levels.values())


def test_train_poet_plr_smoke(tmp_path: Path):
    # Create a tiny valid archive pointing at the bundled tutorial level.
    cell_dir = tmp_path / "archive" / "cells" / "d0_c0"
    cell_dir.mkdir(parents=True, exist_ok=True)
    lvl_path = cell_dir / "level.json"
    lvl_path.write_text((ROOT / "levels" / "tutorial.json").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "archive" / "archive.json").write_text(
        json.dumps({
            "archive": {
                "d0_c0": {
                    "cell": "d0_c0",
                    "level_id": "tutorial",
                    "level_path": str(lvl_path),
                    "metrics": {"difficulty": 0.1},
                }
            }
        }),
        encoding="utf-8",
    )

    out_dir = tmp_path / "plr_out"
    summary = train_poet_plr(
        tmp_path / "archive",
        out_dir,
        updates=2,
        num_envs=4,
        steps=16,
        epochs=2,
        minibatch=32,
        device_name="cpu",
        seed=0,
    )
    assert summary["transitions"] == 2 * 4 * 16
    assert (out_dir / "policy.pt").exists()
    assert (out_dir / "metrics.jsonl").exists()
    assert (out_dir / "summary.json").exists()


if __name__ == "__main__":
    for name, fn in [
        ("test_boxes_to_meshes_escalation", test_boxes_to_meshes_escalation),
        ("test_coin_gated_course_difficulty", lambda _d: test_coin_gated_course_difficulty()),
        ("test_plr_probs_peak_at_frontier", lambda _d: test_plr_probs_peak_at_frontier()),
        ("test_plr_counts_episodes_longer_than_one_update", test_plr_counts_episodes_longer_than_one_update),
        ("test_train_poet_plr_smoke", test_train_poet_plr_smoke),
    ]:
        with tempfile.TemporaryDirectory() as td:
            fn(Path(td))
        print("PASS:", name)
