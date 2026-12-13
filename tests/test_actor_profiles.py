"""Cross-check the catalog, private DS calibration, and native training frames."""

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
import enemy_ai_catalog as ai
from mario_rl import BatchEnv
from mario_rl.game_visuals import enable, PROFILES


class ActorCatalogTests(unittest.TestCase):
    def test_every_runtime_name_has_a_preset_and_no_orphans(self):
        source = (ROOT / "src/sim/actor_ai.rs").read_text(encoding="utf-8")
        names = set(
            re.findall(
                r'"([a-z_]+)"', source.split("pub const BEHAVIORS:")[1].split("];")[0]
            )
        )
        self.assertEqual(names, set(ai.BEHAVIOR_SPECS))
        for catalog in [ai.N64_ACTORS, ai.GALAXY_ACTORS, ai.SUNSHINE_ACTORS]:
            self.assertFalse(set(catalog.values()) - names)
        self.assertFalse({item[2] for item in ai.DS_ACTORS.values()} - names)

    def test_source_priority_and_preservation(self):
        enemies = [
            {"kind": "thwomp"},
            {"kind": "goomba", "source": {"class": "Yumbo"}},
            {"kind": "goomba", "source": {"class": "SamboHead"}},
            {"kind": "goomba", "source": {"behavior": "lava_bubble"}},
            {"kind": "ds_amp", "ds_amp": {}},
            {"kind": "goomba", "actor_ai": {"behavior": "swoop"}},
        ]
        self.assertEqual(ai.attach_actor_ai(enemies), 4)
        self.assertEqual(ai.attach_actor_ai(enemies), 0)
        self.assertEqual(
            [e["galaxy_ai"]["behavior"] for e in enemies[:4]],
            ["thwomp", "yumbo", "pokey", "lava_bubble"],
        )
        self.assertNotIn("galaxy_ai", enemies[-1])

    def test_ds_object_pair_must_match_rom(self):
        class Decoder:
            @staticmethod
            def _records(parsed):
                yield {}, {}, {"position": [0, 0, 0]}, None, {
                    "object_id": 56,
                    "actor_id": 200,
                }

        entities = {"unsupported": [{"overlay_offset": 0}], "enemies": []}
        self.assertEqual(ai.add_ds_actors(Decoder, {}, 1, entities), 0)
        self.assertEqual(len(entities["unsupported"]), 1)

    def test_no_duplicate_actor_practice_and_filter_preserved(self):
        level = {
            "default_variant": "day",
            "variants": [{"id": "day"}, {"id": "night"}],
            "collectibles": [],
            "enemies": [
                ai.reference_enemy(
                    "target",
                    [4, 1, 1],
                    "king_bobomb",
                    {"class": "BOMBKING"},
                    boss=True,
                    variants=["night"],
                )
            ],
        }
        ai.boss_practice(level)
        ai.boss_practice(level)
        self.assertEqual(len(level["variants"]), 3)
        self.assertEqual(level["enemies"][0]["variants"], ["night", "practice_boss_0"])
        self.assertEqual(level["collectibles"][0]["spawn"]["source"], "target")


def fixture():
    return {
        "schema_version": 1,
        "id": "ds_rig_test",
        "name": "DS calibration",
        "physics_profile": "mario64_ds",
        "bounds": {"min": [-40, -10, -40], "max": [40, 24, 40]},
        "spawn": {"position": [0, 0.55, 0], "yaw": 0},
        "platforms": [
            {
                "id": "floor",
                "shape": "box",
                "size": [50, 1, 50],
                "position": [0, -0.5, 0],
            }
        ],
        "enemies": [
            ai.reference_enemy(
                "watcher", [1, 0.55, 6], "snowman", {"class": "SNOWMAN"}
            ),
            ai.reference_enemy("hopper", [-4, 0.55, 3], "spider", {"class": "SPIDER"}),
        ],
    }


@unittest.skipUnless(
    PROFILES.is_file() and "mario64_ds" in json.loads(PROFILES.read_bytes()),
    "requires private DS motion profiles",
)
class MotionTests(unittest.TestCase):
    def test_loaded_character_pose_is_distinct_and_preserves_physics(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.json"
            detailed = Path(temp) / "detailed.json"
            raw.write_text(json.dumps(fixture()))
            detailed.write_text(json.dumps(enable(fixture())))
            poses = set()
            for character in ("mario", "luigi", "wario", "yoshi"):
                with BatchEnv(raw, character=character) as plain, BatchEnv(
                    detailed, character=character
                ) as styled:
                    for t in range(75):
                        move = np.array([[0.35, 0.15, t == 16, 0, 0]], dtype=np.float32)
                        for a, b in zip(plain.step(move)[:4], styled.step(move)[:4]):
                            np.testing.assert_array_equal(a, b)
                        if t == 6:
                            joints = np.array(styled.state()["pose_joints"])
                            self.assertEqual(joints.shape, (15, 3))
                            self.assertTrue(np.isfinite(joints).all())
                            poses.add(joints.tobytes())
                    self.assertFalse(np.array_equal(plain.render(), styled.render()))
            self.assertEqual(len(poses), 4)

    @unittest.skipUnless(os.getenv("MARIO_RL_GPU_LIBRARY"), "explicit GPU test")
    def test_cuda_motion_and_actor_render(self):
        from mario_rl.gpu import HostGpuBatchEnv

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "actors.json"
            path.write_text(json.dumps(enable(fixture())))
            with HostGpuBatchEnv(path, 2, seed=7) as gpu, BatchEnv(
                path, num_envs=2, library=gpu.library, seed=7
            ) as cpu:
                cpu.reset(seed=7)
                gpu.reset(seed=7)
                for t in range(75):
                    move = np.array([[0, 0, t == 10, 0, 0]] * 2, dtype=np.float32)
                    for a, b in zip(cpu.step(move)[:4], gpu.step(move)[:4]):
                        np.testing.assert_allclose(a, b, atol=1e-4)
                    if t in (5, 18, 47, 68):
                        a, b = cpu.render(64, 64, 3), gpu.render(64, 64, 3)
                        np.testing.assert_allclose(a, b, rtol=0, atol=2)
