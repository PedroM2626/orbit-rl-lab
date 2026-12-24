"""Source-bounded DS Thwomp timing, contact integration and import guards."""
import json
import copy
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
import sm64ds_thwomp as contract
from mario_rl import BatchEnv
from mario_rl.env import _find_library, NativeError

READY = _find_library(None).is_file()


def source_step(state, rng, *, top=400 * 4096, frames=5):
    """Independent integer oracle for the pinned untriggered leaf/base methods."""
    phase = state["state"]
    if phase == 0:
        frame = state["texture_frame_fixed"] >> 12
        if frame:
            state["texture_frame_fixed"] = (frame - 1) << 12
            if frame == 1:
                state["hold"] = 10
        elif state["hold"]:
            state["hold"] -= 1
        else:
            state["height_fixed"] = min(top, state["height_fixed"] + 0xa000)
            if state["height_fixed"] == top:
                rng = (rng * 0x19660d + 0x3c6ef35f) & 0xffffffff
                state.update(state=1, timer=(rng >> 16) % 30 + 10)
    elif phase == 1:
        state["timer"] = max(0, state["timer"] - 1)
        if state["timer"] == 0:
            state["state"] = 2
    elif phase == 2:
        end = (frames << 12) - 1
        state["texture_frame_fixed"] = min(end, state["texture_frame_fixed"] + 4096)
        if state["texture_frame_fixed"] < end:
            state["hold"] = 5
        elif state["hold"]:
            state["hold"] -= 1
        else:
            state["speed_fixed"] -= 0x4000
            state["height_fixed"] += state["speed_fixed"]
            if state["height_fixed"] <= 0:
                state.update(state=3, height_fixed=0, speed_fixed=0, timer=10)
    elif phase in (3, 4):
        state["timer"] = max(0, state["timer"] - 1)
        if state["timer"] == 0:
            if phase == 3:
                rng = (rng * 0x19660d + 0x3c6ef35f) & 0xffffffff
                state.update(state=4, timer=(rng >> 16) % 10 + 20)
            else:
                state.update(state=0, timer=40)
    return rng


def level_fixture(*, rider=False):
    # Closed box, height 2. No Nintendo assets needed by this fixture.
    vertices = [[x, y, z] for y in (0, 2) for z in (-1, 1) for x in (-1, 1)]
    triangles = [[4, 6, 7], [4, 7, 5], [0, 1, 3], [0, 3, 2],
                 [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                 [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return {
        "schema_version": 1, "id": "ds_thwomp_test", "name": "DS nominal Thwomp fixture",
        "spawn": {"position": [0 if rider else 5, 2.45 if rider else 0.45, 0], "yaw": 0},
        "bounds": {"min": [-20, -20, -20], "max": [20, 20, 20]},
        "max_steps": 1500, "physics_profile": "mario64_ds",
        "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
        "platforms": [{"id": "floor", "shape": "box", "position": [0, -0.5, 0], "size": [30, 1, 30]}],
        "meshes": [{"id": "thwomp", "position": [0, 0, 0], "vertices": vertices, "triangles": triangles,
                    "motion": {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0,
                               "ds_thwomp": {"unit_scale": 0.01, "ground_y": 0, "rise_y": 4, "texture_frames": 5}}}],
    }


class FloorProbe(unittest.TestCase):
    def test_evidence_rejects_missing_regressions_and_overstated_source_scope(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/ttc_ds_original.json")
        from ds_thwomp_evidence import evidence_errors
        measured = json.loads((ROOT / "benchmarks/ds_thwomp_20261124.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence_errors(ROOT, measured), [])
        for kind in ("scope", "rows", "cycle", "source"):
            report = copy.deepcopy(measured)
            if kind == "scope":
                report["original_game_equivalence"] = True
            elif kind == "rows":
                report["ds_raw_replays"]["results"].pop()
            elif kind == "cycle":
                report["native_cycle_check"]["comparisons"] = 1
            else:
                report["primary_source"]["commit"] = "unverified-source"
            with self.subTest(kind=kind):
                self.assertTrue(evidence_errors(ROOT, report))

    def test_static_probe_uses_upward_floor_below_source_height(self):
        mesh = {"vertices": [[-2, 0, -2], [-2, 0, 2], [2, 4, -2],
                             [-2, 10, -2], [-2, 10, 2], [2, 10, -2]],
                "triangles": [[0, 1, 2], [3, 4, 5]]}
        self.assertEqual(contract.static_floor(mesh, [0, 3, -1], .01), 2)
        self.assertEqual(contract.static_floor(mesh, [10, 3, 10], .01), 3.5)
        mesh["triangles"] = [[2, 1, 0]]
        self.assertEqual(contract.static_floor(mesh, [0, 3, -1], .01), 3.5)


@unittest.skipUnless(READY, "needs a built native library")
class NativeThwomp(unittest.TestCase):
    def test_a_falling_thwomp_crushes_who_stands_under_it(self):
        with tempfile.TemporaryDirectory() as directory:
            for x, crushed in ((0, True), (3, False)):
                level = level_fixture()
                level["spawn"]["position"][0] = x
                path = Path(directory) / f"level_{x}.json"
                path.write_text(json.dumps(level), encoding="utf-8")
                with BatchEnv(path, num_envs=1, seed=0) as env:
                    env.set_ds_thwomp(400 * 4096, 0, 1, 5, 0)
                    end = None
                    for frame in range(60):
                        env.step(np.zeros((1, 5), np.float32))
                        thwomp = env.state(0)["ds_thwomps"]["thwomp"]
                        if env.terminated[0]:
                            end = thwomp
                            break
                    if crushed:
                        # Dead on the first control with less room than his height over the floor.
                        self.assertEqual((end["state"], end["height_fixed"] // 4096), (2, 136))
                    else:
                        self.assertIsNone(end)

    def test_frames_rng_pose_rays_and_snapshot_follow_the_source_cycle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level_fixture()), encoding="utf-8")
            with BatchEnv(path, num_envs=3, seed=0) as env:
                expected = [{"state": 0, "timer": 40, "hold": 0, "height_fixed": 0,
                             "speed_fixed": 0, "texture_frame_fixed": 0} for _ in range(3)]
                seeds = list(range(3))
                phases = set()
                actions = np.zeros((3, 5), np.float32)
                for frame in range(600):
                    env.step(actions)
                    for i in range(3):
                        seeds[i] = source_step(expected[i], seeds[i])
                        state = env.state(i)
                        self.assertEqual(state["ds_thwomps"]["thwomp"], expected[i], (frame, i))
                        self.assertEqual(state["ds_rng_state"], seeds[i])
                        self.assertAlmostEqual(state["mesh_poses"]["thwomp"]["position"][1],
                                               expected[i]["height_fixed"] / 4096 * .01, places=5)
                        phases.add(expected[i]["state"])
                    if frame % 60 == 0:
                        rays = np.repeat(np.array([[[0, 8, 0, 0, -1, 0]]], np.float32), 3, axis=0)
                        distances = env.raycast(rays, 20)[:, 0]
                        np.testing.assert_allclose(distances, [6 - s["height_fixed"] / 4096 * .01
                                                              for s in expected], atol=1e-5)
                self.assertEqual(phases, set(range(5)))
                with ExitStack() as stack:
                    saved = [stack.enter_context(env.snapshot(i)) for i in range(3)]
                    for _ in range(200):
                        env.step(actions)
                    after = [env.state(i) for i in range(3)]
                    for i, snapshot in enumerate(saved):
                        env.restore(snapshot, mask=np.arange(3) == i)
                    for _ in range(200):
                        env.step(actions)
                    self.assertEqual([env.state(i) for i in range(3)], after)

    def test_rider_is_carried_by_the_rising_collision_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level_fixture(rider=True)), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=1) as env:
                for _ in range(35):
                    env.step(np.zeros((1, 5), np.float32))
                state = env.state(0)
                self.assertTrue(state["grounded"])
                self.assertGreater(state["position"][1], 5.5)
                self.assertEqual(state["health"], 8)

    def test_invalid_actor_motion_combinations_are_rejected(self):
        for key, value in (("texture_frames", 0), ("unit_scale", 0), ("rise_y", -1)):
            level = level_fixture()
            level["meshes"][0]["motion"]["ds_thwomp"][key] = value
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.json"
                path.write_text(json.dumps(level), encoding="utf-8")
                with self.assertRaises(NativeError):
                    with BatchEnv(path, num_envs=1):
                        pass


if __name__ == "__main__":
    unittest.main()
