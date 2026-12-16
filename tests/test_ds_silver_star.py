"""Source-bounded Silver Star dynamics and native snapshot/pickup contracts."""
from contextlib import ExitStack, contextmanager
import json
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
from mario_rl.env import _find_library, NativeError

READY = _find_library(None).is_file()


class SilverStarEvidence(unittest.TestCase):
    def test_report_retains_source_boundaries_and_all_imported_cohorts(self):
        from ds_silver_star_evidence import evidence_errors
        measured = json.loads((ROOT / "benchmarks/ds_silver_star_20261125.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence_errors(ROOT, measured), [])
        for mutation in ("equivalence", "goal", "rows", "cohort", "source", "native"):
            report = copy.deepcopy(measured)
            if mutation == "equivalence": report["original_game_equivalence"] = True
            if mutation == "goal": report["full_start_goal_proof"] = True
            if mutation == "rows": report["source_method_oracle"]["rows"].pop()
            if mutation == "cohort": report["imported_zero_input_samples"].pop()
            if mutation == "source": report["primary_source"]["commit"] = "unverified"
            if mutation == "native": report["native_sha256"] = "unverified"
            with self.subTest(mutation=mutation):
                self.assertTrue(evidence_errors(ROOT, report))


def fixture(*, floor=False, player=(40, .45, 0), locked=True):
    return {
        "schema_version": 1, "id": "silver_star_fixture", "name": "Silver Star fixture",
        "physics_profile": "mario64_ds", "max_steps": 1500,
        "spawn": {"position": list(player), "yaw": 0},
        "bounds": {"min": [-1000, -1000, -1000], "max": [1000, 1000, 1000]},
        "gravity": {"mode": "uniform", "vector": [0, -.1, 0]},
        "metadata": {"scale": 10},
        "platforms": ([{"id": "floor", "shape": "box", "position": [0, -.5, 0],
                        "size": [200, 1, 200]}] if floor else []),
        "collectibles": [{"id": "silver", "kind": "star", "position": [0, 0, 0],
                          "radius": 1, "value": 1,
                          "requires": {"red_coins": 99} if locked else {},
                          "source": {"silver_star": True, "param": 23}}],
    }


@contextmanager
def environment(level, **kwargs):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "level.json"
        path.write_text(json.dumps(level), encoding="utf-8")
        with BatchEnv(path, **kwargs) as env:
            yield env


@unittest.skipUnless(READY, "needs a built native library")
class NativeSilverStar(unittest.TestCase):
    def test_elevated_free_flight_does_not_round_trip_the_integer_accumulator(self):
        level = fixture()
        level["collectibles"][0]["position"] = [11, 84, 7]
        with environment(level) as env:
            initial = env.state(0)["ds_silver_stars"]["silver"]["position_fixed"]
            x, y, z = initial
            speed = 32 * 4096
            for frame in range(1, 151):
                speed = max(-32 * 4096, speed - 11 * 512)
                y += speed
                env.step(np.zeros((1, 5), np.float32))
                self.assertEqual(env.state(0)["ds_silver_stars"]["silver"]["position_fixed"],
                                 [x, y, z], frame)

    def test_free_vertical_motion_and_timer_follow_ds_30_hz_not_player_gravity(self):
        # daStar_c::SetDefaultGravity + dActor_c::UpdatePos: acceleration is
        # applied before translation. These are source 20.12 words per frame.
        with environment(fixture(), num_envs=3) as env:
            y, speed = 0, 32 * 4096
            for frame in range(1, 151):
                speed = max(-32 * 4096, speed - 11 * 512)
                y += speed
                env.step(np.zeros((3, 5), np.float32))
                for i in range(3):
                    state = env.state(i)
                    actor = state["ds_silver_stars"]["silver"]
                    self.assertEqual(actor["position_fixed"], [0, y, 0], (frame, i))
                    self.assertEqual(actor["speed_y_fixed"], speed)
                    self.assertEqual(actor["pickup_timer"], max(0, 15 - frame))
                    self.assertEqual(actor["pickup_ready"], frame >= 16)
                    self.assertEqual(actor["reference_resets"], 0)
                    np.testing.assert_allclose(state["collectible_positions"]["silver"],
                                               [0, y / 4096 * .01, 0], atol=1e-5)

    def test_pickup_cannot_bypass_delay_and_collected_actor_stops(self):
        with environment(fixture(player=(0, 3.4, 0), locked=False)) as env:
            for frame in range(1, 17):
                env.step(np.zeros((1, 5), np.float32))
                state = env.state(0)
                self.assertEqual(state["stars"], int(frame == 16), frame)
            position = state["collectible_positions"]["silver"]
            for _ in range(20):
                env.step(np.zeros((1, 5), np.float32))
            self.assertEqual(env.state(0)["collectible_positions"]["silver"], position)
            self.assertFalse(env.state(0)["success"])

    def test_flat_floor_bounce_moves_away_from_near_player_toward_far_player(self):
        for x, sign in [(4, -1), (40, 1)]:
            with self.subTest(x=x), environment(fixture(floor=True, player=(x, .45, 0))) as env:
                for frame in range(100):
                    env.step(np.zeros((1, 5), np.float32))
                    state = env.state(0)
                    actor = state["ds_silver_stars"]["silver"]
                    if actor["horizontal_speed_fixed"]:
                        self.assertEqual(actor["speed_y_fixed"], 23 * 4096 - 11 * 512)
                        self.assertAlmostEqual(state["collectible_positions"]["silver"][0], sign * .12, places=5)
                        self.assertAlmostEqual(state["collectible_positions"]["silver"][1],
                                               .8 + (23 - 1.375) * .01, places=5)
                        break
                else:
                    self.fail("actor did not bounce from the reference floor")

    def test_wall_reflection_and_ceiling_contact_do_not_pass_through_solids(self):
        level = fixture(floor=True)
        level["platforms"].extend([
            {"id": "wall", "shape": "box", "position": [2, 5, 0], "size": [1, 10, 20]},
            {"id": "ceiling", "shape": "box", "position": [0, 3, 0], "size": [20, 1, 20]},
        ])
        with environment(level) as env:
            xs, ys = [], []
            for _ in range(120):
                env.step(np.zeros((1, 5), np.float32))
                x, y, _ = env.state(0)["collectible_positions"]["silver"]
                xs.append(x); ys.append(y)
            self.assertLess(max(xs), .85)  # wall near face 1.5, radius .8
            self.assertLess(max(ys), 2.1)   # discrete 30-Hz contact, not a sweep
            self.assertTrue(any(b < a - .05 for a, b in zip(xs, xs[1:])))

    def test_snapshot_reset_and_below_level_recovery_preserve_full_actor_state(self):
        level = fixture()
        level["bounds"]["min"][1] = -5
        with environment(level, num_envs=2) as env, ExitStack() as stack:
            action = np.zeros((2, 5), np.float32)
            for _ in range(25):
                env.step(action)
            saved = [stack.enter_context(env.snapshot(i)) for i in range(2)]
            for _ in range(150):
                env.step(action)
            after = [env.state(i) for i in range(2)]
            self.assertGreater(after[0]["ds_silver_stars"]["silver"]["reference_resets"], 0)
            for i, snapshot in enumerate(saved):
                env.restore(snapshot, mask=np.arange(2) == i)
            for _ in range(150):
                env.step(action)
            self.assertEqual([env.state(i) for i in range(2)], after)
            env.reset()
            self.assertEqual(env.state(0)["ds_silver_stars"]["silver"]["position_fixed"], [0, 0, 0])
            self.assertEqual(env.state(0)["ds_silver_stars"]["silver"]["reference_resets"], 0)

    def test_import_scale_is_respected_and_invalid_scale_is_rejected(self):
        for scale in (1, 10, 100):
            level = fixture()
            level["metadata"]["scale"] = scale
            with self.subTest(scale=scale), environment(level) as env:
                env.step(np.zeros((1, 5), np.float32))
                self.assertAlmostEqual(env.state(0)["collectible_positions"]["silver"][1],
                                       (32 - 1.375) * scale / 1000, places=5)
        for scale in (0, -10, "invalid"):
            level = fixture()
            level["metadata"]["scale"] = scale
            with self.subTest(scale=scale), self.assertRaises(NativeError), environment(level):
                pass

    def test_other_profiles_kinds_inactive_variants_and_goals_remain_static(self):
        for mode in ("profile", "kind", "provenance", "inactive", "goal"):
            level = fixture()
            if mode == "profile": level["physics_profile"] = "mario64"
            if mode == "kind": level["collectibles"][0]["source"]["param"] = 7
            if mode == "provenance": level["collectibles"][0]["source"] = "legacy provenance"
            if mode == "goal":
                level.update(default_variant="main", variants=[{"id": "main", "goal_star": "silver"}])
            if mode == "inactive":
                level.update(default_variant="active", variants=[{"id": "active"}, {"id": "other"}])
                level["collectibles"][0]["variants"] = ["other"]
            with self.subTest(mode=mode), environment(level) as env:
                env.step(np.zeros((1, 5), np.float32))
                state = env.state(0)
                self.assertNotIn("ds_silver_stars", state)
                if mode != "inactive":
                    self.assertEqual(state["collectible_positions"]["silver"], [0, 0, 0])

    def test_imported_five_stars_move_even_when_the_clock_is_stopped(self):
        from retail_guard import require_local_asset

        path = ROOT / "levels/ttc_ds_original.json"
        require_local_asset(path)
        for clock in ("slow", "fast", "stopped"):
            with self.subTest(clock=clock), BatchEnv(path, variant="star_7_" + clock) as env:
                before = env.state(0)
                self.assertEqual(len(before["ds_silver_stars"]), 5)
                env.step(np.zeros((1, 5), np.float32))
                after = env.state(0)
                for key in before["ds_silver_stars"]:
                    self.assertAlmostEqual(after["collectible_positions"][key][1]
                                           - before["collectible_positions"][key][1], .30625, places=4)
        with BatchEnv(path, variant="star_1_stopped") as env:
            self.assertNotIn("ds_silver_stars", env.state(0))
