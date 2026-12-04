"""The Super Mario 64 DS Amp: the oracle against the game, and the native actor and shock against the oracle."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from ds_amp_oracle import STANDING, Amp, touches
from measure_sm64ds_amp import compare
from mario_rl import BatchEnv
from mario_rl.env import NativeError, _find_library

READY = _find_library(None).is_file()
# Metres per game unit, and the centre of the fixture's orbit: its cylinder starts 40 cm below.
SCALE, CENTRE = 0.01, (0.0, 0.8, 0.0)


def fixture(param=2, **changes):
    level = {"schema_version": 1, "id": "ds_amp_test", "name": "DS Amp fixture",
             "spawn": {"position": [-1.8, 0.45, 0], "yaw": 0},
             "bounds": {"min": [-30, -20, -30], "max": [30, 30, 30]}, "max_steps": 5000,
             "physics_profile": "mario64_ds", "player_physics": {"ds_motion": True},
             "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
             "platforms": [{"id": "floor", "shape": "box", "position": [0, -0.5, 0], "size": [40, 1, 40]}],
             "enemies": [{"id": "amp", "kind": "ds_amp", "position": list(CENTRE), "radius": 0.45,
                          "ds_amp": {"param": param, "unit_scale": SCALE}}]}
    level.update(changes)
    return level


def units(position, grounded):
    """A level position of Mario's body centre as the 20.12 place of his cylinder's foot, from the orbit's centre: on
    the floor the game places it one control of gravity, 4 units, below his feet."""
    feet = (position[0], position[1] - 0.45 - 4 * SCALE * grounded, position[2])
    return tuple((value - centre) / SCALE * 4096 for value, centre in zip(feet, CENTRE))


class Recorded(unittest.TestCase):
    def test_every_update_and_shock_matches_the_game(self):
        with ZipFile(ROOT / "benchmarks/sources/ds_amp_20261204.zip") as archive:
            record = json.loads(archive.read("recordings.json"))
        self.assertTrue(record["second_run_identical"])
        total = 0
        for name, scene in record["scenes"].items():
            with self.subTest(scene=name):
                compared, shocks, differences = compare(scene)
                self.assertEqual(differences, [])
                self.assertGreater(compared, 140)
                self.assertGreater(shocks, 0)
                total += shocks
                # Electrocuted for 30 controls, motionless, with 30 controls left of not being hurt; then 36 more.
                states = [row["mario"]["state"] for row in scene["samples"]]
                first = next(i for i, state in enumerate(states) if state == 0x21071E4)
                held = [row["mario"] for row in scene["samples"][first:first + 30]]
                self.assertEqual([row["invincible"] for row in held], list(range(30, 0, -1)))
                self.assertEqual(len({(row["x"], row["y"], row["z"]) for row in held}), 1)
                after = scene["samples"][first + 30]["mario"]
                self.assertNotEqual(after["state"], 0x21071E4)
                self.assertEqual(after["invincible"], 36)
        self.assertGreaterEqual(total, 5)


@unittest.skipUnless(READY, "needs a built native library")
class NativeAmp(unittest.TestCase):
    def run_level(self, level, controls, check):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=0) as env:
                check(env, controls)

    def test_the_amp_circles_and_shocks_as_the_oracle_says(self):
        for param in (0, 1, 2, 3):
            with self.subTest(param=param):
                self.run_level(fixture(param), 700, lambda env, controls: self.follow(env, controls, param))

    def follow(self, env, controls, param):
        amp = Amp(param)
        actions = np.zeros((1, 5), np.float32)
        before = env.state(0)
        health, shocks, frozen, safe = before["health"], [], 0, 0
        for control in range(controls):
            met = touches(amp.cylinder((0, 0, 0)), units(before["position"], before["grounded"]), STANDING)
            looks = amp.update()
            env.step(actions)
            state = env.state(0)
            safe = max(0, safe - 1)
            frozen = max(0, frozen - 1)
            if looks and met and not safe:
                amp.shocked()
                shocks.append(control)
                health, safe, frozen = health - 1, 66, 30
            native = state["ds_amps"]["amp"]
            self.assertEqual((native["turn"], native["yaw"], native["orbit"], native["timer"], native["active"]),
                             (amp.turn, amp.yaw, amp.orbit, amp.timer, amp.active), control)
            self.assertEqual(state["health"], health, control)
            if 0 < frozen < 30:
                self.assertEqual(state["position"], before["position"], control)
                self.assertEqual(state["ds_shock"], frozen - 1, control)
            before = state
            if health == 0:
                break
        # The small orbit passes through Mario; the large one stays clear of him.
        if param & 2:
            self.assertGreater(len(shocks), 2)
            self.assertTrue(all(b - a >= 75 for a, b in zip(shocks, shocks[1:])))
        else:
            self.assertEqual(shocks, [])

    def test_a_shocked_mario_ignores_the_pad(self):
        def check(env, controls):
            actions = np.zeros((1, 5), np.float32)
            for _ in range(controls):
                env.step(actions)
                if env.state(0)["ds_shock"]:
                    break
            at = env.state(0)["position"]
            self.assertGreater(env.state(0)["ds_shock"], 0)
            actions[:] = (1, 0, 1, 0, 0)
            for _ in range(29):
                env.step(actions)
                self.assertEqual(env.state(0)["position"], at)
            for _ in range(10):
                env.step(actions)
            self.assertNotEqual(env.state(0)["position"], at)

        self.run_level(fixture(), 300, check)

    def test_snapshots_restore_the_amp_and_the_shock(self):
        def check(env, controls):
            actions = np.zeros((1, 5), np.float32)
            for _ in range(controls):
                env.step(actions)
            with env.snapshot(0) as saved:
                for _ in range(200):
                    env.step(actions)
                after = env.state(0)
                env.restore(saved)
                for _ in range(200):
                    env.step(actions)
                self.assertEqual(env.state(0), after)

        self.run_level(fixture(), 60, check)

    def test_an_amp_needs_the_ported_movement_and_its_record(self):
        broken = fixture()
        del broken["enemies"][0]["ds_amp"]
        for level in (fixture(player_physics={}), broken):
            with self.assertRaisesRegex(NativeError, "ds_amp"):
                self.run_level(level, 1, lambda env, controls: None)


if __name__ == "__main__":
    unittest.main()
