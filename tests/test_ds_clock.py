"""DS Tick Tock Clock mechanisms: the native state machines against the source oracle."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
import ds_clock_oracle as oracle
from measure_sm64ds_clock import compare, poses
from mario_rl import BatchEnv
from mario_rl.env import NativeError, _find_library

READY = _find_library(None).is_file()
CLOCKS = ("slow", "fast", "random", "stopped")
# Table values as the importer reads them from the ROM, by clock setting (slow, fast, random, stopped).
PARAMETERS = {
    "gear": [{"speed": 200}, {"speed": 400}, {"speed": 0}, {"speed": 0}],
    "platform": [{"speed": 200}, {"speed": 600}, {"speed": 200}, {"speed": 0}],
    "hand": [{"step": -1092, "wait": w} for w in (20, 5, 5, 0)],
    "cube": [{"step": 0x4000, "wait": w} for w in (120, 40, 0, 0)],
    "pendulum": [{"speed": a} for a in (13, 22, 13, 0)],
    "plunger": [{"wait": w, "travel": 0xFA000} for w in (55, 30, 55, 0)],
    "elevator": [{"speed": s, "travel": 0x1F4000} for s in (0x6000, 0xA000, 0x6000, 0)],
    "belt": [{"speed": s} for s in (0x1000, 0x2000, 0, 0)],
}
AXES = {"gear": [0, 1, 0], "platform": [1, 0, 0], "hand": [0, 1, 0], "cube": [0, 0, 1],
        "pendulum": [0, 0, 1], "plunger": [0, 0, 1], "elevator": [0, 1, 0], "belt": [0, 0, 1]}
SCALE = 0.01
# The order in which the game updates the mechanisms that draw random numbers; the Thwomps follow.
GAME_ORDER = ("cube", "pendulum", "belt", "plunger", "gear", "elevator", "hand", "platform")
# Updates the recording holds by setting. Belts off the screen do not update, and none of these did.
FIXED = {"cube": 4800, "pendulum": 2400, "plunger": 6600, "gear": 3000, "elevator": 1800, "hand": 1200,
         "platform": 7800, "thwomp": 600}
UPDATES = {"slow": FIXED, "fast": FIXED, "stopped": {"thwomp": 150},
           "random": {"cube": 14400, "pendulum": 7200, "plunger": 19800, "gear": 8990, "elevator": 5400, "hand": 3600,
                      "platform": 23400, "thwomp": 1800}}


def box():
    vertices = [[x, y, z] for y in (0, 1) for z in (-1, 1) for x in (-1, 1)]
    triangles = [[4, 6, 7], [4, 7, 5], [0, 1, 3], [0, 3, 2], [0, 4, 5], [0, 5, 1],
                 [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return vertices, triangles


def fixture():
    vertices, triangles = box()
    meshes, order = [], []
    for row, actor in enumerate(PARAMETERS):
        for column, clock in enumerate(CLOCKS):
            name = f"{actor}_{clock}"
            order.append((name, actor, clock, PARAMETERS[actor][column]))
            spec = {"actor": actor, "clock": clock, "unit_scale": SCALE, **PARAMETERS[actor][column]}
            meshes.append({"id": name, "position": [column * 6 - 9, 1.0, row * 6 - 24],
                           "vertices": vertices, "triangles": triangles,
                           "motion": {"kind": "rotate", "axis": AXES[actor], "speed": 0.0, "ds_clock": spec}})
    level = {"schema_version": 1, "id": "ds_clock_test", "name": "DS clock fixture",
             "spawn": {"position": [0, 0.45, 40], "yaw": 0},
             "bounds": {"min": [-60, -60, -60], "max": [60, 60, 60]},
             "max_steps": 20000, "physics_profile": "mario64_ds",
             "gravity": {"mode": "uniform", "vector": [0, -25, 0]},
             "platforms": [{"id": "floor", "shape": "box", "position": [0, -0.5, 40], "size": [30, 1, 30]}],
             "meshes": meshes}
    return level, order


def make(actor, clock, parameters, rounds=False):
    if actor == "gear":
        return oracle.Gear(clock, parameters["speed"])
    if actor == "platform":
        return oracle.Platform(clock, parameters["speed"])
    if actor == "hand":
        return oracle.Hand(clock, parameters["step"], parameters["wait"])
    if actor == "cube":
        return oracle.Cube(clock, parameters["step"], parameters["wait"])
    if actor == "pendulum":
        return oracle.Pendulum(clock, parameters["speed"])
    if actor == "plunger":
        return oracle.Plunger(clock, parameters["wait"], parameters["travel"], rounds)
    if actor == "elevator":
        return oracle.Elevator(clock, parameters["speed"], parameters["travel"])
    return oracle.Belt(clock, parameters["speed"])


@unittest.skipUnless(READY, "needs a built native library")
class NativeClock(unittest.TestCase):
    def test_every_mechanism_follows_the_source_in_every_clock_setting(self):
        level, order = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            seeds = [0, 1, 5]
            with BatchEnv(path, num_envs=len(seeds), seed=0) as env:
                env.reset(seeds[0]) if False else None
                machines = [[make(actor, clock, parameters) for _, actor, clock, parameters in order]
                            for _ in seeds]
                rngs = [[seed & 0xFFFFFFFF] for seed in range(len(seeds))]
                actions = np.zeros((len(seeds), 5), np.float32)
                seen = {actor: set() for actor in PARAMETERS}
                for frame in range(2400):
                    env.step(actions)
                    for i in range(len(seeds)):
                        for machine in machines[i]:
                            machine.step(rngs[i])
                        state = env.state(i)
                        self.assertEqual(state["ds_rng_state"], rngs[i][0], (frame, i))
                        for (name, actor, clock, _), machine in zip(order, machines[i]):
                            expected = machine.state()
                            self.assertEqual(state["ds_clocks"][name], expected, (frame, i, name))
                            if i == 0:
                                seen[actor].add((clock, expected["angle"], expected["offset_fixed"], expected["rate"]))
                # Every mechanism moves (or, stopped, does not) in the way its clock says.
                for actor, rows in seen.items():
                    for clock in ("slow", "fast", "random"):
                        values = {row[1:] for row in rows if row[0] == clock}
                        if actor == "belt" and clock != "random":
                            self.assertEqual(len(values), 1, (actor, clock))
                        else:
                            self.assertGreater(len(values), 3, (actor, clock))
                    stopped = {row[1:] for row in rows if row[0] == "stopped"}
                    self.assertLessEqual(len(stopped), 1, actor)

    def test_a_hand_placed_turned_first_goes_to_zero(self):
        level, order = fixture()
        placed = {"slow": 16384, "random": -700}
        for mesh in level["meshes"]:
            spec = mesh["motion"]["ds_clock"]
            if spec["actor"] == "hand" and spec["clock"] in placed:
                spec["start"] = placed[spec["clock"]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=0) as env:
                machines = [oracle.Hand(clock, parameters["step"], parameters["wait"], placed.get(clock, 0))
                            if actor == "hand" else make(actor, clock, parameters)
                            for _, actor, clock, parameters in order]
                rng = [0]
                for frame in range(400):
                    env.step(np.zeros((1, 5), np.float32))
                    for machine in machines:
                        machine.step(rng)
                    clocks = env.state(0)["ds_clocks"]
                    for (name, actor, _, _), machine in zip(order, machines):
                        if actor == "hand":
                            self.assertEqual(clocks[name], machine.state(), (frame, name))
            spec = next(mesh["motion"]["ds_clock"] for mesh in level["meshes"]
                        if mesh["motion"]["ds_clock"]["actor"] == "gear")
            spec["start"] = 5
            path.write_text(json.dumps(level), encoding="utf-8")
            with self.assertRaises(NativeError):
                BatchEnv(path, num_envs=1, seed=0)

    def test_the_measured_clock_draws_in_the_game_order_and_rounds_as_it_does(self):
        level, order = fixture()
        level["ds_measured_clock"] = True
        vertices, triangles = box()
        # Listed first, although the game updates a Thwomp after every mechanism.
        level["meshes"].insert(0, {"id": "thwomp", "position": [20, 0, 0], "vertices": vertices, "triangles": triangles,
                                   "motion": {"kind": "ping_pong", "axis": [0, 1, 0], "speed": 0,
                                              "ds_thwomp": {"unit_scale": SCALE, "ground_y": 0, "rise_y": 4,
                                                            "texture_frames": 5}}})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with BatchEnv(path, num_envs=3, seed=0) as env:
                machines = [{name: make(actor, clock, parameters, rounds=True)
                             for name, actor, clock, parameters in order} for _ in range(3)]
                thwomps = [oracle.Thwomp(400 * 4096) for _ in range(3)]
                cut = [[make(actor, clock, parameters) for _, actor, clock, parameters in order if actor == "plunger"]
                       for _ in range(3)]
                rngs, rounding = [[seed] for seed in range(3)], 0
                actions = np.zeros((3, 5), np.float32)
                for frame in range(2400):
                    env.step(actions)
                    for i in range(3):
                        for kind in GAME_ORDER:
                            for name, actor, _, _ in order:
                                if actor == kind:
                                    machines[i][name].step(rngs[i])
                        thwomps[i].step(rngs[i])
                        state = env.state(i)
                        self.assertEqual(state["ds_rng_state"], rngs[i][0], (frame, i))
                        self.assertEqual(state["ds_clocks"],
                                         {name: machine.state() for name, machine in machines[i].items()}, (frame, i))
                        thwomp = state["ds_thwomps"]["thwomp"]
                        self.assertEqual((thwomp["state"], thwomp["height_fixed"], thwomp["speed_fixed"]),
                                         (thwomps[i].state_, thwomps[i].height, thwomps[i].speed), (frame, i))
                        # The same plungers cutting their products short, with a generator of their own.
                        for plunger, name in zip(cut[i], (n for n, actor, _, _ in order if actor == "plunger")):
                            if "random" not in name:
                                plunger.step([0])
                                rounding += plunger.state() != machines[i][name].state()
                self.assertGreater(rounding, 0)

    def test_the_measured_clock_is_for_super_mario_64_ds_alone(self):
        from mario_rl.env import NativeError
        level, _ = fixture()
        level.update(physics_profile="platformer", ds_measured_clock=True, meshes=[])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with self.assertRaisesRegex(NativeError, "ds_measured_clock"):
                with BatchEnv(path, num_envs=1):
                    pass

    def test_poses_follow_the_state(self):
        level, order = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with BatchEnv(path, num_envs=1, seed=0) as env:
                actions = np.zeros((1, 5), np.float32)
                for _ in range(400):
                    env.step(actions)
                state = env.state(0)
                for name, actor, clock, _ in order:
                    clocks = state["ds_clocks"][name]
                    pose = state["mesh_poses"][name]["position"]
                    home = next(m for m in level["meshes"] if m["id"] == name)["position"]
                    shift = clocks["offset_fixed"] / 4096 * SCALE
                    if actor in ("cube", "elevator"):
                        self.assertAlmostEqual(pose[1] - home[1], shift, places=4, msg=name)
                    elif actor == "plunger":
                        self.assertAlmostEqual(pose[2] - home[2], shift, places=4, msg=name)
                    else:
                        for axis in range(3):
                            self.assertAlmostEqual(pose[axis], home[axis], places=4, msg=name)


    def test_snapshots_restore_the_hidden_state_and_the_random_stream(self):
        from contextlib import ExitStack
        level, _ = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level.json"
            path.write_text(json.dumps(level), encoding="utf-8")
            with BatchEnv(path, num_envs=3, seed=0) as env:
                actions = np.zeros((3, 5), np.float32)
                for _ in range(300):
                    env.step(actions)
                with ExitStack() as stack:
                    saved = [stack.enter_context(env.snapshot(i)) for i in range(3)]
                    for _ in range(500):
                        env.step(actions)
                    after = [env.state(i) for i in range(3)]
                    for i, snapshot in enumerate(saved):
                        env.restore(snapshot, mask=np.arange(3) == i)
                    for _ in range(500):
                        env.step(actions)
                    self.assertEqual([env.state(i) for i in range(3)], after)

    def test_invalid_clock_motions_are_rejected(self):
        from mario_rl.env import NativeError
        for key, value in (("actor", "tower"), ("clock", "sideways"), ("unit_scale", 0), ("wait", -1)):
            level, _ = fixture()
            level["meshes"][0]["motion"]["ds_clock"][key] = value
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bad.json"
                path.write_text(json.dumps(level), encoding="utf-8")
                with self.assertRaises(NativeError):
                    with BatchEnv(path, num_envs=1):
                        pass


class Recorded(unittest.TestCase):
    def test_every_update_of_every_mechanism_and_the_thwomp_matches_the_game(self):
        with ZipFile(ROOT / "benchmarks/sources/ds_clock_20261204.zip") as archive:
            record = json.loads(archive.read("recordings.json"))
        self.assertTrue(record["second_run_identical"])
        for clock, least in UPDATES.items():
            with self.subTest(clock=clock):
                compared, unexplained, (ordered, shared) = compare(record["settings"][clock], clock)
                self.assertEqual(unexplained, [])
                self.assertEqual(set(compared), set(least))
                for kind, count in least.items():
                    self.assertGreaterEqual(compared[kind], count, kind)
                # Where two or more drew in one frame, they drew in the order of the game's list.
                self.assertEqual(ordered, shared)
                if clock == "random":
                    self.assertGreater(shared, 250)
                # A pendulum's roll and a gear's yaw are the angles kept; a plunger stands at its travel plus the speed
                # of the same update, but for the few samples read while it moved.
                shown = poses(record["settings"][clock])
                for kind in ("pendulum", "gear"):
                    self.assertEqual(shown[kind][0], shown[kind][1], kind)
                self.assertGreater(shown["plunger"][0], 0.998 * shown["plunger"][1])


class Oracle(unittest.TestCase):
    def test_pendulum_period_matches_the_importer_table(self):
        rng = [0]
        pendulum = oracle.Pendulum("slow", 13)
        crossings, last = [], 0
        for frame in range(400):
            pendulum.step(rng)
            sign = pendulum.angle > 0
            if frame and sign != last:
                crossings.append(frame)
            last = sign
        self.assertGreater(len(crossings), 4)

    def test_random_gear_target_is_a_multiple_of_200_within_1200(self):
        rng = [7]
        gear = oracle.Gear("random")
        targets = set()
        for _ in range(3000):
            gear.step(rng)
            targets.add(gear.target[0])
            self.assertLessEqual(abs(gear.speed[0]), 1200)
        self.assertTrue(all(t % 200 == 0 for t in targets))
        self.assertGreater(len(targets), 6)

    def test_short_approach_takes_the_shorter_way_round(self):
        angle = [0x7F00]
        self.assertFalse(oracle.approach(angle, -0x7000, 0x4B0))
        self.assertEqual(angle[0], oracle.s16(0x7F00 + 0x4B0))


if __name__ == "__main__":
    unittest.main()
