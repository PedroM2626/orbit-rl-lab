"""Compare unmodified imported levels and opt-in retail physics across a whole route."""
import argparse
import json
import math
from pathlib import Path

import galaxy_enemies
from route_physics import load, run, samples, summary
from dolphin_telemetry import mechanism_phase
from calibrate_emulator_start import COURSES, ROOT

# Platforms of the last course turn only while the camera shows them. These are the controls by
# which the recorded route meets each one ahead of the scene clock, read from the game's memory.
TURNED = {
    "koopavs3rotatestepd_e3b32d1b9e71": 21.0,
    "koopavs3rotatestepa_aef1eec75845": 86.7,
    "koopavs3rotatestepb_e3705a78679c": 61.9,
    "koopavs3rotatestepa_683cd379c2f3": 598.0,
    "koopavs3rotatestepa_fcf2f1f9e2a2": 80.7,
    "koopavs3rotatestepsa_cad0132c1720": 121.4,
    "koopavs3rotatestepsa_ae3a71850abb": 595.4,
    "koopavs3rotatestepsa_c5d635d58f18": 242.9,
    "koopavs3rotatestepsa_76d836c9e664": 262.5,
    "koopavs3rotatestepsa_6394c8500e91": 506.9,
    "koopavs3rotatestepsa_2e423d7a1437": 390.9,
}


# Where Mario stands when the game hands over control, in game units.
START = {"twisty": (0, -1150, 500), "ttc": (1470, -4710, 128)}


def route_phase(course, first):
    """Initial mechanism clock in controls, fitted to the local entry slots."""
    if course == "ttc":
        # Measured from the first platform's pitch in ds8, before any delay.
        return 274
    # Sweet Sweet's belts, read from the running game: 32 pieces over two runs.
    return max(0, mechanism_phase(first) + (6 if course == "sweet-sweet" else 0))


class LateBelts:
    """The belts of Sweet Sweet that stand still until the camera shows them.

    The simulator starts them where Mario crosses a plane, up to nine controls early or late,
    which puts them up to 1 m wrong. The running game tells where they are.
    """

    def __init__(self, level):
        self.belts = []
        for mesh in level.get("meshes", []):
            motion = mesh.get("motion") or {}
            if (motion.get("activation") or {}).get("kind") == "beyond" and "path" in motion:
                path = motion["path"]
                self.belts.append((mesh["id"], mesh["position"][0], abs(path[0][0] - path[-1][0]), motion["path_speed"]))

    def clocks(self, state):
        """Seconds that each belt has run, by mesh. The first piece read is the one that starts nearest."""
        if not self.belts or not state.get("belts"):
            return {}
        _, start, length, speed = min(self.belts, key=lambda belt: belt[1])
        gone = start - state["belts"][0]
        seconds = 0. if abs(gone) < .005 else gone % length / speed
        return {belt[0]: seconds for belt in self.belts}


def center_mechanisms(level):
    """Upgrade a pre-lava import in memory without invalidating its fixed replays."""
    rotations = {o["id"]: o["rotation"] for o in level.get("source_objects", []) if "rotation" in o}
    for mesh in level.get("meshes", []):
        if mesh["id"].startswith("lavafloatingstep"):
            rotation = rotations[mesh["id"].rsplit("_collision_", 1)[0]]
            mesh["motion"] = dict(kind="rotate", axis=[-row[1] for row in rotation],
                                  speed=0., phase=0., lava_step=True)
    galaxy_enemies.upgrade(level)
    for field in level.get("gravity_fields", []):
        if not field.get("follow"):
            continue
        # All six lights fit this one start when read frame by frame in the game. Their legs take whole frames.
        field["follow"].setdefault("start_seconds", 380 / 60)
        motion = field["follow"].get("motion", {})
        path = motion.get("path", [])
        leg = sum(math.dist(a, b) for a, b in zip(path, path[1:])) / motion["path_speed"] * 60 if path else 0
        for pause in motion.get("path_pauses", []):
            # The legacy carriers have 49, 50 or 60 frames at the ends.
            frames = round(60 * pause["seconds"])
            if frames in (49, 50, 60):
                pause["seconds"] = (2 * frames + 2) / 60
            if abs(60 * pause["seconds"] - round(60 * pause["seconds"])) < 1e-3:
                pause["seconds"] += max(0, math.ceil(leg - 1e-3) - leg) / 60


def standing_start(level, course):
    """The foot test needs him standing on the floor, not with his centre in it or high above it."""
    if course in START:
        for place in [level, *level.get("variants", [])]:
            if place.get("spawn"):
                place["spawn"]["position"] = [x / 100 + .45 * (axis == 1) for axis, x in enumerate(START[course])]


def galaxy_motion(level, course):
    """Flight, landing and Cloud Mario as read from Mario's velocity in 30 recorded Dolphin runs."""
    physics = level["player_physics"]
    standing_start(level, course)
    if course == "twisty":
        # The importer guesses a copy of Mario that chases him and kills him after 250 controls of rest.
        # In this mission of the game he stood still for 6,298 controls and then finished the course.
        for clone in level.get("clones", []):
            clone["variants"] = [v for v in clone.get("variants", []) if v != "spinning_spinning"]
        level["clones"] = [clone for clone in level.get("clones", []) if clone["variants"]]
    # Super Mario Galaxy 2 drives its long jump a little less than the first game.
    physics["galaxy_air"] = dict(acceleration=[.0665, .0775], lean=[1.08, 1.16]) if course == "twisty" else {}
    physics.update(air_gravity_scale=32.4 / 28, long_jump_gravity_scale=17.1 / 28, air_fall_max_speed=None)
    if isinstance(physics.get("ground_response"), dict):
        physics["ground_response"].update(undriven_drag=2.92)
        if physics["ground_response"].get("turn"):
            physics["ground_response"]["turn"]["swing"] = {}
    if any(item["kind"] == "cloud_flower" for item in level.get("collectibles", [])):
        level["cloud"] = dict(level.get("cloud") or {}, lifetime=394 / 60, fade_seconds=62 / 60, measured_spawn=True, change_controls=32,
                              stationary_jump=dict(launch_speed=14.4, gravity_scale=32.4 / 28, release_multiplier=2.))


def calibrated(level, course, foot=True, refine=True):
    physics = level.setdefault("player_physics", {})
    if course == "ttc":
        physics.update(ds_motion=True, ds_walk_only=True)
        if refine:
            standing_start(level, course)
            # Fit the upper hand's starting yaw independently of the fast
            # platform clock. Its tip points along local +Z. This is an
            # absolute angle so applying the profile twice is harmless.
            for mesh in level.get("meshes", []):
                if mesh["id"] == "ds_ttc_mech_ct_mecha10_a0_t0_038_fast":
                    mesh["rotation"][1] = 120 * math.tau / 600
    else:
        physics.update(galaxy_floor_stick=True, air_fall_max_speed=4.2)
        if foot:
            if course == "center":
                center_mechanisms(level)
            physics["galaxy_foot"] = {} if course == "sweet-sweet" else {"wall_radius": 0.30}
            if refine and course == "center":
                physics["galaxy_foot"]["step_up"] = .65
                for mesh in level.get("meshes", []):
                    steps = TURNED.get(mesh["id"].removesuffix("_collision_0"))
                    if steps is not None:
                        mesh["motion"]["phase"] = mesh["motion"]["speed"] * steps / 30
                for launcher in level.get("launchers", []):
                    if launcher["id"] == "superspindriver_3c33b45347b9":
                        # First spin at 7109, motion starts halfway through control 7135.
                        launcher["charge_seconds"] = 25.5 / 30
            if refine:
                galaxy_motion(level, course)
                return level
        if not isinstance(physics.get("air_spin_response"), dict):
            return level
        for key, speed, acceleration, tail, measured in (
            ("long_jump_drive", 1.575, .215, .18, True),
            ("jump_spin_drive", 2.75, .22, .15, False),
        ):
            physics["air_spin_response"][key] = dict(
                initial_speed=speed, acceleration_per_control=acceleration, max_speed=4.5,
                tail_acceleration_per_control=tail, coast_multiplier=.96, measured_directions=measured)
    return level


def training_level(level, course):
    """The calibrated level without what an agent could lean on although its physics is not measured.

    Balloon Mario flies up at a guessed speed. A route search rose 47 m of the clock with it, which
    says nothing about the game.
    """
    level = calibrated(level, course)
    level["collectibles"] = [c for c in level.get("collectibles", []) if course != "ttc" or c["kind"] != "power_flower"]
    return level


def ds_samples(rows):
    data = []
    for index, row in enumerate(rows):
        player = row["player"]
        following = rows[min(index+1, len(rows)-1)]
        # The desired angle is read after the pad reaches the actor, including camera rotation.
        mask = following["mask"]
        if mask & 128:
            raise ValueError("This DS profile is for agents without Y")
        angle = following["player"]["stick"] * math.tau / 65536
        moving = float(bool(mask & 15))
        heading = player["heading"] * math.tau / 65536
        speed = player["speed"] * .30 / 4096
        grounded = bool(player["collision"] & 1)
        rise = 0. if grounded else player["rise"] * .30 / 4096
        velocity = [speed * math.sin(heading), rise, speed * math.cos(heading)]
        row.update(grounded=grounded, keys=["jump"] if mask & 32 else [], velocity=velocity)
        data.append(dict(feet=[v / 100 for v in row["position"]], velocity=velocity,
                         grounded=grounded, up=[0, 1, 0],
                         action=[moving*math.sin(angle), moving*math.cos(angle), float(bool(mask & 32)),
                                 float(bool(mask & 512)), 0.],
                         skip=math.dist(row["position"], following["position"]) > 150))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", choices=COURSES)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path, default=ROOT / "target/route/release/examples/probe_dynamics.exe")
    args = parser.parse_args()
    course = args.course
    name, variant = COURSES[course]
    base = ROOT / "levels" / (name + ".json")
    rows = load(args.trace)
    if course == "center":
        from center_course import course_prefix
        rows = course_prefix(rows)
        variant = "course_before_bowser"
    data = ds_samples(rows) if course == "ttc" else samples(rows)
    previous_phase = 274 if course == "ttc" else mechanism_phase(rows[0])
    previous_variant = variant
    preroll = route_phase(course, rows[0])
    args.output.mkdir(parents=True, exist_ok=False)
    candidate = args.output / base.name
    candidate.write_text(json.dumps(calibrated(json.loads(base.read_text(encoding="utf8")), course)), encoding="utf8")
    previous = args.output / "previous.json"
    previous.write_text(json.dumps(calibrated(json.loads(base.read_bytes()), course, refine=False)))
    result = dict(course=course, variant=variant, samples=len(rows), preroll=preroll,
                  previous_phase=previous_phase, previous_variant=previous_variant)
    for tag, path in [("base", base), ("previous", previous), ("calibrated", candidate)]:
        old = tag == "previous"
        records = run(args.probe, path, previous_variant if old else variant, data,
                      previous_phase if old else preroll, 5)
        result[tag] = summary(rows, records)
        if tag == "previous":
            worst = sorted(records, key=lambda r: math.hypot(*r["errors"][-1]["position"]), reverse=True)
            indices = {r["index"] for r in worst[:math.ceil(len(worst) / 10)]}
        if tag != "base":
            subset = [r for r in records if r["index"] in indices]
            if len(subset) != len(indices):
                raise ValueError("Inconsistent route windows")
            result[tag]["hardest_previous_decile"] = summary(rows, subset)["all"]
        print(tag, result[tag]["all"], flush=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
