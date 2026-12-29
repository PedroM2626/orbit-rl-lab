"""Live policies for tools/dolphin_robustness.py. Each call maps game RAM to buttons."""
import copy
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # every thread reserves memory, and many emulators run at once
import numpy as np  # noqa: E402

from dolphin_imitation import Observation, decide  # noqa: E402
from dolphin_telemetry import ground_axes, mechanism_phase, world_direction  # noqa: E402
from ds_floor import Floor  # noqa: E402
from route_physics import tangent  # noqa: E402
from calibrate_retail_routes import LateBelts, route_phase  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPEED = 0.6  # units per 60 Hz frame to metres per second
POLE = "0x21077fc"  # Mario's state on a pole of the DS game


class Tree:
    """Decision tree fitted to one demonstration by tools/dolphin_imitation.py."""

    def __init__(self, path):
        self.model = json.loads(Path(path).read_text())
        self.reset()

    def reset(self):
        self.observation = Observation()

    def __call__(self, state):
        if (self.observation.previous is None and self.model["course"] == "center"
                and math.dist(state["position"], (14950, -4100.269, 115000)) < 1):
            self.observation.rest = max(0, (state["scene_frame"] - 403) // 2)
        return decide(self.model, self.observation(state))


class CenterRunner(Tree):
    """Imitate the route to the launch, then use live feedback on the stairs."""

    def reset(self):
        from center_course import StairClimb
        if self.model["course"] != "center":
            raise ValueError("Expected a Center imitation model")
        super().reset()
        self.stairs = StairClimb()

    def __call__(self, state):
        keys = self.stairs.control(state)
        return super().__call__(state) if keys is None else keys


class Stick:
    """Turn a world heading into one of eight stick directions, carrying the rounding error.

    `across` is what a run on the ground leaves of the side of a slanted stick.
    """

    def __init__(self, across=1.):
        self.error = np.zeros(2)
        self.across = across

    def feedback(self, requested, delivered):
        """Correct quantization debt when a held stick replaces a command."""
        def vector(keys):
            v = np.array([int("d" in keys) - int("a" in keys),
                          int("w" in keys) - int("s" in keys)])
            return v / max(1., np.linalg.norm(v))
        self.error = np.clip(self.error + vector(requested) - vector(delivered), -.75, .75)

    def __call__(self, state, heading):
        axes = ground_axes(state)
        length = math.hypot(*heading)
        if axes is None or length < 0.1:
            self.error[:] = 0
            return []
        wanted = np.array([np.dot(axes[0], heading), np.dot(axes[1], heading)]) / length
        target = wanted + self.error
        angle = round(math.atan2(target[1], target[0]) / (math.pi / 4)) * (math.pi / 4)
        actual = np.array([math.cos(angle), math.sin(angle)])
        x, y = np.rint(actual * 1.2)
        if self.across != 1. and state["grounded"]:
            actual[0] *= self.across
            actual /= np.linalg.norm(actual)
        self.error = np.clip(target - actual, -0.5, 0.5)
        return [k for k, on in (("d", x > 0), ("a", x < 0), ("w", y > 0), ("s", y < 0)) if on]


class Turning:
    """The fire bars and turning platforms of Center of the Universe. In the game they only turn while the camera shows
    them, so the clock does not tell their angle and the copy takes it from the running game."""

    # For each entry of dolphin_telemetry.TURNING: the platform and the column of its matrix that is read.
    PLATFORMS = (("e3b32d1b9e71", 1), ("aef1eec75845", 2), ("e3705a78679c", 0), ("683cd379c2f3", 0),
                 ("fcf2f1f9e2a2", 2), ("cad0132c1720", 2), ("ae3a71850abb", 2), ("c5d635d58f18", 2),
                 ("76d836c9e664", 2), ("6394c8500e91", 2), ("2e423d7a1437", 2))

    def __init__(self, level):
        self.bars = [(h["id"], h["position"]) for h in level.get("hazards", []) if h.get("kind") == "fire_bar"]
        placed = {o["id"].rsplit("_", 1)[-1]: o["rotation"] for o in level.get("source_objects", []) if "rotation" in o}
        meshes = {m["id"].split("_")[-3]: m for m in level.get("meshes", []) if "_collision_" in m["id"]}
        self.jets = [(h["id"], h["flame_jet"], h["source"]["class"] == "LavaSteam", h["position"])
                     for h in level.get("hazards", []) if h.get("kind") == "flame_jet"]
        self.platforms, self.names = [], None
        self.enemies = [(e["id"], e["galaxy_actor"]["kind"], e["position"])
                        for e in level.get("enemies", []) if e.get("galaxy_actor")]
        self.dossuns = [(m["id"], m["position"], m["motion"]["axis"], m["motion"]["drop_cycle"])
                        for m in level.get("meshes", [])
                        if (m.get("motion") or {}).get("drop_cycle")]
        self.dossun_prev = {}
        self.placed = None
        if all(name in placed and name in meshes for name, _ in self.PLATFORMS):
            from dolphin_telemetry import TURNING, turned
            for (name, column), (_, _, axis, speed) in zip(self.PLATFORMS, TURNING["KoopaBattleVs3Galaxy"]):
                motion = meshes[name]["motion"]
                start = turned([row[column] for row in placed[name]], axis, speed)
                self.platforms.append((meshes[name]["id"], start, 360 / speed, motion["phase"] / motion["speed"]))

    def show(self, state, mirror):
        for (mesh, start, period, late), now in zip(self.platforms, state.get("turning") or ()):
            if now is not None:
                mirror.set_mesh_clock(mesh, (now - start - late * 30) % period / 30)
        bars = state.get("fire_bars") if self.bars else None
        if bars and self.names is None:
            self.names = [min(self.bars, key=lambda b: math.dist(b[1], [x / 100 for x in bar[:3]]))[0] for bar in bars]
            if len(set(self.names)) < len(self.names):
                raise ValueError("The fire bars of the game are not those of the level")
        for name, bar in zip(self.names or (), bars or ()):
            mirror.set_fire_bar(name, bar[3:])
        self.show_enemies(state, mirror)
        for place in (state.get("moving") or ()) if self.dossuns else ():
            if place is None:
                continue
            mid, pos0, ax, dc = min(self.dossuns, key=lambda d: math.dist(d[1], place))
            if math.dist(pos0, place) > dc["travel"] + 4.0:
                continue
            s = max(0.0, min(dc["travel"], sum((a - b) * c for a, b, c in zip(place, pos0, ax))))
            prev = self.dossun_prev.get(mid, s)
            self.dossun_prev[mid] = s
            ab, fl, gr, ri = dc["above_frames"], dc["fall_frames"], dc["ground_frames"], dc["rise_frames"]
            tr = max(1e-6, dc["travel"])
            if s >= tr - 0.05:
                frame = ab * 0.5
            elif s <= 0.05:
                frame = ab + fl + gr * 0.5
            elif s < prev - 0.01:
                frame = ab + fl * ((tr - s) / tr) ** 0.5
            else:
                frame = ab + fl + gr + ri * (s / tr)
            mirror.set_mesh_clock(mid, frame / 60.0)
        for *place, now, frames in (state.get("jets") or ()) if self.jets else ():
            name, spec, steam = min(self.jets, key=lambda j: math.dist(j[3], [x / 100 for x in place]))[:3]
            burns, rests = spec["full_seconds"] + spec["shrink_seconds"], spec["rest_seconds"]
            # The time since it began to burn at which each state begins in the copy, and how much of it is left there.
            begin, last = {"burn": (0, burns), "end": (burns, 1.5), "up": (0, spec["grow_seconds"]),
                           "keep": (spec["grow_seconds"], spec["full_seconds"] - spec["grow_seconds"]),
                           "down": (spec["full_seconds"], spec["shrink_seconds"]),
                           "sign": (burns + rests - 1.5, 1.5)}.get(
                               now, (burns + 1.5, 2.0) if steam else (burns, rests - 1.5))
            wait = now == "switch"  # It has not begun its cycle.
            mirror.set_flame_jet(name, begin + (0 if wait else min(frames / 60, last - 0.02)))

    def show_enemies(self, state, mirror):
        """The Dry Bones and the Bullet Bills. Each object of the game belongs to the enemy whose place it had first; a
        Bullet Bill that is not flying rests at its launcher or where it burst."""
        speeds = state.get("enemy_speeds")
        if not speeds or not self.enemies or not hasattr(mirror._lib, "mrl_set_galaxy_actor"):
            return
        if self.placed is None:
            self.placed = [min(self.enemies, key=lambda e: math.dist(e[2], place)) for place in state["enemies"]]
            if len({e[0] for e in self.placed}) < len(self.placed):
                raise ValueError("The enemies of the game are not those of the level")
        for (name, kind, home), place, speed in zip(self.placed, state["enemies"], speeds):
            flies = math.hypot(*speed) > 1 or 0.05 < math.dist(home, place) < 2.2
            mirror.set_galaxy_actor(name, place, speed, kind == "karon" or flies)


class SimulatorPolicy:
    """A network trained in the simulator. Mechanisms come from a copy on the game's clock."""

    def __init__(self, argument):
        sys.path[:0] = [str(ROOT / "python"), str(ROOT / "examples")]
        import torch
        import train_sweet_pure_rl as T
        from mario_rl import BatchEnv
        from mario_rl.rollout import crouch_masked_in_air

        path, _, mode = argument.partition("@")
        mode, _, recovery = mode.partition("+")
        if recovery not in ("", "contact"):
            raise ValueError(f"Unknown recovery mode: {recovery}")
        self.reactive = recovery == "contact"
        torch.set_num_threads(1)
        self.torch, self.T, self.sample = torch, T, mode.startswith("sample")
        self.seed = int(mode[6:] or 0) if self.sample else 0
        saved = torch.load(path, map_location="cpu", weights_only=False)
        arguments = json.loads((Path(path).parent / "training_args.json").read_text())
        self.mask_obs = bool(saved.get("mask_obs", False))
        self.mask_clock = bool(saved.get("mask_clock", False))
        self.across = arguments.get("stick_across") or 1.
        self.air_crouch = not crouch_masked_in_air(saved)
        self.actions = np.array(saved.get("actions", T.ACTIONS), dtype=np.float32)[:, :5]
        self.held = np.array(saved.get("held_actions", saved.get("actions", T.HOLD)), dtype=np.float32)[:, :5]
        if saved.get("crouch_tap"):
            self.held[:, 3] = 0.0
        self.repeat = int(saved.get("repeat", 2))
        self.jump_hold = bool(saved.get("jump_hold", False))
        self.model = T.Policy(T.FEATURE_DIM, len(self.actions), saved["model"]["body.0.weight"].shape[0])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        level, variant = os.environ.get("MARIO_RL_MIRROR_LEVEL") or arguments["level"], arguments["variant"]
        self.phase_offset = 0
        if folder := os.environ.get("MARIO_RL_TRANSFER_PROFILE"):
            profile = json.loads((Path(folder) / "report.json").read_text())
            if profile.get("accepted") is False:
                raise ValueError("Calibration did not improve validation runs")
            if "level_sha256" in profile:
                import hashlib
                if hashlib.sha256(Path(level).read_bytes()).hexdigest() != profile["level_sha256"]:
                    raise ValueError("Calibration belongs to another level revision")
            expected = {"twisty": "spinning_spinning", "sweet-sweet": "scenario_1",
                        "center": "course_before_bowser", "ttc": "star_4_fast"}
            if expected[profile["course"]] != variant or Path(level).stem != profile["course"].replace("-", "_") + "_retail":
                raise ValueError("Calibration belongs to another course")
            level = Path(folder) / Path(level).name
            self.phase_offset = int(profile["changes"].get("phase", 0))
        self.goal = np.asarray(T.goal_position(Path(level), variant))
        loaded = json.loads(Path(level).read_text(encoding="utf-8"))
        self.max_steps = loaded.get("max_steps", 18000)
        self.late_belts = LateBelts(loaded)
        self.turning = Turning(loaded)
        rules = loaded.get("player_physics") or {}
        self.digital, self.ds_body = bool(rules.get("ds_pad")), bool(rules.get("ds_body"))
        self.mirror = BatchEnv(level, variant=variant, num_envs=1, seed=0)
        self.reset()

    def reset(self):
        self.started = False
        self.count = 0
        self.stick = Stick(getattr(self, "across", 1.))
        self.facing = np.array([0., 0., -1.])
        self.torch.manual_seed(self.seed)
        self.progress = 0.
        self.paused_controls = 0
        self.await_delivery = False
        self.pending = None
        self.last_grounded = None
        self.interrupted = False
        self.redecisions = 0
        self.known, self.follows, self.last_keys = True, 0, []
        self.jump_down = self.keep = False

    def sync_pose(self, state):
        up = -np.array(state["gravity"])
        centre = np.array(state["position"]) / 100 + up * 0.45
        velocity = np.array(state["velocity"]) * SPEED
        follows = hasattr(self.mirror._lib, "mrl_follow")
        if getattr(self, "ds_body", False):
            self.follow_ds(state)
        elif follows:
            belts = getattr(self, "late_belts", None)
            for mesh, seconds in (belts.clocks(state) if belts else {}).items():
                self.mirror.set_mesh_clock(mesh, seconds)
            if turning := getattr(self, "turning", None):
                turning.show(state, self.mirror)
            self.mirror.follow(centre, velocity, state["grounded"], up)
        return up, centre, velocity, follows

    def pressed(self, state, row, axes):
        """The direction buttons for an action. A level with `ds_pad` walks unless Y is held, and on a pole the pad
        itself counts: up climbs."""
        x, z = (float(part) for part in row[:2])
        push = math.hypot(x, z)
        if getattr(self, "digital", False) and state.get("state") == POLE:
            if push < 0.1:
                return []
            return [key for key, part in (("d", x), ("a", -x), ("w", z), ("s", -z)) if part > 0.38 * push]
        keys = self.stick(state, np.asarray(row[:2]) @ axes)
        if keys and getattr(self, "digital", False) and push > 0.75:
            keys.append("run")
        return keys

    def moved(self, state, keys, axes):
        """The simulator's stick for these buttons."""
        if getattr(self, "digital", False):
            if state.get("state") == POLE:
                pad = np.array([("d" in keys) - ("a" in keys), ("w" in keys) - ("s" in keys)], float)
                return pad / max(1., np.linalg.norm(pad))
            if "run" not in keys:
                return axes @ self.pushed(state, keys) * 0.5
        return axes @ self.pushed(state, keys)

    def pushed(self, state, keys):
        """Where the simulator's copy goes with these buttons."""
        return world_direction(state, keys, getattr(self, "across", 1.) if state["grounded"] else 1.)

    def follow_ds(self, state):
        """The copy keeps the game's clock and Thwomp. Its Mario is put on the game's only where they part, since the
        copy knows contacts that the game's memory does not show."""
        from compare_sm64ds_course import CODES, OFF, player
        self.mirror.set_ds_thwomp(*state["thwomp_state"])
        if "thrower_state" in state:
            self.mirror.set_ds_thrower(*state["thrower_state"])
        here = np.asarray(state["position"]) / 100 + [0, 0.45, 0]
        away = float(np.linalg.norm(self.mirror.observations[0, :3] * 50 - here))
        known = state["state"] in CODES
        if known and (away > OFF or not self.started or not getattr(self, "known", True)):
            self.follows = getattr(self, "follows", 0) + self.started
            self.mirror.follow_ds(player(dict(p=state["player"], keys=self.last_keys)))
        self.known = known

    def features(self, state):
        up, centre, velocity, follows = self.sync_pose(state)
        raw = self.mirror.observations[:1].copy()
        if getattr(self, "ds_body", False):
            return self.assemble(raw, np.linalg.norm(self.goal - centre))
        flat = velocity - up * np.dot(velocity, up)
        if np.linalg.norm(flat) > 0.25:
            self.facing = flat / np.linalg.norm(flat)
        raw[0, 0:3], raw[0, 3:6] = centre / 50, velocity / 20
        if state.get("stage") == "ttc" and "heading" in state:
            yaw = state["heading"] * math.tau / 65536
            raw[0, 9:12] = [math.sin(yaw), 0., math.cos(yaw)]
        elif not follows:
            raw[0, 9:12] = self.facing
        raw[0, 12] = float(bool(state["grounded"]))
        # DS omits max_health and may report unknown health. Preserve a real zero.
        raw[0, 13] = (1.0 if state.get("health") is None else
                      state["health"] / (state.get("max_health") or 3))
        delta = self.goal - centre
        # State::observe uses the local gravity frame, including inverted planets.
        right, forward = tangent(up)
        raw[0, 18:21] = np.asarray([right, up, forward]) @ delta / 50
        raw[0, 21] = np.linalg.norm(delta) / 100
        return self.assemble(raw, np.linalg.norm(delta))

    def assemble(self, raw, distance):
        from mario_rl.sensors import body_rays
        T, distance = self.T, float(distance)
        rays = self.mirror.raycast(body_rays(raw, T.RAYS), 12.0)
        if self.mask_obs:
            raw[:, 14:17] = 0
            raw[:, 24:64] = 0
        seconds = (1 - raw[:, 17]) * self.max_steps / 30
        phase = [f(2 * math.pi * seconds / p) for p in T.PERIODS for f in (np.sin, np.cos)]
        out = np.concatenate([raw, np.clip(rays / 12, 0, 1), np.stack(phase, 1), (seconds / 60)[:, None]], axis=1)
        if self.mask_clock:
            out[:, 17] = 0
            out[:, 64 + len(T.RAYS):] = 0
        self.start = getattr(self, "start", distance) if self.started else distance
        self.progress = max(self.progress, round(self.start - distance, 2))
        return out.astype(np.float32)

    def __call__(self, state):
        # In the DS sign interaction the camera continues moving while the
        # mechanism clock is stopped. Do not advance the network or mirror.
        if state.get("stage") == "ttc" and state.get("state") == "0x210758c":
            self.paused_controls += 1
            return ["A"] if self.paused_controls % 12 == 0 else []
        # In Center of the Universe, the final launch star preview temporarily snaps Mario to
        # the boss entrance pose while waiting for dialogue acknowledgement (release between presses).
        # Do not advance the network or mirror while the preview dialogue is open.
        if (state.get("stage") == "KoopaBattleVs3Galaxy" and state.get("scenario") == 1
                and math.dist(state["position"], (60608.625, 35397.46, 129950.08)) < 50):
            self.paused_controls += 1
            return ["jump"] if (self.paused_controls - 1) % 17 < 3 else []
        self.paused_controls = 0
        idle = np.zeros((1, 5), np.float32)
        if not self.started:
            self.mirror.reset(seed=0)
            # The DS telemetry reads the clock of the mechanisms itself.
            if "clock" in state:
                phase = state["clock"]
            elif state["stage"] == "BeltConveyerExGalaxy":
                phase = route_phase("sweet-sweet", state)
            else:
                phase = mechanism_phase(state)
            for _ in range(max(0, phase + self.phase_offset)):
                if not getattr(self, "ds_body", False) and hasattr(self.mirror._lib, "mrl_follow"):
                    self.mirror.follow(np.array(state["position"]) / 100 - np.array(state["gravity"]) * 0.45,
                                       np.zeros(3), state["grounded"], -np.array(state["gravity"]))
                self.mirror.step(idle)
        # On the first control after a missed input or a contact transition
        # the held action may no longer make sense. Ask the same actor again.
        if (getattr(self, "reactive", False) and self.count % self.repeat
                and (self.interrupted or self.last_grounded != state["grounded"])):
            self.count += self.repeat - self.count % self.repeat
            self.redecisions += 1
        self.last_grounded = state["grounded"]
        self.interrupted = False
        if self.count % self.repeat == 0:
            with self.torch.no_grad():
                logits, _ = self.model(self.torch.as_tensor(self.features(state)))
            self.action = int(self.torch.distributions.Categorical(logits=logits).sample()
                              if self.sample else logits.argmax(-1))
            row = self.actions[self.action]
            if getattr(self, "jump_hold", False):
                from mario_rl.rollout import keep_jump
                self.keep = bool(self.jump_down and keep_jump(np.array([True]), self.mirror.observations[:1])[0])
                self.jump_down = self.keep or bool(self.held[self.action][2] > 0.5)
        else:
            # Held inputs still advance contacts, facing and pickups in the mirror.
            self.sync_pose(state)
            row = self.held[self.action]
        if getattr(self, "keep", False):
            row = np.array(row)
            row[2] = 1.
        self.started = True
        self.count += 1
        axes = np.asarray(tangent(-np.asarray(state["gravity"])))
        keys = self.pressed(state, row, axes)
        played = np.asarray(row, np.float32)[None, :5].copy()
        played[0, :2] = self.moved(state, keys, axes)
        if not self.air_crouch and not state["grounded"]:
            played[0, 3] = 0.
        keys += ["jump"] * bool(row[2] > 0.5) + ["spin"] * bool(row[4] > 0.5)
        if played[0, 3] > 0.5:
            keys.append("crouch")
        self.last_keys = list(keys)
        if getattr(self, "await_delivery", False):
            self.pending = (state, axes, played)
        else:
            self.mirror.step(played)
        return keys

    def delivered(self, requested, actual):
        """Apply one physical input, including a held previous command, to the mirror."""
        if self.pending is None:
            return  # dialogue with frozen clock
        state, axes, played = self.pending
        self.pending = None
        if set(requested) != set(actual):
            self.interrupted = True
            self.last_keys = list(actual)
            self.stick.feedback(requested, actual)
            played[0, :2] = self.moved(state, actual, axes)
            played[0, 2:] = [key in actual for key in ("jump", "crouch", "spin")]
        self.mirror.step(played)


DEFAULTS = dict(look=8.0, clock=-7.8, turn=60.0, speed=0.01, lead=6.0, side=0.0, gain=1.0, copy=0.0)
# Practice samples these as mean and spread. clock is a natural logarithm.
SPREAD = dict(look=4.0, clock=1.0, turn=15.0, speed=0.006, lead=4.0, side=0.12, gain=0.3, copy=0.3)


class Tracker:
    """Follow a recorded route with feedback from live position, velocity and camera.

    The reference supplies the plan. Every decision finds where Mario is on it,
    steers toward the route ahead and presses the buttons that belong there. The
    route is split at places with fixed ground. There the policy waits until the
    mechanisms ahead are where the reference met them, so each section starts the
    same whatever happened before. Parameters are tuned per section by practice.
    """

    BACK, AHEAD = 3, 12
    STUCK = 20  # steps in one place before he goes on to the next buttons of the route
    BELOW, HOP = 40, 14  # steps in one place below the route before he jumps, and how long he holds that jump
    PASSED = 40  # rows after the start of a section where a landing no longer counts as arriving there
    FROZEN = 6  # steps with the same angle before a platform counts as standing still, one may be a lost frame

    def __init__(self, argument):
        model = argument if isinstance(argument, dict) else json.loads(Path(argument).read_text())
        model = copy.deepcopy(model)
        rows = self.reference(model)
        self.model = model
        self.falls = 0  # times the policy had to find the route again
        self.sections = [dict(s, params=dict(DEFAULTS, **s.get("params", {}))) for s in model["sections"]]
        self.phase = [self.clock(r) for r in rows]
        self.position = np.array([r["position"] for r in rows]) / 100
        self.velocity = np.array([r["velocity"] for r in rows]) * SPEED
        self.grounded = np.array([bool(r["grounded"]) for r in rows])
        moved = np.linalg.norm(np.diff(self.position, axis=0, append=self.position[-1:]), axis=1)
        self.belts = [r.get("belts") for r in rows]
        self.turning = [r.get("turning") for r in rows]
        self.moving = [r.get("moving") for r in rows]
        self.keys = [r["keys"] for r in rows[1:]] + [[]]
        # Without buttons only time passes, also while he still slows down or a platform carries him.
        idle = np.array([not k for k in self.keys])
        self.resting = self.grounded & (moved < np.where(idle, 0.12, 0.015))
        # `way` is the direction of a stretch that tools replaced by an even run.
        self.heading = np.array([r.get("way") or world_direction(r, k) for r, k in zip(rows, self.keys)], float)
        # Rows where the reference holds the stick and yet hardly moves: something stops it there.
        slow = np.linalg.norm(self.velocity, axis=1) < 2.5
        self.pushing = np.array([self.grounded[i] and np.linalg.norm(self.heading[i]) > 0.1
                                 and bool(slow[i + 2:i + 11].all()) for i in range(len(rows))])
        self.reset()

    clock = staticmethod(mechanism_phase)

    @staticmethod
    def reference(model):
        """`cuts` removes stretches of the recorded run that tried something again. Starts keep the old numbers."""
        rows = [json.loads(line) for line in (ROOT / model["reference"]).read_text(encoding="utf-8").splitlines()]
        kept = [i for i in range(len(rows)) if not any(a <= i < b for a, b in model.get("cuts", []))]
        for section in model["sections"]:
            section.setdefault("recorded", section["start"])
            section["start"] = kept.index(section["recorded"])
        return [rows[i] for i in kept]

    def reset(self, section=0):
        """Start before the wait of one section."""
        self.section = section
        self.index = self.sections[section]["start"] if section else -1
        self.row = self.sections[section]["start"]  # place of the wait, later than the start after some falls
        self.holding = True
        self.stick = Stick()
        self.progress = 0.
        self.remaining = None
        self.target = None
        self.departed = None  # clock at which this section started, when the model uses `sync`
        self.turned = None  # platform angles one step ago
        self.frozen = {}  # steps that a platform kept its angle
        self.stuck = 0  # steps on the ground without getting on along the route
        self.hop = 0  # steps left of a jump up to the route after he landed below it
        self.before = None  # place of the object of a `gate` one step ago
        self.again = False  # a jump did not happen and needs a new press
        self.away = 0  # steps on a floor off the route
        self.foes = self.foes_before = None  # places of the enemies now and one step ago
        self.distance = None  # to the enemy that the section waits for

    @property
    def params(self):
        return self.sections[self.section]["params"]

    def wait(self, state):
        """Steps left until the mechanisms match the reference.

        `period` repeats everything ahead exactly. `mechanisms` lists pairs of period
        and speed in metres per step when no short common period exists. The policy then
        takes the first moment at which every one is `within` this distance of its place in
        the reference. A third number asks for it that many steps behind its place there.
        `slack` is the number of steps a section may start late instead of waiting a period.
        `turning` lists platform, period and speed for platforms that only turn while the
        camera shows them. Their live angle replaces the clock, unless they stand still now.
        `gate` names an object that goes back and forth and must be where the reference had it.
        `belt` gives the metres per step of a conveyor that does not follow the scene
        clock. Its live position then replaces the clock.
        A fourth number asks for a platform that many steps behind its place there.
        `passed` is (enemy, near, far): he starts only while that enemy of the live game goes
        away from him and is between these distances in metres.
        `pace` keeps him at the clock of the route: behind it he leaves out the moments without the
        stick, ahead of it he waits on the floor for the mechanisms.
        """
        section = self.sections[self.section]
        now = self.clock(state)
        passed = True
        if "passed" in section:
            which, near, far = section["passed"]
            away = float(np.linalg.norm(np.subtract(state["enemies"][which], np.array(state["position"]) / 100)))
            passed = self.distance is not None and away > self.distance and near < away < far
            self.distance = away
        if "gate" in section:
            # An object that goes back and forth: wait until it passes the same place the same way.
            which, i = section["gate"], self.row
            here, before = np.array(state["moving"][which]), self.before
            self.before, self.target = here, now
            if before is None:
                return 1
            away = np.linalg.norm(here - self.moving[i][which])
            same = np.dot(here - before, np.subtract(self.moving[i][which], self.moving[i - 1][which])) > 0
            return 0 if same and away < 0.3 else 1
        if self.target is None or section.get("turning"):
            start = self.row
            lead = round(self.params["lead"])
            late = now - self.phase[start] + lead
            if section.get("belt"):
                late = round((self.belts[start][0] - state["belts"][0]) / section["belt"]) + lead
            cycles = [(late + sum(shift), period, speed) for period, speed, *shift in section.get("mechanisms", ())]
            for which, period, speed, *shift in section.get("turning", ()):
                angle = state["turning"][which]
                same = self.turned is not None and angle == self.turned[which]
                self.frozen[which] = self.frozen.get(which, 0) + 1 if same else 0
                if self.frozen[which] < self.FROZEN:
                    cycles.append((angle - self.turning[start][which] + lead + sum(shift), period, speed))
            # A floor that itself moves on cannot be waited on. Being a little late is then better.
            slack = section.get("slack", 0)
            wait = 0
            if cycles:
                steps = np.arange(-slack, section.get("horizon", 1800))
                off = np.zeros(len(steps))
                for behind, period, speed in cycles:
                    off = np.maximum(off, speed * np.abs((steps + behind + period / 2) % period - period / 2))
                best = int(np.flatnonzero(off <= max(section.get("within", 0.25), off.min() + 1e-6))[0])
                while best + 1 < len(off) and off[best + 1] < off[best]:
                    best += 1
                wait = best - slack
            elif section.get("period"):
                wait = int((slack - late) % section["period"]) - slack
            self.target = now + wait
        if self.target <= now and not passed:
            self.target = None
            return 1
        return max(0, self.target - now)

    def watch(self, state):
        """Remember where the enemies were one step ago."""
        if state.get("enemies"):
            self.foes, self.foes_before = np.array(state["enemies"], float), self.foes

    def depart(self):
        self.holding = False
        if self.model.get("sync") is not None:
            self.departed = self.target - (self.row - self.sections[self.section]["start"])

    def astray(self, state):
        """Whether Mario is off the route for good. In Galaxy a fall is fatal and needs no test."""
        return False

    def locate(self, position, velocity, grounded):
        p = self.params
        low = max(0, self.index + 1 - self.BACK)
        high = min(len(self.position), self.index + 2 + self.AHEAD)
        span = np.arange(low, high)
        cost = (np.sum((self.position[span] - position) ** 2, 1)
                + abs(p["speed"]) * np.sum((self.velocity[span] - velocity) ** 2, 1)
                + 0.05 * (self.grounded[span] != grounded)
                + math.exp(p["clock"]) * (span - self.index - 1) ** 2)
        if self.departed is None:
            return int(span[np.argmin(cost)])
        following = self.index + 1
        if (not grounded and 0 < following < len(self.position) and not self.grounded[[following - 1, following]].any()
                and np.linalg.norm(self.position[following] - position) < 1.5):
            return following  # a jump takes the same time wherever it starts, and so does holding its button
        found = int(span[np.argmin(cost)])
        if self.resting[found]:
            # The mechanisms follow the clock, so a pause in the reference is also part of the route.
            first = last = found
            while first > low and self.resting[first - 1]:
                first -= 1
            while last + 1 < len(self.position) and self.resting[last]:
                last += 1
            found = max(first, min(last, self.due))
        low = max(1, low)
        if grounded and not self.grounded[found] and self.grounded[found - 1:low - 1:-1].any():
            # Still on the floor the reference jumped from: the jump is yet to come.
            take = found - 1 - int(np.argmax(self.grounded[found - 1:low - 1:-1]))
            if "jump" in self.keys[take] and np.linalg.norm(self.position[take] - position) < 1:
                found = take
                self.again = found <= self.index
        return found

    def hurry(self, i):
        """Where the route lets go of the stick for a moment, someone behind its clock walks on at once."""
        for k in range(i, min(i + 8, self.due, len(self.position) - 1)):
            if np.linalg.norm(self.heading[k]) > 0.1 or not self.grounded[k] or self.resting[k] or self.keys[k]:
                return k if np.linalg.norm(self.heading[k]) > 0.1 and self.grounded[k] else i
        return i

    def relocate(self, position, grounded):
        """After a hit or a fall Mario stands elsewhere: go on from the nearest floor of the route."""
        away = np.linalg.norm(self.position[self.index] - position)
        self.away = self.away + 1 if grounded and away > 1.5 else 0
        if self.away < 6:
            return False
        self.away = 0
        span = np.arange(max(1, self.index - 250), min(len(self.position) - 1, self.index + 250))
        distance = np.linalg.norm(self.position[span] - position, axis=1) + 9. * ~self.grounded[span]
        nearest = int(np.argmin(distance))
        if distance[nearest] < min(2., 0.6 * away):
            self.index = int(span[nearest])
            self.section = max(k for k, s in enumerate(self.sections) if s["start"] <= self.index)
            self.holding, self.target, self.again = False, None, False
            self.departed = self.now - (self.index - self.sections[self.section]["start"])
            self.falls += 1
            return True
        return False

    @property
    def due(self):
        """Index the reference had at this phase of the mechanisms."""
        return self.sections[self.section]["start"] + self.now - self.departed

    def exact(self, state, position):
        """Whether Mario is where the reference was, at the same moment and with the same camera."""
        i = self.index
        if self.departed is None or i != self.due or np.linalg.norm(self.position[i] - position) > 0.12:
            return False
        if np.linalg.norm(self.heading[i]) < 0.1:
            return True
        pad = [k for k in self.keys[i] if k in "wasd"]
        return float(np.dot(world_direction(state, pad), self.heading[i])) > 0.99

    def __call__(self, state):
        position = np.array(state["position"]) / 100
        velocity = np.array(state["velocity"]) * SPEED
        up = -np.array(state["gravity"])
        grounded = bool(state["grounded"])
        self.now = self.clock(state)
        self.watch(state)
        last, self.index = self.index, self.locate(position, velocity, grounded)
        # Pushing something that does not give way: the buttons that follow may bring him over it.
        self.stuck = self.stuck + 1 if self.index <= last and grounded and not self.holding else 0
        # Where the route lets go of the stick only his speed brings him on, so `pace` goes on at once.
        pace = self.sections[self.section].get("pace")
        if self.stuck > (3 if pace and not self.keys[self.index] else self.STUCK) and np.linalg.norm(self.position[self.index] - position) < 0.5:
            self.index = min(last + 1, len(self.position) - 1)
        if self.hop or self.stuck > self.BELOW and up.dot(self.position[self.index] - position) > 0.5:
            # He came down under the edge that the route lands on, so he jumps up to it.
            self.hop, self.stuck = (self.hop or self.HOP) - 1, 0
            ahead = self.position[min(self.index + 12, len(self.position) - 1)] - position
            return self.stick(state, ahead - up * up.dot(ahead)) + ["jump"]
        if self.departed is not None and self.relocate(position, grounded):
            last = self.index
        following = self.section + 1
        if following < len(self.sections) and self.index >= self.sections[following]["start"] and grounded:
            self.section, self.holding, self.target, self.departed = following, True, None, None
            self.row = self.sections[following]["start"]
            if self.index > self.row + self.PASSED:
                # He flew past the place to wait at, so there is nothing left to wait for.
                self.target = self.now
                self.depart()
                self.departed = None if self.departed is None else self.now - (self.index - self.row)
        start = self.sections[self.section]["start"]
        if self.holding:
            self.remaining = self.wait(state)
            self.turned = state.get("turning")
            if self.remaining == 0:
                self.depart()
            else:
                self.index = start
                back = self.position[start] - position
                back -= up * back.dot(up)
                # Where he would stop if the stick were released now.
                flat = velocity - up * velocity.dot(up)
                want, speed = back - 0.2 * flat, np.linalg.norm(flat)
                # A fast run turns in a wide arc that never meets the place, so he brakes first.
                brake = speed > 4 and (np.linalg.norm(want) < 0.5 or flat.dot(want) < 0.5 * speed * np.linalg.norm(want))
                return self.stick(state, np.zeros(3) if np.linalg.norm(back) < 0.35 or brake else want)
        if grounded and self.departed is not None and pace:
            self.index = self.hurry(self.index)
            early = self.due
            if (early + 2 < self.index and self.grounded[early]
                    and np.linalg.norm(self.position[early] - position) < 2):
                # The platforms ahead are not there yet, so he lets the route catch up with him.
                self.index = early
                k = early + 4 if self.grounded[early:early + 5].all() else early  # a stop costs more than it gains
                need = self.position[k] - position - 0.2 * (velocity - self.velocity[k])
                need = need - up * need.dot(up)
                return self.stick(state, need if np.linalg.norm(need) > 0.25 else np.zeros(3))
        i = self.index
        p = self.params
        self.progress = round(i / (len(self.position) - 1), 4)
        buttons = set(self.keys[i])
        # A press that falls between two located samples still has to happen.
        for k in range(last + 1, i):
            buttons |= {b for b in self.keys[k] if b in ("jump", "spin") and b not in self.keys[max(k - 1, 0)]}
        if self.exact(state, position):
            self.stick.error[:] = 0
            return list(self.keys[i])
        if self.again:
            buttons.discard("jump")  # released once, pressed on the next step
            self.again = False
        ahead = min(i + max(1, round(p["look"])), len(self.position) - 1)
        plan = self.position[ahead] - self.position[i]
        target = self.position[ahead]
        plan = plan - up * plan.dot(up)
        if np.linalg.norm(plan) > 0.3:
            target = target + p["side"] * np.cross(up, plan / np.linalg.norm(plan))
        need = target - position
        need = need - up * need.dot(up)
        heading = self.heading[i]
        if np.linalg.norm(heading) > 0.1 and np.linalg.norm(plan) > 0.3 and np.linalg.norm(need) > 0.1:
            angle = p["gain"] * math.atan2(np.dot(np.cross(plan, need), up), np.dot(plan, need))
            limit = math.radians(p["turn"])
            angle = max(-limit, min(limit, angle))
            heading = (heading * math.cos(angle) + np.cross(up, heading) * math.sin(angle)
                       + up * up.dot(heading) * (1 - math.cos(angle)))
        if grounded and self.pushing[i]:
            # Elsewhere the same push would take him away, so he goes to that place first.
            k = min(i + 2, len(self.position) - 1)
            need = self.position[k] - position - 0.2 * (velocity - self.velocity[k])
            need = need - up * need.dot(up)
            if np.linalg.norm(need) > 0.35:
                heading = need
        elif np.linalg.norm(heading) <= 0.1 and grounded:
            # The reference stands still here, perhaps on a platform that carries it along.
            if self.departed is not None:
                need = self.position[i] - position - 0.2 * (velocity - self.velocity[i])
                need = need - up * need.dot(up)
            if np.linalg.norm(need) > 0.25:
                heading = need
        return self.stick(state, heading) + [b for b in ("jump", "crouch", "spin") if b in buttons]


class Defender(Tracker):
    """The Tracker plus a spin when an enemy of the live game comes close in sections marked `defend`.

    What flies at him turns too slowly to follow a jump, so in sections marked `dodge` he jumps when
    it is within the first number of metres, holding the button for the second number of steps.
    """

    PAUSE = 25  # steps between spins

    def reset(self, section=0):
        super().reset(section)
        self.spun = 0
        self.leap = 0  # steps left of a jump out of the way

    def threat(self, state, reach):
        """Whether something comes straight at him and is within this many metres."""
        if self.foes is None or self.foes_before is None:
            return False
        away = np.array(state["position"]) / 100 - self.foes
        distance = np.linalg.norm(away, axis=1)
        step = self.foes - self.foes_before
        speed = np.linalg.norm(step, axis=1)
        closing = np.einsum("ij,ij->i", step, away) / np.maximum(distance * speed, 1e-6)
        return bool(((distance < reach) & (speed > 0.1) & (speed < 3) & (closing > 0.8)).any())

    def __call__(self, state):
        keys = super().__call__(state)
        reach, leap = self.sections[self.section].get("dodge", (0, 0))
        if self.leap or (reach and state["grounded"] and self.threat(state, reach)):
            self.leap = (self.leap or leap) - 1
            return keys + ["jump"] * ("jump" not in keys)
        self.spun += 1
        reach = self.sections[self.section].get("defend")
        if reach and state["grounded"] and self.spun > self.PAUSE and "jump" not in keys:
            here = np.array(state["position"]) / 100
            if min(np.linalg.norm(here - e) for e in state["enemies"]) < reach:
                keys = keys + ["spin"] * ("spin" not in keys)
        if "spin" in keys:
            self.spun = 0
        return keys


class CenterDefender(Defender):
    """Use the live obstacle tracker through the launch, then climb the stairs."""

    def reset(self, section=0):
        from center_course import StairClimb
        super().reset(section)
        self.stairs = StairClimb()

    def __call__(self, state):
        keys = self.stairs.control(state)
        if keys is None:
            return super().__call__(state)
        self.progress = min(.999, .95 + .05 * max(0., (state["position"][0] - 50244) / 10365))
        return keys


class CenterSimulatorPolicy(SimulatorPolicy):
    """Use SimulatorPolicy through the launch, then StairClimb on the final straight stairs."""

    def reset(self):
        from center_course import StairClimb
        super().reset()
        self.stairs = StairClimb()

    def __call__(self, state):
        keys = self.stairs.control(state)
        if keys is None:
            return super().__call__(state)
        self.progress = min(.999, .95 + .05 * max(0., (state["position"][0] - 50244) / 10365))
        return keys


class FeedbackTracker(Tracker):
    """Experimental compensation for controllers reporting applied button masks."""

    def feedback(self, requested, delivered):
        self.stick.feedback(requested, delivered)


# D-pad directions of the DS game and the heading each asks for, relative to the camera.
PAD = [((), None), (("s",), 0), (("d", "s"), 0x2000), (("d",), 0x4000), (("d", "w"), 0x6000), (("w",), -0x8000),
       (("a", "w"), -0x6000), (("a",), -0x4000), (("a", "s"), -0x2000)]
FREE = {"Walk", "Wait", "Jump", "Fall", "Land", "WallJump", "SideFlip", "BackFlip", "TurnAround", "OnWall"}
HANG, CLIMB, POLE = "0x210710c", "0x2107124", "0x21077fc"  # holding a ledge, climbing onto it, on a pole
HELD = {HANG, CLIMB, POLE}
AMP_STEP = 1000  # angle that an Amp moves in a control
RUN = 22  # units per frame. All 62 skids in 180,000 recorded controls happened above 24
SKID = 0x5800  # angle from the heading at which a run turns around. The game takes 0x6000 and the pad is coarse


def lift_height(lift, ahead):
    """Height of an elevator some controls ahead. It goes up and down at one speed."""
    y, rate, low, high = lift
    turn = 2 * (high - low)
    place = ((y - low if rate > 0 else turn - (y - low)) + abs(rate) * ahead) % turn
    return low + min(place, turn - place)


def wrap(angle):
    return (angle + 0x8000) % 0x10000 - 0x8000


class ClockTracker(Tracker):
    """The Tracker in Tick Tock Clock DS.

    Mario turns slowly in the air, so the heading at take-off decides where he lands. Every
    control tries sequences of three pad directions on the movement rules that src/sim/ds_motion.rs
    takes from the game and keeps the first direction of the one that stays closest to the route.
    """

    FIRST, SECOND = 2, 6  # controls at which the second and third directions begin
    STOP = 20  # controls planned ahead while waiting in one place
    CHAIN = 8  # longest stay on the ground between two jumps that belong together
    PATIENCE = 240  # controls without a step forward on the route before he tries the section again

    def __init__(self, argument):
        super().__init__(argument)
        self.states = self.model["states"]
        self.flights = self.model.get("flights", True)
        for i in range(len(self.keys) - 2):
            # A button still held from the last jump does nothing on the ground. A policy that
            # starts here would press it anew and jump.
            if self.grounded[i:i + 3].all() and {*self.states[i:i + 3]} <= FREE:
                self.keys[i] = [k for k in self.keys[i] if k != "jump"]
        self.settled = self.grounded | np.array([s in HELD for s in self.states])  # a pole ends a flight too
        # Double and triple jumps: (first row on the ground, row of the next press). The press goes by
        # the controls since he really landed, because a late one gives a low jump.
        self.chained, landed = [], 0
        for i in range(1, len(self.keys)):
            if self.grounded[i] and not self.grounded[i - 1]:
                landed = i
            if ("jump" in self.keys[i] and "jump" not in self.keys[i - 1] and self.grounded[i - 1]
                    and not self.grounded[i:i + 3].all() and 0 < i - landed <= self.CHAIN):
                self.chained.append((landed, i))
        self.turn = np.array([0 if a is None else a for _, a in PAD], float)
        self.angles = {frozenset(keys): angle for keys, angle in PAD if angle is not None}
        self.floor, self.ways, self.dropping, self.walls = None, {}, False, None
        self.drops = 0  # drops in a row that did not bring him down
        self.tries = {}  # how often he went on from a row without waiting for the mechanisms
        if self.model.get("floor"):
            self.floor = Floor(ROOT / self.model["floor"])
            for k, section in enumerate(self.sections):
                cell = self.floor.nearest(self.position[section["start"]], 0.5)
                if cell is not None:
                    self.ways[k] = self.floor.ways(cell)
            self.walls = self.floor.beside(self.position)
            cells = [self.floor.nearest(p, 0.5) if g else None for p, g in zip(self.position, self.grounded)]
            self.islands = np.array([-1 if c is None else self.floor.island[c] for c in cells])
        each = range(len(PAD))
        self.options = np.array([(a, b, c, run) for a in each for b in each for c in each for run in (0, 1)])

    @staticmethod
    def reference(model):
        rows = Tracker.reference(model)
        model["states"] = [r["state"] for r in rows]
        return rows

    @staticmethod
    def clock(state):
        return state["clock"]

    def reset(self, section=0):
        super().reset(section)
        self.ramp, self.grace = 0, 0  # counters of the walk: how long he turns, how long he keeps the speed
        self.jumping, self.press, self.stalled = False, False, 0
        self.climbing = self.busy = False  # on a ledge one control ago and now
        self.play = 0  # controls left of a stretch that is played by count
        self.still = 0  # controls he stood waiting
        self.delay = 0  # extra controls to wait at the start, set by the practice
        self.tapped = self.held = 0  # small steps to the start of a section, controls spent there
        self.back, self.lost = None, 0  # where he walks after a fall, controls off the route
        self.best, self.idle = -1, 0  # farthest row of this try and the controls since it was reached
        self.landed = 0  # controls since he came down
        self.missed = 0  # controls on the ground while the reference holds a pole or a ledge

    def toward(self, state, angle):
        """Pad direction nearest to a heading of the game."""
        return list(PAD[1 + int(np.argmin(np.abs(wrap(self.turn[1:] + state["yaw"] - angle))))][0])

    def copy(self, state, index):
        """The recorded direction in the world, whatever the camera does now."""
        x, _, z = self.heading[index]
        return self.toward(state, math.atan2(x, z) * 0x8000 / math.pi) if math.hypot(x, z) > 0.1 else []

    def recorded(self, state, index):
        return self.copy(state, index) + [k for k in self.keys[index] if k in ("jump", "crouch")]

    def locate(self, position, velocity, grounded):
        """Pushing a wall or standing looks the same on every sample, so time moves the index there."""
        if "lift" in self.sections[self.section]:
            # An elevator may be anywhere on its way, so height does not tell the place on the route.
            level = self.position[min(max(self.index, 0) + 1, len(self.position) - 1), 1]
            position = np.array([position[0], level, position[2]])
        if self.riding:
            start = self.sections[self.section]["start"]
            return min(max(self.due, start), start + self.sections[self.section]["ride"][1])
        found = super().locate(position, velocity, grounded)
        if self.climbing and not self.busy:
            while found + 1 < len(self.states) and self.states[found] in (HANG, CLIMB):
                found += 1  # already up, sooner than the reference
        self.stalled = self.stalled + 1 if found <= self.index and not self.holding else 0
        if self.stalled > 12 and np.linalg.norm(self.position[max(found, 0)] - position) < 0.5:
            found = min(max(found, self.index) + 1, len(self.position) - 1)
        return found

    @property
    def riding(self):
        """Whether a mechanism carries him over the rows of a `ride` section."""
        section = self.sections[self.section]
        return "ride" in section and not self.holding and self.index < section["start"] + section["ride"][1]

    def depart(self):
        super().depart()
        if "ride" in self.sections[self.section]:
            period, start = self.sections[self.section]["ride"][0], self.sections[self.section]["start"]
            self.departed = self.now - round((self.now - self.phase[start] + period / 2) % period - period / 2)

    def exact(self, state, position):
        """Here he also has to move as the reference did, or the same buttons turn him to another direction."""
        velocity = np.array(state["velocity"]) * SPEED
        return (super().exact(state, position) and bool(state["grounded"]) == self.grounded[self.index]
                and np.linalg.norm(self.velocity[self.index] - velocity) < 0.3 + 0.1 * np.linalg.norm(velocity))

    def astray(self, state):
        away = np.array(state["position"]) / 100 - self.position[max(self.index, 0)]
        if state["position"][1] / 100 < self.sections[self.section].get("above", -np.inf):
            return True  # he is no longer on what carries him
        if "lift" in self.sections[self.section]:
            away[1] = 0 if self.holding else max(0, abs(away[1]) - 3)  # he may be on an elevator
        return bool(np.linalg.norm(away) > 3)

    def wait(self, state):
        """The Thwomp draws part of its cycle, so its own timer on the ground replaces the clock.

        `lift` lists (elevator, controls ahead, base, controls ahead, low, high). He starts when the
        elevator will be between `low` and `high` metres above the base, another elevator or a height.
        An empty `lift` only says that his height differs from the route's, as on the Thwomp.
        `thwomp` is its timer on the ground or (mode, lowest timer, highest timer).
        `amp` is (number, angle, controls): he starts when that Amp is at the angle or up to that many
        controls past it.
        `ride` is (period, rows): a mechanism with that period carries him for so many rows, so its
        phase tells the row, whenever he got on it.
        """
        section = self.sections[self.section]
        if section.get("lift"):
            def height(which, ahead):
                return lift_height(state["lifts"][which], ahead) if isinstance(which, int) else which
            self.target = self.now
            return 0 if all(low <= height(top, n + late) - height(base, k + late) <= high for late in (-2, 0, 2)
                            for top, n, base, k, low, high in section["lift"]) else 1
        if "amp" in section and self.row == section["start"]:
            which, angle, controls = section["amp"]
            self.target = self.now
            past = (state["amps"][which] - angle) % 65536 / AMP_STEP
            return 0 if past <= controls else 65536 / AMP_STEP - past
        if "thwomp" not in section or self.row > section["start"]:
            return super().wait(state)
        mode, timer = state["thwomp"]
        if isinstance(section["thwomp"], list):
            wanted, low, high = section["thwomp"]
            self.target = self.now
            return 0 if mode == wanted and low <= timer <= high else 1
        if mode != 4:
            return 99
        left = timer - section["thwomp"] - round(self.params["lead"])
        self.target = self.now + left
        return 99 if left < -2 else max(0, left)

    def plan(self, state, path, grounded, flight=0, like=None, rows=None):
        """Best direction (index into PAD) and run button now along `path` (metres, one row per control).

        `flight` is how many controls the reference still flies after the end of the path. `rows` are the
        rows of the path in the reference, whose walls stop him without changing speed or heading.
        """
        a, b, c, run = self.options[:: 1 if state["grounded"] else 2].T
        n = len(a)
        heading = np.full(n, float(state["heading"]))
        speed = np.full(n, state["speed"])
        x = np.full(n, state["position"][0] / 100)
        z = np.full(n, state["position"][2] / 100)
        ramp = np.full(n, float(self.ramp))
        grace = np.full(n, self.grace)
        braking = np.zeros(n, bool)
        timer, cost = state["walk_timer"], np.zeros(n)
        near = state["grounded"] or any(grounded[:6])  # he is on the ground or lands soon
        weight = self.params["gain"]
        for k in range(len(path)):
            choice = a if k < self.FIRST else b if k < self.SECOND else c
            pad = choice > 0
            wanted = self.turn[choice] + state["yaw"]
            difference = wrap(wanted - heading)
            apart = np.abs(difference)
            if grounded[k] or k < self.FIRST and near:
                # A pad against a fast run makes him skid, and a jump then goes backwards.
                cost += 3. * (pad & (apart > SKID) & (speed > RUN))
            if grounded[k]:
                # After standing still he walks slowly for two seconds unless the run button is held.
                # Later controls may press it too, so the plan counts on the normal speed there.
                walk = 9. if k < self.FIRST and timer > k else 18.
                # Three controls without direction keep the speed. Then he brakes.
                grace = np.where(pad, 4, np.maximum(grace - 1, 0))
                fast = ~pad & (grace == 0) & (speed > 14.4)
                braking = ~pad & (braking | fast)
                speed = np.where(fast, 14.4, speed)
                target = np.where(pad, np.where(run & (k < self.FIRST), 36., walk), np.where(grace == 0, 0., speed))
                wide = apart >= 0x1000
                ramp = np.where(pad, np.where(wide, np.minimum(ramp + 1, 24), np.maximum(ramp - 2, 0)), ramp)
                divisor = np.where(apart > 0x6000, 4., np.where(wide, 16 - ramp // 2, 16.))
                step = np.clip(difference / divisor, -0x2000, 0x2000)
                step = np.where(np.abs(step) < 0x40, np.clip(difference, -0x40, 0x40), step)
                turned = np.where(speed < 0.5, wanted, heading + step)
                rate = np.where(braking, 2., 1.)
            else:
                back = apart > 0x6000
                target = np.where(pad, np.where(back, -29.7, 29.7), 0.)
                aim = np.where(back, wrap(wanted + 0x8000 - heading), difference)
                turned = np.where(np.abs(speed) < 0.01, wanted, heading + np.clip(aim / 16, -0x100, 0x100))
                rate = np.where(pad, 0.81, 0.5)
            heading = np.where(pad, turned, heading)
            speed = speed + np.clip(target - speed, -rate, rate)
            angle = heading * (math.pi / 0x8000)
            x = x + speed * np.sin(angle) / 100
            z = z + speed * np.cos(angle) / 100
            for nx, nz, d in self.walls[rows[k]] if rows is not None and self.walls is not None else ():
                inside = np.maximum(d - nx * x - nz * z, 0)
                x, z = x + nx * inside, z + nz * inside
            cost += (x - path[k, 0]) ** 2 + (z - path[k, 2]) ** 2
        last = path[-1] - path[-2] if len(path) > 1 else np.zeros(3)
        if rows is not None and not grounded[-1]:
            last = self.velocity[rows[-1]] / SPEED / 50  # also against a wall
        # Where he would land: in the air he can hardly correct the direction he jumped off with.
        far = max(5, flight)
        cost += weight * len(path) * ((flight > 0) * (x - path[-1, 0]) + far * (speed * np.sin(angle) / 100 - last[0])) ** 2
        cost += weight * len(path) * ((flight > 0) * (z - path[-1, 2]) + far * (speed * np.cos(angle) / 100 - last[2])) ** 2
        cost += 1e-4 * run
        if like is not None:
            # The plan knows no walls. Where several ways are as good, the one of the reference is safer.
            cost += max(self.params["copy"], 0) * (a != like)
        best = np.argmin(cost)
        return int(a[best]), bool(run[best])

    def steer(self, state, path, grounded, flight=0, like=None, rows=None):
        best, run = self.plan(state, path, grounded, flight, like, rows)
        return list(PAD[best][0]) + ["run"] * run

    def aim(self, position):
        """After a fall: (row to go on from, ways to it, floor to drop to first) or None.

        The start of a section waits for the mechanisms, so it is better than a later row of that section.
        """
        if self.floor is None:
            return None
        starts = {k: ways for k, ways in self.ways.items() if k <= self.section}
        cell = self.floor.nearest(position)
        if cell is not None:
            reached = [k for k, (distance, _) in starts.items() if np.isfinite(distance[cell])]
            following = self.section + 1
            end = self.sections[following]["start"] if following < len(self.sections) else len(self.position)
            same = np.flatnonzero(self.islands[:end] == self.floor.island[cell])
            if len(same):
                row = last = int(same[-1])
                while same[same < row].size and row - same[same < row][-1] < 6 and row > last - 60:
                    row = int(same[same < row][-1])  # short hops are part of the way
                section = max(k for k, s in enumerate(self.sections) if s["start"] <= row)
                # A few tries from there. Then he lets himself fall and takes the section from its start.
                if section > max(reached, default=-1) and self.tries.get(row, 0) < 4:
                    self.tries[row] = self.tries.get(row, 0) + 1
                    return row, self.floor.ways(self.floor.nearest(self.position[row], 0.5)), None
            if reached:
                return self.sections[max(reached)]["start"], self.ways[max(reached)], None
        # Each drop that did not work looks for floor farther away.
        found = self.floor.below(position, starts, clear=1.5 + 1.5 * (self.drops % 4))
        return found and (self.sections[found[0]]["start"], self.ways[found[0]], found[1])

    def recover(self, state, position, horizon):
        """Walk to the place `aim` chose. Without one the tracker goes on from the nearest place of the route.

        Returns None when he is there or when nothing of the route is near.
        """
        if self.back is None:
            found = self.aim(position)
            if found is None:
                return self.resume(position)
            self.falls += not self.dropping
            self.reset(max(k for k, s in enumerate(self.sections) if s["start"] <= found[0]))
            self.back, self.walked, self.places = found, 0, position
            self.dropping = found[2] is not None
        row, ways, drop = self.back
        self.index, self.walked = row, self.walked + 1
        if drop is not None:
            down = position[1] < drop[1] + 0.6 and state["grounded"]
            if down or self.walked > 80:
                self.drops = 0 if down else self.drops + 1
                self.back, self.lost = None, 16  # look for the way from here
                return []
            path = np.repeat(drop[None], horizon, 0)
        else:
            path = self.floor.walk(ways, position, horizon)
            if (np.linalg.norm((self.position[row] - position)[[0, 2]]) < 0.6 or self.walked > 1500
                    or path is None and state["grounded"]):
                self.back, self.lost, self.dropping = None, 0, False
                self.row, self.holding, self.target = row, True, None
                return None
            if path is None:
                return []
        stuck = False
        if self.walked % 40 == 0:
            stuck, self.places = np.linalg.norm(self.places - position) < 0.3, position
        return self.steer(state, path, [True] * horizon) + ["jump"] * bool(stuck)

    def resume(self, position):
        away = self.position - position
        flat = np.linalg.norm(away[:, [0, 2]], axis=1)
        near = self.grounded & (np.abs(away[:, 1]) < 0.6) & (flat < 6)
        self.lost = self.idle = 0
        if near.any():
            found = int(np.flatnonzero(near & (flat <= flat[near].min() + 0.3))[-1])
            self.falls += 1
            self.reset(max(k for k, s in enumerate(self.sections) if s["start"] <= found))
            self.index, self.holding = found, False

    def route(self, horizon):
        """Reference positions and ground for the next controls, faster or slower to be on time again."""
        i, end = self.index, len(self.position) - 1
        late = self.due - i if self.departed is not None else 0
        soon = np.minimum(np.arange(i, i + 12), end)
        # The speed at take-off decides the jump, so the time is made up before that.
        rate = 1 + np.clip(late, -4, 6) * 0.12 if self.grounded[soon].all() else 1.
        steps = np.minimum(i + rate * np.arange(1, horizon + 1), end)
        low = np.floor(steps).astype(int)
        part = (steps - low)[:, None]
        path = self.position[low] * (1 - part) + self.position[np.minimum(low + 1, end)] * part
        flight = int(np.argmax(self.settled[low[-1]:])) if self.flights else 0
        return path, self.grounded[low], flight, low

    def __call__(self, state):
        keys = self.act(state)
        pad = frozenset(keys) & {*"wasd"}
        if state["grounded"]:
            self.grace = 4 if pad else max(self.grace - 1, 0)
            if pad in self.angles:
                apart = abs(wrap(self.angles[pad] + state["yaw"] - state["heading"]))
                if apart <= 0x6000:
                    self.ramp = min(self.ramp + 1, 24) if apart >= 0x1000 else max(self.ramp - 2, 0)
        return keys

    def act(self, state):
        position = np.array(state["position"]) / 100
        velocity = np.array(state["velocity"]) * SPEED
        grounded = bool(state["grounded"])
        self.now = self.clock(state)
        self.climbing, self.busy = self.busy, state["state"] in (HANG, CLIMB)
        if self.play:
            self.play, self.index = self.play - 1, self.index + 1
            return self.recorded(state, self.index)
        last, self.index = self.index, self.locate(position, velocity, grounded)
        following = self.section + 1
        if following < len(self.sections) and self.index >= self.sections[following]["start"] and grounded:
            self.section, self.holding, self.target, self.departed = following, True, None, None
            self.row = self.sections[following]["start"]
        horizon = max(4, round(self.params["look"]))
        self.lost = self.lost + 1 if self.astray(state) else 0
        if self.holding or self.index > self.best:
            self.best, self.idle = self.index, 0
        self.idle += 1
        standing = grounded and state["state"] in FREE
        self.landed = self.landed + 1 if grounded else 0
        row = max(self.index, 0)
        if standing and not self.holding and self.states[row] in (HANG, CLIMB):
            # He is up already, sooner than the reference or without hanging at all.
            after = next((k for k in range(row, len(self.states)) if self.states[k] not in (HANG, CLIMB)), row)
            away = np.abs(self.position[after] - position)
            if away[1] < 1.5 and np.hypot(away[0], away[2]) < 1.2:
                self.index = row = after
        if standing and not self.holding and (self.states[row] in HELD or not self.grounded[row]):
            self.missed += 2 if self.states[row] in HELD else 1
        else:
            self.missed = 0
        if state["state"] == POLE and (self.holding or self.back is not None) and self.states[self.row] != POLE:
            return ["crouch"] * (self.now % 2)  # on the way back he caught a pole, so he lets go of it
        if self.back is not None or (self.lost > 15 or self.missed > 20 or self.idle > self.PATIENCE) and standing:
            keys = self.recover(state, position, horizon)
            if keys is not None:
                return keys
        start = self.row
        if self.holding:
            self.remaining = self.wait(state)
            if self.delay:
                self.delay, self.target, self.remaining = self.delay - 1, None, max(self.remaining, 1)
            spot = self.sections[self.section].get("spot")
            if spot and start == self.sections[self.section]["start"]:
                # Single steps until he stands closer to the start than walking there brings him.
                apart = (self.position[start] - position)[[0, 2]]
                away, angle = np.linalg.norm(apart), math.atan2(*apart) * 0x8000 / math.pi
                face = self.sections[self.section].get("face")  # degrees
                # The camera may offer no such direction. After some cycles of the mechanism any has to do.
                self.held += 1
                late = self.held > 300
                # Single steps may never bring him that close, so after a while a little farther has to do.
                spot = max(spot, 0.1 + 0.05 * (self.held // 100)) if self.held > 100 else spot
                turned = face is None or abs(wrap(state["heading"] - face * 65536 / 360)) < (0x1400 if late else 0x900)
                if away < 0.6 and state["speed"] < 4 and (away > spot or not turned):
                    self.index, self.jumping, self.tapped = start, False, self.tapped + 1
                    # One control turns him, the second one moves him.
                    press = self.tapped % 3 if away > spot else self.tapped % 2
                    return self.toward(state, angle if away > spot else face * 65536 / 360) if press else []
                # Between two walls he trembles, and a jump from the wrong side of that hits an edge.
                exact = 0.3 if late else self.sections[self.section].get("exact", 0.3)
                if away >= exact or state["speed"] >= 4:
                    if self.remaining == 0:
                        self.target = None  # the right moment passes without him, so look for the next one
                    self.remaining = max(self.remaining, 1)
            if self.sections[self.section].get("blind") and state["state"] in HELD:
                # The count begins when he stands. A moment that passes before that does not count.
                self.target, self.remaining = None if self.remaining == 0 else self.target, max(self.remaining, 1)
                if state["state"] == HANG and self.states[start] not in HELD:
                    self.index, self.jumping = start, not self.jumping
                    return ["jump"] * self.jumping
            if self.remaining:
                self.index, self.jumping = start, False
                if np.linalg.norm((self.position[start] - position)[[0, 2]]) < 0.3 and state["speed"] < 4:
                    # He falls asleep when he stands for long, and waking up takes 25 controls.
                    self.still += 1
                    if self.still % 120 == 0 and self.remaining > 12:
                        return self.copy(state, start) or self.toward(state, state["heading"])
                    return []
                # He needs 18 controls to stop from a walk, so the plan looks that far ahead.
                return self.steer(state, np.repeat(self.position[start][None], self.STOP, 0), [True] * self.STOP)
            self.depart()
            # A somersault from standing looks the same on many rows, so its buttons go by count.
            self.play = self.sections[self.section].get("blind", 0) if start == self.sections[self.section]["start"] else 0
            if self.play:
                self.index, self.jumping = start, False
                return self.recorded(state, start)
        i = self.index
        self.progress = round(i / (len(self.position) - 1), 4)
        keys = self.keys
        if standing and self.riding:
            # The floor carries him, so only his distance from the place on it counts.
            self.jumping = False
            if np.linalg.norm((self.position[i] - position)[[0, 2]]) < 0.35 and state["speed"] < 4:
                return []
            return self.steer(state, np.repeat(self.position[i][None], self.STOP, 0), [True] * self.STOP)
        if self.exact(state, position) and not self.press:
            self.jumping = "jump" in keys[i]
            return list(keys[i])
        if state["state"] == "WallSlide":
            # The jump off a wall waits until he slides on it, and does not wait longer.
            ahead = [k for k in range(max(i - 8, 1), min(i + 12, len(keys)))
                     if self.states[k] == "WallJump" != self.states[k - 1]]
            if ahead:
                if self.jumping:
                    self.jumping = False
                    return self.copy(state, i)
                self.index, self.jumping, self.press = ahead[0] - 1, True, False
                return ["jump"]
        if state["state"] == HANG:
            # A new press of jump is the fast way up, 15 controls shorter than holding the direction.
            self.jumping = not self.jumping
            return ["jump"] * self.jumping
        elif state["state"] in FREE and self.states[min(i + 1, len(keys) - 1)] in FREE - {"OnWall"}:
            like = next(k for k, (pad, _) in enumerate(PAD) if {*pad} == {*self.copy(state, i)})
            path, ground, flight, rows = self.route(horizon)
            pad = self.steer(state, path, ground, flight, like, rows)
        else:  # walls, poles and ledges answer to the direction itself
            pad = self.copy(state, i)
        jump = "jump" in keys[i]
        if self.landed and not pad and any(low - 4 <= i <= k for low, k in self.chained):
            pad = self.copy(state, i)  # one control without the stick takes half his speed from the next jump
        if self.landed and not self.holding:
            due = [k for low, k in self.chained if k - low + 1 == self.landed and low - 4 <= i <= k + 1]
            if due and not self.jumping:
                self.index, self.jumping, self.press = due[0], True, False
                return pad + ["jump"]
        if any("jump" in keys[k] and "jump" not in keys[max(k - 1, 0)] for k in range(last + 1, i + 1)):
            jump, self.press = True, self.jumping  # a new press needs a release first
        if self.again:
            jump, self.press, self.again = True, self.jumping, False
        if self.press:
            jump, self.press = not self.jumping, self.jumping
        elif (jump and self.jumping and grounded and state["state"] in FREE and self.states[i] not in HELD
                and not self.grounded[min(i + 1, len(keys) - 1)]):
            jump = False  # the last press did nothing, so release and press again
        self.jumping = jump
        return pad + ["jump"] * jump + ["crouch"] * ("crouch" in keys[i])


class RetryClock(ClockTracker):
    """Correct button-edge and steering history after a dropped control packet."""

    def __call__(self, state):
        self.before_ramp = self.ramp, self.grace
        self.before_heading = state["heading"], state["yaw"], state["grounded"]
        return super().__call__(state)

    def feedback(self, requested, delivered):
        self.jumping = "jump" in delivered
        heading, yaw, grounded = self.before_heading
        if "jump" in requested and not self.jumping and grounded:
            self.again = True
        if not grounded:
            return
        # Motion prediction must start from the input the game actually received.
        self.ramp, self.grace = self.before_ramp
        pad = frozenset(delivered) & set("wasd")
        self.grace = 4 if pad else max(self.grace - 1, 0)
        if pad in self.angles:
            apart = abs(wrap(self.angles[pad] + yaw - heading))
            if apart <= 0x6000:
                self.ramp = min(self.ramp + 1, 24) if apart >= 0x1000 else max(self.ramp - 2, 0)
