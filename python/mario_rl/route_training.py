"""Training along a route found in the simulator: pay for new ground on it, and start episodes all over it.

A reverse curriculum learns one stretch at a time, from the end of a course to its start. Here every
stretch is learnt at once: an episode may begin at any place of the route, more often where the
policy still fails, and is paid for each new metre of the route.
States that the policy itself reached from the start of the course replace the ones of the route, so
that it practises with its own timing, health and speed. The policy never sees the route.
"""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .env import BatchEnv
from .rl_task import action_table


def hazard_axes(rotation):
    """The local x and z axes of an object turned by intrinsic XYZ Euler angles."""
    (cx, cy, cz), (sx, sy, sz) = map(math.cos, rotation), map(math.sin, rotation)
    return (cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz), (sy, -sx * cy, cx * cy)


def route_parts(route):
    """`(seed, controls, first, last, start)` of every part of a route file.

    A file may join parts of other files, `{"parts": [{"route": ..., "first": ..., "last": ...}]}`, that meet
    at one place at different times: training needs the places and states of a route, not one continuous run.
    `"played_on"` of a part names an older version of the level, in which its controls still work.
    `"kept_healthy"` beside it undoes each control in which he is hit and carries him on, for a route through dangers
    that the older version did not have.
    `"poses"` names an .npz file with the pose after every control instead of an older level: a pass recorded in the
    level that a section of a joined course came from.
    `start` puts the character elsewhere first, for a route found when the course began at another place.
    """
    route = Path(route)
    saved = json.loads(route.read_text(encoding="utf-8"))
    if "parts" not in saved:
        if "controls" in saved:
            controls = np.asarray(saved["controls"], np.float32)
        else:
            controls = action_table(saved["action_preset"]).astype("float32")[saved["actions"]]
        return [(int(saved.get("root_seed", saved.get("seed", 0))), controls, 0, len(controls), None)]
    parts = []
    for part in saved["parts"]:
        (seed, controls, _, end, _), = route_parts(route.parent / part["route"])
        parts.append((seed, controls, int(part.get("first", 0)), int(part.get("last", end)),
                      part.get("start")))
    return parts


class RouteProgress:
    """How far along the route each environment stands. `step` runs inside a captured graph."""

    def __init__(self, places, n, device, pay=0.2, radius=2.0, ahead=16, unpaid=0):
        self.places = torch.tensor(places, dtype=torch.float32, device=device)
        self.pay, self.radius = float(pay), float(radius)
        self.ahead = torch.arange(1, ahead + 1, device=device)
        self.at = torch.zeros(n, dtype=torch.long, device=device)
        self.final = torch.zeros_like(self.at)
        # Hits on the way to `target`, now and in the episode that ended last.
        self.target, self.hits, self.final_hits = (torch.zeros_like(self.at) for _ in range(3))
        # A route may use a hit as a shortcut, thrown by the fire over what is in the way. For `unpaid` decisions after
        # a hit new places give nothing, so that the policy looks for the way around.
        self.unpaid, self.sore = int(unpaid), torch.zeros_like(self.at)
        self.log = None

    def watch_falls(self, path, place_control, metres, steps, leaps):
        """Note at each of the `steps` decisions of a rollout who is off the route. Looking only at its end, a fall
        seemed to pay: the critic does not know that the places below were paid already and values them for the way
        back up, and the cost came up to a whole rollout later, charged to other actions."""
        device = self.at.device
        self.path, self.path_steps = path[::6], torch.arange(len(path), device=device)[::6]
        self.place_control, self.leaps = place_control, leaps
        self.limit = torch.full((len(self.at),), float(metres), device=device)
        self.gone = torch.zeros_like(self.at, dtype=torch.bool)
        # 1: the decision in which he strayed, 2: the later ones of the same episode.
        self.log = torch.zeros((steps, len(self.at)), dtype=torch.uint8, device=device)
        self.log_at = torch.zeros(1, dtype=torch.long, device=device)

    def _note_fall(self, here, reached, ended):
        control = self.place_control[reached].unsqueeze(1)
        away = torch.cdist(here, self.path)
        away = away.masked_fill((self.path_steps < control - 150) | (self.path_steps > control + 900), 1e9).amin(1)
        fell = (away > self.limit) & ~self.leaps[reached] & ~self.gone & ~ended
        self.log.index_copy_(0, self.log_at, (fell + 2 * self.gone).to(torch.uint8).unsqueeze(0))
        self.log_at.add_(1).remainder_(len(self.log))
        self.gone.copy_((self.gone | fell) & ~ended)

    def step(self, terminal, ended, hurt=None):
        index = self.at.unsqueeze(1) + self.ahead
        exists = index < len(self.places)
        there = self.places[index.clamp(max=len(self.places) - 1)]
        near = torch.linalg.vector_norm(there - terminal[:, None, :3] * 50.0, dim=2) < self.radius
        paid = gain = ((near & exists) * self.ahead).amax(1)
        reached = self.at + gain
        if self.log is not None:
            self._note_fall(terminal[:, :3] * 50.0, reached, ended)
        if hurt is not None:
            hits = self.hits + (hurt & (self.at < self.target))
            self.final_hits.copy_(torch.where(ended, hits, self.final_hits))
            self.hits.copy_(torch.where(ended, 0, hits))
            if self.unpaid:
                self.sore.copy_(torch.where(hurt, self.unpaid, (self.sore - 1).clamp(min=0)))
                paid = torch.where(self.sore > 0, 0, gain)
                self.sore.masked_fill_(ended, 0)
        self.final.copy_(torch.where(ended, reached, self.final))
        self.at.copy_(torch.where(ended, 0, reached))
        return self.pay * paid.float()


def lesson_choices(controls, first, held, stick=0.6):
    """Which actions of the tables come close to the two controls of each decision: the same buttons, and a stick at most
    `stick` away, because a recorded pass has the eight directions of its camera."""
    near = torch.ones((len(controls), len(first)), dtype=torch.bool, device=controls.device)
    for k, table in enumerate((first, held)):
        near &= torch.linalg.vector_norm(controls[:, None, k, :2] - table[None, :, :2], dim=2) <= stick
        near &= ((controls[:, None, k, 2:] > 0.5) == (table[None, :, 2:5] > 0.5)).all(2)
    return near


class OwnStart:
    """A state that the policy reached by itself, and what came of the episodes that began there."""

    def __init__(self, snapshot, place):
        self.snapshot, self.place, self.tries, self.wins = snapshot, place, 0, 0


class PoseLead:
    """Leads the character along recorded poses, one after each control: a pass of the same place in another level."""

    def __init__(self, file):
        with np.load(file) as saved:
            self.poses = {key: saved[key] for key in ("position", "velocity", "grounded", "up")}
        self.at = -1

    def reset(self, seed=0):
        self.at = -1

    def step(self, controls):
        self.at += 1

    def follow(self, *_):
        pass  # `start` moves the character alone

    def state(self, index=0):
        at = min(max(self.at, 0), len(self.poses["position"]) - 1)
        return {"position": self.poses["position"][at], "velocity": self.poses["velocity"][at],
                "grounded": bool(self.poses["grounded"][at]), "up": self.poses["up"][at]}


class RouteStarts:
    """Starts all over the route, with what the policy reached by itself kept per stretch."""

    mechanisms = None  # what `turned` moves, read from the level once

    def __init__(self, env, route, goal=None, num_anchors=128, seed=0, standing=0, spawn_share=0.2, own_share=0.5,
                 reach_controls=300, bank=4, stray_m=15.0, stall_decisions=400, pay=0.2, radius=2.0, spacing=1.0,
                 lost_cost=1.0, ahead=16, wait=(0, 0), waits=128, turn=False, fall_share=0.0, fall_m=0.0,
                 clean=False, unpaid=0, hopeless=0, weak=0.0, rays=None, turned=0, only=None, more=(), watch=0, **_):
        self.env, self.rng, self.stage = env, random.Random(seed), 0
        self.anchors, self.anchor_steps = [], []
        self.total_restores = self.spawn_episodes = self.spawn_successes = 0
        # With `rays`, what the character sees along the route and what was pressed there: (observation, rays, controls).
        self.rays, self.seen = rays, []
        # The recorded pass met every fire bar and turning platform at one angle. With `turned`, each start also has this
        # many copies in which they point elsewhere, so that the policy must look when to go.
        self.turned, self.copies, self.stretch = [], int(turned), only
        path, places, behind = self._replay(route, num_anchors, standing, spacing)
        self.spawns = self._wait_at_spawn(*wait, waits, turn) if wait[1] else []
        device, n = env.device, env.num_envs
        self.path = torch.tensor(path, dtype=torch.float32, device=device)
        self.place_control = torch.tensor([behind.index(i) for i in range(len(places))], device=device)
        self.progress = RouteProgress(places, n, device, pay, radius, ahead, unpaid)
        # Parts of a route may meet across a flight that no part recorded. Who has come to its edge cannot stray.
        gaps = torch.nonzero(torch.linalg.vector_norm(self.path[1:] - self.path[:-1], dim=1) > stray_m).squeeze(1)
        before = gaps.unsqueeze(0) - self.place_control.unsqueeze(1)
        self.leaps = ((before >= 0) & (before <= 30)).any(1)
        self.anchor_place = [behind[min(s, len(behind) - 1)] for s in self.anchor_steps]
        self.anchor_target = [behind[min(s + reach_controls, len(behind) - 1)] for s in self.anchor_steps]
        self.spawn_share, self.own_share = float(spawn_share), float(own_share)
        self.lost_cost, self.fall_share, self.falls = float(lost_cost), float(fall_share), 0
        self.fall_m, self.clean = float(fall_m), bool(clean)
        self.stray_m, self.stall = float(stray_m), int(stall_decisions)
        self.rate = [0.0] * len(self.anchors)
        # Practice of one stretch: episodes begin only between these two controls of the route, and never at its start.
        self.only = [a for a, s in enumerate(self.anchor_steps) if only is None or only[0] <= s <= only[1]]
        if not self.only:
            raise ValueError("no start of the route lies in the stretch to practise")
        # There the first starts take the place of the start of the course: what the policy reaches from them is its own.
        self.doors = self.only[:4] if only else []
        # Stretches (first control, last control, times) to begin at more often than the rest of the route.
        self.often = [1.0] * len(self.anchor_steps)
        for low, high, times in more:
            inside = [a for a in self.only if low <= self.anchor_steps[a] <= high]
            if not inside or times <= 0:
                raise ValueError(f"no start of the route to repeat between controls {low:g} and {high:g}, {times:g} times")
            for a in inside:
                self.often[a] *= times
        if only:
            self.spawn_share = 0.0
        self.own = [[] for _ in self.anchors]
        # A state from which `hopeless` episodes failed and none did not may be one where he is already lost.
        self.bank, self.hopeless, self.dropped = int(bank), int(hopeless), 0
        self.source = [None] * env.num_envs
        # Three hits kill, but a start with all of his health forgives two of them. This share begins with one hit left.
        self.weak = float(weak)
        if self.weak and not hasattr(env, "weaken"):
            raise ValueError("weak starts need the simulator on the processor")
        self.begun = torch.full((n,), -1, dtype=torch.long, device=device)  # -1: from the start of the course
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)  # descends from the start of the course
        self.best_at = torch.zeros(n, dtype=torch.long, device=device)
        self.waited = torch.zeros(n, dtype=torch.long, device=device)
        self.gain, self.recent_spawn, self.kept = 0.0, [], 0
        if watch:  # decisions of a rollout
            self.progress.watch_falls(self.path, self.place_control, self.stray_m, int(watch), self.leaps)

    def _replay(self, route, count, standing, spacing):
        """Play the route on the CPU, keep `count` starts of it and list its places `spacing` metres apart, with how
        many of them lie behind at each control."""
        parts = route_parts(route)
        total = sum(last - first for _, _, first, last, _ in parts)
        wanted = {round(i * max(1, total - 40) / (count - 1)) for i in range(count)}
        path, places, behind = [], [], []
        cpu = self.env.cpu_mirror()
        saved = json.loads(Path(route).read_text(encoding="utf-8"))
        older = [part.get("played_on") for part in saved.get("parts", [saved])]
        lead_libs = [part.get("lead_library") for part in saved.get("parts", [saved])]
        healthy = [part.get("kept_healthy", False) for part in saved.get("parts", [saved])]
        self.led = self.spared = 0
        for number, (seed, controls, first, last, start) in enumerate(parts):
            cpu.reset(seed=seed)
            lead_level = Path(route).parent / older[number] if older[number] else self.env.level
            poses = saved.get("parts", [saved])[number].get("poses")
            lead = PoseLead(Path(route).parent / poses) if poses else (older[number] or lead_libs[number]) and BatchEnv(
                lead_level, variant=self.env.variant, num_envs=1,
                library=lead_libs[number] or self.env.library,
            )
            if lead:
                lead.reset(seed=seed)
                spawn = cpu.state(0)
            if start is not None:
                for env in (cpu, lead) if lead else (cpu,):
                    env.follow(np.asarray(start), np.zeros(3), False)
            waiting, stood = False, 0
            for step in range(last):
                if step >= first:
                    here = cpu.observations[0, :3].copy() * 50.0
                    if not places or ((here - places[-1]) ** 2).sum() >= spacing ** 2:
                        places.append(here)
                    waiting |= len(path) in wanted
                    stood = stood + 1 if cpu.observations[0, 12] > 0.5 else 0
                    if waiting and stood >= standing:
                        self.env.upload(0, cpu, 0)
                        self.anchors.append(self.env.snapshot(0))
                        self.anchor_steps.append(len(path))
                        wanted_copies = self.stretch is None or self.stretch[0] <= len(path) <= self.stretch[1]
                        self.turned.append(self._turn_around(cpu) if wanted_copies else [])
                        waiting = False
                    path.append(here.tolist())
                    behind.append(len(places) - 1)
                if self.rays is not None and step >= first and step % 2 == 0 and step + 1 < last:
                    self.seen.append((cpu.observations[0].copy(), cpu.sense_body(self.rays, 12.0)[0].copy(),
                                      controls[step:step + 2, :5].copy()))
                before = cpu.snapshot(0) if lead and healthy[number] and step < last - 1 else None
                health = cpu.observations[0, 13]
                cpu.step(controls[step][None])
                if before is not None:
                    if cpu.observations[0, 13] < health or cpu.terminated[0]:
                        cpu.restore(before)
                        self.spared += 1
                    before.close()
                if lead:
                    # The level was corrected after this part was found. Before it begins the character waits at the
                    # start of the course. Then he goes where the older level has him whenever the two part.
                    lead.step(controls[step][None])
                    pose = spawn if step + 1 < first else lead.state(0)
                    away = np.linalg.norm(cpu.observations[0, :3] * 50 - pose["position"])
                    if step < last - 1 and away > 0.01:
                        cpu.follow(pose["position"], pose["velocity"], pose["grounded"], pose["up"])
                        self.led += step >= first
                if (cpu.terminated[0] or cpu.truncated[0]) and step < last - 1:
                    raise ValueError(f"part {number} of the route stops at control {step + 1} of {last}")
        if not (cpu.terminated[0] and cpu.state(0)["success"]):
            raise ValueError("the route does not reach the goal")
        return path, [p.tolist() for p in places], behind

    def _turning(self):
        """The fire bars, in the groups that turn together, and the platforms that turn by themselves."""
        level, groups = json.loads(Path(self.env.level).read_text(encoding="utf-8")), []
        for hazard in level.get("hazards", []):
            if hazard.get("kind") == "fire_bar":
                near = [g for g in groups if math.dist(g[0]["position"], hazard["position"]) < 6]
                near[0].append(hazard) if near else groups.append([hazard])
        return groups, [(m["id"], math.tau / abs(m["motion"]["speed"]), "activation" in m["motion"])
                        for m in level.get("meshes", [])
                        if (m.get("motion") or {}).get("kind") == "rotate" and m["motion"].get("speed")]

    def _turn_around(self, cpu):
        """Copies of this state with the fire bars and platforms turned, except those that move or hurt him at once."""
        if not self.copies:
            return []
        if self.mechanisms is None:
            meshes = json.loads(Path(self.env.level).read_text(encoding="utf-8")).get("meshes", [])
            self.mechanisms = self._turning(), [m["position"] for m in meshes if "ttc" in (m.get("motion") or {})]
        ((bars, platforms), clockwork), copies, idle = self.mechanisms, [], np.zeros((1, 5), np.float32)
        with cpu.snapshot(0) as here:
            def follow():
                for _ in range(12):
                    cpu.step(idle)
                    if cpu.terminated[0] or cpu.truncated[0]:
                        return None
                return cpu.observations[0, :3] * 50.0, cpu.state(0)["health"]

            pose = cpu.state(0)
            # The machinery of Tick Tock Clock has no angle to set: it runs on while he is held in place.
            runs = any(math.dist(p, pose["position"]) < 30 for p in clockwork)

            stays = follow()
            for _ in range(self.copies if stays else 0):
                cpu.restore(here)
                self._turn(cpu, bars, platforms)
                for _ in range(self.rng.randint(1, 240) if runs else 0):
                    cpu.step(idle)
                    cpu.follow(pose["position"], pose["velocity"], pose["grounded"], pose["up"])
                with cpu.snapshot(0) as turned:
                    now = follow()
                    if now and now[1] == stays[1] and np.linalg.norm(now[0] - stays[0]) < 0.5:
                        self.env.restore_many({0: turned})
                        copies.append(self.env.snapshot(0))
            cpu.restore(here)
        return copies

    def _turn(self, cpu, bars, platforms):
        for group in bars:
            spin, tilt = self.rng.uniform(0, math.tau), hazard_axes(group[0]["rotation"])
            ahead = [math.cos(spin) * x + math.sin(spin) * z for x, z in zip(*tilt)]
            for hazard in group:
                cpu.set_fire_bar(hazard["id"], ahead)
        for mesh, period, waits in platforms:
            # One that waits for the player meets him near the angle it was placed at: half of the starts keep it.
            if not waits or self.rng.random() < 0.5:
                cpu.set_mesh_clock(mesh, self.rng.uniform(0, period))

    def _wait_at_spawn(self, low, high, count, turn=False):
        """Starts of the course after standing there for `low` to `high` controls. `random_initial_phase_s` does not
        reach every mechanism (the DS clock, the areas of gravity on rails), and a real game begins at any phase.
        With `turn`, fire bars and turning platforms also point anywhere: those of Super Mario Galaxy stand still while
        the camera does not show them."""
        bars, platforms = self._turning() if turn else ((), ())
        jets = [h for h in json.loads(Path(self.env.level).read_text(encoding="utf-8")).get("hazards", [])
                if turn and h.get("kind") == "flame_jet"]
        cpu, idle, starts = self.env.cpu_mirror(), np.zeros((1, 5), np.float32), []
        for number in range(count):
            cpu.reset(seed=1000 + number)
            for _ in range(self.rng.randint(low, high)):
                cpu.step(idle)
                if cpu.terminated[0] or cpu.truncated[0]:
                    raise ValueError("the character cannot wait at the start for that long")
            self._turn(cpu, bars, platforms)
            for jet in jets:
                cycle = sum(jet["flame_jet"].get(k, 0) for k in ("full_seconds", "shrink_seconds", "rest_seconds"))
                cpu.set_flame_jet(jet["id"], self.rng.uniform(0, cycle))
            self.env.upload(0, cpu, 0)
            starts.append(self.env.snapshot(0))
        return starts

    @torch.no_grad()
    def after_rollout(self, done, wins, rewards, seed):
        """Close stray and stalled episodes, note the results and begin the next ones."""
        env, at = self.env, self.progress.at
        any_done, any_win = done.any(0), wins.any(0)
        self.waited += len(done)
        moved = at > self.best_at
        self.waited[moved | any_done] = 0
        self.best_at.copy_(torch.where(any_done | moved, at, self.best_at))
        here = env.observations[:, :3] * 50.0
        away = torch.cdist(here, self.path)
        control = self.place_control[at].unsqueeze(1)
        steps = torch.arange(len(self.path), device=env.device)
        off = away.masked_fill((steps < control - 150) | (steps > control + 900), 1e9).amin(1)
        off = off > torch.where(self.begun == -2, max(self.stray_m, 1.25 * self.fall_m), self.stray_m)
        off &= ~self.leaps[at]
        gone = self.progress.gone.clone() if self.progress.log is not None else torch.zeros_like(off)
        off = off | gone
        lost = ~any_done & (off | (self.waited >= self.stall))
        done[-1] |= lost
        # Standing still must not be better than trying a hard jump and falling.
        rewards[-1] -= (lost & ~gone).float() * self.lost_cost
        self.skip = None
        if self.progress.log is not None:
            fell, self.skip = self.progress.log == 1, self.progress.log == 2
            done |= fell
            rewards -= fell.float() * self.lost_cost
        ended = any_done | lost
        reach = torch.where(any_done, self.progress.final, at)
        hits = torch.where(any_done, self.progress.final_hits, self.progress.hits).tolist() if self.clean else None
        ids = torch.nonzero(any_done | lost).squeeze(1).tolist()
        begun, reach_l, win_l = self.begun.tolist(), reach.tolist(), any_win.tolist()
        for i in ids:
            a = begun[i]
            if a == -2:
                continue  # went on after a fall
            if a < 0:
                self.spawn_episodes += 1
                self.spawn_successes += int(win_l[i])
                self.recent_spawn.append((1.0 if win_l[i] else reach_l[i] / max(1, len(self.progress.places) - 1), win_l[i]))
            else:
                ok = win_l[i] or reach_l[i] >= self.anchor_target[a] > self.anchor_place[a]
                # Three hits kill: a stretch played with one of them is not learned yet.
                ok = ok and not (self.clean and hits[i])
                if self.source[i] is not None:
                    self._judge(a, self.source[i], ok)
                self.gain += 0.01 * (reach_l[i] - self.anchor_place[a] - self.gain)
                self.rate[a] += 0.05 * (float(ok) - self.rate[a])
        self.recent_spawn = self.recent_spawn[-256:]
        self._keep(ended)
        fell = self._fall(lost & off, here) if self.fall_share else torch.zeros_like(lost)
        self._begin(ended & ~fell, (lost | gone) & ~fell, seed)
        if self.progress.log is not None:
            self.restart_watch()
        return ended

    def restart_watch(self):
        """Before a rollout. Those that go on after a fall may be as far from the route as they began."""
        p = self.progress
        p.limit.copy_(torch.where(self.begun == -2, max(self.stray_m, 1.25 * self.fall_m), self.stray_m))
        p.gone.zero_(), p.log.zero_(), p.log_at.zero_()

    def _judge(self, anchor, start, ok):
        start.tries, start.wins = start.tries + 1, start.wins + int(ok)
        if self.hopeless and start.tries >= self.hopeless and not start.wins and start in self.own[anchor]:
            if self.env.device.type == "cuda":
                torch.cuda.synchronize(self.env.device)
            self.own[anchor].remove(start)
            start.snapshot.close()
            self.dropped += 1

    def _fall(self, off, here):
        """Some of those that fell off the route begin a new episode where they are. The nearest place of the route is
        where they stand on it, so that the way back up is paid again and the policy learns to go on after a fall. `fall_m` lets
        him begin further from the route than he may stray from it, as at the foot of a tower."""
        off = off & (torch.rand(len(off), device=off.device) < self.fall_share)
        away, place = torch.cdist(here, self.progress.places).min(1)
        fell = off & (away < (self.fall_m or 0.8 * self.stray_m)) & (place < self.progress.at)
        self.progress.at.copy_(torch.where(fell, place, self.progress.at))
        self.best_at.copy_(torch.where(fell, place, self.best_at))
        self.begun[fell], self.waited[fell] = -2, 0
        self.falls += int(fell.sum())
        return fell

    @torch.no_grad()
    def begin(self, seed):
        everyone = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        self._begin(everyone, everyone, seed)

    def _begin(self, ended, lost, seed):
        """Start the ended environments; the simulator has already reset the ones that are not `lost`."""
        env, at = self.env, self.progress.at
        ids = torch.nonzero(ended).squeeze(1).tolist()
        weights = [self.often[a] * (1.05 - self.rate[a]) ** 2 for a in self.only]
        mapping, slots, chosen, own, spawn = {}, [], [], [], []
        for i in ids:
            self.source[i] = None
            if self.rng.random() < self.spawn_share:
                spawn.append(i)
                continue
            a = self.rng.choices(self.only, weights)[0]
            mine = bool(self.own[a]) and self.rng.random() < self.own_share
            self.source[i] = self.rng.choice(self.own[a]) if mine else None
            mapping[i] = self.source[i].snapshot if mine else self.rng.choice([self.anchors[a], *self.turned[a]])
            slots.append(i), chosen.append(a), own.append(mine or a in self.doors)
        if spawn:
            mask = torch.zeros_like(ended)
            mask[spawn] = True
            if self.spawns:
                env.restore_many({i: self.rng.choice(self.spawns) for i in spawn})
                at[mask] = 0
                mask.zero_()
            mask &= lost
            if mask.any():
                env.reset_done(mask, seed=seed)
                at[mask] = 0
            self.begun[spawn], self.fresh[spawn] = -1, True
        if mapping:
            env.restore_many(mapping)
            s = torch.tensor(slots, device=env.device)
            self.begun[s] = torch.tensor(chosen, device=env.device)
            self.fresh[s] = torch.tensor(own, device=env.device)
            weak = [i for i in slots if self.rng.random() < self.weak] if self.weak else []
            if weak:
                # What he reached by himself still counts as such with less health: its timing and speed are his own.
                env.weaken(weak)
                for i in weak:
                    self.source[i] = None  # what comes of it says nothing about the state itself
            at[s] = torch.tensor([self.anchor_place[a] for a in chosen], device=env.device)
            self.total_restores += len(mapping)
        self.waited[ended] = 0
        self.best_at.copy_(torch.where(ended, at, self.best_at))
        targets = torch.tensor(self.anchor_target, device=env.device)[self.begun.clamp(min=0)]
        self.progress.target.copy_(torch.where(ended, torch.where(self.begun < 0, 0, targets), self.progress.target))
        self.progress.hits.masked_fill_(ended, 0)
        self.progress.sore.masked_fill_(ended, 0)

    def _keep(self, ended, most=12):
        """Keep some standing states that descend from the start of the course."""
        good = torch.nonzero(self.fresh & ~ended & (self.waited == 0)
                             & (self.env.observations[:, 12] > 0.5) & (self.progress.at > 0)).squeeze(1).tolist()
        at = self.progress.at.tolist()
        if self.env.device.type == "cuda":
            torch.cuda.synchronize(self.env.device)  # a replaced state may still be the source of a copy
        for i in self.rng.sample(good, min(most, len(good))):
            a = max((k for k, p in enumerate(self.anchor_place) if p <= at[i]), default=None)
            if a is None or self.anchor_place[a] < at[i] - 6:
                continue
            bank = self.own[a]
            if len(bank) >= self.bank:
                bank.pop(self.rng.randrange(len(bank))).snapshot.close()
            bank.append(OwnStart(self.env.snapshot(i), at[i]))
            self.kept += 1

    def advance(self):
        return False

    def metrics(self):
        s, rates = self.recent_spawn, [self.rate[a] for a in self.only]
        return {"route_rate_mean": round(sum(rates) / len(rates), 3),
                "route_gain": round(self.gain, 2),
                "route_rates": [round(r, 2) for r in rates[::max(1, len(rates) // 24)]],
                "route_own": sum(bool(b) for b in self.own), "route_dropped": self.dropped,
                "route_kept": self.kept, "route_falls": self.falls, "route_starts": len(self.anchors), "route_turned": sum(map(len, self.turned)),
                "spawn_reach": round(sum(x[0] for x in s) / max(1, len(s)), 3),
                "spawn_reach_best": round(max((x[0] for x in s), default=0), 3),
                "spawn_recent_win": round(sum(x[1] for x in s) / max(1, len(s)), 3),
                "spawn_episodes": self.spawn_episodes, "spawn_successes": self.spawn_successes}

    def close(self):
        for bank in getattr(self, "own", []):
            for start in bank:
                start.snapshot.close()
            bank.clear()
        for snap in self.anchors + getattr(self, "spawns", []) + sum(getattr(self, "turned", []), []):
            snap.close()
        self.anchors.clear()
