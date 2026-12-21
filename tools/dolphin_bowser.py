"""Closed-loop controller for the three Bowser fights of The Center of the Universe.

It reacts to where Bowser is and to what his state machine is doing. Nothing is
replayed, so any starting moment and any outcome of an exchange is played the same
way. The rules are: jump over every shock wave, spin when he is about to come into
reach while he can be hit, and in the last arena lure his dive onto a lava cover.

`observe_boss` reads the actor, the state machines and the shock waves from RAM.
Run as a script with the smg-rl environment, it plays from saved arena states.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
from dolphin_policies import SPEED, Stick, Tracker  # noqa: E402

BOWSER, BOWSER_CLASS = 0x814C3480, 0x80557874
TAIL = 0x81531E20  # the large tail spike, which shows where he faces
# Centres of the travelling wave planes. Their ring on the ground is the shock wave.
WAVES = (0x8156CEEC, 0x8156F4E8, 0x81571AA8, 0x81574068, 0x81576628, 0x81578BE8, 0x8157B1A8, 0x8157D768)
# The fireballs he breathes, taken from a fixed pool.
FIRES = (0x815369B4, 0x815384CC) + tuple(0x81539F08 + 0x1A40 * k for k in range(30))
# Planet centre and the state machines that run there: sequence first, then details.
ARENAS = (
    (np.array([731.1, 419.0, 1244.5]), (0x8157E930, 0x8157EA50, 0x815831A4)),
    (np.array([906.1, 354.0, 1371.5]), (0x815835FC, 0x81584590)),
    (np.array([1406.1, 354.0, 1299.5]), (0x81584650, 0x81584A78, 0x81584BC8, 0x81584AD0)),
)
RADIUS = 12.6
# Lava covers of the last arena, from its centre.
COVERS = [np.array(c) for c in ((0, 11.8, 0), (0, -11.8, 0), (-8.4, 0, -8.3), (8.3, 0, 8.3),
                                (-8.4, 0, 8.3), (8.3, 0, -8.3))]
# Springy plants of the second arena, from its centre. Spinning into one swings it at
# Bowser, and that is the only way to hurt him there while he is on his feet.
PLANTS = [np.array(c) for c in (
    (-0.05, 12.25, 3.27), (-12.65, -0.07, -0.04), (-0.01, -0.06, -12.31), (0.02, -0.03, 12.31),
    (-0.13, -12.5, 0.04), (12.31, -0.22, -0.05), (7.87, 5.89, 7.38), (-7.43, 7.1, 6.8),
    (-7.59, 6.55, -7.16), (7.11, 7.08, -7.17), (6.75, -7.95, 6.65), (-6.52, -8.12, 6.71),
    (-7.44, -7.29, -6.65), (6.82, -7.47, -7.09))]
# Fixed fires on the first two planets, from their centres. They burn within 1.5 m.
BURNS = ([np.array(c) for c in (
    (1.1, 13.8, 1.2), (6.8, -0.9, -12.3), (-3.8, -7.5, -11.3), (-4.6, -7.8, 10.5), (1.2, -12.8, -5.8),
    (12.8, 3.0, 5.8), (-12.9, 4.2, 3.7), (8.9, -10.2, 3.4), (-2.3, 9.7, -10.1), (1.2, 5.3, 13.1))],
         [np.array(c) for c in (
    (-11.0, 8.3, -0.9), (10.1, -0.5, -9.4), (-6.9, -12.1, -0.5), (-0.2, 10.8, 8.7), (11.7, -5.8, 4.3))], [])
STAR = np.array([0, 17.0, 0])  # the Grand Star over the last planet
STATES = {
    0x8069EA20: "stomp", 0x8069EA18: "rock", 0x8069EA24: "hurt", 0x8069EA30: "recover",
    0x8069EA3C: "walk", 0x8069EA38: "attack", 0x8069EA40: "hurt", 0x8069EA4C: "recover",
    0x8069E9D0: "stomp", 0x8069E9DC: "rock", 0x8069E9D4: "dive", 0x8069E9E0: "hurt", 0x8069E9CC: "walk",
    0x8069EBC0: "charge", 0x8069EBC4: "leap", 0x8069EBC8: "fall", 0x8069EBCC: "roll",
    0x8069EBD0: "broken", 0x8069EBD4: "broken",
    0x8069EB80: "charge", 0x8069EB84: "leap", 0x8069EB88: "fall", 0x8069EB8C: "roll",
    0x8069EB68: "rise", 0x8069EB70: "drop", 0x8069EB78: "landed",
    0x8069EBD8: "burn", 0x8069EBDC: "burn", 0x8069EBE0: "burn", 0x8069EBE4: "run", 0x8069EBE8: "dizzy",
    0x8069EBF0: "flee", 0x8069EBF8: "run", 0x8069EBF4: "flee", 0x8069EBFC: "run",
    0x8069EC08: "blown", 0x8069EC0C: "down", 0x8069EC10: "down",
    0x8069EA28: "taunt", 0x8069EA48: "taunt", 0x8069E9C0: "taunt",
    0x8069EB90: "broken", 0x8069EB94: "broken", 0x8069EB60: "idle",
}


def observe_boss(emulator, position):
    """Bowser, his states and the shock waves, or None away from the arenas."""
    here = np.array(position) / 100
    arena = min(range(3), key=lambda i: np.linalg.norm(ARENAS[i][0] - here))
    if np.linalg.norm(ARENAS[arena][0] - here) > 40:
        return None
    read = emulator.memory.reader.read_bytes
    if struct.unpack(">I", read(BOWSER, 4))[0] != BOWSER_CLASS:
        return None
    machines = []
    for address in ARENAS[arena][1]:
        nerve, _, step = struct.unpack(">IIi", read(address, 12))
        machines.append((STATES.get(nerve, hex(nerve)), step))
    return dict(arena=arena, position=struct.unpack(">3f", read(BOWSER + 0xC, 12)), machines=machines,
                tail=struct.unpack(">3f", read(TAIL + 0xC, 12)),
                fires=[struct.unpack(">3f", read(a + 0xC, 12)) for a in FIRES] if arena else [],
                waves=[struct.unpack(">3f", read(a + 0xC, 12)) for a in WAVES])


def angle(a, b):
    """Degrees between two directions from the planet centre."""
    return math.degrees(math.acos(max(-1., min(1., float(a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b)))))))


def meeting(gap, rock, speed, pushed, way, start, stop):
    """Decisions until a rolling rock closes a gap, and Mario's mean speed until then.

    The gap is in degrees around the planet and the rock moves `rock` degrees per decision.
    Mario moves away from it at `speed` metres per second, and has held the stick for
    `pushed` decisions. He will push away (way 1) or towards it (way -1) from decision
    `start` until decision `stop`. He needs five decisions to get going, gains 0.55 m/s per
    decision at first, tops out near 8 m/s and loses a fifth of his speed per decision once
    the stick is released. All of this was measured on the first planet.
    """
    moved = 0.
    for step in range(1, 150):
        if start < step <= stop:
            if speed * way < -0.5:
                speed, pushed = speed * 0.8, 0
            else:
                pushed += 1
                if pushed > 4:
                    speed += way * 0.55 * (1 - abs(speed) / 8)
        else:
            speed, pushed = speed * 0.82, 0
        moved += speed * DEGREES
        gap -= rock - speed * DEGREES
        if gap <= 0:
            return step, moved
    return 150, moved


# One metre per second along the ground, in degrees around the planet per decision.
DEGREES = math.degrees(1 / 30 / 12.8)
PLANS = ([(1, 0, 0)] + [(way, start, 999) for way in (1, -1) for start in range(16)]
         + [(way, 0, stop) for way in (1, -1) for stop in range(1, 16)])


class BowserFight:
    DEFAULTS = dict(jump=5.0, reach=4.4, early=3.0, away=65.0, leave=2.0, hold=1.0, swing=60.0,
                    walk_reach=4.1, contact=16.0, face=0.75, aim=1.0,
                    dodge=24.0, ready=50, room=75.0, far=90.0,
                    follow=9.0, fire=4.0, low=0.5, berth=1.4, over=1.7,
                    behind=1.45, skirt=2.2, flee=14.0, swings=3.7, ahead=10.0, near=2.0, clear=4.5, lead=5.0, touch=2.4, turn=60.0)

    def __init__(self, params=None):
        self.params = dict(self.DEFAULTS, **(params or {}))
        self.used = set()
        self.reset()

    def reset(self):
        self.stick = Stick()
        self.previous = None
        self.arena = None
        self.clock = 0
        self.last_spin = -99
        self.jump_until = -1
        self.last_jump = -99
        self.burning = False
        self.leaping = False
        self.mode = None
        self.over = None
        self.side = None
        self.aside = None
        self.plant = None  # the plant he waits behind
        self.course = np.zeros(3)
        self.push = (0, 0)  # which way he runs from a rock and for how many decisions
        self.turning = -0.23
        self.rock = 2.

    @staticmethod
    def reach(speed, count, slant):
        """Metres run towards him in `count` decisions from `speed`, the last six at a slant."""
        total, pushed = 0., 5 if speed > 0.7 else 0
        for step in range(count):
            pushed += 1
            if pushed > 4:
                speed += 0.55 * (1 - speed / 8)
            total += speed / 30 * (slant if count - step <= 6 else 1.)
        return total

    def wave_time(self, boss, mario, before):
        """Decisions until the next shock wave passes under Mario."""
        centre = ARENAS[boss["arena"]][0]
        soonest = math.inf
        for now, then in zip(boss["waves"], self.previous["waves"]):
            now, then = np.array(now) / 100 - centre, np.array(then) / 100 - centre
            move = now - then
            speed = np.linalg.norm(move)
            if not 0.005 < speed < 1 or np.linalg.norm(now) > RADIUS + 0.2:
                continue
            axis = -move / speed  # from the planet centre to the place he struck
            ring = math.degrees(math.acos(max(-1., min(1., now.dot(axis) / RADIUS))))
            gap = angle(mario, axis) - ring
            closing = 1.0 - (angle(mario, axis) - angle(before, axis))
            if gap > -2:
                soonest = min(soonest, max(0., gap) / max(0.2, closing))
        return soonest

    def incoming(self, boss, mario, before):
        """Decisions until a fireball would hit Mario, the way out of its path, and its height.

        The balls fly around the planet in a plane through its centre and sink slowly. Close
        to Bowser they pass over Mario's head.
        """
        centre = ARENAS[boss["arena"]][0]
        soonest, way, low = math.inf, None, math.inf
        for now, then in zip(boss["fires"], self.previous["fires"]):
            now, then = np.array(now) / 100 - centre, np.array(then) / 100 - centre
            if not 0.2 < np.linalg.norm(now - then) < 2:
                continue
            axis = np.cross(then, now)
            axis /= np.linalg.norm(axis)
            off, was = mario.dot(axis), before.dot(axis)
            there = math.atan2(np.cross(now, mario).dot(axis), now.dot(mario - axis * off))
            closing = math.atan2(np.cross(then, before).dot(axis), then.dot(before - axis * was)) - there
            if there < -0.05 or closing < 0.01:
                continue
            when = there / closing
            height = np.linalg.norm(now) + (np.linalg.norm(now) - np.linalg.norm(then)) * when - np.linalg.norm(mario)
            miss = off + (off - was) * when
            if when < min(soonest, 25) and abs(miss) < self.params["berth"] and height < self.params["over"]:
                soonest, way, low = when, axis * (1. if miss > 0 else -1.), height
        return soonest, way, low

    def steer(self, arena, mario, move):
        """Bend a direction around the fires on the ground."""
        size = np.linalg.norm(move)
        if size < 1e-6:
            return move
        move = move / size
        for burn in BURNS[arena]:
            if burn.dot(mario) < 0:
                continue
            off = burn * np.linalg.norm(mario) / np.linalg.norm(burn) - mario
            off -= mario * off.dot(mario) / mario.dot(mario)
            gap = np.linalg.norm(off)
            if gap < 1e-3 or gap > self.params["skirt"] + 2 or move.dot(off) <= 0:
                continue
            side = move - off * move.dot(off) / gap ** 2
            # How far from it he would pass if he kept going straight.
            if gap * np.linalg.norm(side) < self.params["skirt"]:
                if np.linalg.norm(side) < 0.1:
                    side = np.cross(mario, off)
                move = side / np.linalg.norm(side) - off / gap * (0.6 if gap < self.params["skirt"] else 0.)
                move /= np.linalg.norm(move)
        return move * size

    def ambush(self, bowser, past, mario, before):
        """Wait behind a plant with Bowser on its far side, and spin into it when he is close."""
        p = self.params
        self.course += 0.3 * (bowser - past - self.course)

        def flat(vector, normal):
            normal = normal / np.linalg.norm(normal)
            return vector - normal * vector.dot(normal)

        def spot(plant):
            away = flat(plant - ahead, plant)
            place = plant + away / max(np.linalg.norm(away), 1e-6) * p["behind"]
            return place * np.linalg.norm(mario) / np.linalg.norm(place)

        def cost(index):
            plant, place = PLANTS[index], spot(PLANTS[index])
            span = place - mario
            along = max(0., min(1., (bowser - mario).dot(span) / max(span.dot(span), 1e-6)))
            clear = np.linalg.norm(mario + span * along - bowser)  # how near to him the way there leads
            return (p["near"] * max(0., np.linalg.norm(ahead - plant) - p["swings"] + 0.5) + np.linalg.norm(span)
                    + 4 * max(0., p["clear"] - clear) - (2. if index == self.plant else 0.))

        ahead = bowser + self.course * p["ahead"]
        self.plant = min(range(len(PLANTS)), key=cost)
        plant, place = PLANTS[self.plant], spot(PLANTS[self.plant])
        swing = flat(plant - mario, plant)
        gap = np.linalg.norm(plant - mario)
        him = flat(bowser - plant, plant)
        turn = math.degrees(math.acos(max(-1., min(1., float(
            swing.dot(him) / max(np.linalg.norm(swing) * np.linalg.norm(him), 1e-6))))))
        closing = np.linalg.norm(past - plant) - np.linalg.norm(bowser - plant)
        soon = np.linalg.norm(bowser - plant) - closing * p["lead"]
        if self.clock - self.last_spin <= p["follow"] and gap < 3:
            return swing, False  # keep pushing into the plant while the spin lasts
        if gap < p["touch"] and turn < p["turn"] and soon < p["swings"]:
            return swing, True
        step = flat(place - mario, mario)
        size = np.linalg.norm(step)
        danger = flat(mario - bowser, mario)
        distance = np.linalg.norm(danger)
        if distance < p["clear"] and step.dot(danger) < 0:
            # Go around him, not through him.
            around = np.cross(mario, danger)
            step = around * math.copysign(1., around.dot(step)) / np.linalg.norm(around) + danger / distance
        elif size < 0.4 or (mario - before).dot(step) / size * 4 > size:
            step = np.zeros(3)  # he slides about four more steps once the stick is released
        rush = bowser - past
        if np.linalg.norm(rush) > 0.2 and rush.dot(mario - bowser) > 0 and distance < p["flee"] and gap > p["touch"]:
            # No plant is at hand and he comes at a run: get out of his course.
            side = np.cross(mario, rush)
            step = side * math.copysign(1., side.dot(mario - bowser)) / np.linalg.norm(side)
        return step, False

    def __call__(self, state):
        boss = state["boss"]
        p = self.params
        arena = boss["arena"]
        centre = ARENAS[arena][0]
        position = np.array(state["position"]) / 100
        mario, bowser = position - centre, np.array(boss["position"]) / 100 - centre
        up = -np.array(state["gravity"])
        grounded = bool(state["grounded"])
        self.clock += 1
        if arena != self.arena or self.previous is None:
            self.arena, self.previous = arena, dict(boss, mario=mario)
        if arena == 2 and np.linalg.norm(bowser) < 1:
            # He is beaten and put away. Once Mario can move, jump into the star.
            if np.linalg.norm(mario) < 5:  # the scene keeps him at the centre of the planet
                return []
            near = np.linalg.norm(mario - STAR * mario.dot(STAR) / STAR.dot(STAR)) < 2.5
            if near and grounded and not self.leaping:
                self.leaping = True
            elif grounded and self.clock % 12 == 0:
                self.leaping = False  # only a new press jumps again
            return self.stick(state, STAR - up * STAR.dot(up)) + (["jump"] if self.leaping else [])
        before, past = self.previous["mario"], np.array(self.previous["position"]) / 100 - centre
        wave = self.wave_time(boss, mario, before)
        fire, aside, height = self.incoming(boss, mario, before)

        names = [m[0] for m in boss["machines"]]
        steps = dict(boss["machines"])
        mode = names[0]
        if mode == "rock":
            mode = names[1] if arena == 0 else names[2]
        elif mode == "dive":
            mode = names[1]
        elif mode == "hurt":
            mode = names[-1]
        self.mode = mode
        burning = arena == 2 and names[0] == "hurt"
        if burning and not self.burning:
            self.used.add(min(range(6), key=lambda i: np.linalg.norm(COVERS[i] - bowser)))
        self.burning = burning

        offset = bowser - mario
        toward = offset - up * offset.dot(up)
        toward /= max(np.linalg.norm(toward), 1e-6)
        distance = np.linalg.norm(offset)
        rate = np.linalg.norm(past - before) - distance  # closing distance per decision
        apart = angle(mario, bowser)
        move = np.zeros(3)
        spin = False
        soon = distance - p["early"] * max(rate, 0.) <= p["reach"]
        head = bowser - (np.array(boss["tail"]) / 100 - centre)
        over = math.atan2(head.dot(up), -head.dot(toward))  # where his head is, zero when it faces Mario
        away = -(mario - before).dot(toward) * 30  # metres per second
        if mode == "roll":
            if self.over is not None:
                # The spike jumps as the rock bounces, so follow the rotation with a filter.
                expected = self.over + self.turning + math.radians(away * DEGREES)
                wrong = (over - expected + math.pi) % (2 * math.pi) - math.pi
                over = expected + 0.4 * wrong
                self.turning = max(-0.25, min(-0.2, self.turning + 0.05 * wrong))
                self.rock += 0.2 * (angle(bowser, past) - self.rock)
            self.over = over
        else:
            self.over, self.turning, self.rock = None, -0.23, 2.
            if mode != "fall":
                self.push = (0, 0)

        crossing = arena == 2 and (mode in ("roll", "fall") or mode == "leap" and steps["leap"] >= p["ready"])
        if crossing:
            # His rock cannot be hurt here. He comes faster than Mario runs, so already run
            # across his path as he falls.
            if mode != "roll" or distance < p["dodge"] and rate > 0:
                side = np.cross(up, toward)
                if self.side is None:
                    self.side = math.copysign(1., (mario - before).dot(side))
                move = self.side * side
            else:
                self.side = None
        elif mode in ("roll", "fall"):
            # Only his head can be hit and it turns over with the rock. Choose to wait, to
            # run ahead or to meet it, whichever brings it into reach with the head this side.
            if mode == "fall" and apart < p["room"]:
                # A rock that lands close leaves no time to choose. Already run as it falls.
                self.push = (1, self.push[1] + 1)
                move = -toward
            elif mode == "roll" and rate > 0:
                gap = max(0., apart - p["contact"])
                way, pushed = self.push

                def miss(plan):
                    steps, moved = meeting(gap, self.rock, away, pushed, *plan)
                    ends = over + self.turning * steps + math.radians(moved) - p["aim"]
                    return abs((ends + math.pi) % (2 * math.pi) - math.pi)

                first = {plan: plan[0] if plan[1] == 0 < plan[2] else 0 for plan in PLANS}
                # Once he moves, a change of mind costs him all his speed.
                doubt = 0.25 if abs(away) > 2 else 0.06
                best = min(PLANS, key=lambda plan: miss(plan) + doubt * (first[plan] != way))
                self.push = (first[best], pushed + 1 if first[best] == way else 1)
                move = first[best] * -toward
                contact = gap / max(rate * 3.6, 0.1)
                ends = over + self.turning * contact
                spin = contact <= p["early"] and math.cos(ends - p["aim"]) >= p["face"]
                if contact <= 1:
                    move = np.zeros(3)
        elif mode == "run":
            spin = soon and rate > 0
            velocity = bowser - past
            normal = np.cross(bowser, velocity)
            size = np.linalg.norm(normal)
            if size > 0.5 and apart > 35:
                # Stand where his circle around the planet will pass.
                off = mario.dot(normal / size)
                if abs(off) > 0.8:
                    move = -math.copysign(1., off) * normal / size
        elif arena == 1 and mode in ("walk", "attack", "taunt", "recover", "hurt", "stomp"):
            move, spin = self.ambush(bowser, past, mario, before)
            spin = spin and mode in ("walk", "attack")
        elif mode in ("walk", "attack", "dizzy"):
            spin = distance - p["early"] * max(rate, 0.) <= p["reach"] and mode == "dizzy"
            if mode == "dizzy":
                move = toward
            elif apart < p["away"]:
                move = -toward
        elif mode in ("stomp", "charge", "leap", "recover") and apart < (p["away"] if arena == 1 else p["far"]):
            move = -toward

        if arena == 2 and names[0] in ("stomp", "rock", "dive", "walk", "recover", "taunt") and mode != "roll" and not crossing:
            free = [i for i in range(6) if i not in self.used] or list(range(6))
            cover = COVERS[min(free, key=lambda i: np.linalg.norm(COVERS[i] - mario))]
            if mode == "drop" and steps["drop"] >= p["leave"]:
                move = -toward
            elif mode in ("rise", "drop") or apart >= p["far"]:
                off = cover - mario
                off -= up * off.dot(up)
                move = off if np.linalg.norm(off) > 0.8 else np.zeros(3)

        if aside is not None and not spin and self.clock - self.last_spin > p["follow"]:
            if self.aside is None:
                self.aside = aside  # keep one side, or two balls can hold him in place
            move = self.aside if self.aside.dot(aside) > 0 or fire > 8 else aside
            if arena == 1:
                near = PLANTS[min(range(len(PLANTS)), key=lambda i: np.linalg.norm(PLANTS[i] - mario))] - mario
                if np.linalg.norm(near) < 2.4 and near.dot(move) > 0.5:
                    move = -move  # a plant stands in the way
        elif aside is None:
            self.aside = None

        buttons = []
        if (wave <= p["jump"] or fire <= p["fire"] and height < p["low"]) and grounded and self.clock - self.last_jump > 12:
            self.last_jump, self.jump_until = self.clock, self.clock + p["hold"]
        if self.clock <= self.jump_until:
            buttons.append("jump")
        if spin and self.clock - self.last_spin > 30:
            self.last_spin = self.clock
        if self.clock - self.last_spin <= 1:
            buttons.append("spin")
        self.previous = dict(boss, mario=mario)
        return self.stick(state, self.steer(arena, mario, move)) + buttons


class Center(Tracker):
    """The whole mission: the recorded route up to Bowser, then the three fights by rule.

    The caller sets `emulator`, because Bowser's state is read from RAM.
    """

    emulator = None

    def reset(self, section=0):
        super().reset(section)
        self.fight = None

    def __call__(self, state):
        boss = observe_boss(self.emulator, state["position"])
        if boss is None and self.fight is None:
            return super().__call__(state)
        if self.fight is None:
            self.fight = BowserFight()
        if boss is None:  # flying to the next planet
            self.fight.reset()
            return []
        return self.fight(dict(state, boss=boss))


class CenterHybrid:
    """Imitate the route and first two arenas, then control the lava fight by live boss state."""

    def __init__(self, path):
        from dolphin_policies import Tree
        self.approach = Tree(path)
        if self.approach.model["course"] != "center":
            raise ValueError("Expected a Center policy")
        self.reset()

    def reset(self):
        self.approach.reset()
        self.first = True
        self.fight = None
        self.progress = 0

    def __call__(self, state):
        if self.first:
            # Slot 3 starts at scene frame 403. Count any initial neutral hold
            # toward the stationary pose, only while still on the entry floor.
            if math.dist(state["position"], (14950, -4100.269, 115000)) < 1:
                self.approach.observation.rest = max(0, (state["scene_frame"] - 403) // 2)
            self.first = False
        boss = observe_boss(self.emulator, state["position"])
        if self.fight is None:
            if boss is None or boss['arena'] < 2:
                return self.approach(state)
            # During the initial descent the camera still moves. Begin steering
            # on solid ground in the opening stomp, before the first wave.
            mode, age = boss["machines"][0]
            if not state["grounded"] or mode != "stomp" or age < 76:
                return []
            self.fight = BowserFight()
        if boss is None:
            self.fight.reset()
            return []
        self.progress = boss["arena"]
        return self.fight(dict(state, boss=boss))


def main():
    from dolphin_robustness import open_dolphin
    from dolphin_telemetry import observe
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("states", type=Path, nargs="+", help="Saved arena states")
    parser.add_argument("--waits", type=int, nargs="+", default=[0], help="Idle decisions before control starts")
    parser.add_argument("--params", type=json.loads, nargs="+", default=[{}], help="One JSON object per variant")
    parser.add_argument("--first-hit", action="store_true", help="Stop at the first hit or loss of health")
    parser.add_argument("--save", action="store_true", help="Save a state on arrival at each planet")
    parser.add_argument("--limit", type=int, default=6000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    emulator, _, _ = open_dolphin("center", args.output.resolve(), 0)
    try:
        for path in args.states:
            for wait, (variant, params) in itertools.product(args.waits, enumerate(args.params)):
                emulator.load_state(path.resolve())
                fight, begin = BowserFight(params), time.time()
                rows, arenas = [], set()
                for step in range(args.limit):
                    state = observe(emulator)
                    state["boss"] = observe_boss(emulator, state["position"])
                    if state["complete"] or state["dead"]:
                        break
                    if state["boss"] is None:
                        keys = []
                        fight.reset()
                    else:
                        keys = fight(state) if step >= wait else []
                        saved = args.output.resolve() / f"{path.stem}w{wait}v{variant}a{state['boss']['arena']}.state"
                        if args.save and state["boss"]["arena"] not in arenas:
                            arenas.add(state["boss"]["arena"])
                            emulator.save_state(saved)
                    rows.append(dict(keys=keys, mode=fight.mode, **state))
                    if args.first_hit and (fight.mode == "flee" or state["health"] < rows[0]["health"]):
                        break
                    emulator.advance(tuple(keys))
                name = f"{path.stem}_w{wait}_v{variant}.jsonl"
                (args.output / name).write_text("\n".join(json.dumps(r) for r in rows))
                hits = [(i, b["mode"]) for i, (a, b) in enumerate(zip(rows, rows[1:]))
                        if b["mode"] in ("flee", "blown") and a["mode"] != b["mode"]]
                hurt = [i for i, (a, b) in enumerate(zip(rows, rows[1:])) if b["health"] < a["health"]]
                print(json.dumps(dict(state=path.stem, wait=wait, params=params, steps=step, complete=state["complete"],
                                      dead=state["dead"], health=state["health"], hits=hits, hurt=hurt,
                                      arena=state["boss"] and state["boss"]["arena"],
                                      seconds=round(time.time() - begin))), flush=True)
    finally:
        emulator.close()


if __name__ == "__main__":
    main()

