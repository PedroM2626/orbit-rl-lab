"""The camera of Super Mario Galaxy for videos of simulated runs.

Where the real game was recorded, the camera looks the way it looked at that place in the game, from the distance and
with the lens of the stage's own camera list (`tools/galaxy_camera.py` measures both from the user's copy). Elsewhere it
is the game's follow camera (`CameraFollow`): 3 to 12 metres away, 10 to 30 degrees above, turning slowly behind Mario.
Jumps do not lift the view until Mario leaves the middle of the picture (`CameraHeightArrange`).
"""

from __future__ import annotations

import json
import math

import numpy as np

FRAMES = 2  # game frames (60 Hz) per control
FOLLOW = {"distance": 12.0, "nearest": 3.0, "low": math.radians(10), "high": math.radians(30), "fov": 45.0, "lift": 1.5}
UPPER, LOWER = 0.3, 0.1  # how far from the middle of the picture Mario may move in the air


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


class GalaxyCamera:
    """Call it once per control with `env.state(0)`: eye, target, up and field of view of the next picture."""

    def __init__(self, sections=(), sight=None):
        self.sections = [
            {
                "low": np.array(s["box"][0]) - 25.0,
                "high": np.array(s["box"][1]) + 25.0,
                "place": np.array(s["place"], float),
                "back": np.array(s["back"], float),
                "up": np.array(s["up"], float),
                "body": np.array(s["body"], float),
                "lens": np.array(s["lens"], float),
            }
            for s in sections
        ]
        self.sight = sight
        self.view = self.lag = self.last = self.last_eye = None
        self.near = 1.0

    @classmethod
    def load(cls, path, sight=None):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["sections"], sight)

    def recorded(self, place, up):
        """Direction, picture's up and (distance, fov, lift) recorded around a place, or None."""
        for s in self.sections:
            if np.all(place > s["low"]) and np.all(place < s["high"]):
                away = np.linalg.norm(s["place"] - place, axis=1) + 6.0 * (1 - s["body"] @ up)
                near = np.argsort(away)[:8]
                if away[near[0]] > 25.0:
                    return None
                weight = np.exp(-(away[near] - away[near[0]]) / 1.5)
                back, above, lens = (weight @ s[k][near] / weight.sum() for k in ("back", "up", "lens"))
                return unit(back), unit(above), lens
        return None

    def __call__(self, state):
        place, up = np.array(state["position"], float), unit(np.array(state["up"], float))
        front = np.array(state["facing"], float)
        grounded = bool(state["grounded"])
        jumped = self.last is None or np.linalg.norm(place - self.last) > 10.0
        found = self.recorded(place, up)
        if found:
            back, above, (distance, fov, lift) = found
        else:
            distance, fov, lift = FOLLOW["distance"], FOLLOW["fov"], FOLLOW["lift"]
        if jumped:
            self.lag = 0.0
        elif grounded:
            self.lag *= 0.9**FRAMES
        else:
            self.lag -= float((place - self.last) @ up)
        half = distance * math.tan(math.radians(fov) / 2)
        self.lag = float(np.clip(self.lag, -UPPER * half, LOWER * half))
        target = place + up * (lift + self.lag)
        if not found:
            back, above, distance = self.follow(target, up, front, jumped)
        rate = 1.0 if jumped or self.view is None else 1 - (0.93 if found else 0.8) ** FRAMES
        if self.view is None or jumped:
            view = [back, above, distance, fov]
        else:
            view = [old + (new - old) * rate for old, new in zip(self.view, (back, above, distance, fov))]
            view[0], view[1] = unit(view[0]), unit(view[1])
        self.view, self.last = view, place
        back, above, distance, fov = view
        if found:
            self.last_eye = target + back * distance
        # As in the game, a wall between them brings the camera in front of it; afterwards it moves back slowly.
        if self.sight:
            clear = max(0.8, min(distance, self.sight(target, target + back * distance) - 0.3))
            free = 1.0 if jumped else self.near + (1 - self.near) * 0.08 * FRAMES
            self.near = min(clear / distance, free)
            distance *= self.near
        if abs(float(above @ back)) > 0.98:
            above = unit(front - back * float(front @ back))
        return target + back * distance, target, above, float(fov)

    def follow(self, target, up, front, fresh):
        behind = unit(-(front - up * float(front @ up)))
        if self.view is None or fresh:
            flat, pitch, distance = behind, math.radians(18), FOLLOW["distance"]
        else:
            arm = self.last_eye - target
            distance = float(np.clip(np.linalg.norm(arm), FOLLOW["nearest"], FOLLOW["distance"]))
            pitch = math.asin(float(np.clip(unit(arm) @ up, -1, 1)))
            flat = arm - up * float(arm @ up)
            flat = unit(flat) if np.linalg.norm(flat) > 0.05 else behind
            flat = unit(flat + behind * 0.02 * FRAMES)
        pitch = float(np.clip(pitch, FOLLOW["low"], FOLLOW["high"]))
        back = flat * math.cos(pitch) + up * math.sin(pitch)
        self.last_eye = target + back * distance
        return back, up, distance
