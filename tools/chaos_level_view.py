"""Shows a level with another gravity to the chaos tools as if its floor lay flat.

The chaos policy's map looks down the world's Y axis and expects the chaos level's frame
(down is +Y). For a level like SMG1's Purple Coins, a wall under gravity -Z, this module
turns positions, velocity, facing and the geometry the map is drawn from into that frame.
The simulator still runs the level as it is; sensing and stick inputs are already
relative to gravity.
"""

import json
from pathlib import Path

import numpy as np

from mario_rl import BatchEnv


def frame(level: str, variant: str) -> np.ndarray:
    """The rotation from the level's world to the chaos frame, from the gravity at spawn.
    The identity for the chaos level itself."""
    with BatchEnv(level, variant=variant, num_envs=1, seed=0) as env:
        raw, _ = env.reset(seed=0)
        up = np.round(raw[0, 6:9].astype(np.float64), 5)
    up /= np.linalg.norm(up)
    reference = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.95 else np.array([0.0, 0.0, 1.0])
    x = reference - up * reference.dot(up)
    x /= np.linalg.norm(x)
    return np.stack([x, -up, -np.cross(x, up)]).astype(np.float32)


def rotation(angles) -> np.ndarray:
    """Matrix of a level's Euler XYZ rotation."""
    (a, b, c) = angles
    cos, sin = np.cos, np.sin
    rx = np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])
    ry = np.array([[cos(b), 0, sin(b)], [0, 1, 0], [-sin(b), 0, cos(b)]])
    rz = np.array([[cos(c), -sin(c), 0], [sin(c), cos(c), 0], [0, 0, 1]])
    return rx @ ry @ rz


def view_level(level: str, variant: str, matrix: np.ndarray, out: Path) -> str:
    """The level file the map is drawn from: `level` itself when the frame is the identity,
    else a turned copy keeping only the faces near the coins' floor (moving meshes at rest)."""
    if np.allclose(matrix, np.eye(3), atol=1e-4):
        return level
    document = json.loads(Path(level).read_text(encoding="utf-8"))
    turn = lambda p: (np.asarray(p, np.float64) @ matrix.T)
    coins = turn([c["position"] for c in document["collectibles"] if c.get("kind") == "purple_coin"])
    low, high = coins[:, 1].min() - 1.5, coins[:, 1].max() + 2.5
    meshes = []
    for mesh in document["meshes"]:
        if variant not in mesh.get("variants", [variant]):
            continue
        world = np.asarray(mesh["vertices"], np.float64) @ rotation(mesh.get("rotation", [0, 0, 0])).T
        vertices = turn(world + np.asarray(mesh["position"]))
        keep = [i for i, t in enumerate(mesh["triangles"]) if low <= vertices[list(t), 1].mean() <= high]
        if not keep:
            continue
        position = turn(mesh["position"])
        meshes.append({
            "position": position.tolist(), "vertices": (vertices - position).tolist(),
            "triangles": [mesh["triangles"][i] for i in keep],
            "surfaces": [mesh["surfaces"][i] for i in keep] if mesh.get("surfaces") else [],
            **({"collapse": mesh["collapse"]} if mesh.get("collapse") else {}),
        })
    for item in document["collectibles"]:
        item["position"] = turn(item["position"]).tolist()
    document["spawn"]["position"] = turn(document["spawn"]["position"]).tolist()
    for entry in document.get("variants", []):
        if "spawn" in entry:
            entry["spawn"]["position"] = turn(entry["spawn"]["position"]).tolist()
    document["meshes"] = meshes
    out.write_text(json.dumps(document), encoding="utf-8")  # disc-derived: keep under runs/
    return str(out)


class TurnedEnv:
    """A `BatchEnv` whose observations give position, velocity, up and facing in the chaos
    frame. Everything else in them is already relative to gravity; the rest of the batch is
    passed through."""

    def __init__(self, level: str, matrix: np.ndarray, **options):
        self.env = BatchEnv(level, **options)
        self.matrix = None if np.allclose(matrix, np.eye(3), atol=1e-4) else matrix

    def __getattr__(self, name):
        return getattr(self.env, name)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.env.close()

    def turned(self, observations):
        if self.matrix is None:
            return observations
        out = np.array(observations)
        for start in (0, 3, 6, 9):
            out[:, start : start + 3] = out[:, start : start + 3] @ self.matrix.T
        return out

    @property
    def observations(self):
        return self.turned(self.env.observations)

    def reset(self, *args, **kwargs):
        observations, info = self.env.reset(*args, **kwargs)
        return self.turned(observations), info

    def reset_done(self, *args, **kwargs):
        observations, info = self.env.reset_done(*args, **kwargs)
        return self.turned(observations), info

    def step(self, actions):
        observations, *rest = self.env.step(actions)
        return (self.turned(observations), *rest)

    def restore(self, *args, **kwargs):
        observations, *rest = self.env.restore(*args, **kwargs)
        return (self.turned(observations), *rest)
