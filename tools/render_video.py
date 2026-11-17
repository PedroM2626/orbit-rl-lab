"""Render a short video of the simulated character moving through a level (matplotlib + ffmpeg, no GPU).

The level is run in the real Rust simulator through the Python interface; every action's state is drawn
with a chase camera. Moving meshes are drawn at the pose the simulator reports (`mesh_poses`: paths, rotations,
seesaw tilt, triggered and falling platforms); collapsed meshes and signal-gated meshes are hidden when they
are gone. The default demo patrols the corridor in front of the spawn (-Z), jumping and (with the galaxy
profile) spinning; `--idle` sends no input, and `--spawn x y z` starts somewhere else (for example on a carpet).

    python tools/render_video.py --level levels/twisty_trials_original.json --variant spinning_spinning \
        --seconds 12 --output docs/media/twisty_trials.mp4
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def rodrigues(points, axis, angle):
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        return points
    k = axis / norm
    cos, sin = math.cos(angle), math.sin(angle)
    return (
        points * cos + np.cross(k, points) * sin + np.outer(points @ k, k) * (1 - cos)
    )


def quaternion_matrix(q):
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def octahedron(center, radius, color):
    """Eight triangles around `center`; drawn with the level so depth sorting hides it behind geometry correctly."""
    c = np.asarray(center, dtype=float)
    top, bottom = c + [0, radius, 0], c - [0, radius, 0]
    ring = [
        c + [radius, 0, 0],
        c + [0, 0, radius],
        c - [radius, 0, 0],
        c - [0, 0, radius],
    ]
    polys = []
    for i in range(4):
        polys.append(np.array([top, ring[i], ring[(i + 1) % 4]]))
        polys.append(np.array([bottom, ring[(i + 1) % 4], ring[i]]))
    return polys, [np.array(color)] * 8


class Scene:
    def __init__(self, level, variant):
        self.level = level
        variant_info = next(
            (v for v in level["variants"] if v["id"] == variant), level["variants"][0]
        )
        self.time_scale = variant_info.get("time_scale", 1.0)
        self.parts = []
        for mesh in level["meshes"]:
            variants = mesh.get("variants") or []
            if variants and variant not in variants:
                continue
            vertices = np.array(mesh["vertices"], dtype=float)
            triangles = np.array(mesh["triangles"], dtype=int)
            motion = mesh.get("motion")
            if motion and motion.get("kind") != "rotate":
                motion = None  # other motions are drawn at their base pose
            position = np.array(mesh.get("position", [0, 0, 0]), dtype=float)
            radius = (
                float(np.linalg.norm(vertices, axis=1).max()) if len(vertices) else 0.0
            )
            self.parts.append(
                {
                    "id": mesh.get("id"),
                    "v": vertices,
                    "t": triangles,
                    "p": position,
                    "m": motion,
                    "r": radius,
                    "require": mesh.get("require_signal"),
                    "block": mesh.get("block_signal"),
                    "moving": bool((mesh.get("motion") or {}).get("kind")),
                }
            )

    def faces(self, center, reach, time, state=None):
        state = state or {}
        poses = state.get("mesh_poses") or {}
        gone = set(state.get("collapsed_meshes") or [])
        signals = set(state.get("active_signals") or [])
        polys, colors = [], []
        light = np.array([0.35, 0.8, 0.45])
        light /= np.linalg.norm(light)
        for part in self.parts:
            if (
                part["id"] in gone
                or (part["require"] and part["require"] not in signals)
                or (part["block"] and part["block"] in signals)
            ):
                continue
            pose = poses.get(part["id"])
            origin = np.array(pose["position"], dtype=float) if pose else part["p"]
            if np.linalg.norm(origin - center) - part["r"] > reach:
                continue
            vertices = part["v"]
            if pose:
                vertices = vertices @ quaternion_matrix(pose["rotation"]).T
            elif part["m"]:
                angle = part["m"].get("speed", 0.0) * time * self.time_scale + part[
                    "m"
                ].get("phase", 0.0)
                vertices = rodrigues(vertices, part["m"].get("axis", [0, 1, 0]), angle)
            world = vertices + origin
            tri = world[part["t"]]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            # drop degenerate, far and huge triangles (invisible walls and kill planes span hundreds of meters)
            edge = np.maximum.reduce(
                [
                    np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                    np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                    np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
                ]
            )
            near = np.linalg.norm(tri.mean(axis=1) - center, axis=1) < reach
            keep = (lengths > 1e-9) & (edge < 45.0) & near
            tri, normals, lengths = tri[keep], normals[keep], lengths[keep]
            shade = 0.45 + 0.55 * np.clip((normals / lengths[:, None]) @ light, 0, 1)
            base = (
                np.array([0.42, 0.62, 0.9])
                if (part["m"] or pose)
                else np.array([0.62, 0.78, 0.55])
            )
            polys.extend(tri)
            colors.extend(np.clip(base * shade[:, None], 0, 1))
        return polys, colors


class Demo:
    """Closed-loop demo: patrol back and forth along the level's -Z corridor, jumping, and spinning in the air."""

    def __init__(self, profile, z_min=-12.0, z_max=4.0):
        self.profile, self.z_min, self.z_max = profile, z_min, z_max
        self.direction = -1.0
        self.last_jump = -100

    def action(self, step, state):
        x, _, z = state["position"]
        if z < self.z_min:
            self.direction = 1.0
        elif z > self.z_max:
            self.direction = -1.0
        action = np.zeros(5, dtype=np.float32)
        if step < 15:
            return action
        action[0] = float(
            np.clip(-0.5 * x, -0.6, 0.6)
        )  # stay in the middle of the strip
        action[1] = self.direction
        if state["grounded"] and step - self.last_jump > 60:
            action[2] = 1.0
            self.last_jump = step
        elif step - self.last_jump in (1, 2, 3, 4):
            action[2] = 1.0
        elif (
            self.profile == "galaxy"
            and step - self.last_jump in (18, 19, 20)
            and not state["grounded"]
        ):
            action[4] = 1.0
        return action


def render(
    level_path,
    variant,
    seconds,
    output,
    fps=30,
    size=(640, 360),
    azimuth=-90.0,
    elevation=24.0,
    idle=False,
    spawn=None,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import imageio.v2 as imageio
    from mario_rl import BatchEnv

    level = json.loads(Path(level_path).read_text(encoding="utf8"))
    if spawn is not None:
        import tempfile

        level["spawn"]["position"] = list(spawn)
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf8"
        )
        json.dump(level, handle)
        handle.close()
        level_path = handle.name
    scene = Scene(level, variant)
    steps = int(seconds * fps)
    demo = Demo(level.get("physics_profile", ""))
    action = np.zeros(5, dtype=np.float32)
    state = {"position": level["spawn"]["position"], "grounded": True}
    figure = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    axes = figure.add_subplot(111, projection="3d")
    ended = 0
    writer = imageio.get_writer(
        str(output), fps=fps, codec="libx264", quality=7, macro_block_size=1
    )
    with BatchEnv(str(level_path), variant=variant, num_envs=1) as env:
        env.reset(seed=0)
        for step in range(steps):
            action = np.zeros(5, dtype=np.float32) if idle else demo.action(step, state)
            env.step(action[None, :])
            state = env.state(0)
            state = json.loads(state) if isinstance(state, str) else state
            if state.get("terminated"):
                ended += 1
                if ended > 20:
                    break
            position = np.array(state["position"], dtype=float)
            axes.clear()
            polys, colors = scene.faces(position, 70.0, state["time"], state)
            facing = np.array(state["facing"], dtype=float)
            for extra_polys, extra_colors in (
                octahedron(position, 0.55, (0.91, 0.28, 0.24)),
                octahedron(position + facing * 0.75, 0.22, (1.0, 0.85, 0.2)),
            ):
                polys.extend(extra_polys)
                colors.extend(extra_colors)
            axes.add_collection3d(
                Poly3DCollection(polys, facecolors=colors, edgecolors="none")
            )
            axes.set_xlim(position[0] - 9, position[0] + 9)
            axes.set_ylim(position[1] - 5, position[1] + 7)
            axes.set_zlim(position[2] - 15, position[2] + 15)
            axes.set_box_aspect((18, 12, 30), zoom=1.3)
            axes.view_init(elev=elevation, azim=azimuth, vertical_axis="y")
            axes.set_axis_off()
            axes.set_title(
                f"{level['name'][:60]} | t={state['time']:.1f}s  grounded={state['grounded']}",
                fontsize=8,
                color="white",
            )
            figure.patch.set_facecolor("#10161f")
            axes.set_facecolor("#10161f")
            figure.canvas.draw()
            writer.append_data(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
    writer.close()
    plt.close(figure)
    return steps


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--azimuth", type=float, default=-90.0)
    parser.add_argument("--elevation", type=float, default=24.0)
    parser.add_argument("--idle", action="store_true", help="send no input")
    parser.add_argument(
        "--spawn",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="start here instead of the level's spawn",
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--checkpoint",
        type=Path,
        help="Evaluate a PPO or distilled policy with the native renderer",
    )
    inputs.add_argument(
        "--record",
        type=Path,
        help="Render an editor/evaluation JSONL trajectory without replaying physics",
    )
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        if args.spawn is not None or args.idle:
            parser.error(
                "Checkpoint evaluation uses the saved policy and the normal level start"
            )
        import torch
        from evaluate_levels import evaluate

        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        name = "checkpoint" if "args" in saved else "distilled"
        result = evaluate(
            args.level,
            args.variant,
            name,
            1,
            max(1, int(args.seconds * 30)),
            0,
            args.checkpoint,
            args.output,
        )
        print(json.dumps(result))
        return
    if args.record:
        from mario_rl.pixels import PixelRenderer
        import imageio.v2 as imageio

        renderer = PixelRenderer(args.level, args.variant, size=(240, 320))
        frames = 0
        with imageio.get_writer(
            str(args.output), fps=30, codec="libx264", macro_block_size=1
        ) as writer:
            with args.record.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record.get("type") == "end":
                        continue
                    state = record.get("state")
                    if not isinstance(state, dict) or "position" not in state:
                        raise ValueError(
                            "Each trajectory frame needs a state with position"
                        )
                    writer.append_data(renderer.render(state))
                    frames += 1
                    if frames >= args.seconds * 30:
                        break
        print(
            f"{args.output}: {frames} recorded frames (visual playback, no physics replay)"
        )
        return
    steps = render(
        args.level,
        args.variant,
        args.seconds,
        args.output,
        azimuth=args.azimuth,
        elevation=args.elevation,
        idle=args.idle,
        spawn=args.spawn,
    )
    print(f"{args.output}: {steps} frames")


if __name__ == "__main__":
    main()
