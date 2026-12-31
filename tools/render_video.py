"""Render MP4 videos, GIFs, and snapshots of simulated levels (native Rust rasterizer or matplotlib 3D).

Every trajectory is executed in the real Rust simulator (`BatchEnv`). Supports:
  - `--trajectory <discovered_trajectory.json>`: replay a Go-Explore / RRT action sequence.
  - `--policy-checkpoint <best.pt>`: roll out a trained `PolicyAgent` (GRU or MLP) deterministically.
  - `--checkpoint <legacy.pt>`: evaluate a legacy PPO/distilled checkpoint via `evaluate_levels.py`.
  - `--record <trace.jsonl>`: render an editor/evaluation JSONL trajectory without replaying physics.
  - Default demo / `--idle`: patrol or idle from `--spawn`.

Backends:
  - `--renderer native` (default for `--trajectory` and `--policy-checkpoint`): uses the fast native
    Rust z-buffer RGB rasterizer (`BatchEnv.render`) with an informative Pillow HUD overlay.
  - `--renderer matplotlib` (default for legacy demo mode): 3D matplotlib chase camera with EMA
    camera smoothing, recent trajectory trail, analytic platforms, and goal star rendering.

Output formats:
  - `.mp4` (H.264 `yuv420p` for universal browser/player compatibility)
  - `.gif` (palette-quantized Pillow GIF, compact for documentation)
  - Optional `--snapshot <path.png>` (saves a clean highlight frame, e.g. near star collection)

Example:
    python tools/render_video.py --level levels/sweet_sweet_original.json --variant scenario_1 \
        --trajectory runs/sweet_sweet_go_explore_phase2_gru/discovered_trajectory.json \
        --stride 4 --output docs/media/sweet_sweet_go_explore.gif --snapshot docs/screenshots/sweet_sweet_star.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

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


def box_triangles(center, half_size, color):
    """Twelve triangles for an axis-aligned analytic platform box."""
    c = np.asarray(center, dtype=float)
    h = np.asarray(half_size, dtype=float)
    verts = np.array(
        [[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]]
         for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )
    idx = [
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
        (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
        (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ]
    polys = [verts[list(t)] for t in idx]
    return polys, [np.array(color)] * len(polys)


def find_goal_position(level: dict, variant: str) -> np.ndarray | None:
    variant_info = next(
        (v for v in level.get("variants", []) if v.get("id") == variant),
        (level.get("variants") or [{}])[0],
    )
    goal_id = variant_info.get("goal_star")
    for container in ("stars", "collectibles"):
        for item in level.get(container, []):
            if goal_id and item.get("id") == goal_id and "position" in item:
                return np.asarray(item["position"], dtype=float)
    for container in ("stars", "collectibles"):
        for item in level.get(container, []):
            if item.get("kind", "star") == "star" and "position" in item:
                return np.asarray(item["position"], dtype=float)
    return None


class Scene:
    def __init__(self, level, variant):
        self.level = level
        variant_info = next(
            (v for v in level["variants"] if v["id"] == variant), level["variants"][0]
        )
        self.time_scale = variant_info.get("time_scale", 1.0)
        self.goal_pos = find_goal_position(level, variant)
        self.platforms = []
        for plat in level.get("platforms", []):
            variants = plat.get("variants") or []
            if variants and variant not in variants:
                continue
            center = np.asarray(plat.get("center", plat.get("position", [0, 0, 0])), dtype=float)
            size = np.asarray(plat.get("size", [2, 1, 2]), dtype=float)
            self.platforms.append((center, size * 0.5))
        self.parts = []
        for mesh in level.get("meshes", []):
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
        for p_center, p_half in self.platforms:
            if np.linalg.norm(p_center - center) - float(np.linalg.norm(p_half)) <= reach:
                bp, bc = box_triangles(p_center, p_half, (0.58, 0.64, 0.72))
                polys.extend(bp)
                colors.extend(bc)
        if self.goal_pos is not None and np.linalg.norm(self.goal_pos - center) <= reach:
            gp, gc = octahedron(self.goal_pos, 0.9, (1.0, 0.88, 0.22))
            polys.extend(gp)
            colors.extend(gc)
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


def _draw_hud(
    frame: np.ndarray,
    *,
    title: str,
    step: int,
    total_steps: int,
    pos: np.ndarray,
    goal_dist: float | None,
    hp: float,
    grounded: bool,
    completed: bool,
) -> np.ndarray:
    """Draw a clean semi-transparent telemetry bar onto an RGB uint8 frame using Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(frame, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size
    bar_h = 26
    draw.rectangle([(0, 0), (w, bar_h)], fill=(12, 18, 28, 185))
    font = ImageFont.load_default()
    dist_txt = f" | dist={goal_dist:5.1f}m" if goal_dist is not None else ""
    line = (
        f"{title[:26]} | {step}/{total_steps} | "
        f"y={pos[1]:+6.1f}m{dist_txt} | hp={hp:.0f} | {'GND' if grounded else 'AIR'}"
    )
    draw.text((8, 7), line, fill=(240, 245, 255, 255), font=font)

    # Progress bar along bottom edge
    frac = min(1.0, max(0.0, step / max(1, total_steps)))
    draw.rectangle([(0, h - 5), (w, h)], fill=(15, 20, 30, 180))
    bar_color = (64, 214, 124, 235) if completed else (76, 168, 255, 230)
    draw.rectangle([(0, h - 5), (int(w * frac), h)], fill=bar_color)

    if completed:
        bw, bh = 180, 28
        bx0, by0 = (w - bw) // 2, 34
        draw.rectangle([(bx0, by0), (bx0 + bw, by0 + bh)], fill=(20, 128, 66, 225))
        draw.text((bx0 + 36, by0 + 8), "STAR COLLECTED!", fill=(255, 245, 160, 255), font=font)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


class MediaWriter:
    """Unified writer for `.mp4` (H.264 yuv420p) and `.gif` (palette-optimized Pillow GIF)."""

    def __init__(self, output: Path, fps: int = 30, gif_colors: int = 128):
        self.output = Path(output)
        self.fps = int(max(1, fps))
        self.gif_colors = int(gif_colors)
        self.is_gif = self.output.suffix.lower() == ".gif"
        self._frames: list = []
        self._mp4_writer = None
        if not self.is_gif:
            import imageio.v2 as imageio

            self._mp4_writer = imageio.get_writer(
                str(self.output),
                fps=self.fps,
                codec="libx264",
                quality=7,
                pixelformat="yuv420p",
                macro_block_size=1,
            )

    def append(self, rgb: np.ndarray) -> None:
        if self.is_gif:
            from PIL import Image

            self._frames.append(
                Image.fromarray(rgb, mode="RGB").quantize(
                    colors=self.gif_colors, method=Image.Quantize.FASTOCTREE
                )
            )
        else:
            self._mp4_writer.append_data(rgb)

    def close(self) -> int:
        if self.is_gif:
            if self._frames:
                duration_ms = max(20, int(round(1000.0 / self.fps)))
                self._frames[0].save(
                    str(self.output),
                    save_all=True,
                    append_images=self._frames[1:],
                    duration=duration_ms,
                    loop=0,
                    optimize=True,
                )
            return len(self._frames)
        self._mp4_writer.close()
        return -1


def render_native_rollout(
    level_path: Path,
    variant: str,
    output: Path,
    *,
    trajectory_path: Path | None = None,
    policy_checkpoint: Path | None = None,
    action_preset: str = "platformer54",
    obs_mode: str = "lidar",
    start_step: int = 0,
    max_steps: int | None = None,
    stride: int = 1,
    fps: int = 30,
    size: tuple[int, int] = (640, 360),
    fov: float = 75.0,
    distance: float = 6.5,
    lift: float = 2.8,
    far: float = 120.0,
    hud: bool = True,
    snapshot_path: Path | None = None,
    title: str | None = None,
) -> dict:
    """Fast native Rust z-buffer renderer for Go-Explore trajectories or PolicyAgent checkpoints."""
    from PIL import Image
    from mario_rl import BatchEnv
    from mario_rl.rl_task import action_table

    level = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    goal_pos = find_goal_position(level, variant)
    display_title = title or f"{level.get('name', level_path.stem)} ({variant})"
    stride = max(1, int(stride))
    w, h = int(size[0]), int(size[1])

    root_seed = 0
    actions_seq: np.ndarray | None = None
    action_vectors_seq: np.ndarray | None = None
    agent = None
    table = action_table(action_preset)

    if trajectory_path is not None:
        tdoc = json.loads(Path(trajectory_path).read_text(encoding="utf-8-sig"))
        root_seed = int(tdoc.get("root_seed", 0))
        if "action_vectors" in tdoc:
            action_vectors_seq = np.asarray(tdoc["action_vectors"], dtype=np.float32)
            total_steps = len(action_vectors_seq) if max_steps is None else min(len(action_vectors_seq), int(max_steps))
        else:
            actions_seq = np.asarray(tdoc["actions"], dtype=np.int64)
            if "action_preset" in tdoc:
                table = action_table(str(tdoc["action_preset"]))
            total_steps = len(actions_seq) if max_steps is None else min(len(actions_seq), int(max_steps))
    elif policy_checkpoint is not None:
        import torch
        from mario_rl.benchmark_suite import native_vector_observation
        from mario_rl.policy_baseline import PolicyAgent, PolicyConfig

        ckpt = torch.load(policy_checkpoint, map_location="cpu", weights_only=False)
        pcfg = (
            PolicyConfig(**ckpt["policy_config"])
            if "policy_config" in ckpt
            else PolicyConfig(hidden=256, recurrent=True)
        )
        agent = PolicyAgent(
            tuple(ckpt["obs_shape"]), int(ckpt["num_actions"]), pcfg, device="cpu"
        )
        agent.model.load_state_dict(ckpt["model"])
        agent.model.eval()
        agent.hidden = None
        total_steps = int(max_steps or level.get("max_steps", 7200))
    else:
        raise ValueError("render_native_rollout requires --trajectory or --policy-checkpoint")

    writer = MediaWriter(output, fps=fps)
    frames_written = 0
    completed = False
    best_dist = float("inf")
    best_frame: np.ndarray | None = None
    final_frame: np.ndarray | None = None
    buf = None
    prev_pos: np.ndarray | None = None
    max_step_dp = 0.0
    jump_events = 0

    with BatchEnv(str(level_path), variant=variant, num_envs=1, seed=root_seed) as env:
        env.reset(seed=root_seed)
        prev_pos = env.observations[0, :3].astype(np.float64) * 50.0
        if agent is not None:
            from mario_rl.benchmark_suite import native_vector_observation
            obs = native_vector_observation(env, obs_mode, sensor_range=20.0)
        for step in range(total_steps):
            if action_vectors_seq is not None:
                act_vec = action_vectors_seq[step : step + 1]
            elif actions_seq is not None:
                act_vec = table[np.array([int(actions_seq[step])], dtype=np.int64)]
            else:
                a_idx = agent.act(obs, deterministic=True)
                act_vec = table[np.asarray(a_idx, dtype=np.int64)]
            _, _, term, trunc, _ = env.step(act_vec)
            pos = env.observations[0, :3].astype(np.float64) * 50.0
            step_dp = float(np.linalg.norm(pos - prev_pos)) if prev_pos is not None else 0.0
            if step_dp > max_step_dp:
                max_step_dp = step_dp
            if step_dp > 3.0:
                jump_events += 1
            prev_pos = pos.copy()
            if agent is not None:
                obs = native_vector_observation(env, obs_mode, sensor_range=20.0)
            done = bool(term[0] or trunc[0])
            is_success = False
            if bool(term[0]):
                st_end = env.state(0)
                st_end = json.loads(st_end) if isinstance(st_end, str) else st_end
                is_success = bool(st_end.get("success", False) or st_end.get("stars", 0) > 0)
            if is_success:
                completed = True

            in_window = step >= int(start_step)
            need_frame = in_window and (
                ((step - int(start_step)) % stride == 0) or done or is_success or (step == total_steps - 1)
            )
            if need_frame:
                buf = env.render(w, h, 3, fov=fov, distance=distance, lift=lift, far=far, out=buf)
                frame = buf[0].copy()
                grounded = bool(env.observations[0, 12] > 0.5)
                hp = float(env.state(0)["health"])  # the observation holds the share of the most he can have
                gdist = float(np.linalg.norm(pos - goal_pos)) if goal_pos is not None else None
                if hud:
                    frame = _draw_hud(
                        frame,
                        title=display_title,
                        step=step + 1,
                        total_steps=total_steps,
                        pos=pos,
                        goal_dist=gdist,
                        hp=hp,
                        grounded=grounded,
                        completed=completed,
                    )
                writer.append(frame)
                frames_written += 1
                final_frame = frame
                if gdist is not None and gdist < best_dist:
                    best_dist = gdist
                    best_frame = frame
                if is_success:
                    # Hold the victory banner briefly so viewers see star collection
                    hold_n = max(6, fps // 2)
                    for _ in range(hold_n):
                        writer.append(frame)
                        frames_written += 1
            if done or is_success:
                break

    writer.close()
    if snapshot_path is not None and (final_frame is not None or best_frame is not None):
        snap = final_frame if completed and final_frame is not None else (best_frame if best_frame is not None else final_frame)
        Path(snapshot_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(snap, mode="RGB").save(str(snapshot_path))

    return {
        "output": str(output),
        "frames_written": frames_written,
        "completed": completed,
        "best_goal_dist_m": None if not math.isfinite(best_dist) else round(best_dist, 2),
        "max_step_dp_m": round(max_step_dp, 2),
        "jump_events_gt_3m": jump_events,
        "snapshot": str(snapshot_path) if snapshot_path else None,
    }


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
    stride=1,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from mario_rl import BatchEnv

    level = json.loads(Path(level_path).read_text(encoding="utf-8-sig"))
    tmp_path = None
    if spawn is not None:
        level["spawn"]["position"] = list(spawn)
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump(level, handle)
        handle.close()
        tmp_path = handle.name
        level_path = tmp_path
    try:
        scene = Scene(level, variant)
        steps = int(seconds * fps)
        stride = max(1, int(stride))
        demo = Demo(level.get("physics_profile", ""))
        action = np.zeros(5, dtype=np.float32)
        state = {"position": level["spawn"]["position"], "grounded": True}
        cam_center = np.array(level["spawn"]["position"], dtype=float)
        trail: list[np.ndarray] = []
        figure = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
        axes = figure.add_subplot(111, projection="3d")
        ended = 0
        writer = MediaWriter(Path(output), fps=fps)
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
                cam_center = 0.85 * cam_center + 0.15 * position
                trail.append(position.copy())
                if len(trail) > 90:
                    trail.pop(0)
                if step % stride != 0:
                    continue
                axes.clear()
                polys, colors = scene.faces(cam_center, 70.0, state["time"], state)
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
                if len(trail) >= 2:
                    tarr = np.asarray(trail)
                    axes.plot(tarr[:, 0], tarr[:, 1], tarr[:, 2], color="#ffd166", linewidth=1.6, alpha=0.85)
                axes.set_xlim(cam_center[0] - 9, cam_center[0] + 9)
                axes.set_ylim(cam_center[1] - 5, cam_center[1] + 7)
                axes.set_zlim(cam_center[2] - 15, cam_center[2] + 15)
                axes.set_box_aspect((18, 12, 30), zoom=1.3)
                axes.view_init(elev=elevation, azim=azimuth, vertical_axis="y")
                axes.set_axis_off()
                dist_txt = (
                    f"  dist={np.linalg.norm(position - scene.goal_pos):.1f}m"
                    if scene.goal_pos is not None
                    else ""
                )
                axes.set_title(
                    f"{level['name'][:48]} | t={state['time']:.1f}s  y={position[1]:+.1f}m{dist_txt}",
                    fontsize=8,
                    color="white",
                )
                figure.patch.set_facecolor("#10161f")
                axes.set_facecolor("#10161f")
                figure.canvas.draw()
                writer.append(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        writer.close()
        plt.close(figure)
        return steps
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=None, help="Optional PNG/JPG highlight frame path")
    parser.add_argument("--renderer", choices=("auto", "native", "matplotlib"), default="auto")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--stride", type=int, default=1, help="Record every Nth simulation step")
    parser.add_argument("--start-step", type=int, default=0, help="First simulation step to record (for smooth highlight clips)")
    parser.add_argument("--fov", type=float, default=75.0)
    parser.add_argument("--distance", type=float, default=6.5)
    parser.add_argument("--lift", type=float, default=2.8)
    parser.add_argument("--far", type=float, default=120.0)
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument("--title", default=None)
    parser.add_argument("--action-preset", default="platformer54")
    parser.add_argument("--obs", default="lidar", choices=("vector", "lidar"))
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
        "--trajectory",
        type=Path,
        help="Replay a Go-Explore/RRT discovered_trajectory.json in the real simulator",
    )
    inputs.add_argument(
        "--policy-checkpoint",
        type=Path,
        help="Roll out a trained PolicyAgent (GRU/MLP) best.pt checkpoint deterministically",
    )
    inputs.add_argument(
        "--checkpoint",
        type=Path,
        help="Evaluate a legacy PPO or distilled policy with the native renderer",
    )
    inputs.add_argument(
        "--record",
        type=Path,
        help="Render an editor/evaluation JSONL trajectory without replaying physics",
    )
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.trajectory or args.policy_checkpoint:
        res = render_native_rollout(
            args.level,
            args.variant,
            args.output,
            trajectory_path=args.trajectory,
            policy_checkpoint=args.policy_checkpoint,
            action_preset=args.action_preset,
            obs_mode=args.obs,
            start_step=args.start_step,
            max_steps=None if args.trajectory else max(1, int(args.seconds * 30)),
            stride=args.stride,
            fps=args.fps,
            size=(args.width, args.height),
            fov=args.fov,
            distance=args.distance,
            lift=args.lift,
            far=args.far,
            hud=not args.no_hud,
            snapshot_path=args.snapshot,
            title=args.title,
        )
        print(json.dumps(res))
        return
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

        renderer = PixelRenderer(args.level, args.variant, size=(args.height, args.width))
        frames = 0
        writer = MediaWriter(args.output, fps=args.fps)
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
                writer.append(renderer.render(state))
                frames += 1
                if frames >= args.seconds * args.fps:
                    break
        writer.close()
        print(
            f"{args.output}: {frames} recorded frames (visual playback, no physics replay)"
        )
        return
    steps = render(
        args.level,
        args.variant,
        args.seconds,
        args.output,
        fps=args.fps,
        size=(args.width, args.height),
        azimuth=args.azimuth,
        elevation=args.elevation,
        idle=args.idle,
        spawn=args.spawn,
        stride=args.stride,
    )
    print(f"{args.output}: {steps} frames")


if __name__ == "__main__":
    main()
