"""Render live-simulated Multi-Agent RL (MARL) episodes in true 3D using Rust `mrl_rasterize`.

Executes `MarlBatchEnv` directly (CPU or GPU) with trained agents and renders a true 3D
perspective z-buffered RGB chase camera via Orbit's native Rust rasterizer (`mrl_rasterize`),
drawing all 3D level geometry (including moving platforms/meshes), all `M` concurrent 3D
agents with distinct colors, jump heights, ground shadows, mode objects (coins/switches/goal),
and a live Pillow HUD overlay.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]

from mario_rl.marl import MarlBatchEnv, MarlConfig
from mario_rl.pixels import BOX_TRIANGLES, BOX_VERTICES, LIGHT, PixelRenderer, octahedron
from train_marl import train_marl_run


def box_triangles(center, size):
    c = np.asarray(center, dtype=float)
    half = np.asarray(size, dtype=float) * 0.5
    verts = c + BOX_VERTICES * half
    return verts[BOX_TRIANGLES]

AGENT_RGB = (
    (0.95, 0.22, 0.22),  # Red
    (0.20, 0.55, 0.98),  # Blue
    (0.12, 0.82, 0.45),  # Green
    (0.98, 0.72, 0.12),  # Gold
    (0.75, 0.35, 0.95),  # Purple
    (0.96, 0.40, 0.72),  # Pink
)
AGENT_HEX = ("#f23838", "#338cfa", "#1fd173", "#fab81f", "#bf59f2", "#f566b8")


def _render_3d_marl_frame(
    renderer: PixelRenderer,
    state0: dict,
    *,
    eye: np.ndarray,
    target: np.ndarray,
    positions: np.ndarray,
    alive: np.ndarray,
    scores: np.ndarray,
    mode: str,
    step_idx: int,
    max_steps: int,
    coins_pos: np.ndarray | None = None,
    coins_rem: np.ndarray | None = None,
    switches_pos: np.ndarray | None = None,
    switches_act: np.ndarray | None = None,
    goal_pos: np.ndarray | None = None,
    unlocked: bool = True,
    winner_text: str = "",
    level_label: str = "",
    characters: tuple[str, ...] = (),
) -> Image.Image:
    # Base 3D level geometry (static & moving platforms/meshes/hazards) from PixelRenderer
    base_tris, base_cols = renderer._frame_triangles(state0, target)
    # Remove the single default player octahedron (last 8 triangles) so we draw all M MARL bodies cleanly
    tris_list = [base_tris[:-8]]
    cols_list = [base_cols[:-8]]

    # Mode-specific 3D objects
    if mode == "coin_hoard" and coins_pos is not None and coins_rem is not None:
        for c_i, cp in enumerate(coins_pos):
            if coins_rem[c_i]:
                ct = octahedron(cp, 0.38)
                tris_list.append(ct)
                cols_list.append(np.tile((1.0, 0.88, 0.18), (len(ct), 1)))
    if mode == "coop_switch" and switches_pos is not None and switches_act is not None:
        for s_i, sp in enumerate(switches_pos):
            st = box_triangles(sp - np.array([0.0, 0.25, 0.0]), (1.2, 0.22, 1.2))
            col = (0.15, 0.92, 0.40) if switches_act[s_i] else (0.98, 0.48, 0.12)
            tris_list.append(st)
            cols_list.append(np.tile(col, (len(st), 1)))
    if goal_pos is not None:
        gt = octahedron(goal_pos, 0.72)
        gcol = (1.0, 0.94, 0.35) if unlocked else (0.45, 0.50, 0.58)
        tris_list.append(gt)
        cols_list.append(np.tile(gcol, (len(gt), 1)))

    # Draw all M concurrent 3D agents (body + head + subtle vertical shadow cue)
    for i, pos in enumerate(positions):
        col = AGENT_RGB[i % len(AGENT_RGB)]
        if not alive[i]:
            col = (0.35, 0.35, 0.38)
        r_body = 0.52 if (mode == "tag" and i == 0) else 0.46
        body = octahedron(pos, r_body)
        head = octahedron(pos + np.array([0.0, r_body + 0.24, 0.0]), 0.26)
        tris_list.extend((body, head))
        cols_list.append(np.tile(col, (len(body), 1)))
        cols_list.append(np.tile(tuple(min(1.0, c + 0.18) for c in col), (len(head), 1)))

    tris = np.concatenate(tris_list, axis=0)
    colors = np.concatenate(cols_list, axis=0)

    up = np.array([0.0, 1.0, 0.0], dtype=float)
    forward = target - eye
    forward /= max(float(np.linalg.norm(forward)), 1e-6)
    right = np.cross(forward, up)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    true_up = np.cross(right, forward)

    rel = tris - eye
    cam = np.stack([rel @ right, rel @ true_up, rel @ forward], axis=-1)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(normals, axis=1)
    shade = 0.42 + 0.58 * np.abs((normals / np.maximum(length, 1e-9)[:, None]) @ LIGHT)
    valid = length > 1e-9

    rgb = np.empty((renderer.height_px, renderer.width, 3), dtype=np.uint8)
    status = renderer._native.mrl_rasterize(
        np.ascontiguousarray(cam[valid], dtype=np.float32),
        np.ascontiguousarray(colors[valid] * shade[valid, None], dtype=np.float32),
        int(valid.sum()),
        renderer.width,
        renderer.height_px,
        renderer.focal,
        renderer.far,
        rgb,
    )
    if status:
        raise RuntimeError(f"mrl_rasterize failed with status {status}")

    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    # Top HUD bar
    draw.rectangle([(0, 0), (renderer.width, 40)], fill=(10, 15, 28, 210))
    max_y = float(positions[:, 1].max())
    lvl_part = f" {level_label}" if level_label else ""
    hud = f"ORBIT 3D MARL [{mode}]{lvl_part}  step {step_idx:03d}/{max_steps}  maxY={max_y:.2f}m"
    if mode == "coop_switch":
        hud += f"  goal={'UNLOCKED' if unlocked else 'LOCKED'}"
    draw.text((10, 6), hud, fill=(248, 250, 252, 255))

    x_cur = 10
    for i in range(len(positions)):
        if characters and i < len(characters):
            lbl = characters[i].capitalize()[:6]
        else:
            lbl = "Pursuer" if (mode == "tag" and i == 0) else f"A{i}"
        draw.rectangle([(x_cur, 23), (x_cur + 9, 32)], fill=AGENT_HEX[i % len(AGENT_HEX)])
        txt = f"{lbl}:{scores[i]:.0f}"
        draw.text((x_cur + 13, 22), txt, fill=(226, 232, 240, 255))
        x_cur += 92 if characters else 72

    if winner_text:
        draw.rectangle([(renderer.width // 2 - 110, renderer.height_px - 34), (renderer.width // 2 + 110, renderer.height_px - 8)], fill=(16, 185, 129, 230))
        draw.text((renderer.width // 2 - 96, renderer.height_px - 27), winner_text, fill=(255, 255, 255, 255))
    return img


def render_marl_gif(
    level: Path,
    mode: str,
    algo: str,
    out_gif: Path,
    *,
    num_agents: int = 4,
    action_head: str = "flat",
    body_collision: bool = True,
    characters: tuple[str, ...] = (),
    train_updates: int = 55,
    max_steps: int = 300,
    stride: int = 2,
    fps: int = 12,
    width: int = 512,
    height: int = 320,
    seed: int = 42,
    snapshot_path: Path | None = None,
) -> dict[str, object]:
    train_cfg = MarlConfig(
        level=level,
        mode=mode,
        num_arenas=64,
        num_agents=num_agents,
        max_steps=max_steps,
        step_repeat=2,
        action_head=action_head,
        body_collision=body_collision,
        characters=characters,
        use_gpu=torch.cuda.is_available(),
        seed=seed,
    )
    train_out = train_marl_run(train_cfg, algo, steps=32, updates=train_updates, hidden=192)
    policies = train_out["policies"]

    eval_cfg = MarlConfig(
        level=level,
        mode=mode,
        num_arenas=1,
        num_agents=num_agents,
        max_steps=max_steps,
        step_repeat=2,
        action_head=action_head,
        body_collision=body_collision,
        characters=characters,
        use_gpu=False,
        seed=seed + 1000,
    )
    for pol in policies.values():
        pol.to("cpu").eval()

    renderer = PixelRenderer(
        level, variant=eval_cfg.variant, size=(height, width), fov=62.0, far=140.0, backend="native"
    )
    frames: list[Image.Image] = []
    winner_text = ""
    cam_target = None
    cam_eye = None

    import json as _json
    _lvl_meta = _json.loads(Path(level).read_text(encoding="utf-8-sig"))
    _is_proxy = _lvl_meta.get("provenance", {}).get("kind") == "original_approximation"
    level_label = f"{Path(level).name}{'[proxy]' if _is_proxy else ''}"

    with MarlBatchEnv(eval_cfg) as env:
        obs, g_state = env.reset(seed + 1000)
        goal_np = env.goal_pos.cpu().numpy()
        coins_np = env.coin_positions.cpu().numpy()
        switches_np = env.switch_positions.cpu().numpy()

        for step_idx in range(1, max_steps + 1):
            with torch.no_grad():
                if mode == "tag":
                    ap, _, _ = policies["pursuer"].act(obs, g_state, deterministic=False)
                    ar, _, _ = policies["runner"].act(obs, g_state, deterministic=False)
                    acts = torch.cat((ap[:, :1], ar[:, 1:]), dim=1)
                else:
                    acts, _, _ = policies["shared"].act(obs, g_state, deterministic=False)

            out = env.step(acts)
            pre_pos = out["next_obs"][0, :, :3].cpu().numpy() * 50.0
            done = bool(out["done"][0].item())
            if done:
                w_idx = [i for i in range(num_agents) if bool(out["winners"][0, i].item())]
                winner_text = f"WINNER: {','.join(f'A{i}' for i in w_idx)}" if w_idx else "TIMEOUT"

            if step_idx % stride == 0 or done or step_idx == 1:
                # Smooth 3D chase/overview camera following the pack centroid + leader elevation
                pack_center = pre_pos.mean(axis=0)
                desired_target = pack_center + np.array([2.5, 0.8, 0.0])
                desired_eye = desired_target + np.array([-10.5, 7.2, -11.5])
                if cam_target is None:
                    cam_target = desired_target
                    cam_eye = desired_eye
                else:
                    cam_target = 0.80 * cam_target + 0.20 * desired_target
                    cam_eye = 0.80 * cam_eye + 0.20 * desired_eye

                state0 = env._env.state(0)
                frame = _render_3d_marl_frame(
                    renderer,
                    state0,
                    eye=cam_eye,
                    target=cam_target,
                    positions=pre_pos,
                    alive=env.agent_alive[0].cpu().numpy(),
                    scores=env.agent_scores[0].cpu().numpy(),
                    mode=mode,
                    step_idx=step_idx,
                    max_steps=max_steps,
                    coins_pos=coins_np,
                    coins_rem=env.coins_remaining[0].cpu().numpy(),
                    switches_pos=switches_np,
                    switches_act=env.switches_active[0].cpu().numpy(),
                    goal_pos=goal_np,
                    unlocked=bool(env.goal_unlocked[0].item()),
                    winner_text=winner_text,
                    level_label=level_label,
                    characters=characters,
                )
                frames.append(frame)
            obs, g_state = out["obs"], out["global_state"]
            if done:
                frames.extend([frames[-1]] * 6)
                break

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / max(fps, 1)),
            loop=0,
            optimize=True,
        )
        if snapshot_path is not None:
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            frames[-1].save(snapshot_path)

    return {
        "mode": mode,
        "algo": algo,
        "action_head": action_head,
        "body_collision": body_collision,
        "renderer": "native_3d_rust_zbuffer",
        "resolution": f"{width}x{height}",
        "frames": len(frames),
        "winner_text": winner_text,
        "output": str(out_gif),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, default=ROOT / "levels" / "tutorial.json")
    p.add_argument("--mode", choices=["race", "coin_hoard", "tag", "coop_switch"], default="race")
    p.add_argument("--algo", choices=["ippo", "mappo", "comm_mappo"], default="ippo")
    p.add_argument("--action-head", choices=["flat", "factorized"], default="factorized")
    p.add_argument("--no-collision", action="store_true")
    p.add_argument("--characters", default="", help="comma-separated per-slot characters, e.g. mario,luigi,wario,yoshi")
    p.add_argument("--num-agents", type=int, default=4)
    p.add_argument("--train-updates", type=int, default=55)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snapshot", type=Path)
    args = p.parse_args(argv)
    chars = tuple(c.strip().lower() for c in args.characters.split(",") if c.strip())
    info = render_marl_gif(
        args.level,
        args.mode,
        args.algo,
        args.out,
        num_agents=args.num_agents,
        action_head=args.action_head,
        body_collision=not args.no_collision,
        characters=chars,
        train_updates=args.train_updates,
        max_steps=args.max_steps,
        stride=args.stride,
        fps=args.fps,
        width=args.width,
        height=args.height,
        seed=args.seed,
        snapshot_path=args.snapshot,
    )
    print(info)


if __name__ == "__main__":
    main()
