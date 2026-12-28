"""Record 60 Hz Dolphin telemetry for Cloud Mario movement and SpinCloudBlock mechanics in SB4E01.

Replays a verified Twisty Trials (`SB4E01.s01`) prefix up to the static platform beside the
Cloud Flower, picks up the Cloud Flower, settles on flat static ground with 3 cloud charges,
and branches controlled 60 Hz input sequences covering jumps, runs, ground spin, midair cloud
spins, rapid spin cooldown, and jumping from a spawned cloud.

Raw traces stay under `local_assets/` or `runs/` (ignored by Git).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

from dolphin_frame_trace import mario_bytes, swing  # noqa: E402
from dolphin_robustness import open_dolphin  # noqa: E402
from dolphin_telemetry import observe  # noqa: E402
from measure_galaxy2_items import locate  # noqa: E402

NERVES = {
    0x807D4450: "mini_wait",
    0x807D4454: "transform",
    0x807D4458: "wait",
    0x807D445C: "disperse",
    0x807D4460: "disappear",
}


def decode_sb4_mario(raw: bytes) -> dict:
    return {
        "flags_008": struct.unpack_from(">I", raw, 0x008)[0],
        "flags_00c": struct.unpack_from(">I", raw, 0x00C)[0],
        "flags_010": struct.unpack_from(">I", raw, 0x010)[0],
        "m_vel": [round(v, 5) for v in struct.unpack_from(">3f", raw, 0x160)],
        "front": [round(v, 5) for v in struct.unpack_from(">3f", raw, 0x208)],
        "walk_speed": round(struct.unpack_from(">f", raw, 0x278)[0], 5),
        "jump_vec": [round(v, 5) for v in struct.unpack_from(">3f", raw, 0x2D4)],
        "jump_frames": struct.unpack_from(">H", raw, 0x3BC)[0],
        "jump_type": struct.unpack_from(">I", raw, 0x42C)[0],
        "jump_sub": struct.unpack_from(">h", raw, 0x426)[0],
    }


def read_clouds(memory, actors: dict) -> list[dict]:
    out = []
    for (label, addr), spine in sorted(actors.items()):
        if label != "cloud":
            continue
        raw = memory.reader.read_bytes(addr, 0xD4)
        dead = bool(raw[0x70])
        if dead:
            continue
        nerve = memory.nerve(spine) if spine else None
        step = memory.u32(spine + 12) if spine else None
        spring_ptr = struct.unpack_from(">I", raw, 0x90)[0]
        spring_val = None
        if 0x80000000 <= spring_ptr < 0x94000000:
            spring_val = round(struct.unpack(">f", memory.reader.read_bytes(spring_ptr + 4, 4))[0], 4)
        out.append(
            {
                "addr": f"0x{addr:x}",
                "pos": [round(v, 3) for v in struct.unpack_from(">3f", raw, 0x14)],
                "scale": [round(v, 4) for v in struct.unpack_from(">3f", raw, 0x2C)],
                "nerve": NERVES.get(nerve, f"0x{nerve:x}") if nerve is not None else None,
                "step": step,
                "spring": spring_val,
            }
        )
    return out


def sample_frame(emulator, actors: dict, keys: tuple[str, ...]) -> dict:
    st = observe(emulator)
    actor = st["actor"]
    player_mode = struct.unpack(">H", emulator.memory.reader.read_bytes(actor + 0x6F8, 2))[0]
    _, raw = mario_bytes(emulator.memory, actor)
    clouds = read_clouds(emulator.memory, actors)
    mini_count = sum(1 for c in clouds if c["nerve"] == "mini_wait")
    active_clouds = [c for c in clouds if c["nerve"] != "mini_wait"]
    return {
        "frame": st["scene_frame"],
        "keys": list(keys),
        "pos": [round(v, 4) for v in st["position"]],
        "vel": [round(v, 4) for v in st["velocity"]],
        "grounded": st["grounded"],
        "dead": st["dead"],
        "player_mode": player_mode,
        "charges": mini_count,
        "clouds": active_clouds,
        **swing(emulator.memory, "SB4E01", actor),
        **decode_sb4_mario(raw),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefix-trace",
        type=Path,
        default=ROOT / "runs/retail/playTw/w0/d1_n0.0_s0.jsonl",
    )
    parser.add_argument("--delay", type=int, default=1)
    parser.add_argument("--pivot", type=int, default=470)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "local_assets/re/cloud_mario_dolphin_60hz.json",
    )
    args = parser.parse_args()

    prefix = [json.loads(l) for l in args.prefix_trace.read_text(encoding="utf-8").splitlines() if l.strip()]
    target = (1350.0, -1000.0, -9950.0)

    with TemporaryDirectory(prefix="orbit-cloud-60hz-", ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        emu, slot, _ = open_dolphin("twisty", tmp_path, 0, frame_skip=1, capture="cpu")
        try:
            emu.load_slot(slot)
            for _ in range(args.delay * 2):
                emu.advance(())
            for i in range(1, args.pivot + 1):
                keys = tuple(prefix[i]["keys"])
                emu.advance(keys)
                emu.advance(keys)
            st = observe(emu)
            ref_pos = prefix[args.pivot]["position"]
            err = math.dist(st["position"], ref_pos)
            print(f"[pivot {args.pivot}] pos={st['position']} ref={ref_pos} err={err:.3f} cm grounded={st['grounded']}", flush=True)
            if err > 5.0:
                raise RuntimeError(f"Prefix diverged at pivot {args.pivot}: err={err:.3f} cm")

            # Walk gently toward the Cloud Flower at (1350, -1000, -9950) on the static island.
            actors = locate(emu.memory, "cloud", target)
            print(f"Located {len(actors)} cloud/flower actors", flush=True)
            pickup_frames = []
            picked = False
            for step_i in range(200):
                cur = observe(emu)
                pm = struct.unpack(">H", emu.memory.reader.read_bytes(cur["actor"] + 0x6F8, 2))[0]
                if pm == 12:
                    picked = True
                    break
                # Steer toward (1350, -9950) using camera-aligned a/w/d/s
                dx = target[0] - cur["position"][0]
                dz = target[2] - cur["position"][2]
                ks = []
                if dx < -30:
                    ks.append("a")
                elif dx > 30:
                    ks.append("d")
                if dz < -30:
                    ks.append("w")
                elif dz > 30:
                    ks.append("s")
                emu.advance(tuple(ks))
                pickup_frames.append(sample_frame(emu, actors, tuple(ks)))
            if not picked:
                raise RuntimeError("Failed to pick up Cloud Flower on static island")
            print(f"Picked up Cloud Flower after {len(pickup_frames)} frames! Waiting for transform...", flush=True)
            # Wait through the 62-64 frame transform freeze + settle cleanly on the static island
            for _ in range(90):
                emu.advance(())
                pickup_frames.append(sample_frame(emu, actors, ()))

            # Move back slightly toward center of island (+x, +z) so we have room to walk/long-jump/triple-jump
            for _ in range(18):
                emu.advance(("d", "s"))
            for _ in range(30):
                emu.advance(())

            # Re-locate actors in case any spawned/moved
            actors = locate(emu.memory, "cloud", target)
            base_row = sample_frame(emu, actors, ())
            print(
                f"CLOUD MARIO BASE STATE: frame={base_row['frame']} pos={base_row['pos']} "
                f"grounded={base_row['grounded']} mode={base_row['player_mode']} charges={base_row['charges']}",
                flush=True,
            )
            if base_row["player_mode"] != 12 or not base_row["grounded"] or base_row["charges"] != 3:
                raise RuntimeError(f"Unexpected Cloud Mario base state: {base_row}")

            marker = tmp_path / "cloud_base.state"
            emu.save_state(marker)

            programs: dict[str, list[tuple[int, tuple[str, ...]]]] = {
                "single_jump_hold": [(45, ("jump",)), (85, ())],
                "single_jump_tap": [(2, ("jump",)), (118, ())],
                "walk_run": [(50, ("a", "w")), (30, ())],
                "double_jump": [(2, ("jump",)), (66, ()), (2, ("jump",)), (100, ())],
                "double_jump_hold": [(45, ("jump",)), (55, ()), (45, ("jump",)), (90, ())],
                "triple_jump": [
                    (20, ("a", "w")),
                    (2, ("a", "w", "jump")),
                    (58, ("a", "w")),
                    (2, ("a", "w", "jump")),
                    (64, ("a", "w")),
                    (2, ("a", "w", "jump")),
                    (110, ("a", "w")),
                ],
                "long_jump": [(24, ("a", "w")), (4, ("a", "w", "crouch", "jump")), (100, ("a", "w"))],
                "backflip": [(14, ("crouch",)), (40, ("crouch", "jump")), (90, ())],
                "ground_spin": [(2, ("spin",)), (120, ())],
                "air_spin_single": [(22, ("jump",)), (2, ("spin",)), (420, ())],
                "air_spin_rapid": [(18, ("jump",))] + [(2, ("spin",)), (8, ())] * 18,
                "air_spin_triple": [
                    (18, ("jump",)),
                    (2, ("spin",)),
                    (80, ()),
                    (2, ("spin",)),
                    (80, ()),
                    (2, ("spin",)),
                    (120, ()),
                ],
                "jump_from_cloud": [(18, ("jump",)), (2, ("spin",)), (95, ()), (45, ("jump",)), (95, ())],
            }

            result = {
                "course": "twisty",
                "game": "SB4E01",
                "hz": 60,
                "pickup_tail": pickup_frames[-95:],
                "base": base_row,
                "branches": {},
            }
            for name, phases in programs.items():
                emu.load_state(marker)
                rows = [sample_frame(emu, actors, ())]
                for count, keys in phases:
                    for _ in range(count):
                        emu.advance(keys)
                        rows.append(sample_frame(emu, actors, keys))
                        if rows[-1]["dead"]:
                            break
                    if rows[-1]["dead"]:
                        break
                result["branches"][name] = rows
                min_y = min(r["pos"][1] for r in rows)
                max_y = max(r["pos"][1] for r in rows)
                end_ch = rows[-1]["charges"]
                n_cl = max(len(r["clouds"]) for r in rows)
                print(
                    f"  branch {name:18s}: frames={len(rows):3d} y=[{min_y:7.1f}, {max_y:7.1f}] "
                    f"charges_end={end_ch} max_active_clouds={n_cl} dead={rows[-1]['dead']}",
                    flush=True,
                )
        finally:
            emu.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"Saved {args.output} ({args.output.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
