"""Search and verify a full-start route for LLL Volcano star_05 with --enemies enabled.

Uses the verified enemy-free star_05 trajectory (`examples/sequences/sm64_lll_volcano_star_05.json`)
only to extract geometric breadcrumbs along the volcano climb, then runs an offline snapshot beam
search on the `--enemies` level (`bhvSmallBully` + `bhvBouncingFireball`) from step 250 until
Mario collects `star_05`. Also re-verifies `star_06` under `--enemies`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402


def reference_waypoints(base_level: Path, seq_path: Path):
    seq = json.loads(seq_path.read_text(encoding="utf-8-sig"))
    controls = np.asarray(seq["controls"], dtype=np.float32)
    pts = []
    with BatchEnv(base_level, variant="star_05", num_envs=1, seed=0) as env:
        for i, a in enumerate(controls):
            env.step(a[None])
            pts.append((env.observations[0, :3] * 50.0).copy())
    return controls, pts


def candidate_macros(cur_pos: np.ndarray, target: np.ndarray, rng: np.random.Generator):
    """Generate 64 diverse 10-step control macros aimed around the target waypoint."""
    delta = target - cur_pos
    base_yaw = math.atan2(float(delta[0]), float(delta[2]))
    macros = []
    # Systematic headings + jump/long-jump/crouch/wait variations
    angle_offsets = [0.0, 0.25, -0.25, 0.55, -0.55, 0.95, -0.95, 1.5, -1.5, math.pi]
    for ang in angle_offsets:
        dx, dz = math.sin(base_yaw + ang), math.cos(base_yaw + ang)
        macros.append((10, np.tile([dx, dz, 0.0, 0.0, 0.0], (10, 1)).astype(np.float32)))
        m = np.tile([dx, dz, 0.0, 0.0, 0.0], (12, 1)).astype(np.float32)
        m[:6, 2] = 1.0
        macros.append((12, m))
        m2 = np.tile([dx, dz, 0.0, 0.0, 0.0], (14, 1)).astype(np.float32)
        m2[:10, 2] = 1.0
        macros.append((14, m2))
        lj = np.tile([dx, dz, 0.0, 0.0, 0.0], (14, 1)).astype(np.float32)
        lj[:2, 3] = 1.0
        lj[2:8, 2] = 1.0
        lj[2:8, 3] = 1.0
        macros.append((14, lj))
    macros.append((10, np.zeros((10, 5), dtype=np.float32)))
    jp = np.zeros((12, 5), dtype=np.float32)
    jp[:8, 2] = 1.0
    macros.append((12, jp))
    while len(macros) < 64:
        ang = base_yaw + float(rng.uniform(-math.pi, math.pi))
        dx, dz = math.sin(ang), math.cos(ang)
        dur = int(rng.choice([8, 10, 12, 16]))
        m = np.tile([dx, dz, 0.0, 0.0, 0.0], (dur, 1)).astype(np.float32)
        mode = int(rng.integers(0, 4))
        if mode == 1:
            m[: min(dur, 8), 2] = 1.0
        elif mode == 2:
            m[:2, 3] = 1.0
            m[2 : min(dur, 8), 2] = 1.0
            m[2 : min(dur, 8), 3] = 1.0
        elif mode == 3:
            m[2 : min(dur, 10), 2] = 1.0
        macros.append((dur, m))
    return macros[:64]


def search_star_05_enemies(base_level: Path, enemies_level: Path, base_seq: Path):
    controls, ref_pts = reference_waypoints(base_level, base_seq)
    # Sample breadcrumbs every 35 steps from 290 to end, plus final star position
    wps = [ref_pts[i] for i in range(290, len(ref_pts), 35)]
    if np.linalg.norm(wps[-1] - ref_pts[-1]) > 0.5:
        wps.append(ref_pts[-1])
    prefix_len = 250
    prefix = controls[:prefix_len].tolist()
    rng = np.random.default_rng(20261205)

    with BatchEnv(enemies_level, variant="star_05", num_envs=64, seed=0) as env:
        env.reset(seed=0)
        for a in prefix:
            env.step(np.tile(a, (64, 1)).astype(np.float32))
        beam = [(0.0, 0, env.snapshot(0), list(prefix))]
        t0 = time.perf_counter()

        for depth in range(130):
            next_candidates = []
            for _, wp_idx, snap, seq_so_far in beam:
                env.restore(snap)
                cur_pos = (env.observations[0, :3] * 50.0).copy()
                # Advance waypoint index if close enough
                while wp_idx < len(wps) - 1 and np.linalg.norm(cur_pos - wps[wp_idx]) < 2.2:
                    wp_idx += 1
                target = wps[wp_idx]
                macros = candidate_macros(cur_pos, target, rng)
                max_len = max(d for d, _ in macros)
                done_slot = np.zeros(64, dtype=bool)
                win_step = np.full(64, -1, dtype=int)
                for step_i in range(max_len):
                    act = np.zeros((64, 5), dtype=np.float32)
                    for k, (dur, arr) in enumerate(macros):
                        if step_i < dur and not done_slot[k]:
                            act[k] = arr[step_i]
                    env.step(act)
                    newly = (~done_slot) & (env.terminated | env.truncated)
                    for k in np.flatnonzero(newly):
                        if env.state(int(k)).get("success"):
                            win_step[k] = step_i + 1
                    done_slot |= newly

                # Check for immediate victory
                winners = np.flatnonzero(win_step > 0)
                if len(winners):
                    k = int(winners[0])
                    dur, arr = macros[k]
                    padded = np.zeros((max_len, 5), dtype=np.float32)
                    padded[:dur] = arr
                    full_controls = seq_so_far + padded[: win_step[k]].tolist()
                    for _, _, s_old, _ in beam:
                        s_old.close()
                    for _, _, s_new, _ in next_candidates:
                        s_new.close()
                    return full_controls, time.perf_counter() - t0

                # Score surviving states
                positions = env.observations[:, :3] * 50.0
                health = np.rint(env.observations[:, 13] * 8.0)
                for k in range(64):
                    if done_slot[k]:
                        continue
                    pos = positions[k]
                    # Reject lava-level falls (y < 4.0 after prefix)
                    if pos[1] < 4.0:
                        continue
                    wi = wp_idx
                    while wi < len(wps) - 1 and np.linalg.norm(pos - wps[wi]) < 2.2:
                        wi += 1
                    dist = float(np.linalg.norm(pos - wps[wi]))
                    # Strongly prefer advancing waypoints + staying high + preserving HP
                    score = wi * 12.0 - dist + 0.25 * float(health[k]) + 0.08 * float(pos[1])
                    dur, arr = macros[k]
                    padded = np.zeros((max_len, 5), dtype=np.float32)
                    padded[:dur] = arr
                    next_candidates.append((score, wi, env.snapshot(k), seq_so_far + padded.tolist()))

            for _, _, s_old, _ in beam:
                s_old.close()
            if not next_candidates:
                raise RuntimeError(f"Beam died at depth {depth}")
            next_candidates.sort(key=lambda x: x[0], reverse=True)
            # Spatial deduplication across top candidates
            kept = []
            kept_cells = set()
            for item in next_candidates:
                score, wi, snap, seq_c = item
                env.restore(snap, np.arange(64) == 0)
                p = env.observations[0, :3] * 50.0
                cell = (wi, int(round(p[0] / 1.5)), int(round(p[1] / 1.5)), int(round(p[2] / 1.5)))
                if cell in kept_cells:
                    snap.close()
                    continue
                kept_cells.add(cell)
                kept.append(item)
                if len(kept) >= 8:
                    break
            for item in next_candidates:
                if item not in kept:
                    item[2].close()
            beam = kept
            if depth % 10 == 0:
                best = beam[0]
                print(
                    f"depth={depth} wp={best[1]}/{len(wps)-1} score={best[0]:.2f} len={len(best[3])} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        for _, _, s_old, _ in beam:
            s_old.close()
    raise RuntimeError("Search exhausted without reaching star_05")


def verify_route(level: Path, variant: str, controls, episodes: int = 8):
    acts = np.asarray(controls, dtype=np.float32)
    results = []
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=0) as env:
        for seed in range(episodes):
            env.reset(seed=seed)
            done = False
            succ = False
            steps = 0
            hp = 8
            for i, a in enumerate(acts):
                env.step(np.tile(a, (episodes, 1)))
                steps = i + 1
                if env.terminated[0] or env.truncated[0]:
                    st = env.state(0)
                    succ = bool(st.get("success"))
                    hp = int(st.get("health", 0))
                    done = True
                    break
            st = env.state(0)
            results.append(
                {
                    "seed": seed,
                    "success": succ,
                    "steps": steps,
                    "health": int(st.get("health", hp)),
                    "stars": int(st.get("stars", 0)),
                    "position": [round(float(x), 4) for x in st["position"]],
                }
            )
    return results


def main():
    base_level = ROOT / "runs/lll_enemies/sm64_lll_volcano_base.json"
    enemies_level = ROOT / "runs/lll_enemies/sm64_lll_volcano_enemies.json"
    base_seq = ROOT / "examples/sequences/sm64_lll_volcano_star_05.json"
    star6_seq = ROOT / "examples/sequences/sm64_lll_volcano_star_06.json"

    controls, elapsed = search_star_05_enemies(base_level, enemies_level, base_seq)
    print(f"Found star_05 --enemies route: {len(controls)} steps in {elapsed:.1f}s!", flush=True)

    res5 = verify_route(enemies_level, "star_05", controls, episodes=8)
    s6_doc = json.loads(star6_seq.read_text(encoding="utf-8-sig"))
    res6 = verify_route(enemies_level, "star_06", s6_doc["controls"], episodes=8)

    out_seq = ROOT / "examples/sequences/sm64_lll_volcano_star_05_enemies.json"
    seq_payload = {
        "kind": "offline_searched_native_reachability_not_learned_policy",
        "level_importer": "tools/import_sm64_lll.py --source local_assets/sm64_source --enemies",
        "variant": "star_05",
        "hold": 1,
        "steps": len(controls),
        "expected_stars": 1,
        "expected_deaths": 0,
        "controls": controls,
    }
    out_seq.write_text(json.dumps(seq_payload, separators=(",", ":")), encoding="utf-8")

    bench = {
        "kind": "searched_sequence_reachability_not_learned_policy",
        "date": "2026-12-05",
        "enemies_enabled": True,
        "level_importer": "tools/import_sm64_lll.py --source local_assets/sm64_source --enemies",
        "level_sha256": hashlib.sha256(enemies_level.read_bytes()).hexdigest(),
        "star_05": {
            "sequence": "examples/sequences/sm64_lll_volcano_star_05_enemies.json",
            "steps": len(controls),
            "episodes": len(res5),
            "successes": sum(1 for r in res5 if r["success"]),
            "results": res5,
        },
        "star_06": {
            "sequence": "examples/sequences/sm64_lll_volcano_star_06.json",
            "steps": len(s6_doc["controls"]),
            "episodes": len(res6),
            "successes": sum(1 for r in res6 if r["success"]),
            "results": res6,
        },
    }
    out_bench = ROOT / "benchmarks/sm64_lll_volcano_enemies_routes_20261205.json"
    out_bench.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    print(f"star_05 --enemies: {bench['star_05']['successes']}/8; star_06 --enemies: {bench['star_06']['successes']}/8")


if __name__ == "__main__":
    main()
