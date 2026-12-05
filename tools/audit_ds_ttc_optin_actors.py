"""Audit verified SM64DS TTC fixed-clock canonical sequences against opt-in DS actor flags.

Imports temporary DS TTC levels under `runs/ds_actors_audit/` with each opt-in actor flag
(`--amps`, `--signs`, `--flame-chomp`, `--heave-ho-motion`, `--enemy-spawners`, and all combined),
then replays the verified fixed-clock canonical routes (`stopped`, `slow`, `fast`) to report
honestly which routes still pass unmodified and which diverge once each actor is active.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.wrappers import action_table  # noqa: E402


ROM = next(iter((ROOT / "roms").glob("*64 DS*.nds")), None) or next(
    iter((ROOT / "roms").glob("*DS*.nds")), None
)

CONFIGS = [
    ("baseline", []),
    ("amps", ["--amps"]),
    ("signs", ["--signs"]),
    ("flame_chomp", ["--flame-chomp"]),
    ("heave_ho_motion", ["--heave-ho-motion"]),
    ("enemy_spawners", ["--enemy-spawners"]),
    (
        "all_optin_actors",
        ["--amps", "--signs", "--flame-chomp", "--heave-ho-motion", "--enemy-spawners"],
    ),
]

SEQUENCES = [
    ("star_1_stopped", "examples/sequences/ttc_ds_luigi_in_the_cage_stopped.json"),
    ("star_1_slow", "examples/sequences/ttc_ds_luigi_in_the_cage_slow.json"),
    ("star_1_fast", "examples/sequences/ttc_ds_luigi_in_the_cage_fast.json"),
    ("star_2_stopped", "examples/sequences/ttc_ds_luigi_star_2_stopped.json"),
    ("star_2_slow", "examples/sequences/ttc_ds_luigi_star_2_slow.json"),
    ("star_2_fast", "examples/sequences/ttc_ds_luigi_star_2_fast.json"),
    ("star_3_stopped", "examples/sequences/ttc_ds_get_a_hand_stopped.json"),
    ("star_3_slow", "examples/sequences/ttc_ds_get_a_hand_slow.json"),
    ("star_3_fast", "examples/sequences/ttc_ds_get_a_hand_fast.json"),
    ("star_4_stopped_seed0", "examples/sequences/ttc_ds_luigi_star_4_stopped_seed0.json"),
    ("star_4_slow_seed0", "examples/sequences/ttc_ds_luigi_star_4_slow_seed0.json"),
    ("star_4_fast_seed0", "examples/sequences/ttc_ds_luigi_star_4_fast_seed0.json"),
    ("star_5_stopped", "examples/sequences/ttc_ds_luigi_star_5_stopped.json"),
    ("star_5_slow", "examples/sequences/ttc_ds_luigi_star_5_slow.json"),
    ("star_5_fast", "examples/sequences/ttc_ds_luigi_star_5_fast.json"),
    ("star_6_stopped", "examples/sequences/ttc_ds_red_coins_stopped.json"),
    ("star_6_slow", "examples/sequences/ttc_ds_red_coins_slow.json"),
    ("star_6_fast", "examples/sequences/ttc_ds_red_coins_fast.json"),
    ("star_7_stopped", "examples/sequences/ttc_ds_luigi_star_7_stopped.json"),
    ("star_7_slow", "examples/sequences/ttc_ds_luigi_star_7_slow.json"),
    ("star_7_fast", "examples/sequences/ttc_ds_luigi_star_7_fast.json"),
]


def load_actions(seq_doc: dict) -> np.ndarray:
    if "controls" in seq_doc:
        return np.asarray(seq_doc["controls"], dtype=np.float32)
    if "actions" in seq_doc:
        preset = seq_doc.get("preset", "compact21")
        table = action_table(preset)
        return table[np.asarray(seq_doc["actions"], dtype=np.int64)]
    raise KeyError("Sequence missing controls/actions")


def replay_sequence(level_path: Path, seq_path: Path, seeds: int = 4) -> dict:
    doc = json.loads(seq_path.read_text(encoding="utf-8-sig"))
    variant = doc["variant"]
    character = doc.get("character")
    hold = int(doc.get("hold", 1))
    acts = load_actions(doc)
    passes = 0
    first_fail = None
    with BatchEnv(
        level_path, variant=variant, num_envs=1, seed=0, character=character
    ) as env:
        for seed in range(seeds):
            env.reset(seed=seed)
            succ = False
            step_end = 0
            for idx, act in enumerate(acts):
                for _ in range(hold):
                    env.step(act[None])
                    step_end += 1
                    if env.terminated[0] or env.truncated[0]:
                        succ = bool(env.state(0).get("success"))
                        break
                if env.terminated[0] or env.truncated[0]:
                    break
            if succ:
                passes += 1
            elif first_fail is None:
                st = env.state(0)
                first_fail = {
                    "seed": seed,
                    "step": step_end,
                    "health": int(st.get("health", 0)),
                    "position": [round(float(x), 2) for x in st["position"]],
                }
    return {"passes": passes, "seeds": seeds, "first_fail": first_fail}


def main():
    if ROM is None:
        raise SystemExit("Local SM64DS ROM not found in roms/")
    work = ROOT / "runs/ds_actors_audit"
    work.mkdir(parents=True, exist_ok=True)

    # Check which sequences actually exist on disk
    present = [(label, ROOT / rel) for label, rel in SEQUENCES if (ROOT / rel).is_file()]
    report = {
        "date": "2026-12-05",
        "kind": "ds_ttc_optin_actors_canonical_route_audit",
        "rom": ROM.name,
        "sequences_checked": [label for label, _ in present],
        "configs": {},
    }

    for cfg_name, flags in CONFIGS:
        lvl_path = work / f"ttc_ds_{cfg_name}.json"
        cmd = [
            sys.executable,
            str(ROOT / "tools/import_sm64ds.py"),
            "--rom",
            str(ROM),
            "--mode",
            "original",
            "--sampled-hand",
            "--source-actors",
            "approximated",
            "--output",
            str(lvl_path),
            "--force",
            *flags,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            report["configs"][cfg_name] = {"import_error": res.stderr or res.stdout}
            print(f"{cfg_name}: IMPORT ERROR: {res.stderr[:200]}", flush=True)
            continue
        sys.path.insert(0, str(ROOT / "tools"))
        from ds_responses import add_measured_responses, without_responses

        doc = json.loads(lvl_path.read_text(encoding="utf-8-sig"))
        had_ds_motion = bool((doc.get("player_physics") or {}).get("ds_motion"))
        doc["player_physics"] = without_responses(doc.get("player_physics"))
        add_measured_responses(doc)
        if had_ds_motion:
            doc["player_physics"]["ds_motion"] = True
        lvl_path.write_text(json.dumps(doc), encoding="utf-8")
        cfg_results = {}
        passed_routes = 0
        for label, seq_path in present:
            r = replay_sequence(lvl_path, seq_path, seeds=4)
            cfg_results[label] = r
            if r["passes"] == r["seeds"]:
                passed_routes += 1
        report["configs"][cfg_name] = {
            "flags": flags,
            "routes_passing_all_seeds": passed_routes,
            "routes_total": len(present),
            "routes": cfg_results,
        }
        print(
            f"{cfg_name:18s}: {passed_routes}/{len(present)} canonical routes pass 4/4 seeds",
            flush=True,
        )

    out = ROOT / "benchmarks/ds_ttc_optin_actors_audit_20261205.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
