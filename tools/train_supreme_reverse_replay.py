"""Launch accelerated GPU reverse curriculum or route-everywhere training for Supreme Challenge.

Wraps `tools/train_accelerated_ppo.py` without modifying it so concurrent edits remain isolated:
- In reverse-curriculum mode, injects continuous replay across already-mastered anchors
  `[stage + 1, last]` to prevent catastrophic forgetting at mega-stage Launch Star boundaries,
  and saves milestone snapshots under `<out>/snap/stage_XXX.pt`.
- In `--route-everywhere` mode, patches `mario_rl.route_training.route_places` so it accepts
  raw continuous/discrete `"controls"` lineage JSONs (such as `supreme_clean_v3/lineage_decisions.json`)
  in addition to `"action_preset"` + `"actions"` routes.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

import mario_rl.gpu_explore as gpu_explore  # noqa: E402
from mario_rl.rl_task import action_table  # noqa: E402
import train_accelerated_ppo as accel  # noqa: E402


def _extract_flag(argv: list[str], flag: str, default: float) -> tuple[float, list[str]]:
    if flag not in argv:
        return default, argv
    idx = argv.index(flag)
    value = float(argv[idx + 1])
    return value, argv[:idx] + argv[idx + 2 :]


def route_places_with_controls(env, route, spacing: float = 1.0):
    """Backward-compatible `route_places` supporting both `"controls"` and `"actions"` route JSONs."""
    saved = json.loads(Path(route).read_text(encoding="utf-8"))
    if "controls" in saved and "actions" not in saved:
        controls = np.asarray(saved["controls"], dtype=np.float32)
        if controls.ndim != 2 or controls.shape[0] == 0:
            raise ValueError(f"route {route} has invalid controls shape {controls.shape}")
        step_iter = (controls[i : i + 1] for i in range(controls.shape[0]))
    else:
        table = action_table(saved["action_preset"]).astype("float32")
        step_iter = (table[int(index)][None] for index in saved["actions"])

    cpu = env.cpu_mirror()
    cpu.reset(seed=int(saved.get("root_seed", saved.get("seed", 0))))
    path, places, behind = [], [], []
    spacing_sq = float(spacing) ** 2
    for action in step_iter:
        here = cpu.observations[0, :3].copy() * 50.0
        path.append(here.tolist())
        if not places or float(((here - places[-1]) ** 2).sum()) >= spacing_sq:
            places.append(here)
        behind.append(max(0, len(places) - 1))
        cpu.step(action)
    return path, [p.tolist() for p in places], behind


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    replay_prob, args = _extract_flag(args, "--explore-replay-prob", 0.30)
    snap_every, args = _extract_flag(args, "--snap-every-stages", 5.0)
    snap_every_i = max(1, int(snap_every))

    if "--route-everywhere" in args:
        import mario_rl.route_training as route_training

        route_training.route_places = route_places_with_controls

    out_dir = Path(args[args.index("--out") + 1]) if "--out" in args else None
    snap_dir = out_dir / "snap" if out_dir is not None else None
    best_stage: list[int | None] = [None]
    saved_stages: set[int] = set()

    base_cls = gpu_explore.GpuReverseCurriculum

    class ReplayReverseCurriculum(base_cls):
        def __init__(self, *a, **kw):
            kw.setdefault("replay_prob", replay_prob)
            super().__init__(*a, **kw)

        def advance(self) -> bool:
            promoted = super().advance()
            if promoted and snap_dir is not None and out_dir is not None:
                st = self.stage
                if best_stage[0] is None or st < best_stage[0]:
                    best_stage[0] = st
                    if st == 0 or st < 25 or st % snap_every_i == 0:
                        latest = out_dir / "latest.pt"
                        if latest.exists() and st not in saved_stages:
                            snap_dir.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(latest, snap_dir / f"stage_{st:03d}.pt")
                            saved_stages.add(st)
                            print(f"[snap] saved {snap_dir / f'stage_{st:03d}.pt'}", flush=True)
            return promoted

    accel.GpuReverseCurriculum = ReplayReverseCurriculum
    return int(accel.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
