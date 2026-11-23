"""Evaluate immutable copies of legacy pixel IQN checkpoints and declared levels.

No training, archive starts, demonstrations or original-file writes. Reports
evaluation fingerprints separately from unavailable historical training hashes.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import pickle
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "examples"), str(ROOT / "python")]
import torch
from train_btr_pixels import evaluate
from benchmark_metadata import machine_report
from mario_rl.env import _find_library


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--cap", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.episodes < 1 or args.cap < 1 or args.seed < 0:
        parser.error("Use positive counts and nonnegative seed")
    if len({p.stem for p in args.checkpoints}) != len(args.checkpoints):
        parser.error("Use distinct checkpoint names")
    library = _find_library(args.library)
    os.environ["MARIO_RL_LIBRARY"] = str(library)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, errors = [], []
    for original in args.checkpoints:
        original = original.resolve()
        before = sha(original)
        folder = args.output / original.stem
        folder.mkdir()
        checkpoint = folder / "checkpoint.pt"
        shutil.copyfile(original, checkpoint)
        try:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except (RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            if sha(original) != before or sha(checkpoint) != before:
                raise RuntimeError("Original checkpoint changed") from exc
            errors.append(
                {
                    "checkpoint": str(original),
                    "sha256": before,
                    "stage": "checkpoint_decode",
                    "error": str(exc),
                }
            )
            print(
                json.dumps(
                    {"checkpoint": original.name, "evaluated": False, "error": str(exc)}
                ),
                flush=True,
            )
            continue
        level = Path(saved["level"])
        if not level.is_absolute():
            level = ROOT / level
        frozen = folder / "level.json"
        shutil.copyfile(level, frozen)
        result = evaluate(
            checkpoint,
            args.episodes,
            args.seed,
            args.device,
            args.cap,
            level_override=frozen,
        )
        if sha(original) != before or sha(checkpoint) != before:
            raise RuntimeError("Original checkpoint changed")
        rows.append(
            {
                "original_checkpoint": str(original),
                "original_checkpoint_sha256": before,
                "declared_level": str(level),
                "frozen_level": str(frozen.resolve()),
                **result,
            }
        )
        print(
            json.dumps(
                {
                    "checkpoint": original.name,
                    "successes": result["successes"],
                    "episodes": args.episodes,
                }
            ),
            flush=True,
        )
    report = {
        "kind": "immutable_legacy_pixel_iqn_evaluation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "torch_threads": 1,
        "machine": machine_report(),
        "native_library": str(library),
        "native_library_sha256": sha(library),
        "evaluator_sha256": sha(ROOT / "examples/train_btr_pixels.py"),
        "terminal_adapter_sha256": sha(ROOT / "python/mario_rl/terminal.py"),
        "evaluations": rows,
        "input_errors": errors,
        "all_inputs_evaluated": not errors,
        "notice": "These are copied historical policies evaluated on the current simulator and copies of their declared level files. Missing historical training level/native hashes prevent a claim of the original training environment or cross-version equivalence. No causal algorithm ranking.",
    }
    (args.output / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
