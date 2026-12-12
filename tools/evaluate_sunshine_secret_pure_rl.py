"""Evaluate a pure-RL Sunshine secret-course policy on the unmodified original level.

The trainer writes a derived copy of the level with a denser reward; this script instead loads the *original*
`levels/sms_<scene>_original.json` and runs the frozen policy from the canonical spawn of the chosen variant, so
success means the native Shine/success flag, not the training reward.  It reports greedy and sampled episodes,
deaths, timeouts, the number of controls used and the closest approach to the Shine, and refuses a variant that has
FLUDD (these agents were trained for the first visits without it).

    python tools/evaluate_sunshine_secret_pure_rl.py --checkpoint runs/.../best.pt --level levels/sms_rico_ex1_original.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from mario_rl import BatchEnv  # noqa: E402
import train_sunshine_secret_pure_rl as T  # noqa: E402
from train_ppo_explore import goal_position  # noqa: E402


def has_fludd(level, variant):
    fludd = level.get("fludd")
    if not fludd:
        return False
    listed = fludd.get("variants")
    return not listed or variant in listed


def load_policy(path, device):
    saved = torch.load(path, map_location=device, weights_only=False)
    actions = np.asarray(saved["actions"], dtype=np.float32)
    if actions.shape[1] != 8:
        raise SystemExit("this checkpoint does not use the eight-column Sunshine controls")
    T.ACTIONS = actions
    T.HOLD = actions.copy()
    T.HOLD[:, 2] = 0.0
    T.HOLD[:, 4] = 0.0
    T.HOLD[:, 5] = 0.0
    if saved.get("crouch_tap"):
        T.HOLD[:, 3] = 0.0
    if "held_actions" in saved:
        T.HOLD = np.asarray(saved["held_actions"], dtype=np.float32)
        if T.HOLD.shape != actions.shape:
            raise ValueError("invalid held action table")
    T.AIR_CROUCH_MASK = bool(saved.get("air_crouch_mask"))
    T.MASK = bool(saved.get("mask_obs"))
    model = T.Policy(T.FEATURE_DIM, len(actions), saved["model"]["body.0.weight"].shape[0]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    return model, int(saved["repeat"])


@torch.no_grad()
def run(model, level_path, variant, repeat, episodes, seed, greedy, cap, device):
    data = json.loads(Path(level_path).read_text(encoding="utf-8"))
    max_steps = data.get("max_steps", 18000)
    goal = goal_position(level_path, variant)
    with BatchEnv(level_path, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        feat = T.Featurizer(episodes, max_steps)
        done = np.zeros(episodes, bool)
        success = np.zeros(episodes, bool)
        died = np.zeros(episodes, bool)
        timed_out = np.zeros(episodes, bool)
        decisions = np.zeros(episodes, int)
        best = np.linalg.norm(env.observations[:, :3] * 50.0 - goal, axis=1)
        for _ in range(cap):
            logits, _ = model(torch.as_tensor(feat(env), device=device))
            act = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
            reward, term, trunc = T.step_decision(env, act.cpu().numpy(), repeat)
            live = ~done
            decisions[live] += 1
            pos = env.observations[:, :3] * 50.0
            best[live] = np.minimum(best[live], np.linalg.norm(pos[live] - goal, axis=1))
            newly = live & (term | trunc)
            win = newly & (reward > 20.0)  # native Shine +10 and success +25 in one control; a death is -5
            success |= win
            died |= newly & term & ~win
            timed_out |= newly & trunc & ~win
            done |= newly
            if done.all():
                break
    return {
        "episodes": episodes, "success": int(success.sum()), "died": int(died.sum()),
        "timed_out": int(timed_out.sum()), "unfinished": int((~done).sum()),
        "mean_controls_on_success": float(decisions[success].mean() * repeat) if success.any() else None,
        "closest_goal_m_best": round(float(best.min()), 1), "closest_goal_m_mean": round(float(best.mean()), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", default="main")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--cap", type=int, default=0, help="decisions per episode (0: the level's max steps)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    level = json.loads(args.level.read_text(encoding="utf-8"))
    if has_fludd(level, args.variant):
        raise SystemExit(f"variant {args.variant!r} has FLUDD; these agents are for the first visits without it")
    if level.get("waypoints"):
        raise SystemExit("the level has waypoints (a route); refusing")
    device = torch.device(args.device)
    model, repeat = load_policy(args.checkpoint, device)
    cap = args.cap or int(level.get("max_steps", 18000) / repeat) + 1
    result = {
        "checkpoint": str(args.checkpoint), "level": str(args.level), "variant": args.variant, "repeat": repeat,
        "greedy": run(model, args.level, args.variant, repeat, args.episodes, args.seed, True, cap, device),
        "sampled": run(model, args.level, args.variant, repeat, args.episodes, args.seed + 1, False, cap, device),
    }
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
