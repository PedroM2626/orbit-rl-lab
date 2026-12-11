"""Teaches the chaos policy one found completion, so that it plays it from observations.

The completion comes from `plan_chaos_completion.py` / `finish_chaos_completion.py`. The
network learns the action of each decision along it (imitation of that one run), then
plays the level greedily in the trainer's own evaluation. The simulator is deterministic,
so this reproduces the run; it does not make a policy that copes with other starts, and
the report says how it does when its actions are sampled.

    python tools/clone_chaos_completion.py runs/<finish>/completion.json runs/<ppo>/last.pt \
        --out runs/<clone> --report benchmarks/<name>.json
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
import train_chaos_spatial_rl as chaos

LEVEL = str(ROOT / "levels/luigis_purple_coin_chaos_smg2_clones.json")
SMG1 = ROOT / "levels/luigis_purple_coins_original.json"
VARIANT = "scenario_2"
REPEAT = 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("completion", type=Path)
    parser.add_argument("checkpoint", type=Path, help="a chaos policy to start from")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--iterations", type=int, default=6000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    device = torch.device("cuda")
    completion = json.loads(args.completion.read_text(encoding="utf-8"))
    decisions, seed = completion["decisions"], completion["seed"]

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    shape = {k: checkpoint[k] for k in ("vec_dim", "grid_size", "in_channels")}
    num_actions = completion["num_actions"]
    agent = chaos.HybridSpatialEgocentricAgent(
        shape["vec_dim"], num_actions, grid_size=shape["grid_size"], in_channels=shape["in_channels"]
    ).to(device)
    chaos.load_policy(agent, checkpoint["state_dict"])

    # The observations along the run, built as the evaluation builds them.
    env = BatchEnv(LEVEL, variant=VARIANT, num_envs=1, seed=seed)
    raw, _ = env.reset(seed=seed)
    tracker = chaos.SpatialMapTracker(
        LEVEL, VARIANT, 1, grid_size=shape["grid_size"], surface_channels=shape["in_channels"] == 7
    )
    tracker.reset_all(raw)
    sense = np.empty((1, chaos.COMBINED_RAYS.shape[0]), np.float32)
    previous = np.zeros((1, 5), np.float32)
    firsts, holds = chaos.action_tables(num_actions)
    vectors, grids = [], []
    for action in decisions:
        vector, grid, _, _ = chaos.build_hybrid_obs(env, tracker, raw, previous, sense)
        vectors.append(vector[0].copy())
        grids.append(grid[0].copy())
        for control in range(REPEAT):
            raw, reward, term, trunc, _ = env.step((firsts if control == 0 else holds)[[action]])
            tracker.record_substep(raw, np.ones(1, bool), reward)
            if term[0] or trunc[0]:
                break
        previous = firsts[[action]].copy()
    env.close()
    vectors = torch.as_tensor(np.stack(vectors), device=device)
    grids = torch.as_tensor(np.stack(grids), device=device)
    targets = torch.as_tensor(decisions, dtype=torch.long, device=device)

    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    for iteration in range(1, args.iterations + 1):
        logits, _ = agent(vectors, grids)
        loss = F.cross_entropy(logits, targets)
        if iteration % 100 == 0:
            best_other = logits.detach().scatter(1, targets[:, None], float("-inf")).amax(1)
            margin = (logits.detach().gather(1, targets[:, None])[:, 0] - best_other).min().item()
            print(f"iteration {iteration}: loss {loss.item():.5f}, smallest margin {margin:.2f}", flush=True)
            if margin > 3.0:  # every decision is the clear first choice
                break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    torch.save({"state_dict": agent.state_dict(), **shape}, args.out / "completion_policy.pt")

    def evaluate(level, variant, episodes, greedy, record=None):
        return chaos.evaluate_policy(
            agent, level, variant, REPEAT, device, episodes=episodes, greedy=greedy,
            seed=seed, record_best_traj=record,
        )

    greedy = evaluate(LEVEL, VARIANT, 1, True, args.out / "completion_policy_trajectory.json")
    sampled = evaluate(LEVEL, VARIANT, 16, False)
    result = {
        "date": "2026-12-11", "level": Path(LEVEL).name, "variant": VARIANT,
        "completion": {k: completion[k] for k in
                       ("verified", "seconds", "within_120_s", "damage_taken", "replay_coins", "seed", "num_actions")},
        "policy_greedy": greedy, "policy_sampled": sampled,
        "decisions": decisions,
    }
    if SMG1.exists():
        result["transfer_smg1_greedy"] = evaluate(str(SMG1), "scenario_5", 1, True)
        result["transfer_smg1_sampled"] = evaluate(str(SMG1), "scenario_5", 16, False)
    (args.out / "report.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if args.report:
        args.report.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for key in ("policy_greedy", "policy_sampled", "transfer_smg1_greedy", "transfer_smg1_sampled"):
        if key in result:
            r = result[key]
            print(f"{key}: {r['successes']}/{r['episodes']} completions, coins mean {r['mean_purple_coins']:.1f} "
                  f"max {r['max_purple_coins']}, health {r['mean_hp']:.1f}")
    return 0 if greedy["successes"] == greedy["episodes"] else 1


if __name__ == "__main__":
    sys.exit(main())
