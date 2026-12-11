"""Looks for a completion of Luigi's Purple Coin Chaos by a trained policy.

Plays many episodes from the start on the unchanged level (its own 120 s limit), sampled
and greedy. A success is saved with its actions and replayed in a fresh environment before
it counts.

    python tools/find_chaos_completion.py runs/<run>/best.pt --out runs/<run>/completion.json
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from mario_rl import BatchEnv
import train_chaos_spatial_rl as chaos

LEVEL = str(ROOT / "levels/luigis_purple_coin_chaos_smg2_clones.json")
VARIANT = "scenario_2"
REPEAT = 4


def play(agent, checkpoint, episodes, seed, greedy):
    """Runs `episodes` to their end; returns coins, successes, controls and actions."""
    env = BatchEnv(LEVEL, variant=VARIANT, num_envs=episodes, seed=seed)
    raw, _ = env.reset(seed=seed)
    tracker = chaos.DeviceSpatialMapTracker(
        LEVEL, VARIANT, episodes, grid_size=checkpoint["grid_size"],
        surface_channels=checkpoint["in_channels"] == 7,
    )
    tracker.reset_all(raw)
    sense = np.empty((episodes, chaos.COMBINED_RAYS.shape[0]), np.float32)
    previous = np.zeros((episodes, 5), np.float32)
    done = np.zeros(episodes, bool)
    coins, controls = np.zeros(episodes, int), np.zeros(episodes, int)
    success, damage = np.zeros(episodes, bool), np.zeros(episodes, int)
    picked = []
    while not done.all():
        vector, grid, _, _ = chaos.build_hybrid_obs(env, tracker, raw, previous, sense)
        with torch.no_grad():
            logits = agent(vector, grid)[0]
        if greedy:
            action = logits.argmax(-1).cpu().numpy()
        else:
            action = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
        picked.append(action)
        for control in range(REPEAT):
            table = chaos.action_tables(agent.num_actions)[control > 0]
            raw, _, term, trunc, _ = env.step(table[action])
            tracker.record_substep(raw, ~done)
            controls += ~done
            for i in np.flatnonzero((term | trunc) & ~done):
                state = env.state(int(i))
                coins[i], success[i] = state["purple_coins"], state["success"]
                damage[i] = 8 - state["health"]
            done |= term | trunc
        previous = chaos.action_tables(agent.num_actions)[0][action]
    env.close()
    return coins, success, controls, damage, np.stack(picked, 1)


def replay(actions, controls, seed, num_actions):
    """The saved decisions in a new single environment; returns its final state."""
    with BatchEnv(LEVEL, variant=VARIANT, num_envs=1, seed=seed) as env:
        env.reset(seed=seed)
        for control in range(controls):
            table = chaos.action_tables(num_actions)[control % REPEAT > 0]
            env.step(table[[actions[control // REPEAT]]])
        return env.state(0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=1024, help="per batch")
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=10_000)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    num_actions = checkpoint["state_dict"]["actor.bias"].shape[0]
    agent = chaos.HybridSpatialEgocentricAgent(
        checkpoint["vec_dim"], num_actions,
        grid_size=checkpoint["grid_size"], in_channels=checkpoint["in_channels"],
    ).cuda().eval()
    agent.load_state_dict(checkpoint["state_dict"])

    torch.manual_seed(args.seed)
    all_coins, wins = [], []
    runs = [(args.seed - 1, 16, True)] + [
        (args.seed + k * args.episodes, args.episodes, False) for k in range(args.batches)
    ]
    for seed, episodes, greedy in runs:
        coins, success, controls, damage, actions = play(agent, checkpoint, episodes, seed, greedy)
        all_coins.extend(coins.tolist())
        for i in np.flatnonzero(success):
            wins.append((int(controls[i]), int(damage[i]), seed + int(i), greedy, actions[i]))
        print(f"{'greedy' if greedy else 'sampled'} seed {seed}: {int(success.sum())}/{episodes} completed, "
              f"coins mean {coins.mean():.1f} max {coins.max()}", flush=True)

    result = {
        "checkpoint": str(args.checkpoint), "level": Path(LEVEL).name, "variant": VARIANT,
        "num_actions": num_actions, "episodes": len(all_coins), "completions": len(wins), "best_coins": max(all_coins),
    }
    if wins:
        # The least damage first (the sim gives 8 health, the game 3), then the fastest.
        length, hurt, seed, greedy, actions = min(wins, key=lambda w: (w[1], w[0]))
        state = replay(actions, length, seed, num_actions)
        result.update(
            verified=bool(state["success"] and state["purple_coins"] >= 100),
            replay_coins=state["purple_coins"], controls=length, seconds=round(length / 30, 2),
            damage_taken=hurt, completions_with_damage_below_3=sum(w[1] < 3 for w in wins),
            seed=seed, greedy=greedy, decisions=[int(a) for a in actions[: (length + REPEAT - 1) // REPEAT]],
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "decisions"}), flush=True)
    return 0 if result.get("verified") else 1


if __name__ == "__main__":
    sys.exit(main())
