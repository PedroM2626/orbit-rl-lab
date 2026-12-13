"""PPO from pixels: natively rendered chase-camera frames, a CNN on the GPU, discrete actions.

    python examples/train_ppo_pixels.py --level levels/tutorial.json --variant segment_landing --num-envs 128 --updates 300

Frames come from `BatchEnv.render` (all environments drawn in parallel inside the native library, no JSON), are
stacked (`--stack`, grayscale by default) and kept as uint8 on the device. The policy is a small Nature-style CNN
over the stack; `--with-vector` also feeds the 64-float state vector to the heads (a hybrid observation). Actions
are the 21 `compact21` controls. One JSON line per update reports throughput (environment steps per second,
including rendering and the PPO update) and the success rate of finished episodes.

Every episode starts at the level's spawn (`env.reset_done`): there is no start-state archive and no curriculum,
so a success must come from the spawn by construction.

`--shaped-reward` replaces the native per-action reward (step cost, distance shaping, waypoints, death penalty)
with three pure-vision-friendly terms, computed from the 64-float observation's coin count (index 14) and health
(index 13), not from pixels: `--coin-reward` per coin picked up, `--star-reward` once when the episode succeeds
(native success always adds +25, used here only to detect the event), and `--damage-penalty` each time health
drops. There is no separate death penalty: dying only costs whatever health it took to die.
"""
from __future__ import annotations

import argparse
import hashlib
import tempfile
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mario_rl import BatchEnv  # noqa: E402
from mario_rl.pixels import BatchPixelSource  # noqa: E402
from mario_rl.wrappers import action_table  # noqa: E402

from mario_rl.terminal import native_successes  # noqa: E402


class PixelPolicy(nn.Module):
    def __init__(self, channels, size, actions, vector_dim=0):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, channels, size, size)).shape[1]
        self.vector_dim = vector_dim
        self.body = nn.Sequential(nn.Linear(flat + vector_dim, 512), nn.ReLU())
        self.policy = nn.Linear(512, actions)
        self.value = nn.Linear(512, 1)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)

    def forward(self, frames, vector=None):
        x = self.cnn(frames.float() / 255.0)
        if self.vector_dim:
            x = torch.cat([x, vector.clamp(-10, 10)], dim=1)
        h = self.body(x)
        return self.policy(h), self.value(h).squeeze(-1)


@contextmanager
def evaluation_level(level, saved):
    """Restore visual settings without mutating the evaluation course or embedding assets."""
    level = Path(level)
    args = saved.get("args", {})
    game = str(args.get("game_visuals", False)).lower() == "true"
    avatar = str(args.get("avatar_visuals", False)).lower() == "true"
    if not game and not avatar:
        yield level
        return
    data = json.loads(level.read_text(encoding="utf-8-sig"))
    if game and data.get("game_visuals") is None:
        from mario_rl.game_visuals import enable

        enable(data)
    elif avatar and not game:
        data["avatar_visuals"] = True
    payload = json.dumps(data).encode()
    if saved.get("source_sha256") == hashlib.sha256(level.read_bytes()).hexdigest():
        if saved.get("level_sha256") != hashlib.sha256(payload).hexdigest():
            raise ValueError("Training visual profile changed. Evaluate using the prepared training JSON.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / level.name
        path.write_bytes(payload)
        yield path


def evaluate(
    checkpoint,
    level,
    variant,
    episodes,
    seed,
    device,
    greedy=True,
    cap=3000,
    *,
    pixel_backend=None,
    visual_randomization=False,
):
    """Success rate of a saved pixel policy over `episodes` parallel episodes (greedy by default)."""
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    size, channels_total, vector_dim = int(saved["size"]), int(saved["channels"]), int(saved["vector_dim"])
    stack_n = int(saved["args"]["stack"])
    channels = channels_total // stack_n
    backend = pixel_backend or saved["args"].get("pixel_backend", "native")
    table = action_table(saved["actions"])
    model = PixelPolicy(channels_total, size, len(table), vector_dim).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    with evaluation_level(level, saved) as level, BatchEnv(level, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        source = BatchPixelSource(
            env,
            level,
            variant,
            size,
            channels,
            device,
            backend=backend,
            visual_randomization=visual_randomization,
            seed=seed,
        )
        frames = source.render()
        stack = frames.repeat(1, stack_n, 1, 1)
        done = np.zeros(episodes, dtype=bool)
        success = np.zeros(episodes, dtype=bool)
        steps = np.zeros(episodes, dtype=int)
        for _ in range(cap):
            with torch.no_grad():
                logits, _ = model(stack, torch.as_tensor(env.observations, device=device) if vector_dim else None)
                action = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
            env.step(table[action.cpu().numpy()])
            steps[~done] += 1
            newly = ~done & (env.terminated | env.truncated)
            for i in np.flatnonzero(newly):
                success[i] = bool(env.state(int(i)).get("success"))
            done |= newly
            if done.all():
                break
            fresh = source.render()
            stack = torch.cat([stack[:, channels:], fresh], dim=1)
    return float(success.mean()), float(steps[success].mean()) if success.any() else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=Path, default=Path("levels/tutorial.json"))
    parser.add_argument("--variant", default="segment_landing")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=128, help="rollout length per environment")
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--minutes", type=float, default=0.0, help="stop after this wall time instead of --updates (0: use --updates)")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--stack", type=int, default=4)
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--pixel-backend", choices=("native", "cuda", "cuda-reference"), default="native",
                        help="pixel rasterizer backend for frame collection ('native' CPU, 'cuda' mrl_scene GPU, or 'cuda-reference' JSON GPU)")
    parser.add_argument("--game-visuals", action="store_true",
                        help="Use the articulated native renderer, contact shadows and local motion profiles")
    parser.add_argument("--avatar-visuals", action="store_true",
                        help="draw Mario's facing-direction marker in rendered pixel frames (opt-in; off by default)")
    parser.add_argument("--visual-randomization", action="store_true",
                        help="apply seeded per-episode visual domain randomization to rendered frames")
    parser.add_argument("--with-vector", action="store_true", help="also give the 64-float state vector to the network")
    parser.add_argument("--shaped-reward", action="store_true",
                        help="train on coin/star/damage only instead of the native reward (see --coin-reward etc.)")
    parser.add_argument("--coin-reward", type=float, default=20.0, help="reward for each coin picked up (--shaped-reward)")
    parser.add_argument("--star-reward", type=float, default=50.0, help="reward for completing the level (--shaped-reward)")
    parser.add_argument("--damage-penalty", type=float, default=1.0, help="cost of each hit that lowers health (--shaped-reward)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/ppo_pixels.pt"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--evaluate", type=Path, help="only evaluate this checkpoint (greedy and sampled) and exit")
    parser.add_argument("--episodes", type=int, default=32)
    args = parser.parse_args()
    if args.size < 36:
        parser.error("--size must be at least 36 for the CNN's three convolutions")
    if args.evaluate:
        for greedy in (True, False):
            rate, length = evaluate(
                args.evaluate,
                args.level,
                args.variant,
                args.episodes,
                args.seed + 7,
                torch.device(args.device),
                greedy,
                pixel_backend=args.pixel_backend,
                visual_randomization=args.visual_randomization,
            )
            print(json.dumps({"checkpoint": str(args.evaluate), "greedy": greedy, "episodes": args.episodes,
                              "pixel_backend": args.pixel_backend, "visual_randomization": args.visual_randomization,
                              "success_rate": rate, "mean_length": length}))
        return
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    table = action_table("compact21")
    table_t = table  # numpy lookup for the native step
    channels = 3 if args.rgb else 1
    n, t = args.num_envs, args.steps
    level_path = args.level
    source_sha256 = hashlib.sha256(level_path.read_bytes()).hexdigest()
    if args.game_visuals and args.pixel_backend == "cuda-reference":
        raise ValueError("--game-visuals needs the native or cuda scene backend")
    if args.avatar_visuals or args.game_visuals:
        data = json.loads(args.level.read_text(encoding="utf-8-sig"))
        if args.game_visuals:
            from mario_rl.game_visuals import enable
            enable(data)
        else:
            data["avatar_visuals"] = True
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        level_path = args.checkpoint.parent / f"{args.level.stem}_{'game_visuals' if args.game_visuals else 'avatar_visuals'}.json"
        level_path.write_text(json.dumps(data), encoding="utf-8")
    level_sha256 = hashlib.sha256(level_path.read_bytes()).hexdigest()
    if args.gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        env = batch_env(level_path, args.variant, n, args.seed, gpu=True)
    else:
        env = BatchEnv(level_path, variant=args.variant, num_envs=n, seed=args.seed)
    env.reset(seed=args.seed)
    pixel_source = BatchPixelSource(
        env,
        level_path,
        args.variant,
        args.size,
        channels,
        device,
        backend=args.pixel_backend,
        visual_randomization=args.visual_randomization,
        seed=args.seed,
    )
    stack = pixel_source.render().repeat(1, args.stack, 1, 1)
    vector_dim = env.obs_dim if args.with_vector else 0
    model = PixelPolicy(channels * args.stack, args.size, len(table), vector_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    obs_buf = torch.zeros((t, n, channels * args.stack, args.size, args.size), dtype=torch.uint8, device=device)
    vec_buf = torch.zeros((t, n, max(vector_dim, 1)), device=device)
    act_buf = torch.zeros((t, n), dtype=torch.long, device=device)
    logp_buf = torch.zeros((t, n), device=device)
    rew_buf = torch.zeros((t, n), device=device)
    done_buf = torch.zeros((t, n), device=device)
    val_buf = torch.zeros((t, n), device=device)
    prev_coins = np.rint(env.observations[:, 14] * 100).astype(np.int64)
    prev_health = np.rint(env.observations[:, 13] * 8).astype(np.int64)
    episode_return = np.zeros(n)
    finished, successes, returns = 0, 0, []
    log = args.log.open("w") if args.log else None
    start = time.perf_counter()
    total = 0
    update = 0
    while True:
        update += 1
        if args.minutes:
            if time.perf_counter() - start > args.minutes * 60:
                break
        elif update > args.updates:
            break
        update_start = time.perf_counter()
        update_finished = update_success = 0
        for step in range(t):
            vector = torch.as_tensor(env.observations, device=device)
            obs_buf[step] = stack
            if vector_dim:
                vec_buf[step] = vector
            with torch.no_grad():
                logits, value = model(stack, vector if vector_dim else None)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            act_buf[step], logp_buf[step], val_buf[step] = action, dist.log_prob(action), value
            _, native_reward, terminated, truncated, _ = env.step(table_t[action.cpu().numpy()])
            done = terminated | truncated
            if args.shaped_reward:
                coins_now = np.rint(env.observations[:, 14] * 100).astype(np.int64)
                health_now = np.rint(env.observations[:, 13] * 8).astype(np.int64)
                success_mask = native_successes(env,done)
                reward = (args.coin_reward * np.maximum(coins_now - prev_coins, 0)
                          + args.star_reward * success_mask.astype(np.float32)
                          - args.damage_penalty * (health_now < prev_health).astype(np.float32))
                prev_coins, prev_health = coins_now, health_now
            else:
                reward = native_reward
            rew_buf[step] = torch.as_tensor(reward, device=device)
            done_buf[step] = torch.as_tensor(done, device=device, dtype=torch.float32)
            episode_return += reward
            if done.any():
                for i in np.flatnonzero(done):
                    success = bool(success_mask[i]) if args.shaped_reward else bool(env.state(int(i)).get("success"))
                    finished += 1
                    update_finished += 1
                    successes += success
                    update_success += success
                    returns.append(episode_return[i])
                    episode_return[i] = 0.0
                env.reset_done(done, seed=int(rng.integers(0, 2**31)))
                pixel_source.reset_done(done)
                if args.shaped_reward:
                    prev_coins[done] = np.rint(env.observations[done, 14] * 100).astype(np.int64)
                    prev_health[done] = np.rint(env.observations[done, 13] * 8).astype(np.int64)
            fresh = pixel_source.render()
            stack = torch.cat([stack[:, channels:], fresh], dim=1)
            if done.any():  # new episodes start with a full stack of their first frame
                mask = torch.as_tensor(done, device=device)
                stack[mask] = fresh[mask].repeat(1, args.stack, 1, 1)
        total += n * t
        rollout_seconds = time.perf_counter() - update_start
        with torch.no_grad():
            _, next_value = model(stack, torch.as_tensor(env.observations, device=device) if vector_dim else None)
        advantages = torch.zeros_like(rew_buf)
        last = torch.zeros(n, device=device)
        for step in reversed(range(t)):
            following = next_value if step == t - 1 else val_buf[step + 1]
            nonterminal = 1.0 - done_buf[step]
            delta = rew_buf[step] + args.gamma * following * nonterminal - val_buf[step]
            last = delta + args.gamma * args.gae_lambda * nonterminal * last
            advantages[step] = last
        targets = advantages + val_buf
        b_obs = obs_buf.reshape(t * n, *obs_buf.shape[2:])
        b_vec = vec_buf.reshape(t * n, -1)
        b_act, b_logp = act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_tgt = advantages.reshape(-1), targets.reshape(-1)
        for _ in range(args.epochs):
            order = torch.randperm(t * n, device=device)
            for begin in range(0, t * n, args.minibatch_size):
                idx = order[begin:begin + args.minibatch_size]
                logits, value = model(b_obs[idx], b_vec[idx] if vector_dim else None)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(b_act[idx]) - b_logp[idx]).exp()
                adv = b_adv[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                value_loss = 0.5 * (value - b_tgt[idx]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - args.entropy * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        elapsed = time.perf_counter() - start
        record = {"update": update, "transitions": total, "steps_per_second": round(total / elapsed),
                  "rollout_steps_per_second": round(n * t / rollout_seconds),
                  "episodes": finished, "success_rate": round(update_success / update_finished, 4) if update_finished else None,
                  "total_success_rate": round(successes / finished, 4) if finished else 0.0,
                  "mean_return_recent": round(float(np.mean(returns[-100:])), 3) if returns else None}
        print(json.dumps(record), flush=True)
        if log:
            log.write(json.dumps(record) + "\n")
            log.flush()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "source_sha256": source_sha256, "level_sha256": level_sha256, "args": {**{k: str(v) for k, v in vars(args).items()}, "stack": args.stack}, "actions": "compact21",
                "channels": channels * args.stack, "size": args.size, "vector_dim": vector_dim}, args.checkpoint)
    env.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["accelerated"]:
        sys.path.insert(0, str(ROOT / "tools"))
        from train_accelerated_ppo import main as fast_main

        raise SystemExit(fast_main(["--pixels", *sys.argv[2:]]))
    main()
