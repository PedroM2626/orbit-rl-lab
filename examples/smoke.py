"""Exercise batch reset/step, determinism, masks and optional Gymnasium API."""

import argparse
import json
import time

import numpy as np

from mario_rl import BatchEnv, NativeError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", default="levels/tick_tock_clock.json")
    parser.add_argument("--variant", default="")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--gym-check", action="store_true")
    args = parser.parse_args()
    if args.num_envs < 2 or args.steps < 1:
        parser.error("num-envs must be >=2 and steps >=1")
    with BatchEnv(args.level, args.variant, args.num_envs, seed=123) as env:
        rng = np.random.default_rng(7)
        action = rng.uniform(-1, 1, (env.num_envs, env.action_dim)).astype(np.float32)
        env.reset(seed=123)
        for _ in range(7):
            env.step(action)
        expected = env.observations.copy()
        env.reset(seed=123)
        for _ in range(7):
            env.step(action)
        np.testing.assert_array_equal(expected, env.observations)
        mask = np.zeros(env.num_envs, dtype=bool)
        mask[0] = True
        before = env.observations.copy()
        env.reset_done(mask, seed=999)
        np.testing.assert_array_equal(before[1:], env.observations[1:])
        assert isinstance(env.state(), dict)
        try:
            env.step(np.zeros((env.num_envs, env.action_dim + 1), dtype=np.float32))
            raise AssertionError("Invalid action shape was accepted")
        except ValueError:
            pass
        start = time.perf_counter()
        episodes = 0
        for step in range(args.steps):
            action[:, :2] = rng.uniform(-1, 1, (env.num_envs, 2))
            action[:, 2:] = rng.choice([-1.0, 1.0], (env.num_envs, env.action_dim - 2))
            obs, reward, terminated, truncated, _ = env.step(action)
            assert np.isfinite(obs).all() and np.isfinite(reward).all()
            assert obs.shape == (env.num_envs, env.obs_dim)
            done = terminated | truncated
            episodes += int(done.sum())
            if done.any():
                env.reset_done(done, seed=step + 1000)
        elapsed = time.perf_counter() - start
        print(json.dumps({
            "level": str(env.level), "variant": args.variant,
            "environments": env.num_envs, "steps_per_env": args.steps,
            "transitions": env.num_envs * args.steps, "seconds": elapsed,
            "transitions_per_second": env.num_envs * args.steps / elapsed,
            "episodes": episodes, "determinism": "passed", "masked_reset": "passed",
            "note": "Includes Python random actions and finite-value checks; use native bench for kernel throughput",
        }, indent=2))
    if args.gym_check:
        from gymnasium.utils.env_checker import check_env
        from mario_rl import MarioEnv

        env = MarioEnv(args.level, args.variant)
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()
        print("Gymnasium check_env: passed")


if __name__ == "__main__":
    main()
