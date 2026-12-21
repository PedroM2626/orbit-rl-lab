"""Run visual TTC agents directly in DeSmuME from mario64ds-rl."""
import argparse
import json
from pathlib import Path
import sys


class WallKick:
    """Jump from the middle ledge, release B on approach and kick on contact."""
    def __init__(self):
        self.phase = "approach"
        self.age = 0

    def steer(self, position, action):
        x, y, z = position
        if not (-2010 < x < -1890 and 1490 < y < 2240 and -320 < z < 210):
            self.phase = "approach"
            return action
        if self.phase == "approach":
            if abs(y - 1530) > 2:
                return action
            if z < -176:
                self.phase = "back"
            elif x > -1970 or z > -155:
                return 2
            else:
                self.phase, self.age = "jump", 0
        if self.phase == "back":
            if z < 10:
                return 6
            self.phase = "approach"
            return 2
        self.age += 1
        if self.phase == "jump":
            if self.age <= 2:
                return 9
            if self.age > 4 and z <= -190 and y > 1600:
                self.phase = "kick"
            elif self.age <= 8:
                return 2
            else:
                self.phase = "back"
                return 6
        if self.age > 16 or y >= 2210:
            self.phase = "approach"
            return action
        return 9


class Recovery:
    """Use current height as well as route progress, which never decreases."""
    def __init__(self, transfer):
        self.transfer = transfer
        self.mode = "lower"
        self.recoveries = 0

    def update(self, best, y):
        if self.mode != "lower" and y < 600:
            self.mode = "lower"
            self.recoveries += 1
        elif self.mode == "specialist" and y < 4500:
            self.mode = "main"
            self.recoveries += 1
        elif best >= 340 and y > 5400:
            self.mode = "specialist"
        elif best >= self.transfer and y >= 1200:
            self.mode = "main"
        return self.mode


def opening_policy(source, until=24):
    """Match motion histories to actions. Fall back to vision away from known poses."""
    from collections import deque
    import numpy as np
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if not rows or not rows[-1]["complete"]:
        raise ValueError("Expected a completed visual policy trace")
    stop = next((i for i, r in enumerate(rows) if r["waypoint"] >= until + 1), None)
    if stop is None:
        raise ValueError("The training trace ends before the requested handover")
    positions = np.asarray([[1470., -4710., 128.]] + [r["position"] for r in rows[:stop]])
    actions = [r["action"] for r in rows[:stop+1]]
    if until == 24:
        # Short approach tested with position and velocity only.
        velocity = np.diff(positions, axis=0, prepend=positions[:1])
        previous = positions[0]

        def short_approach(position):
            nonlocal previous
            delta = np.subtract(position, previous)
            previous = position
            cost = np.sum((positions-position)**2 + 4*(velocity-delta)**2, axis=1)
            return actions[int(np.argmin(cost))]

        return short_approach
    lags = np.array([0, 1, 3, 8, 16, 24])
    history = deque([positions[0]] * 25, maxlen=25)
    weights = np.array([1., .7, .4, .18, .08, .04])[:, None]
    def features(window):
        return np.concatenate([window * weights, 2 * (window[..., :1, :] - window[..., 1:2, :])], axis=-2)
    bank = features(positions[np.maximum(0, np.arange(len(positions))[:, None] - lags)])

    def nearest(position):
        history.append(position)
        current = features(np.asarray(history)[-1-lags])
        cost = np.sum((bank-current)**2, axis=(1, 2))
        index = int(np.argmin(cost))
        return actions[index] if cost[index] < 100**2 else None
    return nearest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--delay", type=int, default=0, help="Neutral decisions before policy control")
    parser.add_argument("--adaptive", action="store_true", help="Use the timing-trained network on the lower clock")
    parser.add_argument("--sync", action="store_true", help="Align short late starts and wait on the middle landing")
    parser.add_argument("--transfer", type=int, default=201, help="First waypoint for S9 after the lower clock")
    parser.add_argument("--stall-limit", type=int, default=0, help="End a trial after this many decisions without progress")
    parser.add_argument("--opening", type=Path, help="Learn the opening from a successful visual run")
    parser.add_argument("--handover", type=int, default=24, choices=range(1, 368), metavar="WAYPOINT")
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay must be nonnegative")
    if args.stall_limit < 0 or not 1 <= args.transfer < 340:
        parser.error("Invalid stall limit or transfer waypoint")
    if args.sync and not args.adaptive:
        parser.error("--sync requires --adaptive")
    delay = max(21, args.delay) if args.sync else args.delay
    sys.path.insert(0, str(Path.cwd()))
    import cv2
    import numpy as np
    import torch
    from scripts.eval_ttc_composite import fresh_stack, load_agent
    from scripts.train_btr import ref_env_kwargs
    from src.env import Mario64DSEnv
    from src.envs import rom_path, savestate_path
    from src.route import Route

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    route = Route.load("config/routes/ttc_human_v1.json")
    specialist, ns = load_agent("models/btr_ttc_spec3/final.pt")
    agent, nm = load_agent("models/btr_ttc_s9/step_750000.pt")
    main_agent = agent
    if args.adaptive:
        from src.btr import BTRAgent, checkpoint_actions, checkpoint_layernorm
        path = "models/btr_ttc_plasticity_noop/step_18250005.pt"
        agent = BTRAgent(checkpoint_actions(path), device="cpu", use_layernorm=checkpoint_layernorm(path))
        agent.load(path)
        agents = dict(lower=agent, main=main_agent, specialist=specialist)
        recovery = Recovery(args.transfer)
        wall = WallKick()
    actions = {10: "ref10", 13: "ref13"}[max(ns, nm)]
    args.out.mkdir(parents=True, exist_ok=False)
    env = Mario64DSEnv(rom_path=rom_path(), state_path=savestate_path("ds8"),
                       max_steps=3000 + delay, track_id="ds8", **ref_env_kwargs("ds8", action_set=actions))
    try:
        obs, _ = env.reset()
        initial = int(env.ram.get_course_id())
        for _ in range(delay):
            obs, _, done, truncated, _ = env.step([0] * env.frameskip)
            if done or truncated:
                raise RuntimeError("Episode ended during neutral delay")
        stack = fresh_stack(obs)
        opening = opening_policy(args.opening, args.handover) if args.opening else None
        best = 0
        last_progress = 0
        with (args.out / "trace.jsonl").open("w") as stream:
            for step in range(1, 3001):
                action = int(agent.act(np.stack(list(stack))[None], noisy=False, fixed_taus=args.adaptive)[0])
                hint = opening(env.ram.get_pos_3d().copy()) if opening and best < args.handover else None
                guided = hint is not None
                if guided:
                    action = hint
                if args.sync and best >= 196 and step + delay < 900:
                    x, y, z = env.ram.get_pos_3d()
                    if -2000 <= x <= -1700 and abs(y-1530) < 1 and 0 <= z <= 210:
                        action = 0
                if args.sync and 196 <= best < 210 and step + delay >= 900:
                    action = wall.steer(env.ram.get_pos_3d(), action)
                obs, _, done, truncated, info = env.step(action)
                stack.append(obs[:, :, 0])
                progress = route.passed(0, float(info.get("route_progress") or 0))
                if progress > best:
                    best, last_progress = progress, step
                course = int(env.ram.get_course_id())
                row = dict(step=step, delay=delay, requested_delay=args.delay, seed=args.seed, guided=guided,
                           position=list(map(float, env.ram.get_pos_3d())), action=action,
                           masks=list(map(int, env.last_frame_masks)), specialist=agent is specialist,
                           waypoint=int(best), course=course, complete=bool(info["star_collected"] and course != initial))
                if args.adaptive:
                    row.update(controller=recovery.mode, recoveries=recovery.recoveries)
                print(json.dumps(row), file=stream)
                if step % 100 == 0 or done or truncated:
                    print(row, flush=True)
                    stream.flush()
                if args.adaptive:
                    mode = recovery.update(best, row["position"][1])
                    if mode == "specialist" and agent is not specialist:
                        stack = fresh_stack(obs)
                    agent = agents[mode]
                elif best >= 340 and agent is not specialist:
                    agent, stack = specialist, fresh_stack(obs)
                if best >= 365 and step % 10 == 0:
                    cv2.imwrite(str(args.out / f"{step}.png"), cv2.cvtColor(env.get_screen_rgb(), cv2.COLOR_RGB2BGR))
                if done or truncated or (args.stall_limit and step-last_progress >= args.stall_limit):
                    break
        if not row["complete"]:
            raise SystemExit(1)
    finally:
        env.close()


if __name__ == "__main__":
    main()


