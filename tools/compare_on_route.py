"""PPO, QR-DQN, IQN and BTR on one course under the same conditions.

Every arm meets the same simulator, inputs, actions, rewards, discount and starts, and every environment explores by
itself. `--starts route` begins episodes all along a recorded route, as the trainings do whose policies finish retail
courses; `--starts spawn` begins them all at the start of the course. Each run goes on until it has spent both budgets,
so that the arms can be compared at equal controls and at equal training time. Tests from the start of the course, with
held-out waits before the first decision, take no training time. A finished run is kept: the same command goes on.

    python tools/compare_on_route.py OUT --level LEVEL --variant V --route ROUTE --seeds 5 --controls 1e7 --seconds 600
    python tools/compare_on_route.py OUT --report
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

import train_sunshine_secret_pure_rl as sun  # noqa: E402
from mario_rl.accelerated import advantages, clipped_loss  # noqa: E402
from mario_rl.distributional_rl import DistributionalRLLearner  # noqa: E402
from mario_rl.rollout import Progress, eight_way, keep_jump  # noqa: E402

VALUE = ("qrdqn", "iqn", "rainbow", "btr_smg_ds", "btr_official")
ARMS = ("ppo", "qrdqn", "iqn", "btr_smg_ds", "btr_official")
# BTR is an IQN with several changes at once. These arms change one thing, to find which of them matters.
CAUSES = ("iqn:munchausen", "iqn:noisy", "iqn:layer_norm", "btr_smg_ds:shared", "btr_smg_ds:lr=1e-4",
          "btr_smg_ds:lr=1e-4+ratio=2")
REPEAT = 2


def parse_arm(name):
    """`algorithm:change+change` as the algorithm and its changes; `lr` is a rate and `ratio` multiplies the updates."""
    algo, _, rest = name.partition(":")
    changes = {}
    for part in filter(None, rest.split("+")):
        key, given, number = part.partition("=")
        changes[key] = float(number) if given else True
    allowed = {"lr": float}
    if algo in VALUE:
        allowed["ratio"] = float
    if algo == "iqn":
        allowed.update(munchausen=bool, noisy=bool, layer_norm=bool)
    if "btr" in algo or algo == "rainbow" or changes.get("noisy"):
        allowed["shared"] = bool
    if algo not in ("ppo", *VALUE) or any(type(v) is not allowed.get(k) for k, v in changes.items()):
        raise ValueError(f"unknown arm {name}")
    return algo, changes


def n_step(rewards, done, gamma, n):
    """Returns of up to `n` rewards within a chunk [T, N], the discount of what follows and the index of that state."""
    steps = len(rewards)
    total, discount = torch.zeros_like(rewards), torch.ones_like(rewards)
    for k in range(n):
        m = steps - k
        total[:m] += discount[:m] * rewards[k:]
        discount[:m] *= gamma * (~done[k:]).float()
    after = (torch.arange(steps, device=rewards.device) + n).clamp(max=steps)
    return total, discount, after


class Replay:
    """Prioritized replay on the device of the learner, filled a chunk at a time."""

    def __init__(self, capacity, width, device, alpha=0.2):
        self.capacity, self.alpha, self.at, self.size, self.most = int(capacity), alpha, 0, 0, 1.0
        self.data = {
            "obs": torch.zeros(self.capacity, width, device=device),
            "next_obs": torch.zeros(self.capacity, width, device=device),
            "actions": torch.zeros(self.capacity, dtype=torch.long, device=device),
            "rewards": torch.zeros(self.capacity, device=device),
            "discount": torch.zeros(self.capacity, device=device)}
        self.weight = torch.zeros(self.capacity, dtype=torch.float64, device=device)

    def add(self, **rows):
        count = len(rows["obs"])
        to = (self.at + torch.arange(count, device=self.weight.device)) % self.capacity
        for name, values in rows.items():
            self.data[name][to] = values
        self.weight[to] = self.most ** self.alpha
        self.at, self.size = (self.at + count) % self.capacity, min(self.capacity, self.size + count)

    def sample(self, count, beta):
        edges = self.weight[:self.size].cumsum(0)
        u = (torch.arange(count, device=edges.device) + torch.rand(count, device=edges.device)) / count
        index = torch.searchsorted(edges, u.double() * edges[-1], right=True).clamp(max=self.size - 1)
        share = (self.size * self.weight[index] / edges[-1]).pow(-beta)
        batch = {name: values[index] for name, values in self.data.items()}
        return {**batch, "idx": index, "weights": (share / share.max()).float()}

    def priorities(self, index, errors):
        errors = torch.as_tensor(errors, device=self.weight.device).double().clamp(min=1e-6)
        self.weight[index] = errors.pow(self.alpha)
        self.most = max(self.most, float(errors.max()))


class Ppo:
    chunk, envs = 32, 2048

    def __init__(self, actions, args, device, lr=None):
        self.net = sun.Policy(sun.FEATURE_DIM, actions, args.hidden).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr or args.lr, eps=1e-5)
        self.gamma, self.epochs, self.minibatch, self.updates = args.gamma, 3, 8192, 0

    @torch.no_grad()
    def act(self, x, greedy=False):
        logits = self.net(x)[0]
        return logits.argmax(1) if greedy else torch.distributions.Categorical(logits=logits).sample()

    def learn(self, x, actions, rewards, done, valid):
        with torch.no_grad():
            logits, values = self.net(x.flatten(0, 1))
            logits, values = logits.view(*x.shape[:2], -1), values.view(x.shape[:2])
            logp = logits[:-1].log_softmax(-1).gather(2, actions[..., None]).squeeze(2)
            adv, targets = advantages(rewards, values[:-1], values[-1], done, self.gamma, 0.95)
        keep = valid.flatten().nonzero().squeeze(1)
        flat = [v.flatten(0, 1)[keep] for v in (x[:-1], actions, logp, adv, targets)]
        for _ in range(self.epochs):
            for pick in torch.randperm(len(keep), device=x.device).split(self.minibatch):
                obs, act, old, gain, target = (v[pick] for v in flat)
                loss = clipped_loss(*self.net(obs), act, old, gain, target, 0.2, 0.003)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                self.updates += 1
        self.net.update_stats(flat[0])


class Value:
    chunk, envs = 16, 512

    def __init__(self, algo, actions, args, device, shared=False, lr=None, ratio=1.0, **parts):
        self.learner = DistributionalRLLearner(algo, sun.FEATURE_DIM, actions, args.hidden, lr or args.lr, args.gamma,
                                               device, **parts)
        # The network of IQN is that of BTR without noisy layers, so its class does not tell which one explores by noise.
        self.net, self.noisy, self.shared = self.learner.net, algo not in ("qrdqn", "iqn") or bool(parts.get("noisy")), shared
        # Running statistics of the inputs, in the same units as those of PPO.
        self.scale = sun.Policy(sun.FEATURE_DIM, 1, 1).to(device)
        self.replay, self.batch, self.ratio = Replay(args.replay, sun.FEATURE_DIM, device), 256, ratio * args.replay_ratio
        self.gamma, self.actions, self.owed, self.updates, self.warm = args.gamma, actions, 0.0, 0, args.warmup

    def inputs(self, x):
        return ((x - self.scale.mean) / (self.scale.var + 1e-6).sqrt()).clamp(-10, 10)

    @torch.no_grad()
    def act(self, x, greedy=False):
        if self.noisy and not greedy:
            self.net.resample_noise(None if self.shared else len(x))
        best = self.learner.q_values(self.inputs(x), eval_mode=greedy).argmax(1)
        if greedy or self.noisy:
            return best
        # One rate for each environment, from 0.4 to 0.0007 (Horgan et al. 2018), needs no schedule.
        rate = 0.4 ** (1 + 7 * torch.arange(len(x), device=x.device) / max(1, len(x) - 1))
        return torch.where(torch.rand_like(rate) < rate, torch.randint_like(best, self.actions), best)

    def learn(self, x, actions, rewards, done, valid):
        total, discount, after = n_step(rewards, done, self.gamma, 3)
        keep = valid.flatten().nonzero().squeeze(1)
        rows = {"obs": x[:-1], "next_obs": x[after], "actions": actions, "rewards": total, "discount": discount}
        rows = {name: v.flatten(0, 1)[keep] for name, v in rows.items()}
        self.scale.update_stats(rows["obs"])
        self.replay.add(**rows)
        if self.replay.size < self.warm:
            return
        self.owed += self.ratio * len(keep) / self.batch
        while self.owed >= 1:
            batch = self.replay.sample(self.batch, 0.4)
            index = batch.pop("idx")
            batch["obs"], batch["next_obs"] = self.inputs(batch["obs"]), self.inputs(batch["next_obs"])
            _, errors = self.learner.update(batch)
            self.replay.priorities(index, errors)
            self.owed -= 1
            self.updates += 1


class Player:
    """Environments and what lies between them and a learner: inputs, actions, a slanted stick of eight directions."""

    def __init__(self, args, n, seed, device):
        from mario_rl.host import HostBatchEnv
        self.env = HostBatchEnv(args.level, n, args.variant, seed, library=args.library, device=device)
        self.env.reset(seed)
        first, held = sun.action_tables(hold_jump=True)
        first[:, 4], first[:, 5] = first[:, 5].copy(), 0.0  # Sunshine's dive is the spin of Galaxy
        self.first, self.held = (torch.as_tensor(v, device=self.env.device) for v in (first, held))
        self.features, self.n = sun.Featurizer(n, args.max_steps), n
        self.pressed = torch.zeros(n, dtype=torch.bool, device=self.env.device)
        self.error = torch.zeros(n, 2, device=self.env.device)
        self.yaw = torch.rand(n, device=self.env.device) * 2 * math.pi

    def inputs(self):
        return self.features.from_tensors(self.env.observations, self.env.sense_body(sun.RAYS, 12.0)).clone()

    def step(self, action, seed):
        first, held = self.first[action], self.held[action]
        keep = keep_jump(self.pressed, self.env.observations)
        first[keep, 2], held[keep, 2] = 1, 1
        self.pressed = held[:, 2] > 0.5
        for control in (first, held):
            eight_way(control, self.error, torch.cos(self.yaw), torch.sin(self.yaw))
        return self.env.step_autoreset(first[:, :5], held[:, :5], REPEAT, seed)


def judge(learner, args, starts, seed, greedy, device):
    """From the start of the course: how much of the route each try covers and whether it finishes. And `stretches`: the
    share of tries, begun evenly along the route, that pass the next 300 controls of it. Early in a training hardly
    any policy leaves the start of the course, but they already differ in these."""
    from mario_rl.route_training import RouteProgress
    n, route = args.episodes, starts.progress
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    player = Player(args, n, seed, device)
    try:
        place = RouteProgress(route.places.tolist(), n, device, radius=args.radius, ahead=args.ahead)
        wait = torch.randint(0, args.wait + 1, (n,), device=device)
        live, won = torch.ones(n, dtype=torch.bool, device=device), torch.zeros(n, dtype=torch.bool, device=device)
        reach, still = torch.zeros(n, dtype=torch.long, device=device), torch.zeros(n, device=device)
        for step in range(args.cap):
            action = learner.act(player.inputs(), greedy)
            idle = (player.first == 0).all(1).nonzero()[0, 0]
            _, _, term, trunc, success, last = player.step(torch.where(step < wait, idle, action), seed + step)
            ended = term | trunc
            place.step(last, ended)
            now = torch.where(ended, place.final, place.at)
            still = torch.where(now > reach, 0, still + 1)
            reach = torch.where(live, now, reach)
            won |= live & success & term
            live &= ~ended & (still < args.stall)
            if not live.any():
                break
        share = torch.where(won, 1.0, reach / max(1, len(route.places) - 1))
        chosen = [i * len(starts.anchors) // n for i in range(n)]
        player.env.restore_many({i: starts.anchors[a] for i, a in enumerate(chosen)})
        player.pressed.zero_()
        place.at.copy_(torch.tensor([starts.anchor_place[a] for a in chosen], device=device))
        target = torch.tensor([starts.anchor_target[a] for a in chosen], device=device)
        live, passed = torch.ones_like(live), torch.zeros_like(live)
        for step in range(args.stall):
            _, _, term, trunc, success, last = player.step(learner.act(player.inputs(), greedy), seed + step)
            ended = term | trunc
            place.step(last, ended)
            now = torch.where(ended, place.final, place.at)
            passed |= live & (((now >= target) & ~term) | (success & term))
            live &= ~ended & ~passed
            if not live.any():
                break
        return dict(reach=round(float(share.mean()), 4), wins=round(float(won.float().mean()), 4),
                    stretches=round(float(passed.float().mean()), 4))
    finally:
        player.env.close()
        torch.random.set_rng_state(state)


def run(arm, seed, args, device):
    from mario_rl.route_training import RouteStarts
    algo, changes = parse_arm(arm)
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = args.envs or (Ppo if algo == "ppo" else Value).envs
    player = Player(args, n, seed, device)
    env, actions = player.env, len(player.first)
    learner = Ppo(actions, args, device, **changes) if algo == "ppo" else Value(algo, actions, args, device, **changes)
    chunk = learner.chunk
    route = RouteStarts(env, args.route, num_anchors=args.anchors, standing=3, seed=seed, ahead=args.ahead,
                        radius=args.radius, stray_m=args.stray, stall_decisions=args.stall, pay=args.pay,
                        spawn_share=1.0 if args.starts == "spawn" else 0.2)
    route.begin(seed)
    progress = Progress(env.observations, torch.tensor(args.goal, device=device))
    progress.route, progress.death_cost = route.progress, 4.0
    controls, spent, curve, train_wins = 0, 0.0, [], 0
    marks = [k / args.tests for k in range(1, args.tests + 1)]
    due_controls, due_seconds = list(marks), list(marks)
    while controls < args.controls or spent < args.seconds:
        began = time.perf_counter()
        x, act, rew, done, wins = [], [], [], [], []
        for step in range(chunk):
            x.append(player.inputs())
            act.append(learner.act(x[-1]))
            nxt, reward, term, trunc, success, last = player.step(act[-1], seed * 1_000_003 + controls + step * n)
            shaped, ended, won = progress.step(nxt, reward, term, trunc, success, last)
            player.pressed &= ~ended
            rew.append(shaped), done.append(ended.clone()), wins.append(won)
        x.append(player.inputs())
        rew, done, wins = torch.stack(rew), torch.stack(done), torch.stack(wins)
        # What an environment does between the end of an episode and that of the chunk belongs to no episode.
        valid = torch.cat((torch.ones_like(done[:1]), done[:-1].cumsum(0) == 0))
        again = route.after_rollout(done, wins & valid, rew, seed + controls)
        progress.best.copy_(torch.where(again, progress.distance(env.observations), progress.best))
        progress.health.copy_((env.observations[:, 13] * 8).round())
        player.pressed &= ~again
        learner.learn(torch.stack(x), torch.stack(act), rew * args.reward_scale, done, valid)
        controls += chunk * n * REPEAT
        train_wins += int((wins & valid).sum())
        if device.type == "cuda":
            torch.cuda.synchronize()
        spent += time.perf_counter() - began
        test = False
        while due_controls and controls >= due_controls[0] * args.controls:
            due_controls.pop(0)
            test = True
        while due_seconds and spent >= due_seconds[0] * args.seconds:
            due_seconds.pop(0)
            test = True
        if test:
            scores = {mode: judge(learner, args, route, 90_000 + seed, mode == "greedy", device)
                      for mode in ("greedy", "sampled")}
            curve.append(dict(controls=controls, seconds=round(spent, 2), updates=learner.updates,
                              train_wins=train_wins, **scores))
            print(json.dumps(dict(arm=arm, seed=seed, **curve[-1])), flush=True)
    env.close()
    return dict(arm=arm, seed=seed, envs=n, controls=controls, seconds=round(spent, 2),
                controls_per_second=round(controls / spent), parameters=sum(p.numel() for p in learner.net.parameters()),
                curve=curve), learner.net


def value_at(curve, axis, limit, score):
    """The latest test within a budget, or nothing."""
    inside = [row for row in curve if row[axis] <= limit * 1.02]
    return score(inside[-1]) if inside else 0.0


def interval(values, seed=0):
    """Mean over the seeds and its 95% bootstrap interval."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(seed).integers(0, len(v), (4000, len(v)))].mean(1)
    return [round(float(v.mean()), 4), *(round(float(q), 4) for q in np.percentile(means, (2.5, 97.5)))]


def report(folder):
    setup = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    rows = {}
    for file in sorted(folder.glob("run_*.json")):
        row = json.loads(file.read_text(encoding="utf-8"))
        rows.setdefault(row["arm"], []).append(row)
    result = {}
    for arm, runs in rows.items():
        out = dict(seeds=[r["seed"] for r in runs],
                   controls_per_second=round(float(np.mean([r["controls_per_second"] for r in runs]))))
        for axis, limit in (("controls", setup["controls"]), ("seconds", setup["seconds"])):
            for mode in ("greedy", "sampled"):
                for what in ("stretches", "reach", "wins"):
                    out[f"{what}_{mode}_at_equal_{axis}"] = interval(
                        [value_at(r["curve"], axis, limit, lambda t: t[mode][what]) for r in runs])
        result[arm] = out
    return dict(setup=setup, arms=result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--report", action="store_true", help="only summarize the runs of OUT")
    p.add_argument("--level", type=Path)
    p.add_argument("--variant", default="")
    p.add_argument("--route", type=Path)
    p.add_argument("--library")
    p.add_argument("--arms", nargs="+", default=list(ARMS), help="algorithm:change+change; `causes` stands for the arms that change one thing")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--starts", choices=("route", "spawn"), default="route")
    p.add_argument("--controls", type=float, default=1e7)
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--tests", type=int, default=8, help="tests along each budget")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--wait", type=int, default=30, help="most decisions that a test waits before it begins")
    p.add_argument("--cap", type=int, default=2500, help="decisions of a test")
    p.add_argument("--envs", type=int, default=0, help="0: 2,048 for PPO and 512 for the others")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--reward-scale", type=float, default=0.125)
    p.add_argument("--replay", type=int, default=300_000)
    p.add_argument("--replay-ratio", type=float, default=1.0, help="how often each transition is learned from")
    p.add_argument("--warmup", type=int, default=20_000)
    p.add_argument("--anchors", type=int, default=60)
    p.add_argument("--ahead", type=int, default=16)
    p.add_argument("--radius", type=float, default=2.0)
    p.add_argument("--stray", type=float, default=15.0)
    p.add_argument("--stall", type=int, default=300)
    p.add_argument("--pay", type=float, default=0.2)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    if args.report:
        print(json.dumps(report(args.out), indent=1))
        return 0
    if not args.level or not args.route:
        p.error("a comparison needs --level and --route")
    args.arms = [arm for name in args.arms for arm in (CAUSES if name == "causes" else (name,))]
    for arm in args.arms:
        try:
            parse_arm(arm)
        except ValueError as error:
            p.error(str(error))
    sun.MASK, sun.MASK_CLOCK, sun.AIR_CROUCH_MASK = False, True, False
    device = torch.device(args.device, 0) if args.device == "cuda" else torch.device(args.device)
    level = json.loads(args.level.read_text(encoding="utf-8"))
    args.max_steps = level.get("max_steps", 18000)
    args.goal = goal_of(args)
    args.out.mkdir(parents=True, exist_ok=True)
    setup = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("out", "report", "arms", "seeds")}
    file = args.out / "setup.json"
    if file.exists() and json.loads(file.read_text(encoding="utf-8")) != setup:
        raise SystemExit(f"{file} was written with other options: runs that differ cannot be compared")
    file.write_text(json.dumps(setup, indent=1), encoding="utf-8")
    # Seed by seed, so that a comparison that is stopped early has the same number of runs of every arm.
    for seed in range(args.seeds):
        for arm in args.arms:
            done = args.out / f"run_{arm.replace(':', '-')}_{seed}.json"
            if done.exists():
                continue
            row, net = run(arm, seed, args, device)
            torch.save(net.state_dict(), done.with_suffix(".pt"))
            done.write_text(json.dumps(row), encoding="utf-8")
    (args.out / "report.json").write_text(json.dumps(report(args.out), indent=1), encoding="utf-8")
    return 0


def goal_of(args):
    """The place of the star: where the route ends."""
    from mario_rl.route_training import route_parts
    from mario_rl.env import BatchEnv
    seed, controls, _, last, start = route_parts(args.route)[-1]
    env = BatchEnv(args.level, variant=args.variant, num_envs=1, library=args.library)
    try:
        env.reset(seed=seed)
        if start is not None:
            env.follow(np.asarray(start), np.zeros(3), False)
        for step in range(last - 1):
            env.step(controls[step][None])
        return [float(v) for v in env.observations[0, :3] * 50.0]
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
