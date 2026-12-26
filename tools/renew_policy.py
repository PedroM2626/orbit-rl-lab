"""Teach a network with fresh weights to play like a trained one, on the CPU.

The Tanh units of a policy trained for hundreds of millions of controls saturate: its weights only grow, little gradient
passes through them and it may stop learning. This tool keeps what the network does and renews how it does it. A fresh
network of the same shape learns the action probabilities and the values of the old one over the states of a route, half
of the time in the states that the fresh one reaches itself. The result is a checkpoint for `--init-policy`, so that the
training can be compared from both networks with every option the same (Igl et al. 2021, "Transient non-stationarity").

    python tools/renew_policy.py OLD.pt NEW.pt --level LEVEL --variant V --route ROUTE
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]

import train_sunshine_secret_pure_rl as sun  # noqa: E402
from mario_rl.rollout import eight_way, keep_jump  # noqa: E402


def fresh_like(old, seed=0):
    """A new policy of the shape of `old` that reads its inputs in the same units."""
    torch.manual_seed(seed)
    new = sun.Policy(old.mean.numel(), old.policy.out_features, old.policy.in_features)
    with torch.no_grad():
        for name in ("mean", "var", "count"):
            getattr(new, name).copy_(getattr(old, name))
    return new


@torch.no_grad()
def saturated(model, x):
    """Per layer, the share of activations beyond 0.98, where a Tanh passes less than 4% of the gradient."""
    h, shares = ((x - model.mean) / (model.var + 1e-6).sqrt()).clamp(-10, 10), []
    for layer in model.body:
        h = layer(h)
        if isinstance(layer, torch.nn.Tanh):
            shares.append(round(float((h.abs() > 0.98).float().mean()), 3))
    return shares


def distil_loss(new, x, logits, values, spread):
    mine, worth = new(x)
    old = F.log_softmax(logits, 1)
    kl = (old.exp() * (old - F.log_softmax(mine, 1))).sum(1).mean()
    return kl, F.mse_loss(worth / spread, values / spread)


class Course:
    """The states that a policy meets from the starts of a route, with the stick of the training."""

    def __init__(self, args, saved):
        from mario_rl.host import HostBatchEnv
        from mario_rl.route_training import RouteStarts
        options = saved.get("args", {})
        self.starts, self.holds = torch.as_tensor(saved["actions"]), torch.as_tensor(saved["held_actions"])
        self.stick, self.across = bool(options.get("eight_way_stick")), options.get("stick_across")
        self.jump = bool(options.get("hold_jump"))
        n = self.n = args.envs
        self.env = HostBatchEnv(args.level, n, args.variant, args.seed, device="cpu")
        self.env.reset(args.seed)
        self.route = RouteStarts(self.env, args.route, num_anchors=400, standing=3, turned=2, seed=args.seed,
                                 spawn_share=0.1, ahead=400, radius=5.0)
        self.features = sun.Featurizer(n, json.loads(Path(args.level).read_text(encoding="utf-8")).get("max_steps", 18000))
        self.turn = 0

    @torch.no_grad()
    def play(self, choose, decisions):
        """Yield the inputs of `decisions` decisions; `choose(inputs)` gives the actions. Also counts hits and places."""
        env, n = self.env, self.n
        self.turn += 1
        self.route.begin(1000 * self.turn)
        began, pressed = self.route.progress.at.clone(), torch.zeros(n, dtype=torch.bool)
        error, live = torch.zeros(n, 2), torch.ones(n, dtype=torch.bool)
        yaw = torch.rand(n) * 2 * math.pi
        self.hits, self.deaths, self.gain = torch.zeros(n), torch.zeros(n, dtype=torch.bool), torch.zeros(n)
        for step in range(decisions):
            seen = env.observations.clone()
            x = self.features.from_tensors(seen, env.sense_body(sun.RAYS, 12.0)).clone()
            yield x
            a = choose(x)
            first, held = self.starts[a].clone(), self.holds[a].clone()
            if self.jump:
                keep = keep_jump(pressed, seen)
                first[keep, 2], held[keep, 2] = 1, 1
            pressed = held[:, 2] > 0.5
            if self.stick:
                across = torch.where(seen[:, 12] > 0.5, self.across, 1.0) if self.across else None
                for control in (first, held):
                    eight_way(control, error, torch.cos(yaw), torch.sin(yaw), across)
            _, _, term, trunc, win, last = env.step_autoreset(first[:, :5], held[:, :5], 2, 7 * step + self.turn)
            ended = term | trunc
            hurt = (seen[:, 13] - last[:, 13]) > 1e-3
            self.hits += (hurt & live).float()
            self.route.progress.step(last, torch.zeros_like(ended))
            self.gain = torch.where(live, (self.route.progress.at - began).float(), self.gain)
            self.deaths |= term & ~win & live
            live &= ~ended
            pressed &= ~ended


def sampled(model):
    return lambda x: torch.distributions.Categorical(logits=model(x)[0]).sample()


def judge(course, model, rounds, decisions):
    """Metres gained, hits and deaths per try from the starts of the route, sampling the actions."""
    gain, hits, deaths = [], [], []
    for _ in range(rounds):
        for _ in course.play(sampled(model), decisions):
            pass
        gain.append(course.gain), hits.append(course.hits), deaths.append(course.deaths.float())
    out = {}
    for name, values in (("places", gain), ("hits", hits), ("deaths", deaths)):
        v = torch.cat(values)
        out[name] = [round(float(v.mean()), 3), round(float(v.std() / math.sqrt(len(v))), 3)]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--level", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=12, help="times that states are gathered and learned")
    parser.add_argument("--decisions", type=int, default=160, help="decisions per round and environment")
    parser.add_argument("--updates", type=int, default=250, help="gradient updates per round")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--judge-rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.new.exists():
        raise SystemExit(f"{args.new} exists")
    torch.set_num_threads(args.threads)
    saved = torch.load(args.old, map_location="cpu", weights_only=False)
    sun.MASK, sun.MASK_CLOCK = bool(saved.get("mask_obs")), bool(saved.get("mask_clock"))
    weights = saved["model"]
    old = sun.Policy(weights["body.0.weight"].shape[1], weights["policy.weight"].shape[0], weights["policy.weight"].shape[1])
    old.load_state_dict(weights)
    old.eval()
    new = fresh_like(old, args.seed)
    course, began = Course(args, saved), time.time()
    optimizer = torch.optim.Adam(new.parameters(), lr=args.learning_rate, eps=1e-5)
    total, inputs, targets, worths = args.rounds * args.updates, [], [], []
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: max(0.03, 1 - i / total))
    for turn in range(args.rounds):
        def choose(x, turn=turn):
            theirs, ours = sampled(old)(x), sampled(new)(x)
            return torch.where(torch.arange(len(x)) < len(x) * (0 if turn == 0 else 0.5), ours, theirs)
        for x in course.play(choose, args.decisions):
            with torch.no_grad():
                logits, values = old(x)
            inputs.append(x), targets.append(logits), worths.append(values)
        x, y, v = torch.cat(inputs), torch.cat(targets), torch.cat(worths)
        spread = v.std() + 1e-6
        for _ in range(args.updates):
            pick = torch.randint(0, len(x), (args.batch,))
            kl, worth = distil_loss(new, x[pick], y[pick], v[pick], spread)
            optimizer.zero_grad(set_to_none=True)
            (kl + 0.5 * worth).backward()
            torch.nn.utils.clip_grad_norm_(new.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        print(json.dumps(dict(round=turn + 1, states=len(x), kl=round(float(kl), 4), value_error=round(float(worth), 4),
                              seconds=round(time.time() - began))), flush=True)
    sample = x[torch.randint(0, len(x), (4096,))]
    result = dict(saturated_old=saturated(old, sample), saturated_new=saturated(new, sample))
    for name, model in (("old", old), ("new", new)):
        course.route.rng.seed(99)
        torch.manual_seed(99)
        result[name] = judge(course, model, args.judge_rounds, args.decisions)
    print(json.dumps(result), flush=True)
    keep = {k: v for k, v in saved.items() if k in ("args", "repeat", "actions", "held_actions", "mask_obs", "mask_clock",
                                                    "air_crouch_mask", "level_sha256")}
    args.new.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**keep, "model": new.state_dict(), "renewed_from": str(args.old), "renewal": result}, args.new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
