"""Device-resident PPO from spawn, with vector observations or a native camera.

Run tools/build.ps1 -Gpu first. See docs/GPU.md for comparisons and limits.
"""
import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "examples")]
from mario_rl.accelerated import Actor, FrameHistory, GraphCall, Pauses, Wander, advantages, change_value_units, select_trial
from mario_rl.action_heads import ActionHeadPolicy, compute_gae_truncated, controls_to_held
from mario_rl.env import NativeError
from mario_rl.rollout import NativeRollout, Progress, crouch_masked_in_air
from mario_rl.route_training import lesson_choices
from mario_rl.training_state import SETTINGS, read_state, restore_training, save_training
from mario_rl.gpu import GpuBatchEnv, default_library
from mario_rl.gpu_explore import GpuExplorationArchive, GpuReverseCurriculum
from mario_rl.wrappers import action_table
from train_ppo_pixels import PixelPolicy
import train_sunshine_secret_pure_rl as sun


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=Path, default=ROOT / "levels/avatar_mario64_lab.json")
    p.add_argument("--variant", default="")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--graphs", action="store_true", help="capture policy, advantage and backward kernels")
    p.add_argument("--compile", choices=["off", "aot_eager", "inductor"], default="off")
    p.add_argument("--pixels", action="store_true", help="native camera instead of Sunshine vector features")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--stack", type=int, default=4)
    p.add_argument("--rgb", action="store_true")
    p.add_argument("--rnd", action="store_true", help="Sunshine vector novelty and intrinsic critic")
    p.add_argument("--overlap", action="store_true", help="fit the RND networks during the following rollout")
    p.add_argument("--hold-jump", action="store_true")
    p.add_argument("--jump-hold", action="store_true",
                   help="native rollout: a pressed jump stays down while the character rises, for the games that cut a "
                        "jump when the button is let go")
    p.add_argument("--mask-obs", action="store_true", help="zero non-RAM simulator slots (14:17, 24:64) for live Dolphin transfer")
    p.add_argument("--mask-counters", action="store_true",
                   help="zero the coin and star counters (14:17). With starts from a recorded route they give away the "
                        "place, and a policy that relies on them is lost when it arrives with another number of coins")
    p.add_argument("--mask-clock", action="store_true", help="zero episode-clock (slot 17) and sin/cos time-phase tail so policies rely on geometry/raycast rather than fixed spawn phase")
    p.add_argument("--obs-noise", type=float, default=0.0, help="RAM-calibrated position/velocity observation noise scale inside NativeRollout CUDA graphs")
    p.add_argument("--yaw-dr-deg", type=float, default=0.0, help="per-env stick yaw domain randomization (+/- deg) inside NativeRollout CUDA graphs")
    p.add_argument("--action-slip", type=float, default=0.0,
                   help="share of decisions in which the last action goes on instead of the chosen one, inside "
                        "NativeRollout CUDA graphs")
    p.add_argument("--learning-rate", type=float, default=None,
                   help="of the policy; by default 2.5e-4 from pixels and 3e-4 from the state")
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the policy's entropy in the loss")
    p.add_argument("--spin-actions", action="store_true",
                   help="replace the Sunshine dives of the action table by Galaxy spins")
    p.add_argument("--standing-anchors", type=int, nargs="?", const=3, default=0, metavar="CONTROLS",
                   help="take route anchors only after this many controls on the ground, not in the middle of a fall")
    p.add_argument("--eight-way-stick", action="store_true",
                   help="pass the stick through the eight key directions of a randomly turned camera, as the retail games get it")
    p.add_argument("--camera-yaw-deg", type=float, metavar="DEGREES",
                   help="with --eight-way-stick, a camera that keeps this heading instead of a random one, "
                        "as in a level whose camera never turns (Twisty Trials: 0)")
    p.add_argument("--stick-across", type=float, metavar="SHARE",
                   help="with --eight-way-stick, the share of the side of a slanted stick that a run keeps, for levels "
                        "without galaxy_foot.view (Super Mario Galaxy: 0.862)")
    p.add_argument("--galaxy-air-dr", type=float, default=0.0, help="per-run spread (0 to 1) of the uncertain Galaxy air measurements: coast, ledge, spin_wall and fall_entry (sim-to-real physics DR)")
    p.add_argument("--galaxy-stray", type=float, default=0.0, metavar="SCALE",
                   help="small random shifts and changes of speed on every control; 1 is about how far the simulator "
                        "strays from recorded runs of Super Mario Galaxy")
    p.add_argument("--phase-dr-s", type=float, default=0.0, help="uniform random initial moving-platform phase window in seconds on GPU env resets (sim-to-real phase DR)")
    p.add_argument(
        "--action-head",
        choices=["flat", "factorized", "hierarchical"],
        default="flat",
        help="vector action head: flat (default), factorized MultiDiscrete([9,2,2,2]), or hierarchical (7x9)",
    )
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--auto-batch", type=int, nargs="*", metavar="N",
                   help="probe environment counts, or choose a range for the current observation mode")
    p.add_argument("--budget-mib", type=int, help="upper limit on estimated working memory of a probe")
    p.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--native-rollout", action="store_true", help="queue vector decisions in Rust with graph replays")
    p.add_argument("--curriculum", action="store_true", help="gradually unlock grounded distance milestones")
    p.add_argument("--explore-cpu-replay", action="store_true", help="replay --explore-route on the CPU side of the same library and upload each anchor to the GPU (routes found on the CPU)")
    p.add_argument("--gpu-explore", action="store_true", help="couple a GPU-resident Go-Explore frontier archive directly into the rollout loop")
    p.add_argument("--explore-route", type=Path, help="mario-rl explore JSON route used to build GPU reverse-curriculum anchors")
    p.add_argument("--explore-reset-prob", type=float, default=0.5, help="probability of resetting finished envs to a frontier/reverse-curriculum GPU snapshot")
    p.add_argument("--explore-cell-m", type=float, default=2.5, help="spatial cell size in meters for --gpu-explore")
    p.add_argument("--explore-anchors", type=int, default=16, help="number of GPU reverse-curriculum anchors for --explore-route")
    p.add_argument("--explore-advance-rate", type=float, default=0.45, help="sliding-window win rate to back up one reverse-curriculum stage")
    p.add_argument("--verify-explore-finish", action="store_true",
                   help="require the discovery to win on this GPU at the recorded control before training")
    p.add_argument("--explore-rehearsal-prob", type=float, default=0.0,
                   help="fraction of anchor resets practicing easier terrain after a winless window")
    p.add_argument("--simulate-on-cpu", action="store_true",
                   help="step the simulator on the processor and only the network on the card (mario_rl.host); "
                        "faster on large courses")
    p.add_argument("--route-everywhere", action="store_true",
                   help="start episodes all over the route and pay for new places on it, instead of the reverse "
                        "curriculum (mario_rl.route_training)")
    p.add_argument("--route-spawn-share", type=float, default=0.2)
    p.add_argument("--route-stray-m", type=float, default=15.0)
    p.add_argument("--route-stall-decisions", type=int, default=400)
    p.add_argument("--route-own-share", type=float, default=0.5,
                   help="share of the starts taken from states that the policy reached by itself, where it has some")
    p.add_argument("--route-bank", type=int, default=4, help="how many of those states to keep for each start")
    p.add_argument("--route-weak", type=float, default=0.0,
                   help="share of the starts along the route with one hit left; needs --simulate-on-cpu")
    p.add_argument("--wander", type=float, default=0.0,
                   help="size of the noise on the policy's last layer that half of the environments keep for a whole "
                        "rollout; exploration without a bonus for a policy that has become too sure of itself")
    p.add_argument("--pauses", type=float, default=0.0,
                   help="share of the environments that lean towards standing still for a whole rollout, so that a policy "
                        "sure to run on finds out where waiting is better")
    p.add_argument("--route-lessons", type=float, default=0.0,
                   help="weight of a loss that keeps the actions of the recorded route likely (self-imitation when the "
                        "policy recorded it); a policy that never tries them cannot learn them by trial")
    p.add_argument("--route-turned", type=int, default=0,
                   help="copies of each start in which fire bars and turning platforms point elsewhere, so that the "
                        "policy learns to look when to go instead of the one moment of the recorded pass")
    p.add_argument("--route-only", type=int, nargs=2, metavar=("LOW", "HIGH"),
                   help="begin only at the starts between these controls of the route, to practise one hard stretch by itself")
    p.add_argument("--route-more", type=float, nargs="+", default=[], metavar="LOW HIGH TIMES",
                   help="begin this many times as often between these controls of the route; several stretches in a row")
    p.add_argument("--route-hopeless", type=int, default=0,
                   help="drop such a state after this many episodes from it that all failed (0: never)")
    p.add_argument("--route-reach-controls", type=int, default=300,
                   help="a start counts as mastered when the policy gets this many controls of the route further")
    p.add_argument("--route-pay", type=float, default=0.2, help="reward for each new metre of the route")
    p.add_argument("--reward-scale", type=float, default=1.0,
                   help="what the rewards are multiplied by before learning; aim at returns that vary by about 1, or the "
                        "error of the value estimate drowns the policy in the layers that they share")
    p.add_argument("--gamma", type=float, default=0.995,
                   help="discount per decision of a vector policy; closer to 1 makes waiting for a hazard to pass cheaper")
    p.add_argument("--death-cost", type=float, default=-3.0,
                   help="what dying costs beyond the simulator's own penalty; keep it above the hits that lead to it")
    p.add_argument("--route-clean", action="store_true",
                   help="a stretch of the route counts as done only without losing health on it")
    p.add_argument("--route-hurt-unpaid", type=int, default=0,
                   help="decisions after a hit in which new metres of the route give no reward")
    p.add_argument("--route-lost-cost", type=float, default=1.0,
                   help="what an episode costs that strays from the route or makes no progress; a death costs about 8")
    p.add_argument("--route-ahead", type=int, default=16,
                   help="how many places of the route a shortcut may skip and still be paid for them")
    p.add_argument("--route-radius-m", type=float, default=2.0)
    p.add_argument("--hit-cost", type=float, default=1.0, help="what losing health costs; a death costs about 8")
    p.add_argument("--heal-pay", type=float, default=0.0,
                   help="what getting health back pays; no more than --hit-cost, or being hit would pay")
    p.add_argument("--route-fall-m", type=float, default=0.0,
                   help="How far from the route those may be who go on after a fall (default: 0.8 of --route-stray-m)")
    p.add_argument("--route-fall-share", type=float, default=0.0,
                   help="share of the falls off the route after which the character goes on from where he fell")
    p.add_argument("--route-end-falls", action="store_true",
                   help="end an episode at the decision in which it strays from the route, not at the end of the rollout")
    p.add_argument("--route-turn", action="store_true",
                   help="with --route-wait, fire bars and turning platforms also begin at any angle")
    p.add_argument("--route-wait", type=int, nargs=2, default=(0, 0), metavar=("LOW", "HIGH"),
                   help="controls the character has stood at the start of the course when an episode begins there, so that "
                        "every mechanism is met at any phase")
    p.add_argument("--explore-start-stage", type=int, default=-1, help="optional starting reverse-curriculum stage index (-1 = near-goal anchor)")
    p.add_argument("--idle-steps", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=0, help="evaluate the vector policy on the original CPU level")
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--trace", action="store_true", help="synchronize and record GPU phase boundaries")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path, help="restore optimizer and policy into a fresh output directory")
    group.add_argument("--init-policy", type=Path, help="import compatible pixel or Sunshine policy weights")
    pre, _ = p.parse_known_args(argv)
    if pre.resume:
        saved = read_state(pre.resume)
        previous = saved["args"]
        p.set_defaults(**{k: previous[k] for k in SETTINGS}, level=Path(previous["level"]),
                       graphs=previous["graphs"], native_rollout=previous["native_rollout"],
                       overlap=previous["overlap"], compile=previous["compile"])
    args = p.parse_args(argv)
    if args.auto_batch == []:
        args.auto_batch = [64, 128, 256, 512] if args.pixels else [512, 1024, 2048, 4096, 8192]
    if args.resume and args.auto_batch:
        p.error("resume uses the saved batch size")
    if args.eval_every < 0 or args.eval_episodes < 1 or args.idle_steps < 1:
        p.error("invalid evaluation interval, episode count or idle limit")
    if args.pixels and (args.native_rollout or args.curriculum or args.eval_every):
        p.error("native rollouts, milestones and periodic CPU evaluation require vector input")
    if args.gpu_explore and args.native_rollout:
        p.error("--gpu-explore cannot be combined with --native-rollout")
    if args.action_head != "flat" and (args.pixels or args.native_rollout or args.graphs or args.eval_every):
        p.error("--action-head factorized/hierarchical requires vector mode without --native-rollout, --graphs, or --eval-every")
    if args.verify_explore_finish and not args.explore_route:
        p.error("--verify-explore-finish requires --explore-route")
    if args.wander and (args.pixels or args.action_head != "flat"):
        p.error("--wander needs the flat action head")
    if args.reward_scale <= 0 or args.reward_scale != 1 and (args.pixels or args.action_head != "flat"):
        p.error("--reward-scale must be positive and needs vector input and the flat action head")
    if args.pauses and (args.wander or args.pixels or args.action_head != "flat"):
        p.error("--pauses needs the flat action head and no --wander")
    if args.route_lessons and (not args.route_everywhere or args.pixels or args.action_head != "flat"):
        p.error("--route-lessons needs --route-everywhere and the flat action head")
    if args.route_end_falls and not (args.route_everywhere and args.native_rollout):
        p.error("--route-end-falls needs --route-everywhere and --native-rollout")
    if args.route_more and (not args.route_everywhere or len(args.route_more) % 3):
        p.error("--route-more needs --route-everywhere and three numbers for each stretch")
    if not 0 <= args.explore_rehearsal_prob < 1:
        p.error("--explore-rehearsal-prob must be in [0, 1)")
    if not (0.0 <= args.explore_reset_prob <= 1.0) or args.explore_cell_m <= 0.0 or args.explore_anchors < 2:
        p.error("invalid --explore-reset-prob, --explore-cell-m or --explore-anchors")
    if args.native_rollout:
        args.graphs = True
        if args.steps > 4096:
            p.error("native rollouts are limited to 4096 decisions per update")
    args.num_envs = args.num_envs if args.num_envs is not None else (128 if args.pixels else 4096)
    args.minibatch = args.minibatch if args.minibatch is not None else (512 if args.pixels else 8192)
    if min(args.steps, args.updates, args.epochs, args.num_envs, args.minibatch, args.hidden, args.stack,
           *(args.auto_batch or [1])) < 1 or args.checkpoint_every < 0:
        p.error("counts must be positive and checkpoint-every nonnegative")
    if not args.auto_batch and args.num_envs > 131072:
        p.error("at most 131072 environments")
    if args.budget_mib is not None and args.budget_mib <= 0:
        p.error("use a positive memory budget")
    if args.overlap and not args.rnd:
        p.error("--overlap requires --rnd")
    if args.pixels and (args.rnd or args.hold_jump or args.size < 36):
        p.error("pixel mode needs size >= 36, compact21 actions and no vector RND")
    if args.rgb and not args.pixels:
        p.error("--rgb requires --pixels")
    if args.auto_batch and len(set(args.auto_batch)) != len(args.auto_batch):
        p.error("give distinct candidate sizes")
    args.level = args.level.resolve()
    args.out = args.out.resolve()
    args.variant = args.variant or json.loads(args.level.read_text(encoding="utf-8-sig"))["default_variant"]
    return args


def tune(args):
    # Each candidate gets a fresh CUDA context, allocator, model and RNG.
    trials = []
    for count in args.auto_batch:
        folder = args.out / f"probe_{count}"
        if count > 131072 or (args.graphs and count * args.steps % min(count * args.steps, args.minibatch)):
            trials.append(dict(envs=count, ok=False, reason="invalid environment count or graph minibatch"))
            (args.out / "probes.json").write_text(json.dumps(trials, indent=2))
            continue
        command = [sys.executable, __file__, "--probe"]
        for key, value in {**vars(args), "out": folder, "num_envs": count, "updates": 3}.items():
            if key in ("auto_batch", "probe", "eval_every", "trace") or value is None or value is False:
                continue
            command.append("--" + key.replace("_", "-"))
            if value is not True:
                command.append(str(value))
        with (args.out / f"probe_{count}.txt").open("x", encoding="utf-8") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode == 2 and (folder / "capacity.json").exists():
            trial = json.loads((folder / "capacity.json").read_text())
        elif result.returncode:
            raise RuntimeError(f"probe {count} failed, inspect {args.out / f'probe_{count}.txt'}")
        else:
            rows = [json.loads(s) for s in (folder / "log.jsonl").read_text().splitlines()]
            trial = dict(envs=count, ok=True, controls_s=statistics.median(x["update_sps"] for x in rows[1:]),
                         peak_torch_mib=rows[-1]["cuda_peak_mib"], minibatch=rows[-1]["minibatch"],
                         native_mib=rows[-1]["native_mib"], free_mib=rows[-1]["free_mib"])
        trials.append(trial)
        print(json.dumps(trial), flush=True)
        (args.out / "probes.json").write_text(json.dumps(trials, indent=2))
    args.num_envs = select_trial(trials)["envs"]


def memory_check(args, level, device):
    """Reject clearly oversized runs before allocating the full simulator batch."""
    with GpuBatchEnv(level, 1, args.variant) as single:
        geometry, stride = single.device_bytes
    free, _ = torch.cuda.mem_get_info(device)
    n, t = args.num_envs, args.steps
    if args.pixels:
        storage = (t + args.stack) * args.size**2 * (3 if args.rgb else 1)
    else:
        storage = t * sun.FEATURE_DIM * 4 * (2 if args.overlap else 1)
    estimate = (geometry + n * (stride + storage + 64 * t + 1024)) / 2**20
    budget = min(free * 0.85 / 2**20, args.budget_mib or math.inf)
    if estimate > budget:
        raise MemoryError(f"estimated buffers {estimate:.0f} MiB exceed budget {budget:.0f} MiB")
    return budget, estimate


class Intrinsic:
    """The bonus networks never share trainable parameters with the acting policy."""

    def __init__(self, device, overlap):
        self.rnd = sun.Rnd(device).to(device)
        self.critic = nn.Sequential(nn.Linear(sun.FEATURE_DIM, 256), nn.Tanh(), nn.Linear(256, 256),
                                    nn.Tanh(), nn.Linear(256, 1)).to(device)
        self.rms = sun.RunningStat((), device)
        self.optimizer = torch.optim.Adam([*self.rnd.predictor.parameters(), *self.critic.parameters()],
                                          lr=3e-4, eps=1e-5)
        self.stream = torch.cuda.Stream() if overlap else torch.cuda.current_stream()
        self.pending = None

    def value(self, x):
        return self.critic(((x - self.mean) / self.sigma).clamp(-10, 10)).squeeze(-1)

    def join(self):
        if self.pending is not None:
            self.stream.synchronize()
            self.pending = None
            if not torch.isfinite(self.last_loss).item():
                raise FloatingPointError("non-finite intrinsic loss")

    @torch.no_grad()
    def score(self, model, obs, tail, done):
        # All previous fits must finish before changing normalization or reading weights.
        self.join()
        self.mean = model.mean.clone()
        self.sigma = (model.var + 1e-6).sqrt()
        nov, values, last = sun.intrinsic_rollout(self.rnd, self.value, obs, tail, done.float(), chunk=32768)
        self.rms.update(nov.flatten())
        return advantages(nov / (self.rms.var.sqrt() + 1e-8), values, last, None, 0.99, 0.95)

    def fit(self, data, target, orders, minibatch):
        # Keep the previous rollout alive on a second stream while the simulator
        # fills the other buffer. Only the RND fit can cross an update boundary.
        self.pending = data, target, orders
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            losses = []
            for order in orders:
                for idx in order.split(minibatch):
                    batch = data[idx]
                    loss = self.rnd.novelty(batch).mean() + 0.5 * (self.value(batch) - target[idx]).square().mean()
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                    self.optimizer.step()
                    losses.append(loss.detach())
            self.last_loss = torch.stack(losses).mean()


def checkpoint(args, actor, first, hold, update, total, intrinsic, progress):
    state = dict(model=actor.model.state_dict(), update=update, transitions=total,
                 args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    if args.pixels:
        state.update(actions="compact21", channels=args.stack * (3 if args.rgb else 1), size=args.size, vector_dim=0)
    else:
        state.update(actions=first.tolist(), held_actions=hold.tolist(), repeat=2,
                     mask_obs=bool(args.mask_obs), mask_clock=bool(args.mask_clock), mask_counters=bool(args.mask_counters), jump_hold=bool(args.jump_hold),
                     air_crouch_mask=False)
    if intrinsic:
        intrinsic.join()
        state.update(rnd=intrinsic.rnd.state_dict(), int_value=intrinsic.critic.state_dict(),
                     novelty_stats=[(stat.mean, stat.var, stat.count) for stat in (intrinsic.rnd.stat, intrinsic.rms)])
    for key in ("model", "rnd", "int_value"):
        weights = state.get(key)
        if weights and not torch.stack([torch.isfinite(w).all() for w in weights.values()]).all().item():
            raise FloatingPointError(f"refusing to save non-finite {key} weights")
    save_training(args, actor, intrinsic, progress, state)


def trace(args, update, phase):
    if args.trace:
        torch.cuda.synchronize()
        with (args.out / "cuda_trace.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(dict(update=update, next_phase=phase, allocated=torch.cuda.memory_allocated(),
                                  free=torch.cuda.mem_get_info()[0], time=time.time())), file=log)


def evaluate(args, model, first, hold, max_steps, update, total, start, library=None):
    previous = sun.ACTIONS, sun.HOLD
    sun.ACTIONS, sun.HOLD = first, hold
    scores = {}
    try:
        # Freeze a CPU copy and use separate RNG state so evaluation never changes collection.
        with torch.random.fork_rng(devices=[]):
            cpu = sun.Policy(sun.FEATURE_DIM, len(first), args.hidden)
            cpu.load_state_dict(model.state_dict())
            cpu.eval()
            torch.random.default_generator.manual_seed(args.seed + update)
            for key, greedy in (("greedy", True), ("sampled", False)):
                scores[key], _ = sun.evaluate(cpu, args.level, args.variant, args.eval_episodes,
                                              (1000 if greedy else 2000) + update, torch.device("cpu"),
                                              greedy, max_steps // 2 + 1, 2, max_steps, native_success=True,
                                              library=library)
    finally:
        sun.ACTIONS, sun.HOLD = previous
    return dict(eval="final" if update == args.updates else "periodic", update=update,
                transitions=total, elapsed_s=round(time.perf_counter()-start, 6), **scores)


def collect_features(env, features, rays):
    env.sense_body(sun.RAYS, 12.0, out=rays)
    return features.from_tensors(env.observations, rays)


def route_lessons(seen, first, held, max_steps):
    """Inputs of the network along the recorded route, with full health and with one hit left, and the actions that fit."""
    observations, rays, controls = (torch.as_tensor(np.stack(x), device=first.device) for x in zip(*seen))
    choices = lesson_choices(controls, first, held)
    keep = choices.any(1)
    observations, rays, choices = observations[keep], rays[keep], choices[keep]
    weak = observations.clone()
    weak[:, 13] = weak[:, 13].clamp(max=1 / 3)  # three hits kill
    observations = torch.cat((observations, weak))
    features = sun.Featurizer(len(observations), max_steps)
    return features.from_tensors(observations, rays.repeat(2, 1)).clone(), choices.repeat(2, 1)


def train(args, env, device, max_steps, goal, budget, estimate):
    pixels = args.pixels
    structured = args.action_head != "flat"
    n, t = args.num_envs, args.steps
    minibatch = min(args.minibatch, n * t)
    if args.graphs and n * t % minibatch:
        raise ValueError("CUDA graph mode needs a minibatch dividing the rollout")
    if pixels:
        channels = 3 if args.rgb else 1
        first = hold = action_table("compact21")
        model = PixelPolicy(channels * args.stack, args.size, len(first)).to(device, memory_format=torch.channels_last)
        camera = env.render(args.size, args.size, channels)
        frames = FrameHistory(camera, t, args.stack)
        repeat, gamma = 1, 0.99
    else:
        sun.MASK = bool(args.mask_obs)
        sun.MASK_CLOCK = bool(args.mask_clock)
        sun.MASK_COUNTERS = bool(args.mask_counters)
        # The native rollout plays a crouch in the air as it is.
        sun.AIR_CROUCH_MASK = False
        first, hold = sun.action_tables(hold_jump=args.hold_jump)
        if args.jump_hold:
            hold[:, 2] = first[:, 2]
        if args.spin_actions:
            # The table is Sunshine's. Its dive does nothing in Galaxy, where the spin saves a jump.
            first[:, 4], first[:, 5] = first[:, 5].copy(), 0.0
        if structured:
            model = ActionHeadPolicy(
                sun.FEATURE_DIM, head_type=args.action_head, hidden=args.hidden, control_width=5
            ).to(device)
        else:
            model = sun.Policy(sun.FEATURE_DIM, len(first), args.hidden).to(device)
        features = sun.Featurizer(n, max_steps)
        rays = torch.empty((n, len(sun.RAYS)), device=device)
        buffers = [torch.empty((t, n, sun.FEATURE_DIM), device=device) for _ in range(2 if args.overlap else 1)]
        repeat, gamma = 2, args.gamma
    actor = Actor(model, precision=args.precision, compiler=args.compile, graphs=args.graphs,
                  lr=args.learning_rate or (2.5e-4 if pixels else 3e-4), clip=0.2, entropy=args.entropy)
    if args.wander:
        actor.wander = Wander(n, args.hidden, len(first), args.wander, device=device)
    intrinsic = Intrinsic(device, args.overlap) if args.rnd else None
    gae = GraphCall(lambda r, v, tail, d: advantages(r * args.reward_scale, v, tail, d, gamma, 0.95), args.graphs)
    starts = torch.as_tensor(first, device=device)
    holds = torch.as_tensor(hold, device=device)
    if args.pauses:
        # Nothing pressed in either control of the decision. A spin on the spot is something else, and often a habit
        # already: it would take the whole lean.
        rest = (starts == 0).all(1) & (holds == 0).all(1)
        actor.wander = Pauses(n, rest, args.pauses, device=device)
    act_shape = (t, n) if not structured else ((t, n, 4) if args.action_head == "factorized" else (t, n, 2))
    actions = torch.empty(act_shape, dtype=torch.long, device=device)
    done = torch.empty((t, n), dtype=torch.bool, device=device)
    term_buf = torch.empty((t, n), dtype=torch.bool, device=device)
    trunc_buf = torch.empty((t, n), dtype=torch.bool, device=device)
    trunc_next_v = torch.zeros((t, n), device=device)
    rewards, logps, values = (torch.empty((t, n), device=device) for _ in range(3))
    wins = torch.empty_like(done)
    progress = None if pixels else Progress(env.observations, goal, args.curriculum)
    explore_archive = (
        GpuExplorationArchive(
            env,
            goal,
            cell_m=args.explore_cell_m,
            reset_prob=args.explore_reset_prob,
            seed=args.seed,
        )
        if args.gpu_explore
        else None
    )
    starts_class = GpuReverseCurriculum
    if args.route_everywhere:
        from mario_rl.route_training import RouteStarts
        starts_class = partial(RouteStarts, spawn_share=args.route_spawn_share, stray_m=args.route_stray_m,
                               stall_decisions=args.route_stall_decisions, radius=args.route_radius_m, ahead=args.route_ahead,
                               pay=args.route_pay, lost_cost=args.route_lost_cost,
                               own_share=args.route_own_share, bank=args.route_bank, wait=args.route_wait, turn=args.route_turn, fall_share=args.route_fall_share,
                               fall_m=args.route_fall_m, clean=args.route_clean, unpaid=args.route_hurt_unpaid,
                               hopeless=args.route_hopeless, weak=args.route_weak, turned=args.route_turned, only=args.route_only,
                               more=[args.route_more[i:i + 3] for i in range(0, len(args.route_more), 3)],
                               rays=sun.RAYS if args.route_lessons else None,
                               reach_controls=args.route_reach_controls, watch=t if args.route_end_falls else 0)
    reverse_curr = (
        starts_class(
            env,
            args.explore_route,
            goal,
            num_anchors=args.explore_anchors,
            reset_prob=args.explore_reset_prob,
            advance_rate=args.explore_advance_rate,
            min_stage_episodes=32,
            window_size=128,
            seed=args.seed,
            standing=args.standing_anchors,
            rehearsal_prob=args.explore_rehearsal_prob,
            verify_finish=args.verify_explore_finish,
            cpu_replay=args.explore_cpu_replay,
        )
        if args.explore_route
        else None
    )
    ep_decs = torch.zeros(n, dtype=torch.int32, device=device)
    if reverse_curr is not None and not pixels:
        if 0 <= args.explore_start_stage < len(reverse_curr.anchors):
            reverse_curr.stage = args.explore_start_stage
        if args.route_everywhere:
            reverse_curr.begin(args.seed)
        else:
            reverse_curr.restore_done(torch.ones(n, dtype=torch.bool, device=device))
        progress = Progress(env.observations, goal, args.curriculum)
        progress.hit_cost, progress.death_cost, progress.heal_pay = args.hit_cost, args.death_cost, args.heal_pay
        if args.route_everywhere:
            progress.route = reverse_curr.progress
        if args.route_lessons:
            actor.lessons = args.route_lessons, *route_lessons(reverse_curr.seen, starts, holds, max_steps)
    if args.init_policy:
        saved = torch.load(args.init_policy, map_location="cpu", weights_only=True)
        if pixels:
            if (saved.get("actions") != "compact21" or saved.get("vector_dim") != 0
                    or saved["args"]["stack"] != args.stack or saved["size"] != args.size):
                raise ValueError("incompatible pixel policy")
        else:
            if (saved.get("repeat") != 2
                    or bool(saved.get("mask_obs", False)) != bool(args.mask_obs)
                    or crouch_masked_in_air(saved)):
                raise ValueError("incompatible vector policy")
            for key, table in (("actions", first), ("held_actions", hold)):
                if key not in saved or not torch.equal(torch.as_tensor(saved[key]), torch.as_tensor(table)):
                    raise ValueError(f"incompatible {key}")
        model.load_state_dict(saved["model"])
        if not pixels:
            # Its values are in the units of the rewards that it was trained with.
            change_value_units(model, args.reward_scale / saved.get("args", {}).get("reward_scale", 1.0))
    offset = restore_training(args, actor, intrinsic, progress, first, hold)
    if offset:
        env.reset(args.seed + offset * n * t)
        if pixels:
            env.render(args.size, args.size, channels, out=camera)
            frames.frames[:args.stack].copy_(camera)
        else:
            target = progress.target
            progress = Progress(env.observations, goal, args.curriculum)
            progress.target.copy_(target)
    native = None
    geometry, stride = env.device_bytes
    native_mib = (geometry + n * stride) / 2**20
    torch.cuda.synchronize()
    start = time.perf_counter()
    best_eval_rank = None
    try:
      with (args.out / "log.jsonl").open("x", encoding="utf8") as log:
        for update in range(offset + 1, args.updates + 1):
            begin = time.perf_counter()
            trace(args, update, "rollout")
            if actor.wander:
                actor.wander.resample()
            if not pixels:
                slot = (update - 1) % len(buffers)
                obs = buffers[slot]
            if args.native_rollout:
                if native is None:
                    native = NativeRollout(env, actor, features, sun.RAYS, starts, holds, progress, buffers,
                                           actions, logps, values, rewards, done, wins,
                                           obs_noise=args.obs_noise, yaw_dr_deg=args.yaw_dr_deg,
                                           eight_way_stick=args.eight_way_stick, camera_yaw_deg=args.camera_yaw_deg,
                                           action_slip=args.action_slip, stick_across=args.stick_across,
                                           jump_hold=args.jump_hold)
                    if args.route_end_falls:
                        reverse_curr.restart_watch()  # the recording of the graphs counted as decisions
                tail = native.collect(slot, args.seed + ((update - 1) * t + 1) * n)
                if args.route_everywhere:
                    again = reverse_curr.after_rollout(done, wins, rewards, args.seed + update * t + 77)
                    progress.best.copy_(torch.where(again, progress.distance(env.observations), progress.best))
                    progress.health.copy_((env.observations[:, 13] * 8).round())
                elif reverse_curr is not None:
                    any_done = done.any(dim=0)
                    any_win = wins.any(dim=0)
                    ep_decs = torch.where(any_done, torch.zeros_like(ep_decs), ep_decs + t)
                    stage_lim = reverse_curr.stage_decision_limit(repeat)
                    stage_to = (ep_decs >= stage_lim) & (~any_done)
                    to_restore = any_done | stage_to
                    reverse_curr.record_outcomes(to_restore, any_win)
                    reverse_curr.advance()
                    if to_restore.any().item():
                        reverse_curr.restore_done(to_restore)
                        if stage_to.any().item():
                            non_anc_to = stage_to & (~reverse_curr.from_anchor)
                            if non_anc_to.any().item():
                                env.reset_done(non_anc_to, seed=args.seed + update * t + 77)
                        ep_decs = torch.where(to_restore, torch.zeros_like(ep_decs), ep_decs)
                        progress.best.copy_(torch.where(to_restore, progress.distance(env.observations), progress.best))
                        progress.health.copy_((env.observations[:, 13] * 8).round())
            for step in range(0 if native is not None else t):
                if pixels:
                    x = frames.current()
                else:
                    x = collect_features(env, features, rays)
                    obs[step].copy_(x)
                seed = args.seed + ((update - 1) * t + step + 1) * n
                if structured:
                    with torch.no_grad():
                        action, logp, value, controls = model.act(x)
                    held = controls_to_held(controls)
                else:
                    action, logp, value = actor.act(x)
                    controls = starts.index_select(0, action)
                    held = controls if pixels else holds.index_select(0, action)
                actions[step].copy_(action)
                logps[step].copy_(logp)
                values[step].copy_(value)
                nxt, reward, term, trunc, success, reached = env.step_autoreset(controls, held, repeat, seed)
                term_buf[step].copy_(term)
                trunc_buf[step].copy_(trunc)
                if structured:
                    pure_trunc = trunc & ~term
                    if pure_trunc.any():
                        with torch.no_grad():
                            idx_t = pure_trunc.nonzero(as_tuple=False).squeeze(-1)
                            trunc_x = features.from_tensors(reached[idx_t], rays[idx_t])
                            trunc_next_v[step, idx_t] = model.encode(trunc_x)[1]
                if pixels:
                    ended = term | trunc
                    step_wins = success & term & ~trunc
                    done[step].copy_(ended)
                    wins[step].copy_(step_wins)
                    rewards[step].copy_(reward)
                else:
                    rewards[step], done[step], wins[step] = progress.step(nxt, reward, term, trunc, success, reached)
                    ended = done[step]
                    step_wins = wins[step]
                if explore_archive is not None:
                    if step % 4 == 0:
                        explore_archive.observe(env.observations, alive_mask=~ended)
                    if explore_archive.restore_done(ended) and not pixels:
                        progress.best.copy_(torch.where(ended, progress.distance(env.observations), progress.best))
                        progress.health.copy_((env.observations[:, 13] * 8).round())
                if reverse_curr is not None:
                    reverse_curr.record_outcomes(ended, step_wins)
                    if reverse_curr.restore_done(ended) and not pixels:
                        progress.best.copy_(torch.where(ended, progress.distance(env.observations), progress.best))
                        progress.health.copy_((env.observations[:, 13] * 8).round())
                if pixels:
                    env.render(args.size, args.size, channels, out=camera)
                    frames.append(camera, ended)
            trace(args, update, "advantages")
            with torch.no_grad():
                if native is None:
                    tail = frames.current() if pixels else collect_features(env, features, rays)
                if structured:
                    _, tail_value = model.encode(tail)
                    raw_next = torch.cat((values[1:], tail_value.unsqueeze(0)), dim=0)
                    next_vals = torch.where(trunc_buf & ~term_buf, trunc_next_v, raw_next)
                    adv, targets = compute_gae_truncated(rewards, values, next_vals, term_buf, trunc_buf, gamma, 0.95)
                    trunc_next_v.zero_()
                else:
                    tail_value = actor.forward(tail)[1]
                    adv, targets = gae(rewards, values, tail_value, done)
                    if args.route_end_falls:
                        # What he does after a fall until the rollout ends is not paid and teaches nothing.
                        adv = adv.masked_fill(reverse_curr.skip, 0.0)
                        targets = torch.where(reverse_curr.skip, values, targets)
                if intrinsic:
                    bonus, intrinsic_target = intrinsic.score(model, obs, tail, done)
                    # Retain exploration early, then let goal rewards dominate.
                    curiosity = (1 - progress.target) / 0.8 if args.curriculum else 1.0
                    adv = adv + 0.1 * curiosity * bonus
            trace(args, update, "optimizer")
            orders = [torch.randperm(n * t, device=device) for _ in range(args.epochs)]
            if not pixels:
                flat = obs.flatten(0, 1)
            metrics = torch.zeros(3, device=device)
            flat_actions = actions.flatten(0, 1) if structured else actions.flatten()
            for order in orders:
                for ix in order.split(minibatch):
                    batch = frames.minibatch(ix) if pixels else flat[ix]
                    if structured:
                        new_lp, ent, new_v = model.evaluate_actions(batch, flat_actions[ix])
                        mb_adv = adv.flatten()[ix]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                        ratio = (new_lp - logps.flatten()[ix]).exp()
                        p_loss = -torch.minimum(ratio * mb_adv, ratio.clamp(0.8, 1.2) * mb_adv).mean()
                        loss = p_loss + 0.25 * torch.nn.functional.mse_loss(new_v, targets.flatten()[ix]) - 0.01 * ent.mean()
                        actor.optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        norm = nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        actor.optimizer.step()
                        loss = loss.detach()
                    else:
                        loss, norm = actor.update(batch, flat_actions[ix], logps.flatten()[ix],
                                                  adv.flatten()[ix], targets.flatten()[ix],
                                                  *((ix % n,) if actor.wander else ()))
                    metrics[0] += loss
                    metrics[1] += norm
                    metrics[2] += ~torch.isfinite(norm)
            if pixels:
                frames.rollover()
            elif structured:
                model.update_obs_stats(flat)
            else:
                model.update_stats(flat)
            # Only per-update metrics and periodic checkpoint writes cross the device boundary.
            episodes, successes, loss_sum, norm_sum, overflows = torch.stack((done.sum(), wins.sum(), *metrics)).tolist()
            batches = args.epochs * math.ceil(n*t/minibatch)
            if not math.isfinite(loss_sum) or (args.precision != "fp16" and not math.isfinite(norm_sum)):
                raise FloatingPointError("non-finite PPO update")
            total = update * n * t * repeat
            save = not args.probe and (update == args.updates or
                                       (args.checkpoint_every and update % args.checkpoint_every == 0))
            if intrinsic:
                intrinsic.fit(flat, intrinsic_target.flatten(), orders, minibatch)
                if not args.overlap or update == args.updates:
                    intrinsic.join()
            if progress is not None:
                progress.advance()
            if reverse_curr is not None:
                reverse_curr.advance()
            if save:
                trace(args, update, "save")
                checkpoint(args, actor, first, hold, update, total, intrinsic, progress)
            trace(args, update, "metrics")
            now = time.perf_counter()
            peak = torch.cuda.max_memory_allocated(device) / 2**20
            if args.probe:
                free, capacity = torch.cuda.mem_get_info(device)
                if peak + native_mib > budget or free < capacity * 0.1:
                    raise MemoryError("trial exceeds the budget or leaves less than 10% free VRAM")
            row = dict(phase="pure", update=update, transitions=total, elapsed_s=round(now-start, 5),
                       sps=round((update-offset)*n*t*repeat/(now-start)), update_sps=round(n*t*repeat/(now-begin)),
                       episodes=int(episodes), successes=int(successes), minibatch=minibatch,
                       loss=loss_sum/batches, nonfinite_grad_norms=int(overflows), cuda_peak_mib=round(peak, 2),
                       native_mib=round(native_mib, 2),
                       estimated_buffers_mib=round(estimate, 2), scale=actor.scaler.get_scale())
            if args.probe:
                row["free_mib"] = round(free / 2**20, 2)
            if progress is not None:
                row["closest_landing_m"] = round(progress.closest.min().item(), 3)
                if args.curriculum:
                    row["next_milestone"] = round(progress.target.item(), 2)
            if explore_archive is not None:
                row.update(explore_archive.metrics())
            if reverse_curr is not None:
                row.update(reverse_curr.metrics())
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=log, flush=True)
            if args.eval_every and (update % args.eval_every == 0 or update == args.updates):
                if intrinsic:
                    intrinsic.join()
                trace(args, update, "evaluation")
                # A separately installed CPU library may implement older movement rules.
                scores = evaluate(args, model, first, hold, max_steps, update, total, start, env.library)
                print(json.dumps(scores), flush=True)
                print(json.dumps(scores), file=log, flush=True)
                rank = (
                    float(scores["greedy"]["success_rate"]),
                    float(scores["sampled"]["success_rate"]),
                    -float(scores["greedy"]["closest_goal_m_mean"]),
                    -float(scores["sampled"]["closest_goal_m_mean"]),
                )
                if best_eval_rank is None or rank > best_eval_rank:
                    best_eval_rank = rank
                    best_path = args.out / "best.pt"
                    best_state = dict(
                        model=actor.model.state_dict(), update=update, transitions=total,
                        actions=first.tolist(), held_actions=hold.tolist(), repeat=2,
                        mask_obs=bool(args.mask_obs), mask_clock=bool(args.mask_clock), mask_counters=bool(args.mask_counters), jump_hold=bool(args.jump_hold),
                        air_crouch_mask=False, eval=scores,
                    )
                    tmp = best_path.with_suffix(".pt.tmp")
                    torch.save(best_state, tmp)
                    tmp.replace(best_path)
        trace(args, args.updates, "finished")
    finally:
        if explore_archive is not None:
            explore_archive.close()
        if reverse_curr is not None:
            reverse_curr.close()


def training_library():
    """The library that will hold the physics of the run, and its hash.

    GPU batches read MARIO_RL_GPU_LIBRARY and ignore MARIO_RL_LIBRARY. A library older than the level
    does not know its newer rules and skips them without a word, so naming only the other one is an error.
    """
    library = default_library().resolve()
    named = os.environ.get("MARIO_RL_LIBRARY")
    if named and Path(named).resolve() != library:
        raise SystemExit(f"MARIO_RL_LIBRARY names {named}, but training would use {library}. "
                         "Set MARIO_RL_GPU_LIBRARY to the GPU library to train with")
    return dict(library=str(library), library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())


def main(argv=None):
    args = arguments(argv)
    args.out.mkdir(parents=True)
    if args.auto_batch:
        tune(args)
    if not torch.cuda.is_available():
        raise SystemExit("Requires PyTorch CUDA and tools/build.ps1 -Gpu")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support BF16")
    library = training_library()
    device = torch.device("cuda", 0)
    torch.manual_seed(args.seed)
    level = args.level
    if not args.pixels:
        level, _ = sun.derived_level(level, args.variant, {**sun.DEFAULT_REWARD, "idle_steps": args.idle_steps}, args.out)
        if args.phase_dr_s > 0.0 or args.galaxy_air_dr > 0.0 or args.galaxy_stray > 0.0:
            lvl_doc = json.loads(level.read_text(encoding="utf-8-sig"))
            physics = lvl_doc.setdefault("player_physics", {})
            if args.phase_dr_s > 0.0:
                physics["random_initial_phase_s"] = float(args.phase_dr_s)
            if args.galaxy_air_dr > 0.0:
                physics["galaxy_air_dr"] = float(args.galaxy_air_dr)
            if args.galaxy_stray > 0.0:
                physics["galaxy_stray"] = float(args.galaxy_stray)
            level.write_text(json.dumps(lvl_doc), encoding="utf-8")
    goal = torch.zeros(3, device=device) if args.pixels else torch.tensor(
        sun.goal_position(level, args.variant), dtype=torch.float32, device=device)
    max_steps = json.loads(level.read_text(encoding="utf-8-sig")).get("max_steps", 18000)
    (args.out / "training_args.json").write_text(json.dumps({**vars(args), **library}, default=str, indent=2))
    try:
        budget, estimate = (math.inf, 0) if args.simulate_on_cpu else memory_check(args, level, device)
        batch = GpuBatchEnv
        if args.simulate_on_cpu:
            from mario_rl.host import HostBatchEnv
            batch = partial(HostBatchEnv, library=default_library())
        with batch(level, args.num_envs, args.variant, args.seed) as env:
            train(args, env, device, max_steps, goal, budget, estimate)
    except (torch.cuda.OutOfMemoryError, MemoryError, NativeError) as error:
        if not args.probe or (isinstance(error, NativeError) and "CUDA_ERROR_OUT_OF_MEMORY" not in str(error)):
            raise
        (args.out / "capacity.json").write_text(json.dumps(dict(envs=args.num_envs, ok=False, reason=str(error))))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
