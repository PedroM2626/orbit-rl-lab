"""Pure-RL PPO for Sweet Sweet Galaxy (SMG1 `scenario_1`) with no human route and no demonstration.

Nothing here imitates anything: no behaviour cloning, no recorded or searched route, no human waypoints
(the level used has none).  The reward is the simulator's star/damage reward plus a count-based novelty bonus,
a ratcheted grounded approach to the star and idle/death penalties (see `DEFAULT_REWARD`).

Modes
  --strict            PPO from the canonical spawn only.  No snapshot restores of any kind.
  (default)           Go-Explore-style RL: part of the episodes restart from exact simulator snapshots of cells the
                      policy itself reached (needs the simulator, not the real game), until the policy's own
                      exploration reaches the star.  The action list that led there (the "lineage", built only from
                      the policy's own sampled actions) then defines a start-state curriculum: PPO is trained with
                      the reward alone from snapshots further and further back along it (the "backward algorithm"),
                      ending at the canonical spawn.  The policy is trained by policy gradient only; the lineage
                      supplies start states, never labels.
Actions are `ACTIONS` (no spin: the real game's spin is a controller shake and does not behave like the
simulator's button, see docs/SWEET_SWEET_PURE_RL.md); one decision is `--repeat` simulator controls.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

import curiosity  # noqa: E402
from mario_rl import BatchEnv  # noqa: E402
from train_ppo_explore import DEFAULT_REWARD, SUCCESS_REWARD, Archive, derived_level, goal_position  # noqa: E402

DIAG = math.sqrt(0.5)
DIRS = [(0.0, -1.0), (DIAG, -DIAG), (1.0, 0.0), (DIAG, DIAG), (0.0, 1.0), (-DIAG, DIAG), (-1.0, 0.0), (-DIAG, -DIAG)]


def build_actions():
    """[move_x, move_z, jump, crouch, spin] rows. Index 0 idle; 1-8 run; 9-16 run+jump; 17 crouch; 18 crouch+jump;
    19-26 run+crouch+jump (long jump)."""
    rows = [[0, 0, 0, 0, 0]]
    rows += [[x, z, 0, 0, 0] for x, z in DIRS]
    rows += [[x, z, 1, 0, 0] for x, z in DIRS]
    rows += [[0, 0, 0, 1, 0], [0, 0, 1, 1, 0]]
    rows += [[x, z, 1, 1, 0] for x, z in DIRS]
    return np.asarray(rows, dtype=np.float32)


ACTIONS = build_actions()
HOLD = ACTIONS.copy()
HOLD[:, 2] = 0.0  # the jump is a rising edge: press on the first control of a decision only
CROUCH_TAP = False  # --crouch-tap: crouch too is pressed on the first control only (never held in the air)


def build_rays():
    rays = []
    for k in range(8):
        yaw = k * math.pi / 4
        rays.append([math.sin(yaw), 0.0, math.cos(yaw)])
    for pitch, count in ((45, 8), (70, 4)):
        p = math.radians(pitch)
        for k in range(count):
            yaw = k * (2 * math.pi / count)
            rays.append([math.cos(p) * math.sin(yaw), -math.sin(p), math.cos(p) * math.cos(yaw)])
    return np.asarray(rays, dtype=np.float32)


RAYS = build_rays()
PERIODS = (1.5, 3.0, 6.0, 12.0, 24.0)  # seconds; the mechanisms of the course are periodic in the level clock
FEATURE_DIM = 64 + len(RAYS) + 2 * len(PERIODS) + 1


MASK = False  # --mask-obs: keep only what a real game's RAM + the level geometry can provide


class Featurizer:
    def __init__(self, n, max_steps):
        self.rays = np.empty((n, len(RAYS)), np.float32)
        self.max_steps = max_steps
        self.n = n

    def __call__(self, env):
        if hasattr(env, "observations_tensor"):  # GPU batch: build the features where the policy runs
            return self.on_device(env)
        raw = env.observations
        if MASK:
            raw = raw.copy()
            raw[:, 14:17] = 0.0  # coin/star counters
            raw[:, 24:64] = 0.0  # nearby collectibles, enemies, mechanisms (relative to the simulator body), cooldowns
        sense = env.sense_body if env.has_fast_rollout else env.sense  # same rays, built natively
        sense(directions=RAYS, max_distance=12.0, out=self.rays)
        seconds = (1.0 - raw[:, 17]) * self.max_steps / 30.0
        phase = [f(2 * math.pi * seconds / p) for p in PERIODS for f in (np.sin, np.cos)]
        return np.concatenate([raw, np.clip(self.rays / 12.0, 0, 1), np.stack(phase, 1), (seconds / 60.0)[:, None]],
                              axis=1).astype(np.float32)

    def on_device(self, env):
        """The same features as a CUDA tensor, without copying observations or rays to the host."""
        raw = env.observations_tensor
        if MASK:
            raw = raw.clone()
            raw[:, 14:17] = 0.0
            raw[:, 24:64] = 0.0
        rays = env.sense_body_tensor(RAYS, 12.0)
        seconds = (1.0 - raw[:, 17]) * self.max_steps / 30.0
        phase = [f(2 * math.pi * seconds / p) for p in PERIODS for f in (torch.sin, torch.cos)]
        return torch.cat([raw, (rays / 12.0).clamp(0, 1), torch.stack(phase, 1), (seconds / 60.0)[:, None]], 1)


class Policy(nn.Module):
    def __init__(self, obs_dim, actions, hidden=512):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.policy = nn.Linear(hidden, actions)
        self.value = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("var", torch.ones(obs_dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def update_stats(self, batch):
        bm, bv, n = batch.mean(0), batch.var(0, unbiased=False), batch.shape[0]
        delta, total = bm - self.mean, self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + bv * n + delta.pow(2) * self.count * n / total) / total
        self.count = total

    def forward(self, x):
        h = self.body(((x - self.mean) / (self.var + 1e-6).sqrt()).clamp(-10, 10))
        return self.policy(h), self.value(h).squeeze(-1)


RND_IDX = list(range(0, 14)) + list(range(64, 64 + len(RAYS)))  # kinematics, grounded, health and the lidar; no clock


AIR_CROUCH_MASK = False  # --no-air-crouch: crouch is ignored unless grounded (in the game it starts a ground pound)


def step_decision(env, action_idx, repeat, log=None):
    """One decision = `repeat` simulator controls. Returns summed reward, terminated, truncated."""
    if log is None and env.has_fast_rollout:  # the loop below in one native call
        _, reward, term, trunc, _ = env.step_repeat(ACTIONS[action_idx], HOLD[action_idx], repeat, AIR_CROUCH_MASK)
        return reward.copy(), term, trunc
    total = np.zeros(env.num_envs, np.float32)
    terminated = np.zeros(env.num_envs, bool)
    truncated = np.zeros(env.num_envs, bool)
    for k in range(repeat):
        table = ACTIONS if k == 0 else HOLD
        rows = table[action_idx]
        if AIR_CROUCH_MASK:
            rows = rows.copy()
            rows[:, 3] *= env.observations[:, 12] > 0.5
        if log is not None:
            log.append(rows[0].tolist())
        _, reward, term, trunc, _ = env.step(rows)
        live = ~(terminated | truncated)
        total += np.where(live, reward, 0.0)
        terminated |= term & live
        truncated |= trunc & live
        if (terminated | truncated).all():
            break
    return total, terminated, truncated


class ActionLog:
    """The action indices of every slot's current episode, appended for all slots at once."""

    def __init__(self, n):
        self.data = np.zeros((n, 256), np.int16)
        self.length = np.zeros(n, np.int64)
        self.rows = np.arange(n)

    def append(self, indices):
        if self.length.max() == self.data.shape[1]:
            self.data = np.concatenate([self.data, np.zeros_like(self.data)], 1)
        self.data[self.rows, self.length] = indices
        self.length += 1

    def clear(self, slots):
        self.length[slots] = 0

    def __getitem__(self, i):
        return self.data[i, :self.length[i]].tolist()


@torch.no_grad()
def evaluate(model, level, variant, episodes, seed, device, greedy, cap, repeat, max_steps, record=False):
    """From the canonical spawn only. Returns metrics and (optionally) the per-control action rows of env 0."""
    goal = goal_position(level, variant)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=seed) as env:
        env.reset(seed=seed)
        feat = Featurizer(episodes, max_steps)
        done = np.zeros(episodes, bool)
        success = np.zeros(episodes, bool)
        deaths = np.zeros(episodes, bool)
        decisions = np.zeros(episodes, int)
        best = np.linalg.norm(env.observations[:, :3] * 50.0 - goal, axis=1)
        controls = []
        executed = []
        for _ in range(cap):
            logits, _ = model(torch.as_tensor(feat(env), device=device))
            act = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
            idx = act.cpu().numpy()
            if record:
                controls.append(idx[0].item())
            reward, term, trunc = step_decision(env, idx, repeat, executed if record else None)
            live = ~done
            decisions[live] += 1
            pos = env.observations[:, :3] * 50.0
            best[live] = np.minimum(best[live], np.linalg.norm(pos[live] - goal, axis=1))
            newly = live & (term | trunc)
            win = newly & (reward > SUCCESS_REWARD)
            success |= win
            deaths |= newly & term & ~win
            done |= newly
            if done.all():
                break
    out = {"success_rate": float(success.mean()), "death_rate": float(deaths.mean()),
           "mean_success_decisions": float(decisions[success].mean()) if success.any() else None,
           "closest_goal_m_best": round(float(best.min()), 1), "closest_goal_m_mean": round(float(best.mean()), 1)}
    return out, ((controls[: int(decisions[0])], executed[: int(decisions[0]) * repeat]) if record else None)


def expand_controls(decisions, repeat):
    """Per-simulator-control rows [move_x, move_z, jump, crouch, spin] for a list of action indices."""
    rows = []
    for a in decisions:
        for k in range(repeat):
            rows.append((ACTIONS if k == 0 else HOLD)[a].tolist())
    return rows


def replay_lineage(level, variant, lineage, repeat, log=None):
    """Deterministic replay from the canonical spawn; True when it ends in a star."""
    with BatchEnv(level, variant=variant, num_envs=1, seed=0) as env:
        env.reset(seed=0)
        for a in lineage:
            reward, term, trunc = step_decision(env, np.asarray([a]), repeat, log)
            if term[0] or trunc[0]:
                return bool(reward[0] > SUCCESS_REWARD), env.state()
        return False, env.state()


def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("--level", type=Path, default=Path("levels/sweet_sweet_original.json"))
    P.add_argument("--variant", default="scenario_1")
    P.add_argument("--out", type=Path, required=True)
    P.add_argument("--strict", action="store_true", help="PPO from the spawn only: no archive, no restores")
    P.add_argument("--gpu", action="store_true",
                   help="step the environments on the GPU (tools/build.ps1 -Gpu); pays off from about 4096 --num-envs")
    P.add_argument("--num-envs", type=int, default=512)
    P.add_argument("--steps", type=int, default=64, help="decisions per rollout")
    P.add_argument("--repeat", type=int, default=2, help="simulator controls (1/30 s) per decision")
    P.add_argument("--hours", type=float, default=2.0)
    P.add_argument("--epochs", type=int, default=3)
    P.add_argument("--minibatch", type=int, default=8192)
    P.add_argument("--lr", type=float, default=3e-4)
    P.add_argument("--gamma", type=float, default=0.995)
    P.add_argument("--lam", type=float, default=0.95)
    P.add_argument("--clip", type=float, default=0.2)
    P.add_argument("--entropy", type=float, default=0.01)
    P.add_argument("--hidden", type=int, default=512)
    P.add_argument("--archive-cell", type=float, default=4.0)
    P.add_argument("--start-fraction", type=float, default=0.25, help="explore phase: share of episodes from the spawn")
    P.add_argument("--segment", type=int, default=300, help="explore phase: decisions allowed after an archive restart")
    P.add_argument("--collect-minutes", type=float, default=3.0, help="keep looking for a shorter lineage this long")
    P.add_argument("--snapshot-stride", type=int, default=6, help="backward phase: decisions between start states")
    P.add_argument("--advance-at", type=float, default=0.8, help="backward phase: band success rate to move back")
    P.add_argument("--spawn-share", type=float, default=0.1)
    P.add_argument("--random-share", type=float, default=0.2, help="backward phase: starts anywhere on the lineage")
    P.add_argument("--resume", type=Path, help="run folder: start from its latest.pt policy and its lineage (skip exploration)")
    P.add_argument("--weighted-starts", action="store_true", help="backward phase: favour start states the policy still fails")
    P.add_argument("--no-air-crouch", action="store_true", help="ignore crouch unless grounded")
    P.add_argument("--init-policy", type=Path, help="checkpoint whose weights initialise the policy (weights only)")
    P.add_argument("--crouch-tap", action="store_true", help="crouch only on the first control of a decision")
    P.add_argument("--mask-obs", action="store_true", help="zero the observation slots a real game cannot supply")
    P.add_argument("--action-noise", type=float, default=0.0, help="probability a decision is replaced by a random one")
    P.add_argument("--max-transitions", type=int, default=0, help="stop after this many simulator controls (0 = time limit only)")
    P.add_argument("--rnd", action="store_true", help="same as --curiosity rnd")
    P.add_argument("--curiosity", choices=("none", "rnd", "icm", "ngu"), default="none",
                   help="intrinsic reward with its own value stream (see curiosity.py)")
    P.add_argument("--rnd-coef", type=float, default=0.1, help="weight of the intrinsic advantage")
    P.add_argument("--int-gamma", type=float, default=0.99)
    P.add_argument("--success-bonus", type=float, default=0.0)
    P.add_argument("--damage-penalty", type=float, default=1.0)
    P.add_argument("--death-penalty", type=float, default=2.0)
    P.add_argument("--idle-penalty", type=float, default=1.0)
    P.add_argument("--grounded-progress", type=float, default=0.1)
    P.add_argument("--eval-every", type=int, default=15)
    P.add_argument("--eval-episodes", type=int, default=64)
    P.add_argument("--seed", type=int, default=0)
    P.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = P.parse_args()
    global MASK, AIR_CROUCH_MASK
    MASK = args.mask_obs
    AIR_CROUCH_MASK = args.no_air_crouch
    if args.crouch_tap:
        HOLD[:, 3] = 0.0

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    reward_cfg = DEFAULT_REWARD
    level, variant = derived_level(args.level, args.variant, reward_cfg, args.out)
    max_steps = json.loads(Path(level).read_text(encoding="utf8")).get("max_steps", 18000)
    n, T, R = args.num_envs, args.steps, args.repeat
    if args.gpu:
        from mario_rl.gpu import HostGpuBatchEnv, default_library
        # Evaluation and lineage replay use the CPU side of the same build.
        os.environ.setdefault("MARIO_RL_LIBRARY", str(default_library()))
        env = HostGpuBatchEnv(level, n, variant=variant, seed=args.seed)
    else:
        env = BatchEnv(level, variant=variant, num_envs=n, seed=args.seed)
    env.reset(seed=args.seed)
    feat = Featurizer(n, max_steps)
    goal = goal_position(level, variant)
    model = Policy(FEATURE_DIM, len(ACTIONS), args.hidden).to(device)
    if args.init_policy:
        model.load_state_dict(torch.load(args.init_policy, map_location=device, weights_only=False)["model"])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    bonus = int_value = bonus_opt = int_rms = None
    kind = "rnd" if args.rnd else args.curiosity
    if kind != "none":
        bonus = curiosity.make(kind, RND_IDX, device, len(ACTIONS), n)
        int_value = nn.Sequential(nn.Linear(FEATURE_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                                  nn.Linear(256, 1)).to(device)
        bonus_opt = torch.optim.Adam([p for p in bonus.parameters() if p.requires_grad] + list(int_value.parameters()),
                                     lr=args.lr, eps=1e-5)
        int_rms = curiosity.RunningStat((), device)

    def int_v(x):
        return int_value(((x - model.mean) / (model.var + 1e-6).sqrt()).clamp(-10, 10)).squeeze(-1)

    obs_buf = torch.zeros((T, n, FEATURE_DIM), device=device)
    act_buf = torch.zeros((T, n), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, n), device=device)
    rew_buf = torch.zeros((T, n), device=device)
    done_buf = torch.zeros((T, n), device=device)
    val_buf = torch.zeros((T, n), device=device)

    archive = Archive(rng)
    lineage_of = {}  # archive cell key -> list of action indices from the spawn
    start_lineage = [[] for _ in range(n)]  # lineage of the snapshot each slot started from
    act_log = ActionLog(n)
    from_spawn = np.ones(n, bool)
    seg_steps = np.zeros(n, int)
    ep_cap = np.full(n, 10**9)  # decisions allowed in this episode
    elapsed_dec = np.zeros(n, int)

    def distance():
        return np.linalg.norm(env.observations[:, :3] * 50.0 - goal, axis=1)

    grounded_best = distance()
    prev_health = np.rint(env.observations[:, 13] * 8).astype(int)
    phase = "pure" if args.strict else "explore"
    solutions = []  # (len, lineage)
    first_solution_time = None
    chain = None  # backward phase: list of snapshots along the lineage
    band_back = 0
    band_stats = []
    log = (args.out / "log.jsonl").open("a")
    stats = {"spawn_eps": 0, "spawn_succ": 0, "arch_eps": 0, "arch_succ": 0, "band_eps": 0, "band_succ": 0}
    t0 = time.perf_counter()
    total = 0
    best_eval = {"success_rate": -1.0}

    def spawn_slots(mask):
        env.reset_done(mask, seed=int(rng.integers(0, 2**31)))
        for i in np.flatnonzero(mask):
            start_lineage[i] = []

    def restart(done_mask):
        """Choose a start for each finished slot according to the current phase."""
        nonlocal chain
        idxs = np.flatnonzero(done_mask)
        if phase == "pure" or (phase == "explore" and not archive.cells):
            to_spawn = done_mask.copy()
        elif phase == "explore":
            to_spawn = done_mask & (rng.random(n) < args.start_fraction)
        else:
            to_spawn = done_mask & (rng.random(n) < args.spawn_share)
        if to_spawn.any():
            spawn_slots(to_spawn)
        for i in idxs:
            if to_spawn[i]:
                from_spawn[i] = True
                ep_cap[i] = 10**9
                start_idx[i] = 0
                continue
            from_spawn[i] = False
            mask = np.zeros(n, bool)
            mask[i] = True
            if phase == "explore":
                entry = archive.choose()
                env.restore(entry["snapshot"], mask)
                start_lineage[i] = lineage_of[entry["key"]]
                ep_cap[i] = args.segment
            else:
                length = len(chain)
                if rng.random() < args.random_share:
                    j = int(rng.integers(0, length))
                elif args.weighted_starts and succ_ema is not None:
                    w = (1.0 - succ_ema) + 0.02
                    j = int(rng.choice(length, p=w / w.sum()))
                else:
                    lo = max(0, length - 1 - band_back)
                    j = int(rng.integers(lo, length))
                env.restore(chain[j][0], mask)
                start_lineage[i] = chain[j][1]
                ep_cap[i] = int(1.6 * (len(lineage_full) - len(chain[j][1])) + 80)
                band_marker[i] = j >= max(0, length - 1 - band_back)
                start_idx[i] = j
        act_log.clear(idxs)
        elapsed_dec[idxs] = 0
        seg_steps[idxs] = 0
        d = distance()
        grounded_best[done_mask] = d[done_mask]
        prev_health[done_mask] = np.rint(env.observations[done_mask, 13] * 8).astype(int)

    band_marker = np.zeros(n, bool)
    lineage_full = []
    start_idx = np.full(n, -1)
    succ_ema = None

    def make_chain(lineage):
        """Replay the lineage and keep a snapshot every `snapshot-stride` decisions (and the last one)."""
        out = []
        # Start states are restored into `env`, so they are made on the same device.
        one = (HostGpuBatchEnv(level, 1, variant=variant) if args.gpu
               else BatchEnv(level, variant=variant, num_envs=1, seed=0))
        with one as e1:
            e1.reset(seed=0)
            for k in range(len(lineage) + 1):
                if k % args.snapshot_stride == 0:
                    out.append((e1.snapshot(0), list(lineage[:k])))
                if k < len(lineage):
                    reward, term, trunc = step_decision(e1, np.asarray([lineage[k]]), R)
                    if term[0] or trunc[0]:
                        break
        return out

    def do_eval(update, tag):
        nonlocal best_eval
        model.eval()
        g, executed_rec = evaluate(model, level, variant, args.eval_episodes, 1000 + update, device, True,
                               int(2.2 * (len(lineage_full) or 1000)) + 400, R, max_steps, record=True)
        s, _ = evaluate(model, level, variant, args.eval_episodes, 2000 + update, device, False,
                        int(2.2 * (len(lineage_full) or 1000)) + 400, R, max_steps)
        model.train()
        rec = {"eval": tag, "update": update, "transitions": total, "greedy": g, "sampled": s}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        torch.save({"model": model.state_dict(), "update": update, "transitions": total, "phase": phase,
                    "actions": ACTIONS.tolist(), "repeat": R, "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK}, args.out / "latest.pt")
        near = min(g["closest_goal_m_best"], s["closest_goal_m_best"])
        if near < best_eval.get("near", 1e9):  # furthest progress seen by an eval, kept even without a success
            best_eval["near"] = near
            torch.save({"model": model.state_dict(), "update": update, "near_m": near, "actions": ACTIONS.tolist(), "repeat": R,
                        "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK,
                        "curiosity": kind, "bonus": bonus.state_dict() if bonus is not None else None}, args.out / "closest.pt")
        if g["success_rate"] > 0 and (g["success_rate"] > best_eval["success_rate"]
                                      or (g["success_rate"] == best_eval["success_rate"] and s["success_rate"] > best_eval.get("s", -1))):
            best_eval.update({"success_rate": g["success_rate"], "s": s["success_rate"]})
            torch.save({"model": model.state_dict(), "update": update, "actions": ACTIONS.tolist(), "repeat": R,
                        "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK}, args.out / "best.pt")
            (args.out / f"greedy_spawn_decisions_u{update}.json").write_text(json.dumps(
                {"level": level.name, "variant": variant, "repeat": R, "greedy": g, "sampled": s, "update": update,
                 "decisions": executed_rec[0], "controls": executed_rec[1], "air_crouch_mask": AIR_CROUCH_MASK}))
        return g, s

    if args.resume:
        saved = torch.load(args.resume / "latest.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        doc = json.loads((args.resume / "lineage_decisions.json").read_text())
        lineage_full = doc["decisions"]
        ok, _ = replay_lineage(level, variant, lineage_full, R)
        assert ok, "lineage does not replay"
        (args.out / "lineage_decisions.json").write_text(json.dumps(doc))
        chain = make_chain(lineage_full)
        succ_ema = np.full(len(chain), 0.5)
        phase = "backward"
        band_back = len(chain)
        print(f"[resume] policy and {len(lineage_full)}-decision lineage from {args.resume}; {len(chain)} start states",
              flush=True)
        restart(np.ones(n, bool))
    deadline = t0 + args.hours * 3600
    update = 0
    while time.perf_counter() < deadline and (not args.max_transitions or total < args.max_transitions):
        update += 1
        ustart = time.perf_counter()
        wins = {"spawn": 0, "arch": 0, "band": 0}
        for step in range(T):
            x = torch.as_tensor(feat(env), device=device)
            with torch.no_grad():
                logits, value = model(x)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
            obs_buf[step], act_buf[step], logp_buf[step], val_buf[step] = x, action, dist.log_prob(action), value
            idx = action.cpu().numpy()
            if args.action_noise > 0:
                flip = rng.random(n) < args.action_noise
                idx = np.where(flip, rng.integers(0, len(ACTIONS), n), idx)
            reward, term, trunc = step_decision(env, idx, R)
            act_log.append(idx)
            elapsed_dec += 1
            success = (term | trunc) & (reward > SUCCESS_REWARD)
            native_end = term | trunc
            capped = (~native_end) & (elapsed_dec >= ep_cap)
            done = native_end | capped
            alive = ~native_end
            d = distance()
            pos = env.observations[:, :3] * 50.0
            health = np.rint(env.observations[:, 13] * 8).astype(int)
            reward = reward.copy()
            reward[term & ~success] += 5.0 - args.death_penalty
            reward[trunc & ~term & ~success] -= args.idle_penalty
            reward[success] += args.success_bonus
            grounded = alive & (env.observations[:, 12] > 0.5)
            gain = np.where(grounded, np.maximum(grounded_best - d, 0.0), 0.0)
            reward += args.grounded_progress * np.minimum(gain, 4.0)
            grounded_best = np.where(grounded, np.minimum(grounded_best, d), grounded_best)
            reward[alive & (health < prev_health)] -= args.damage_penalty
            prev_health = health
            if phase == "explore":
                keys = np.floor(pos / args.archive_cell).astype(int)
                elapsed = (1.0 - env.observations[:, 17]) * max_steps
                calm = (env.observations[:, 12] > 0.5) & (env.observations[:, 63] <= 0)
                for i in np.flatnonzero(alive & calm):
                    key = tuple(keys[i])
                    before = archive.cells.get(key)
                    old_snapshot = before["snapshot"] if before is not None else None
                    created = archive.offer(env, int(i), key, float(elapsed[i]), float(d[i]), int(health[i]))
                    entry = archive.cells[key]
                    if created or entry["snapshot"] is not old_snapshot:
                        entry["key"] = key
                        lineage_of[key] = start_lineage[i] + act_log[i]
            if capped.any():  # time limit only: bootstrap the value of the state reached
                with torch.no_grad():
                    rows = np.flatnonzero(capped)
                    tail = model(torch.as_tensor(feat(env), device=device)[rows])[1].cpu().numpy()
                reward[rows] += args.gamma * tail
            rew_buf[step] = torch.as_tensor(reward, device=device)
            done_buf[step] = torch.as_tensor(done, device=device, dtype=torch.float32)
            if done.any():
                for i in np.flatnonzero(done):
                    if phase == "backward":
                        if succ_ema is not None and start_idx[i] >= 0:
                            j0 = start_idx[i]
                            succ_ema[j0] += 0.05 * (float(success[i]) - succ_ema[j0])
                        if band_marker[i]:
                            stats["band_eps"] += 1
                            stats["band_succ"] += int(success[i])
                            band_stats.append(int(success[i]))
                            wins["band"] += int(success[i])
                    kind = "spawn" if from_spawn[i] else "arch"
                    if phase != "backward" or from_spawn[i]:
                        stats[f"{kind}_eps"] += 1
                        stats[f"{kind}_succ"] += int(success[i])
                        wins[kind] += int(success[i])
                    if success[i] and phase == "explore":
                        full = start_lineage[i] + act_log[i]
                        solutions.append((len(full), full))
                        if first_solution_time is None:
                            first_solution_time = time.perf_counter()
                            print(f"[explore] first star after {total:,} transitions, lineage {len(full)} decisions",
                                  flush=True)
                restart(done)
        total += n * T * R
        last_x = torch.as_tensor(feat(env), device=device)
        with torch.no_grad():
            nv = model(last_x)[1]
        model.update_stats(obs_buf.reshape(-1, FEATURE_DIM))
        extra = {}
        if bonus is not None:
            with torch.no_grad():
                nov = bonus.rewards(obs_buf, act_buf, done_buf, last_x)
                int_rms.update(nov.reshape(-1))
                int_r = nov / (int_rms.var.sqrt() + 1e-8)
                ival = int_v(obs_buf)
                inv = int_v(last_x)
                int_adv = torch.zeros_like(int_r)
                ilast = torch.zeros(n, device=device)
                for step in reversed(range(T)):
                    inxt = inv if step == T - 1 else ival[step + 1]
                    inon = 1.0 - done_buf[step] if bonus.episodic else 1.0
                    idelta = int_r[step] + args.int_gamma * inxt * inon - ival[step]
                    ilast = idelta + args.int_gamma * args.lam * inon * ilast
                    int_adv[step] = ilast
                int_tgt = int_adv + ival
            extra = {"bonus_raw": round(float(nov.mean()), 5), "int_r_mean": round(float(int_r.mean()), 3)}
        adv = torch.zeros_like(rew_buf)
        last = torch.zeros(n, device=device)
        for step in reversed(range(T)):
            nxt = nv if step == T - 1 else val_buf[step + 1]
            nonterm = 1.0 - done_buf[step]
            delta = rew_buf[step] + args.gamma * nxt * nonterm - val_buf[step]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[step] = last
        tgt = adv + val_buf
        if bonus is not None:
            extra["adv_ext_std"] = round(float(adv.std()), 3)
            extra["adv_int_std"] = round(float(int_adv.std()), 3)
            adv = adv + args.rnd_coef * int_adv
            b_itgt = int_tgt.reshape(-1)
            b_next = torch.cat([obs_buf[1:], last_x[None]], 0).reshape(-1, FEATURE_DIM)
            b_alive = 1.0 - done_buf.reshape(-1)
        b_obs, b_act, b_logp = obs_buf.reshape(-1, FEATURE_DIM), act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_tgt = adv.reshape(-1), tgt.reshape(-1)
        for _ in range(args.epochs):
            order = torch.randperm(T * n, device=device)
            for b in range(0, T * n, args.minibatch):
                ix = order[b:b + args.minibatch]
                logits, value = model(b_obs[ix])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(b_act[ix]) - b_logp[ix]).exp()
                a = b_adv[ix]
                a = (a - a.mean()) / (a.std() + 1e-8)
                loss = (-torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                        + 0.5 * 0.5 * (value - b_tgt[ix]).pow(2).mean() - args.entropy * dist.entropy().mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                if bonus is not None:
                    rloss = (bonus.loss(b_obs[ix], b_next[ix], b_act[ix], b_alive[ix])
                             + 0.5 * (int_v(b_obs[ix]) - b_itgt[ix]).pow(2).mean())
                    bonus_opt.zero_grad()
                    rloss.backward()
                    nn.utils.clip_grad_norm_(int_value.parameters(), 0.5)
                    bonus_opt.step()

        # phase transitions -------------------------------------------------------------------------------------------
        if phase == "explore" and first_solution_time is not None and \
                time.perf_counter() - first_solution_time > args.collect_minutes * 60:
            solutions.sort(key=lambda s: s[0])
            lineage_full = solutions[0][1]
            lineage_controls = []
            ok, final = replay_lineage(level, variant, lineage_full, R, lineage_controls)
            print(f"[explore] best lineage {len(lineage_full)} decisions, replay from spawn reaches star: {ok}",
                  flush=True)
            (args.out / "lineage_decisions.json").write_text(json.dumps(
                {"level": level.name, "variant": variant, "repeat": R, "replay_ok": ok, "decisions": lineage_full,
                 "controls": lineage_controls, "note": "self-generated by the PPO policy's sampled "
                 "actions during Go-Explore-style exploration; used only to place start states"}))
            if not ok:
                print("lineage does not replay deterministically; continuing exploration", flush=True)
                solutions = []
                first_solution_time = None
            else:
                archive.close()
                lineage_of.clear()
                chain = make_chain(lineage_full)
                phase = "backward"
                succ_ema = np.full(len(chain), 0.5)
                band_back = 2
                print(f"[backward] {len(chain)} start states every {args.snapshot_stride} decisions", flush=True)
                # restart every slot from the new curriculum
                restart(np.ones(n, bool))
        if phase == "backward" and len(band_stats) >= 200:
            rate = float(np.mean(band_stats[-200:]))
            if rate >= args.advance_at and band_back < len(chain):
                band_back = min(len(chain), band_back + max(1, band_back // 6))
                band_stats.clear()
        seconds = time.perf_counter() - t0
        record = {"update": update, "transitions": total, "minutes": round(seconds / 60, 1),
                  "sps": round(total / seconds), "phase": phase, "archive_cells": len(archive.cells),
                  "band_back": band_back, "chain": len(chain) if chain else 0,
                  "closest_m": round(float(grounded_best.min()), 1), **wins, **stats, **extra}
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        if update % args.eval_every == 0:
            do_eval(update, phase)
    do_eval(update, "final")
    torch.save({"model": model.state_dict(), "actions": ACTIONS.tolist(), "repeat": R, "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK}, args.out / "final.pt")
    env.close()


if __name__ == "__main__":
    main()
