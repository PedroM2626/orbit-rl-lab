"""Pure-RL PPO for the Sunshine secret courses' first visits (no FLUDD), with no human route and no demonstration.

The ten first visits without FLUDD are `main` of coro_ex0/1/2/4/5, mam_ex0, monte_ex0, rico_ex1, sirena_ex0/1
(docs/IMPORT_SUNSHINE.md).  Nothing here imitates anything: no behaviour cloning, no recorded or searched route, no
human waypoints (the levels have none; a level with waypoints is refused).  The reward is the simulator's Shine/damage
reward plus a count-based novelty bonus, a ratcheted grounded approach to the Shine and idle/death penalties.

Modes
  --strict            PPO from the canonical spawn only.  No snapshot restores of any kind.
  (default)           Go-Explore-style RL: part of the episodes restart from exact simulator snapshots of cells the
                      policy itself reached (needs the simulator, not the real game), until the policy's own
                      exploration reaches the Shine.  The action list that led there (the "lineage", built only from
                      the policy's own sampled actions) then defines a start-state curriculum: PPO is trained with
                      the reward alone from snapshots further and further back along it (the "backward algorithm"),
                      ending at the canonical spawn.  The policy is trained by policy gradient only; the lineage
                      supplies start states, never labels.
Actions are `ACTIONS`: eight-column Sunshine controls [x, z, jump, crouch, spin, dive, nozzle switch, pitch] without
the FLUDD columns (there is no FLUDD in these visits).  One decision is `--repeat` simulator controls; jump and dive
are tapped by default. --hold-jump adds separate held jump actions.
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

from mario_rl import BatchEnv  # noqa: E402
from train_ppo_explore import DEFAULT_REWARD, SUCCESS_REWARD, Archive, derived_level, goal_position  # noqa: E402

DIAG = math.sqrt(0.5)
DIRS = [(0.0, -1.0), (DIAG, -DIAG), (1.0, 0.0), (DIAG, DIAG), (0.0, 1.0), (-DIAG, DIAG), (-1.0, 0.0), (-DIAG, -DIAG)]


class CountArchive(Archive):
    """The shared archive with an adjustable pull towards cells near the goal in a straight line."""

    def __init__(self, rng, goal_bias, height_bias=0.0, frontier_exp=4.0):
        super().__init__(rng)
        self.goal_bias = goal_bias
        self.height_bias = height_bias
        self.frontier_exp = float(frontier_exp)

    def choose(self):
        return self.choose_many(1)[0]

    def choose_many(self, count):
        """Rank once per restart. Update the sampled cell's weight after each draw."""
        if not count:
            return []
        entries = list(self.cells.values())
        distance = np.array([e["distance"] for e in entries])
        chosen = np.array([e["chosen"] for e in entries], dtype=np.float64)
        seen = np.array([e["seen"] for e in entries], dtype=np.float64)
        rank = distance.argsort().argsort() / max(len(entries) - 1, 1)
        bonus = np.zeros_like(seen) if self.solved else 0.5 / np.sqrt(seen)
        bias = np.ones_like(rank) if self.solved else 1.0 + self.goal_bias * (1.0 - rank) ** self.frontier_exp
        if self.height_bias and not self.solved:
            y = np.array([e.get("key", (0, 0, 0))[1] for e in entries], dtype=np.float64)
            bias = bias * (1.0 + self.height_bias * ((y - y.min()) / max(y.max() - y.min(), 1.0)) ** 8)
        weight = (1.0 / np.sqrt(1 + chosen) + bonus) * bias
        picks = []
        for _ in range(count):
            i = self.rng.choice(len(entries), p=weight / weight.sum())
            picks.append(entries[i])
            entries[i]["chosen"] += 1
            weight[i] = (1.0 / np.sqrt(1 + entries[i]["chosen"]) + bonus[i]) * bias[i]
        return picks


def archive_text(archive, lineage_of, meta):
    """The archive as plain data. Snapshots only live inside the process, so each cell keeps its actions from the spawn."""
    cells = [{"cell": [int(v) for v in key], "lineage": [int(a) for a in lineage_of[key]], "elapsed": float(e["elapsed"]),
              "distance": float(e["distance"]), "health": int(e["health"]), "chosen": int(e["chosen"]),
              "seen": int(e["seen"])} for key, e in archive.cells.items()]
    return json.dumps({**meta, "cells": cells})


def write_archive(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def restore_archive(env, archive, cells, goal, repeat, cell_size, seed=0):
    """Rebuild the snapshots by replaying each cell's actions from the spawn, one cell per environment.

    A cell is kept only if the replay ends where it was recorded. Returns the actions of the kept cells."""
    lineage_of = {}
    n = env.num_envs
    for first in range(0, len(cells), n):
        group = cells[first:first + n]
        env.reset(seed=seed)
        lengths = np.array([len(c["lineage"]) for c in group])
        table = np.zeros((n, int(lengths.max())), np.int64)
        for i, c in enumerate(group):
            table[i, :lengths[i]] = c["lineage"]
        alive = np.ones(len(group), bool)
        for step in range(int(lengths.max()) + 1):
            for i in np.flatnonzero(alive & (lengths == step)):
                c, position = group[i], env.observations[i, :3] * 50.0
                key = tuple(c["cell"])
                if (tuple(np.floor(position / cell_size).astype(int).tolist()) == key[:3]  # a fourth entry is a time slot
                        and abs(float(np.linalg.norm(position - goal)) - c["distance"]) < 0.05):
                    archive.cells[key] = {"snapshot": env.snapshot(int(i)), "key": key,
                                          **{k: c[k] for k in ("elapsed", "distance", "health", "chosen", "seen")}}
                    lineage_of[key] = c["lineage"]
            if step == table.shape[1]:
                break
            _, terminated, truncated = step_decision(env, table[:, step], repeat)
            alive &= ~((terminated | truncated)[:len(group)] & (lengths > step + 1))
    return lineage_of


def build_actions():
    """Eight-column rows [x, z, jump, crouch, spin, dive, switch, pitch].  Index 0 idle; 1-8 run; 9-16 run+jump;
    17 crouch; 18 crouch+jump; 19-26 run+crouch+jump; 27-34 run+dive; 35 dive."""
    def row(x=0.0, z=0.0, jump=0.0, crouch=0.0, dive=0.0):
        return [x, z, jump, crouch, 0.0, dive, 0.0, 0.0]

    rows = [row()]
    rows += [row(x, z) for x, z in DIRS]
    rows += [row(x, z, jump=1) for x, z in DIRS]
    rows += [row(crouch=1), row(jump=1, crouch=1)]
    rows += [row(x, z, jump=1, crouch=1) for x, z in DIRS]
    rows += [row(x, z, dive=1) for x, z in DIRS]
    rows += [row(dive=1)]
    return np.asarray(rows, dtype=np.float32)


def action_tables(talk=False, crouch_tap=False, hold_jump=False, spin_actions=False):
    actions = build_actions()
    if talk:
        talk_row = np.zeros((1, 8), np.float32)
        talk_row[0, 4] = 1.0
        actions = np.concatenate([actions, talk_row])
    held = actions.copy()
    held[:, [2, 4, 5]] = 0
    if hold_jump:
        # Keep every old index stable for saved lineages. Consecutive held actions
        # maintain jump until the policy releases it, including across decisions.
        jumps = actions[actions[:, 2] > 0]
        actions = np.concatenate([actions, jumps])
        held = np.concatenate([held, jumps])
    if spin_actions:
        # Galaxy directional run+spin actions appended after existing indices.
        spins = np.asarray([[x, z, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] for x, z in DIRS], dtype=np.float32)
        spins_held = spins.copy()
        spins_held[:, 4] = 0.0
        actions = np.concatenate([actions, spins])
        held = np.concatenate([held, spins_held])
    if crouch_tap:
        held[:, 3] = 0
    return actions, held


ACTIONS, HOLD = action_tables()


def load_weights(model, saved):
    """Warm start an expanded policy without changing existing action indices."""
    original = np.asarray(saved["actions"], np.float32)
    size = len(original)
    if not np.array_equal(original, ACTIONS[:size]):
        raise ValueError("checkpoint action order differs from training")
    state = dict(saved["model"])
    if size != len(ACTIONS):
        extra = ACTIONS[size:]
        if not np.all((extra[:, 2] == 1) | (extra[:, 4] == 1)):
            raise ValueError("only held jumps or spin actions may be appended to a saved policy")
        source = []
        for row in extra:
            matches = np.flatnonzero((original == row).all(1))
            if len(matches):
                source.append(int(matches[0]))
            else:
                base = row.copy()
                base[4] = 0.0
                source.append(int(np.flatnonzero((original == base).all(1))[0]))
        for name in ("policy.weight", "policy.bias"):
            tail = state[name][source].clone()
            if name == "policy.bias":
                tail -= 0.5
            state[name] = torch.cat([state[name], tail])
    model.load_state_dict(state)


def save_checkpoint(data, path):
    """A crash during serialization must leave the last usable checkpoint intact."""
    tmp = path.with_suffix(".pt.tmp")
    torch.save({**data, "held_actions": HOLD.tolist()}, tmp)
    tmp.replace(path)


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
MASK_COUNTERS = False  # --mask-counters: zero the coin and star counters (14:17), which tell where on a recorded route a start lies
MASK_CLOCK = False  # --mask-clock: zero episode-clock (slot 17) and sin/cos phase tail for phase-invariant Dolphin transfer


class Featurizer:
    def __init__(self, n, max_steps):
        self.rays = np.empty((n, len(RAYS)), np.float32)
        self.max_steps = max_steps
        self.n = n

    def __call__(self, env):
        if hasattr(env, "observations_tensor"):
            raw = env.observations_tensor
            rays = env.sense_body_tensor(RAYS, 12.0)
            return self.from_tensors(raw, rays)
        raw = env.observations
        if MASK:
            raw = raw.copy()
            raw[:, 14:17] = 0.0  # coin/star counters
            raw[:, 24:64] = 0.0  # nearby collectibles, enemies, mechanisms (relative to the simulator body), cooldowns
        sense = env.sense_body if env.has_fast_rollout else env.sense  # same rays, built natively
        sense(directions=RAYS, max_distance=12.0, out=self.rays)
        seconds = (1.0 - raw[:, 17]) * self.max_steps / 30.0
        phase = [f(2 * math.pi * seconds / p) for p in PERIODS for f in (np.sin, np.cos)]
        out = np.concatenate([raw, np.clip(self.rays / 12.0, 0, 1), np.stack(phase, 1), (seconds / 60.0)[:, None]],
                             axis=1).astype(np.float32)
        if MASK_COUNTERS:
            out[:, 14:17] = 0.0
        if MASK_CLOCK:
            out[:, 17] = 0.0
            out[:, 64 + len(RAYS):] = 0.0
        return out

    def from_tensors(self, raw, rays):
        seconds = (1.0 - raw[:, 17:18]) * self.max_steps / 30.0
        if not hasattr(self, "periods") or self.periods.device != raw.device:
            self.periods = raw.new_tensor(PERIODS)
        angles = 2 * math.pi * seconds / self.periods
        phase = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        result = torch.cat((raw, (rays / 12.0).clamp_(0, 1), phase, seconds / 60.0), 1)
        if MASK:
            result[:, 14:17] = 0
            result[:, 24:64] = 0
        if MASK_COUNTERS:
            result[:, 14:17] = 0
        if MASK_CLOCK:
            result[:, 17] = 0
            result[:, 64 + len(RAYS):] = 0
        return result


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
        # Captured CUDA operations retain the addresses of these buffers.
        self.var.copy_((self.var * self.count + bv * n + delta.pow(2) * self.count * n / total) / total)
        self.count.copy_(total)

    def hidden(self, x):
        return self.body(((x - self.mean) / (self.var + 1e-6).sqrt()).clamp(-10, 10))

    def forward(self, x):
        h = self.hidden(x)
        return self.policy(h), self.value(h).squeeze(-1)


RND_IDX = list(range(0, 14)) + list(range(64, 64 + len(RAYS)))  # kinematics, grounded, health and the lidar; no clock


class RunningStat:
    def __init__(self, shape, device):
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = torch.tensor(1e-4, device=device)

    def update(self, batch):
        bm, bv, n = batch.mean(0), batch.var(0, unbiased=False), batch.shape[0]
        delta, total = bm - self.mean, self.count + n
        self.mean = self.mean + delta * n / total
        self.var = (self.var * self.count + bv * n + delta.pow(2) * self.count * n / total) / total
        self.count = total


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Rnd(nn.Module):
    """Random Network Distillation (Burda et al. 2018): intrinsic reward = predictor error against a fixed random net."""

    def __init__(self, device, out=64):
        super().__init__()
        dim = len(RND_IDX)
        self.target, self.predictor = _mlp(dim, 128, out), _mlp(dim, 256, out)
        for prm in self.target.parameters():
            prm.requires_grad_(False)
        self.stat = RunningStat(dim, device)
        self.register_buffer("columns", torch.tensor(RND_IDX, device=device), persistent=False)

    def novelty(self, x):
        z = x.index_select(-1, self.columns)
        z = ((z - self.stat.mean) / (self.stat.var + 1e-6).sqrt()).clamp(-5, 5)
        with torch.no_grad():
            tgt = self.target(z)
        return (self.predictor(z) - tgt).pow(2).mean(-1)


AIR_CROUCH_MASK = False  # --no-air-crouch: crouch is ignored unless grounded (in the game it starts a ground pound)


@torch.no_grad()
def intrinsic_rollout(rnd, int_v, obs, tail, done, chunk=32768):
    """Cap temporary MLP activations even for thousands of parallel environments."""
    flat = obs.flatten(0, 1)
    rnd.stat.update(flat.index_select(-1, rnd.columns))
    values = torch.empty_like(done)
    novelty = torch.empty_like(done)
    n = len(tail)
    # Next observation for the last decision comes from the next rollout.
    for source, dest in ((flat[n:], novelty.flatten()[:-n]), (tail, novelty[-1])):
        for start in range(0, len(source), chunk):
            dest[start:start + chunk] = rnd.novelty(source[start:start + chunk])
    for start in range(0, len(flat), chunk):
        values.flatten()[start:start + chunk] = int_v(flat[start:start + chunk])
    return novelty * (1 - done), values, int_v(tail)


def step_decision(env, action_idx, repeat, log=None):
    """One decision = `repeat` simulator controls. Returns summed reward, terminated, truncated."""
    if log is None and env.has_fast_rollout:  # the loop below in one native call
        _, reward, term, trunc, _ = env.step_repeat(ACTIONS[action_idx], HOLD[action_idx], repeat, AIR_CROUCH_MASK)
        return reward.copy(), term.copy(), trunc.copy()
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
def evaluate(model, level, variant, episodes, seed, device, greedy, cap, repeat, max_steps, record=False,
             native_success=False, library=None):
    """From the canonical spawn only. Returns metrics and (optionally) the per-control action rows of env 0."""
    goal = goal_position(level, variant)
    with BatchEnv(level, variant=variant, num_envs=episodes, seed=seed, library=library) as env:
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
            if native_success:
                for i in np.flatnonzero(newly):
                    win[i] = term[i] and not trunc[i] and env.state(int(i))["success"]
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
    """Per-simulator-control eight-column rows for a list of action indices."""
    rows = []
    for a in decisions:
        for k in range(repeat):
            rows.append((ACTIONS if k == 0 else HOLD)[a].tolist())
    return rows


def one_env(level, variant, gpu=False):
    """A single environment on the side the training runs on."""
    if gpu:
        from mario_rl.gpu import batch_env  # needs PyTorch with CUDA
        return batch_env(level, variant, 1, gpu=True)
    return BatchEnv(level, variant=variant, num_envs=1, seed=0)


def replay_lineage(level, variant, lineage, repeat, log=None, gpu=False):
    """Deterministic replay from the canonical spawn; True when it ends in a star."""
    with one_env(level, variant, gpu) as env:
        env.reset(seed=0)
        for a in lineage:
            reward, term, trunc = step_decision(env, np.asarray([a]), repeat, log)
            if term[0] or trunc[0]:
                return bool(reward[0] > SUCCESS_REWARD), env.state()
        return False, env.state()


def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("--level", type=Path, default=Path("levels/sms_rico_ex1_original.json"))
    P.add_argument("--variant", default="main")
    P.add_argument("--out", type=Path, required=True)
    P.add_argument("--strict", action="store_true", help="PPO from the spawn only: no archive, no restores")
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
    P.add_argument("--resume-archive", type=Path, help="run folder: rebuild its exploration archive from archive.json and "
                   "go on exploring, with its latest.pt policy and novelty networks")
    P.add_argument("--frontier", type=int, default=0, help="backward phase: start most episodes within this many start states of "
                   "the latest one the policy still fails (0 = the original receding band)")
    P.add_argument("--frontier-run", type=int, default=0, help="with --frontier: count a start state as failing only if this "
                   "many states in a row from it mostly fail (0: the mean of four)")
    P.add_argument("--weighted-starts", action="store_true", help="backward phase: favour start states the policy still fails")
    P.add_argument("--no-air-crouch", action="store_true", help="ignore crouch unless grounded")
    P.add_argument("--init-policy", type=Path, help="checkpoint whose weights initialise the policy (weights only)")
    P.add_argument("--crouch-tap", action="store_true", help="crouch only on the first control of a decision")
    P.add_argument("--mask-obs", action="store_true", help="zero the observation slots a real game cannot supply")
    P.add_argument("--action-noise", type=float, default=0.0, help="exploration: probability a decision is replaced by a random one")
    P.add_argument("--max-transitions", type=int, default=0, help="stop after this many simulator controls (0 = time limit only)")
    P.add_argument("--rnd", action="store_true", help="add a Random Network Distillation intrinsic reward (non-episodic stream)")
    P.add_argument("--rnd-coef", type=float, default=0.1, help="weight of the intrinsic advantage")
    P.add_argument("--int-gamma", type=float, default=0.99)
    P.add_argument("--success-bonus", type=float, default=0.0)
    P.add_argument("--damage-penalty", type=float, default=1.0)
    P.add_argument("--death-penalty", type=float, default=2.0)
    P.add_argument("--idle-penalty", type=float, default=1.0)
    P.add_argument("--sticky-explore", type=float, default=0.0, help="exploration phase: fraction of environments that take "
                   "random actions held over several decisions instead of the policy's (Go-Explore style)")
    P.add_argument("--sticky-keep", type=float, default=0.85, help="with --sticky-explore: probability of repeating the last action")
    P.add_argument("--idle-steps", type=int, default=300, help="controls without a new closest distance (or item) before an "
                   "episode is cut; 0 never cuts (secret courses can lead away from the Shine for longer)")
    P.add_argument("--height-bias", type=float, default=0.0,
                   help="exploration: restart more often from the highest places the run reached")
    P.add_argument("--time-cells", type=float, default=0.0,
                   help="exploration: keep a place reached in another time slot of this many seconds as another "
                        "restart point, for things that appear and vanish (0: off)")
    P.add_argument("--wall-cells", action="store_true",
                   help="count wall slides like landings for the climb bonus, and restart exploration from them: "
                        "a chain of wall kicks climbs without ever landing")
    P.add_argument("--goal-bias", type=float, default=3.0, help="exploration phase: extra weight (up to 1+this) of archive "
                   "cells near the Shine in a straight line; 0 chooses by visit counts alone, for courses with dead ends")
    P.add_argument("--frontier-exp", type=float, default=4.0, help="exploration phase: sharpness exponent on (1 - rank) for frontier cell sampling")
    P.add_argument("--grounded-progress", type=float, default=0.1)
    P.add_argument("--eval-every", type=int, default=15)
    P.add_argument("--eval-original", action="store_true",
                   help="evaluate the frozen policy on the input level by its native success flag")
    P.add_argument("--checkpoint-every", type=int, default=5,
                   help="save progress before evaluation and every N updates (0 for evaluation only)")
    P.add_argument("--cuda-trace", action="store_true",
                   help="synchronize and log phase boundaries to cuda_trace.jsonl for fault diagnosis")
    P.add_argument("--resume-band", type=int, default=0, help="with --resume: start the backward curriculum this many start states from the goal (0 = sample the whole route)")
    P.add_argument("--hold-jump", action="store_true", help="also learn held jumps, keeping the original taps")
    P.add_argument("--climb-bonus", type=float, default=0.0,
                   help="reward per new metre landed above the previous highest landing, capped at goal height")
    P.add_argument("--talk", action="store_true", help="add a 37th action that presses spin: the only way to start an NPC throw")
    P.add_argument("--spin-actions", action="store_true", help="append 8 directional run+spin actions for Galaxy Launch Stars and mid-air spins")
    P.add_argument("--stop-at", type=float, default=0.0, help="stop once greedy and sampled success from the spawn both reach this")
    P.add_argument("--eval-episodes", type=int, default=64)
    P.add_argument("--seed", type=int, default=0)
    P.add_argument("--gpu", action="store_true", help="step the training environments on the GPU (tools/build.ps1 -Gpu); pays off from thousands of --num-envs")
    P.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = P.parse_args()
    global MASK, AIR_CROUCH_MASK
    MASK = args.mask_obs
    AIR_CROUCH_MASK = args.no_air_crouch
    global ACTIONS, HOLD
    if args.eval_every < 1 or args.checkpoint_every < 0:
        P.error("eval-every must be positive and checkpoint-every must be nonnegative")
    if args.cuda_trace and torch.device(args.device).type != "cuda":
        P.error("--cuda-trace requires a CUDA policy")
    if args.resume and args.resume_archive:
        P.error("choose either --resume or --resume-archive")
    if args.strict and (args.resume or args.resume_archive):
        P.error("--strict cannot restore a training archive or a lineage")
    if args.hold_jump and args.repeat < 2:
        P.error("--hold-jump needs --repeat at least 2")
    if args.climb_bonus < 0 or not math.isfinite(args.climb_bonus):
        P.error("--climb-bonus must be finite and nonnegative")
    ACTIONS, HOLD = action_tables(args.talk, args.crouch_tap, args.hold_jump, args.spin_actions)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "training_args.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    reward_cfg = {**DEFAULT_REWARD, "idle_steps": args.idle_steps}
    level, variant = derived_level(args.level, args.variant, reward_cfg, args.out)
    max_steps = json.loads(Path(level).read_text(encoding="utf8")).get("max_steps", 18000)
    n, T, R = args.num_envs, args.steps, args.repeat
    if args.gpu:
        from mario_rl.gpu import batch_env, default_library  # needs PyTorch with CUDA

        # Evaluation uses the CPU side of the same build.
        os.environ.setdefault("MARIO_RL_LIBRARY", str(default_library()))
        env = batch_env(level, variant, n, args.seed, gpu=True)
    else:
        env = BatchEnv(level, variant=variant, num_envs=n, seed=args.seed)
    env.reset(seed=args.seed)
    feat = Featurizer(n, max_steps)
    goal = goal_position(level, variant)
    model = Policy(FEATURE_DIM, len(ACTIONS), args.hidden).to(device)
    if args.init_policy:
        load_weights(model, torch.load(args.init_policy, map_location=device, weights_only=False))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    rnd = int_value = rnd_opt = int_rms = None
    if args.rnd:
        rnd = Rnd(device).to(device)
        int_value = nn.Sequential(nn.Linear(FEATURE_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                                  nn.Linear(256, 1)).to(device)
        rnd_opt = torch.optim.Adam(list(rnd.predictor.parameters()) + list(int_value.parameters()), lr=args.lr, eps=1e-5)
        int_rms = RunningStat((), device)

    def int_v(x):
        return int_value(((x - model.mean) / (model.var + 1e-6).sqrt()).clamp(-10, 10)).squeeze(-1)

    obs_buf = torch.zeros((T, n, FEATURE_DIM), device=device)
    act_buf = torch.zeros((T, n), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, n), device=device)
    rew_buf = torch.zeros((T, n), device=device)
    done_buf = torch.zeros((T, n), device=device)
    val_buf = torch.zeros((T, n), device=device)

    archive = CountArchive(rng, args.goal_bias, args.height_bias, args.frontier_exp)
    archive_meta = {"level": args.level.name, "variant": args.variant, "repeat": R, "actions": len(ACTIONS),
                    "cell_size": args.archive_cell, "crouch_tap": args.crouch_tap,
                    "air_crouch_mask": AIR_CROUCH_MASK}
    best_m = float("inf")  # the closest any episode of this run has stood to the Shine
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
    landing_y = env.observations[:, 1] * 50.0
    highest_y = float(landing_y.max())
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
        front = frontier() if phase == "backward" and args.frontier else 0
        if to_spawn.any():
            spawn_slots(to_spawn)
        band_marker[idxs] = False
        if phase == "explore":
            starts = iter(archive.choose_many(np.count_nonzero(done_mask & ~to_spawn)))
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
                entry = next(starts)
                env.restore(entry["snapshot"], mask)
                start_lineage[i] = lineage_of[entry["key"]]
                ep_cap[i] = args.segment
            else:
                length = len(chain)
                if rng.random() < args.random_share:
                    j = int(rng.integers(0, length))
                elif args.frontier:
                    j = int(rng.integers(max(0, front - args.frontier), min(length, front + args.frontier + 1)))
                elif args.weighted_starts and succ_ema is not None:
                    w = (1.0 - succ_ema) + 0.02
                    j = int(rng.choice(length, p=w / w.sum()))
                else:
                    lo = max(0, length - 1 - band_back)
                    j = int(rng.integers(lo, length))
                env.restore(chain[j][0], mask)
                start_lineage[i] = chain[j][1]
                ep_cap[i] = int(1.6 * (len(lineage_full) - len(chain[j][1])) + 80)
                band_marker[i] = (abs(j - front) <= args.frontier) if args.frontier else j >= max(0, length - 1 - band_back)
                start_idx[i] = j
        act_log.clear(idxs)
        for i in idxs:
            elapsed_dec[i] = 0
            seg_steps[i] = 0
        d = distance()
        grounded_best[done_mask] = d[done_mask]
        landing_y[done_mask] = env.observations[done_mask, 1] * 50.0
        prev_health[done_mask] = np.rint(env.observations[done_mask, 13] * 8).astype(int)

    band_marker = np.zeros(n, bool)
    sticky = np.arange(n) < int(round(args.sticky_explore * n))
    learn_buf = torch.ones((T, n), dtype=torch.bool, device=device)
    held = rng.integers(0, len(ACTIONS), n)
    lineage_full = []
    start_idx = np.full(n, -1)
    succ_ema = None

    def frontier():
        """The latest start state (by four-state mean) from which the policy still mostly fails; 0 if none."""
        # The last two snapshots can lie past the Shine, so they never count as failures.
        run = args.frontier_run
        for j in range(len(chain) - (run + 2 if run else 3), -1, -1):
            # A state the lineage left in a bad position fails alone; with --frontier-run it does not pull training.
            if (succ_ema[j:j + run].max() if run else succ_ema[j:j + 4].mean()) < 0.5:
                return j
        return 0

    def make_chain(lineage):
        """Replay the lineage and keep a snapshot every `snapshot-stride` decisions (and the last one)."""
        out = []
        # Start states are restored into `env`, so they are made on the same side.
        with one_env(level, variant, args.gpu) as e1:
            e1.reset(seed=0)
            for k in range(len(lineage) + 1):
                if k % args.snapshot_stride == 0:
                    out.append((e1.snapshot(0), list(lineage[:k])))
                if k < len(lineage):
                    reward, term, trunc = step_decision(e1, np.asarray([lineage[k]]), R)
                    if term[0] or trunc[0]:
                        break
        return out

    saved_update = -1

    def checkpoint(update):
        nonlocal saved_update
        if update == saved_update:
            return
        archive_data = {}
        if phase == "explore" and archive.cells:
            archive_data["archive_json"] = archive_text(archive, lineage_of, archive_meta)
        novelty = {} if rnd is None else {"rnd": rnd.state_dict(), "int_value": int_value.state_dict(),
                                          "novelty_stats": [(s.mean, s.var, s.count) for s in (rnd.stat, int_rms)]}
        save_checkpoint({"model": model.state_dict(), "update": update, "transitions": total, "phase": phase, **novelty, **archive_data,
                    "actions": ACTIONS.tolist(), "repeat": R, "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK}, args.out / "latest.pt")
        if archive_data:
            write_archive(args.out / "archive.json", archive_data["archive_json"])
        saved_update = update

    def do_eval(update, tag):
        nonlocal best_eval
        checkpoint(update)
        trace(update, "evaluation")
        eval_start = time.perf_counter()
        model.eval()
        eval_level = args.level if args.eval_original else level
        cap = int(2.2 * (len(lineage_full) or 1000)) + 400
        g, executed_rec = evaluate(model, eval_level, variant, args.eval_episodes, 1000 + update, device, True,
                                   cap, R, max_steps, record=True, native_success=args.eval_original)
        s, _ = evaluate(model, eval_level, variant, args.eval_episodes, 2000 + update, device, False,
                        cap, R, max_steps, native_success=args.eval_original)
        model.train()
        now = time.perf_counter()
        rec = {"eval": tag, "update": update, "transitions": total, "greedy": g, "sampled": s,
               "elapsed_s": round(now - t0, 6), "evaluation_s": round(now - eval_start, 6)}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        near = min(g["closest_goal_m_best"], s["closest_goal_m_best"])
        if near < best_eval.get("near", 1e9):  # furthest progress seen by an eval, kept even without a success
            best_eval["near"] = near
            save_checkpoint({"model": model.state_dict(), "update": update, "near_m": near, "actions": ACTIONS.tolist(), "repeat": R,
                        "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK,
                        "rnd": rnd.state_dict() if rnd is not None else None}, args.out / "closest.pt")
        if g["success_rate"] > 0 and (g["success_rate"] > best_eval["success_rate"]
                                      or (g["success_rate"] == best_eval["success_rate"] and s["success_rate"] > best_eval.get("s", -1))):
            best_eval.update({"success_rate": g["success_rate"], "s": s["success_rate"]})
            save_checkpoint({"model": model.state_dict(), "update": update, "actions": ACTIONS.tolist(), "repeat": R,
                        "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK}, args.out / "best.pt")
            (args.out / f"greedy_spawn_decisions_u{update}.json").write_text(json.dumps(
                {"level": level.name, "variant": variant, "repeat": R, "greedy": g, "sampled": s, "update": update,
                 "decisions": executed_rec[0], "controls": executed_rec[1], "air_crouch_mask": AIR_CROUCH_MASK}))
        return g, s

    if args.resume:
        saved = torch.load(args.resume / "latest.pt", map_location=device, weights_only=False)
        load_weights(model, saved)
        doc = json.loads((args.resume / "lineage_decisions.json").read_text())
        if doc.get("repeat", R) != R or saved["repeat"] != R:
            raise ValueError("resume requires the recorded action repeat")
        lineage_full = doc["decisions"]
        ok, _ = replay_lineage(level, variant, lineage_full, R, gpu=args.gpu)
        if not ok:
            raise ValueError("lineage does not replay")
        (args.out / "lineage_decisions.json").write_text(json.dumps(doc))
        chain = make_chain(lineage_full)
        succ_ema = np.full(len(chain), 0.0 if args.frontier else 0.5)
        phase = "backward"
        band_back = min(args.resume_band, len(chain)) if args.resume_band else len(chain)
        print(f"[resume] policy and {len(lineage_full)}-decision lineage from {args.resume}; {len(chain)} start states",
              flush=True)
        restart(np.ones(n, bool))
    elif args.resume_archive:
        saved = torch.load(args.resume_archive / "latest.pt", map_location=device, weights_only=False)
        # The checkpoint and cells commit in one rename. A crash may leave the
        # standalone export stale. Older checkpoints only have the export.
        document = json.loads(saved.get("archive_json") or (args.resume_archive / "archive.json").read_text())
        for field in ("air_crouch_mask", "crouch_tap"):
            document.setdefault(field, False)
        for field, value in archive_meta.items():
            if field == "actions" and (args.hold_jump or args.spin_actions) and document[field] <= value:
                continue  # old indices retain their semantics when held-jump or spin actions are appended
            if document[field] != value:
                raise ValueError(f"archive {field} is {document[field]!r}, this run has {value!r}")
        load_weights(model, saved)  # over --init-policy, which a retried run still carries
        if rnd is not None and "rnd" in saved:
            rnd.load_state_dict(saved["rnd"])
            int_value.load_state_dict(saved["int_value"])
            for stat, (mean, var, count) in zip((rnd.stat, int_rms), saved["novelty_stats"]):
                stat.mean, stat.var, stat.count = mean, var, count
        lineage_of.update(restore_archive(env, archive, document["cells"], goal, R, args.archive_cell))
        assert archive.cells, "no archive cell could be replayed"
        write_archive(args.out / "archive.json", archive_text(archive, lineage_of, archive_meta))
        print(f"[resume] rebuilt {len(archive.cells)} of {len(document['cells'])} archive cells from {args.resume_archive}",
              flush=True)
        env.reset(seed=args.seed)
        restart(np.ones(n, bool))
    def trace(update, phase):
        if args.cuda_trace:
            # A new line means all work up to the preceding boundary finished.
            torch.cuda.synchronize(device)
            with (args.out / "cuda_trace.jsonl").open("a", encoding="utf-8") as stream:
                print(json.dumps(dict(update=update, entering=phase, pid=os.getpid(),
                                      allocated=torch.cuda.memory_allocated(device),
                                      reserved=torch.cuda.memory_reserved(device))), file=stream)

    deadline = t0 + args.hours * 3600
    update = 0
    while time.perf_counter() < deadline and (not args.max_transitions or total < args.max_transitions):
        update += 1
        trace(update, "rollout")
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
            if args.action_noise > 0 and phase == "explore":  # random actions only while looking for the path
                flip = rng.random(n) < args.action_noise
                idx = np.where(flip, rng.integers(0, len(ACTIONS), n), idx)
            if phase == "explore" and sticky.any():
                change = rng.random(n) >= args.sticky_keep
                held = np.where(change, rng.integers(0, len(ACTIONS), n), held)
                idx = np.where(sticky, held, idx)
                # not the policy's own samples: left out of the update (their log-probabilities would explode the ratio)
                learn_buf[step] = torch.as_tensor(~sticky, device=device)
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
            wall = alive & (np.asarray(env.state_features())[:, 5] > 0.5) if args.wall_cells else np.zeros_like(alive)
            footing = grounded | wall
            if footing.any():
                height = np.minimum(pos[:, 1], goal[1])
                if args.climb_bonus:
                    reward[footing] += args.climb_bonus * np.maximum(height[footing] - landing_y[footing], 0.0)
                landing_y[footing] = np.maximum(landing_y[footing], height[footing])
            if grounded.any():
                highest_y = max(highest_y, float(pos[grounded, 1].max()))
            gain = np.where(grounded, np.maximum(grounded_best - d, 0.0), 0.0)
            reward += args.grounded_progress * np.minimum(gain, 4.0)
            grounded_best = np.where(grounded, np.minimum(grounded_best, d), grounded_best)
            reward[alive & (health < prev_health)] -= args.damage_penalty
            prev_health = health
            if phase == "explore":
                keys = np.floor(pos / args.archive_cell).astype(int)
                elapsed = (1.0 - env.observations[:, 17]) * max_steps
                calm = ((env.observations[:, 12] > 0.5) | wall) & (env.observations[:, 63] <= 0)
                moment = (elapsed // (30 * args.time_cells)).astype(int) % 16 if args.time_cells else None
                for i in np.flatnonzero(alive & calm):
                    key = tuple(keys[i]) + ((int(moment[i]),) if args.time_cells else ())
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
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rollout_seconds = time.perf_counter() - ustart
        extra = {}
        if rnd is not None:
            trace(update, "intrinsic_reward")
            with torch.no_grad():
                nov, ival, inv = intrinsic_rollout(rnd, int_v, obs_buf, last_x, done_buf)
                int_rms.update(nov.reshape(-1))
                int_r = nov / (int_rms.var.sqrt() + 1e-8)
                int_adv = torch.zeros_like(int_r)
                ilast = torch.zeros(n, device=device)
                for step in reversed(range(T)):
                    inxt = inv if step == T - 1 else ival[step + 1]
                    idelta = int_r[step] + args.int_gamma * inxt - ival[step]
                    ilast = idelta + args.int_gamma * args.lam * ilast
                    int_adv[step] = ilast
                int_tgt = int_adv + ival
            extra = {"rnd_raw": round(float(nov.mean()), 5), "int_r_mean": round(float(int_r.mean()), 3)}
        trace(update, "advantages")
        adv = torch.zeros_like(rew_buf)
        last = torch.zeros(n, device=device)
        for step in reversed(range(T)):
            nxt = nv if step == T - 1 else val_buf[step + 1]
            nonterm = 1.0 - done_buf[step]
            delta = rew_buf[step] + args.gamma * nxt * nonterm - val_buf[step]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[step] = last
        tgt = adv + val_buf
        if rnd is not None:
            extra["adv_ext_std"] = round(float(adv.std()), 3)
            extra["adv_int_std"] = round(float(int_adv.std()), 3)
            adv = adv + args.rnd_coef * int_adv
            b_itgt = int_tgt.reshape(-1)
        b_obs, b_act, b_logp = obs_buf.reshape(-1, FEATURE_DIM), act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_tgt = adv.reshape(-1), tgt.reshape(-1)
        valid = None
        if phase == "explore" and sticky.any():
            valid = learn_buf.reshape(-1).nonzero().squeeze(-1)
            learn_buf.fill_(True)
        trace(update, "ppo")
        for _ in range(args.epochs):
            order = torch.randperm(len(b_obs) if valid is None else len(valid), device=device)
            if valid is not None:
                order = valid[order]
            for b in range(0, len(order), args.minibatch):
                ix = order[b:b + args.minibatch]
                batch = b_obs[ix]
                logits, value = model(batch)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(b_act[ix]) - b_logp[ix]).exp()
                a = b_adv[ix]
                a = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
                loss = (-torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                        + 0.5 * 0.5 * (value - b_tgt[ix]).pow(2).mean() - args.entropy * dist.entropy().mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                if rnd is not None:
                    rloss = rnd.novelty(batch).mean() + 0.5 * (int_v(batch) - b_itgt[ix]).pow(2).mean()
                    rnd_opt.zero_grad()
                    rloss.backward()
                    nn.utils.clip_grad_norm_(int_value.parameters(), 0.5)
                    rnd_opt.step()

        # Freeze input normalization across collection and all PPO epochs.
        model.update_stats(obs_buf.reshape(-1, FEATURE_DIM))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        extra.update(highest_landing_m=round(highest_y, 2), rollout_s=round(rollout_seconds, 4),
                     optimize_s=round(time.perf_counter() - ustart - rollout_seconds, 4))
        if device.type == "cuda":
            extra["cuda_peak_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        trace(update, "curriculum")
        # phase transitions -------------------------------------------------------------------------------------------
        if phase == "explore" and first_solution_time is not None and \
                time.perf_counter() - first_solution_time > args.collect_minutes * 60:
            solutions.sort(key=lambda s: s[0])
            lineage_full = solutions[0][1]
            lineage_controls = []
            ok, final = replay_lineage(level, variant, lineage_full, R, lineage_controls, args.gpu)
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
                succ_ema = np.full(len(chain), 0.0 if args.frontier else 0.5)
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
        best_m = min(best_m, float(grounded_best.min()))
        record = {"update": update, "transitions": total, "elapsed_s": round(seconds, 6), "minutes": round(seconds / 60, 1),
                  "sps": round(total / seconds), "phase": phase, "archive_cells": len(archive.cells),
                  "band_back": band_back, "chain": len(chain) if chain else 0,
                  "frontier": frontier() if chain and args.frontier else None,
                  "closest_m": round(float(grounded_best.min()), 1), "best_m": round(best_m, 1), **wins, **stats, **extra}
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        if args.checkpoint_every and (update == 1 or update % args.checkpoint_every == 0):
            checkpoint(update)
        if update % args.eval_every == 0:
            g, sm = do_eval(update, phase)
            if args.stop_at and phase == "backward" and min(g["success_rate"], sm["success_rate"]) >= args.stop_at:
                print(f"[stop] from-spawn success reached {args.stop_at} (greedy {g['success_rate']}, sampled {sm['success_rate']})", flush=True)
                break
    do_eval(update, "final")
    save_checkpoint({"model": model.state_dict(), "actions": ACTIONS.tolist(), "repeat": R, "mask_obs": MASK, "crouch_tap": bool(HOLD[:, 3].sum() == 0), "air_crouch_mask": AIR_CROUCH_MASK}, args.out / "final.pt")
    trace(update, "complete")
    log.close()
    env.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["accelerated"]:
        sys.path.insert(0, str(ROOT / "tools"))
        from train_accelerated_ppo import main as fast_main

        raise SystemExit(fast_main([*sys.argv[2:]]))
    main()
