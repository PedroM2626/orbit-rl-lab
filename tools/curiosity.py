"""Intrinsic-reward bonuses for `train_sweet_pure_rl.py`: RND, ICM and an NGU-style episodic bonus.

All three see the same inputs (`idx`: kinematics, grounded, health and lidar, no clock) and are called once per
rollout with `obs` (T, envs, features), `act` and `done` (T, envs) and `last` (envs, features), the observation after
the final step. `rewards` returns the raw bonus (T, envs) for the state each decision led to; a decision that ended
an episode gets none, because the next stored observation already belongs to the new episode.

The NGU-style bonus follows the intrinsic reward of Badia et al. 2020 (episodic k-NN novelty over inverse-model
embeddings, scaled by an RND lifelong factor) on top of the same PPO learner as the others. It is not the full NGU
agent: no recurrent off-policy learner and no family of exploration rates.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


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


class Bonus(nn.Module):
    episodic = False  # whether the intrinsic return is cut at the end of an episode

    def __init__(self, idx, device):
        super().__init__()
        self.idx = list(idx)
        self.stat = RunningStat(len(self.idx), device)

    def inputs(self, x):
        z = x[..., self.idx]
        return ((z - self.stat.mean) / (self.stat.var + 1e-6).sqrt()).clamp(-5, 5)

    def observe(self, obs):
        self.stat.update(obs.reshape(-1, obs.shape[-1])[:, self.idx])


class Rnd(Bonus):
    """Random Network Distillation (Burda et al. 2018): predictor error against a fixed random network."""

    def __init__(self, idx, device, out=64):
        super().__init__(idx, device)
        dim = len(self.idx)
        self.target, self.predictor = _mlp(dim, 128, out), _mlp(dim, 256, out)
        for prm in self.target.parameters():
            prm.requires_grad_(False)

    def novelty(self, x):
        z = self.inputs(x)
        with torch.no_grad():
            tgt = self.target(z)
        return (self.predictor(z) - tgt).pow(2).mean(-1)

    @torch.no_grad()
    def rewards(self, obs, act, done, last):
        self.observe(obs)
        return self.novelty(torch.cat([obs[1:], last[None]], 0)) * (1.0 - done)

    def loss(self, obs, nxt, act, alive):
        return self.novelty(obs).mean()


class Icm(Bonus):
    """Intrinsic Curiosity Module (Pathak et al. 2017): forward-model error in inverse-model features."""

    def __init__(self, idx, device, actions, out=64, beta=0.2):
        super().__init__(idx, device)
        self.actions, self.beta = actions, beta
        # features are layer-normalised: unbounded ones drifted and the raw forward error grew for the whole run
        self.encoder = nn.Sequential(_mlp(len(self.idx), 256, out), nn.LayerNorm(out, elementwise_affine=False))
        self.inverse = _mlp(2 * out, 256, actions)
        self.forward_model = _mlp(out + actions, 256, out)

    def errors(self, obs, nxt, act):
        a, b = self.encoder(self.inputs(obs)), self.encoder(self.inputs(nxt))
        logits = self.inverse(torch.cat([a, b], -1))
        pred = self.forward_model(torch.cat([a.detach(), F.one_hot(act, self.actions).float()], -1))
        return 0.5 * (pred - b.detach()).pow(2).sum(-1), logits

    @torch.no_grad()
    def rewards(self, obs, act, done, last):
        self.observe(obs)
        return self.errors(obs, torch.cat([obs[1:], last[None]], 0), act)[0] * (1.0 - done)

    def loss(self, obs, nxt, act, alive):
        err, logits = self.errors(obs, nxt, act)
        per = (1.0 - self.beta) * F.cross_entropy(logits, act, reduction="none") + self.beta * err
        return (per * alive).sum() / alive.sum().clamp(min=1.0)


class Ngu(Bonus):
    """Episodic k-nearest-neighbour novelty times an RND lifelong factor (the NGU intrinsic reward)."""

    episodic = True

    def __init__(self, idx, device, actions, envs, out=32, capacity=2048, k=10, eps=1e-3, c=1e-3,
                 cluster=0.008, max_similarity=8.0, max_scale=5.0):
        super().__init__(idx, device)
        self.actions, self.capacity, self.k, self.eps, self.c = actions, capacity, k, eps, c
        self.cluster, self.max_similarity, self.max_scale = cluster, max_similarity, max_scale
        self.encoder = _mlp(len(self.idx), 256, out)
        self.inverse = _mlp(2 * out, 128, actions)
        self.lifelong = Rnd(idx, device)
        self.memory = torch.zeros((envs, capacity, out), device=device)
        self.stored = torch.zeros(envs, dtype=torch.long, device=device)  # states seen in the current episode
        self.rows = torch.arange(envs, device=device)
        self.distance_stat = RunningStat((), device)
        self.error_stat = RunningStat((), device)
        self.started = False

    def embed(self, x):
        return self.encoder(self.inputs(x))

    def remember(self, emb):
        self.memory[self.rows, self.stored % self.capacity] = emb
        self.stored += 1

    @torch.no_grad()
    def rewards(self, obs, act, done, last):
        self.observe(obs)
        self.lifelong.observe(obs)
        nxt = torch.cat([obs[1:], last[None]], 0)
        emb = self.embed(nxt)
        err = self.lifelong.novelty(nxt)
        self.error_stat.update(err.reshape(-1))
        scale = (1.0 + (err - self.error_stat.mean) / (self.error_stat.var.sqrt() + 1e-8)).clamp(1.0, self.max_scale)
        if not self.started:
            self.remember(self.embed(obs[0]))
            self.started = True
        out = torch.zeros_like(done)
        slots = torch.arange(self.capacity, device=obs.device)
        for t in range(obs.shape[0]):
            d2 = torch.cdist(emb[t][:, None], self.memory)[:, 0].pow(2)
            d2 = d2.masked_fill(slots[None] >= self.stored.clamp(max=self.capacity)[:, None], float("inf"))
            near = d2.topk(self.k, largest=False).values
            found = torch.isfinite(near)
            self.distance_stat.update(near[found])
            norm = (near / (self.distance_stat.mean + 1e-8) - self.cluster).clamp(min=0.0)
            kernel = torch.where(found, self.eps / (norm + self.eps), torch.zeros_like(norm))
            similarity = kernel.sum(-1).sqrt() + self.c
            episodic = torch.where(similarity > self.max_similarity, torch.zeros_like(similarity), 1.0 / similarity)
            out[t] = episodic * scale[t] * (1.0 - done[t])
            # a finished episode forgets; the stored state is then the new episode's first one
            self.stored = torch.where(done[t] > 0.5, torch.zeros_like(self.stored), self.stored)
            self.remember(emb[t])
        return out

    def loss(self, obs, nxt, act, alive):
        logits = self.inverse(torch.cat([self.embed(obs), self.embed(nxt)], -1))
        inverse = (F.cross_entropy(logits, act, reduction="none") * alive).sum() / alive.sum().clamp(min=1.0)
        return inverse + self.lifelong.loss(obs, nxt, act, alive)


def make(kind, idx, device, actions, envs):
    if kind == "rnd":
        return Rnd(idx, device).to(device)
    if kind == "icm":
        return Icm(idx, device, actions).to(device)
    if kind == "ngu":
        return Ngu(idx, device, actions, envs).to(device)
    raise ValueError(kind)
