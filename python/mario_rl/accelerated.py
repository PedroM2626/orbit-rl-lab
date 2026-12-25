"""GPU PPO building blocks. Importing the base simulator does not require torch."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class FrameHistory:
    """Store T+K actual frames rather than T overlapping stacks of K frames.

    A stack never crosses a reset. The rollout carries the last K frames forward
    only after PPO has consumed every sample from the old rollout.
    """

    def __init__(self, frame, steps, stack):
        if frame.dtype != torch.uint8 or frame.ndim != 4 or min(steps, stack) < 1:
            raise ValueError("expected uint8 NHWC frames and positive steps and stack")
        self.steps, self.stack = steps, stack
        self.n, self.h, self.w, self.c = frame.shape
        self.frames = frame.new_empty((steps + stack, *frame.shape))
        self.frames[:stack].copy_(frame)
        self.first = torch.zeros((steps + 1, self.n), device=frame.device, dtype=torch.long)
        self.slots = torch.arange(self.n, device=frame.device)
        self.offsets = torch.arange(stack, device=frame.device)
        self.cursor = 0

    def append(self, frame, done):
        i = self.cursor + self.stack
        self.frames[i].copy_(frame)
        self.first[self.cursor + 1] = torch.where(done, i, self.first[self.cursor])
        self.cursor += 1

    def _read(self, t, slot):
        indices = torch.maximum(t[:, None] + self.offsets, self.first[t, slot, None])
        frames = self.frames[indices, slot[:, None]]
        # Single-channel history is already NCHW. Interleave RGB by frame.
        return frames.permute(0, 1, 4, 2, 3).reshape(-1, self.stack * self.c, self.h, self.w)

    def current(self):
        return self._read(self.slots.new_full((self.n,), self.cursor), self.slots)

    def minibatch(self, flat):
        return self._read(flat // self.n, flat % self.n)

    def rollover(self):
        if self.cursor != self.steps:
            raise ValueError("cannot roll over a partial history")
        tail = self.frames[self.steps:]
        self.frames[:self.stack].copy_(tail.clone() if self.steps < self.stack else tail)
        self.first[0] = (self.first[-1] - self.steps).clamp_min(0)
        self.cursor = 0


def advantages(rewards, values, tail, done, gamma, lam):
    """GAE with episode boundaries. A None mask denotes continuing RND returns."""
    following = torch.cat((values[1:], tail[None]), dim=0)
    discounts = gamma if done is None else gamma * (~done).float()
    delta = rewards + discounts * following - values
    result = torch.empty_like(delta)
    carry = torch.zeros_like(tail)
    for t in reversed(range(len(delta))):
        discount = gamma if done is None else discounts[t]
        carry = delta[t] + lam * discount * carry
        result[t] = carry
    return result, result + values


def advantages_with_truncation(rewards, values, next_values, terminated, truncated, gamma, lam):
    """GAE that zeros bootstrap on `terminated` while preserving V(s_{t+1}) on `truncated`."""
    non_terminal = (~terminated.bool()).float()
    trace_continue = (~(terminated.bool() | truncated.bool())).float()
    delta = rewards + gamma * non_terminal * next_values - values
    result = torch.empty_like(delta)
    carry = torch.zeros_like(values[0])
    for t in reversed(range(len(delta))):
        carry = delta[t] + gamma * lam * trace_continue[t] * carry
        result[t] = carry
    return result, result + values


def clipped_loss(logits, value, actions, old_logp, adv, targets, clip, entropy):
    """FP32 reductions and probability ratios, including under autocast."""
    logp = F.log_softmax(logits.float(), dim=-1)
    ratio = (logp.gather(1, actions[:, None]).squeeze(1) - old_logp).exp()
    normalized = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    policy = -torch.minimum(ratio * normalized, ratio.clamp(1 - clip, 1 + clip) * normalized).mean()
    bonus = -(logp.exp() * logp).sum(-1).mean()
    return policy + 0.25 * F.mse_loss(value.float(), targets) - entropy * bonus


@torch.no_grad()
def change_value_units(model, factor):
    """Multiply the value estimate of a policy, for training with rewards of another scale."""
    model.value.weight.mul_(factor)
    model.value.bias.mul_(factor)


def lesson_loss(logits, choices):
    """How unlikely the policy finds every one of the actions that worked in a recorded pass."""
    logp = F.log_softmax(logits.float(), dim=-1)
    return -torch.logsumexp(logp.masked_fill(~choices, -1e4), dim=-1).mean()


class Wander:
    """Exploration inside the policy, without a reward for it: noise on its last layer, as in NoisyNet, but each
    environment keeps its own for a whole rollout. It then prefers another action whenever it meets the same
    situation, where sampling anew at every decision only trembles around the habit. `share` of the environments get it.
    The update sees the same noise, so the ratios of PPO stay exact. Playing the policy uses none."""

    def __init__(self, envs, hidden, actions, scale, share=0.5, device="cuda"):
        self.scale, self.share = float(scale), float(share)
        self.state = torch.zeros((envs, hidden), device=device)
        self.action = torch.zeros((envs, actions), device=device)
        self.resample()

    @torch.no_grad()
    def resample(self):
        self.state.normal_().div_(self.state.shape[1] ** 0.5)
        self.action.normal_()
        self.action.mul_(self.scale * (torch.rand_like(self.action[:, :1]) < self.share))

    def __call__(self, hidden, env=None):
        state, action = (self.state, self.action) if env is None else (self.state[env], self.action[env])
        return (hidden * state).sum(1, keepdim=True) * action


class Pauses:
    """Exploration by waiting, inside the policy: for a whole rollout `share` of the environments lean towards the actions
    marked in `rest`. A policy that is sure to run on never finds out that a platform would have carried it: to stop for
    one decision changes nothing, and twenty in a row are never drawn. The lean differs between environments, since it must
    match how sure the policy is. As with `Wander` the update sees it, and playing the policy uses none.

    Where waiting is mostly wrong its logit falls without end, and soon no lean brings it back in the few places where it is
    right: after a day it stood 25 below the others. `guard` is a loss that stops the fall `deep` below them, where the
    policy itself waits once in 3,000 decisions."""

    def __init__(self, envs, rest, share, low=3.0, high=9.0, deep=8.0, weight=0.01, device="cuda"):
        self.rest = torch.as_tensor(rest, dtype=torch.float32, device=device)
        self.deep, self.weight = float(deep), float(weight)
        self.share, self.low, self.high = float(share), float(low), float(high)
        self.lean = torch.zeros((envs, 1), device=device)
        self.resample()

    @torch.no_grad()
    def resample(self):
        self.lean.uniform_(self.low, self.high).mul_(torch.rand_like(self.lean) < self.share)

    def __call__(self, hidden, env=None):
        return (self.lean if env is None else self.lean[env]) * self.rest

    def guard(self, logits, env):
        logits = logits - self(None, env)
        others = torch.logsumexp(logits.masked_fill(self.rest > 0, -1e4), 1)
        waiting = torch.logsumexp(logits.masked_fill(self.rest == 0, -1e4), 1)
        return self.weight * F.relu(others - waiting - self.deep).square().mean()


class GraphCall:
    """Capture only tensor work. No native driver calls, optimizer steps or host transfers."""

    def __init__(self, function, enabled):
        self.function, self.enabled = function, enabled
        self.graph = None

    def __call__(self, *args):
        if not self.enabled:
            return self.function(*args)
        if self.graph is None:
            self.inputs = tuple(x.detach().clone() for x in args)
            device = args[0].device
            current = torch.cuda.current_stream(device)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.function(*self.inputs)
            current.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.outputs = self.function(*self.inputs)
        else:
            if len(args) != len(self.inputs):
                raise ValueError("graph input count changed")
            for static, x in zip(self.inputs, args):
                if (x.shape, x.device, x.dtype) != (static.shape, static.device, static.dtype):
                    raise ValueError("graph input shape, device or dtype changed")
                static.copy_(x)
        self.graph.replay()
        return self.outputs


class Actor:
    """Autocast only the network. Keep model state, losses and the simulator in float32."""

    def __init__(self, model, *, precision, compiler, graphs, lr, clip, entropy):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        self.scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        self.network = model if compiler == "off" else torch.compile(model, backend=compiler, dynamic=False)
        self.clip, self.entropy = clip, entropy
        self.wander = None  # `Wander` or `Pauses`; set before the first rollout
        self.lessons = None  # (weight, inputs, choices); set before the first update
        self.act = GraphCall(self._act, graphs)
        self.backward = GraphCall(self._backward, graphs)

    def forward(self, x):
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype != torch.float32):
            logits, values = self.network(x)
        return logits.float(), values.float()

    def explore(self, x, env=None):
        """`forward` with the noise of the environments that the inputs come from."""
        if self.wander is None:
            return self.forward(x)
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype != torch.float32):
            hidden = self.model.hidden(x)
            logits, values = self.model.policy(hidden), self.model.value(hidden).squeeze(-1)
        return logits.float() + self.wander(hidden.float(), env), values.float()

    @torch.no_grad()
    def _act(self, x):
        logits, values = self.explore(x)
        # Equivalent to categorical sampling, without validation synchronizations.
        action = (logits - torch.empty_like(logits).exponential_().log()).argmax(1)
        logp = F.log_softmax(logits, 1).gather(1, action[:, None]).squeeze(1)
        return action, logp, values

    def _backward(self, x, actions, old_logp, adv, targets, env=None):
        # set_to_none at capture makes the graph overwrite its fixed gradient
        # buffers every replay. Never replace those buffers outside the graph.
        self.optimizer.zero_grad(set_to_none=True)
        logits, values = self.explore(x, env)
        loss = clipped_loss(logits, values, actions, old_logp, adv, targets, self.clip, self.entropy)
        if isinstance(self.wander, Pauses):
            loss = loss + self.wander.guard(logits, env)
        if self.lessons:
            weight, seen, choices = self.lessons
            loss = loss + weight * lesson_loss(self.forward(seen)[0], choices)
        self.scaler.scale(loss).backward()
        return loss.detach()

    def update(self, *args):
        loss = self.backward(*args)
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss, norm


def select_trial(trials):
    """Choose the highest measured steady-state throughput among safe probes."""
    valid = [r for r in trials if r.get("ok") and math.isfinite(r["controls_s"]) and r["controls_s"] > 0]
    if not valid:
        raise RuntimeError("No viable batch size. See the probe logs and reduce the candidate sizes.")
    return max(valid, key=lambda r: (r["controls_s"], -r["envs"]))
