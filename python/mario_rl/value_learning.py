"""BTR-style quantile Q-learning for vectors or native pixels.

Independent implementation of the components described by Clark et al. (2025):
IQN, Munchausen targets, prioritized n-step replay, noisy dueling heads and
spectral normalization. The pixel encoder is a scale-2 IMPALA network with 6x6
adaptive max pooling. The vector encoder is an explicit adaptation, not a
reproduction of the paper's visual benchmark or its hyperparameters.
"""

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class NoisyLinear(nn.Module):
    def __init__(self, inputs, outputs, sigma=0.5):
        super().__init__()
        bound = inputs**-0.5
        self.weight = nn.Parameter(torch.empty(outputs, inputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(outputs).uniform_(-bound, bound))
        self.weight_sigma = nn.Parameter(
            torch.full((outputs, inputs), sigma / math.sqrt(inputs))
        )
        self.bias_sigma = nn.Parameter(
            torch.full((outputs,), sigma / math.sqrt(outputs))
        )
        self.register_buffer(
            "weight_noise", torch.zeros(outputs, inputs), persistent=False
        )
        self.register_buffer("bias_noise", torch.zeros(outputs), persistent=False)
        self.row_noise = None
        self.reset_noise()

    @torch.no_grad()
    def reset_noise(self, rows=None):
        """One noise for the batch, or one for each of `rows` rows, so that environments explore apart."""
        def factor(*shape):
            x = torch.randn(*shape, device=self.weight.device)
            return x.sign() * x.abs().sqrt()

        if rows is not None:
            self.row_noise = factor(rows, self.weight.shape[1]), factor(rows, self.weight.shape[0])
            return
        self.row_noise = None
        incoming, outgoing = factor(self.weight.shape[1]), factor(self.weight.shape[0])
        self.weight_noise.copy_(outgoing[:, None] * incoming[None, :])
        self.bias_noise.copy_(outgoing)

    def forward(self, x):
        if not self.training:
            return F.linear(x, self.weight, self.bias)
        if self.row_noise is not None:
            incoming, outgoing = (e.view(len(x), *[1] * (x.dim() - 2), -1) for e in self.row_noise)
            return F.linear(x, self.weight, self.bias) + outgoing * F.linear(
                x * incoming, self.weight_sigma, self.bias_sigma)
        return F.linear(
            x,
            self.weight + self.weight_sigma * self.weight_noise,
            self.bias + self.bias_sigma * self.bias_noise,
        )


def normalized(layer, enabled):
    return nn.utils.parametrizations.spectral_norm(layer) if enabled else layer


class Residual(nn.Module):
    def __init__(self, channels, spectral):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ReLU(),
            normalized(nn.Conv2d(channels, channels, 3, padding=1), spectral),
            nn.ReLU(),
            normalized(nn.Conv2d(channels, channels, 3, padding=1), spectral),
        )

    def forward(self, x):
        return x + self.layers(x)


def encoder(shape, hidden=256, spectral=False):
    if len(shape) == 1:
        return (
            nn.Sequential(
                normalized(nn.Linear(shape[0], hidden), spectral),
                nn.ReLU(),
                normalized(nn.Linear(hidden, hidden), spectral),
                nn.ReLU(),
            ),
            hidden,
        )
    if len(shape) != 3 or min(shape[1:]) < 36:
        raise ValueError("Use a vector or CHW images at least 36x36")
    layers, incoming = [], shape[0]
    for channels in (32, 64, 64):
        layers += [
            normalized(nn.Conv2d(incoming, channels, 3, padding=1), spectral),
            nn.MaxPool2d(3, 2, padding=1),
            Residual(channels, spectral),
            Residual(channels, spectral),
        ]
        incoming = channels
    layers += [nn.ReLU(), nn.AdaptiveMaxPool2d((6, 6)), nn.Flatten()]
    return nn.Sequential(*layers), 64 * 6 * 6


class QuantileQ(nn.Module):
    def __init__(
        self, shape, actions, hidden=256, cosines=64, spectral=True, noisy=True
    ):
        super().__init__()
        self.shape, self.actions = tuple(shape), actions
        self.encoder, features = encoder(shape, hidden, spectral)
        self.register_buffer(
            "frequencies", torch.arange(1, cosines + 1, dtype=torch.float32) * math.pi
        )
        self.embedding = nn.Linear(cosines, features)
        linear = NoisyLinear if noisy else nn.Linear
        self.value = nn.Sequential(
            linear(features, hidden), nn.ReLU(), linear(hidden, 1)
        )
        self.advantage = nn.Sequential(
            linear(features, hidden), nn.ReLU(), linear(hidden, actions)
        )

    def forward(self, observation, taus):
        x = observation.float()
        x = x / 255 if len(self.shape) == 3 else x.clamp(-20, 20)
        features = self.encoder(x)
        phi = F.relu(self.embedding((taus[:, :, None] * self.frequencies).cos()))
        features = features[:, None, :] * phi
        value, advantage = self.value(features), self.advantage(features)
        return value + advantage - advantage.mean(-1, keepdim=True)

    def reset_noise(self, rows=None):
        for layer in self.modules():
            if isinstance(layer, NoisyLinear):
                layer.reset_noise(rows)

    def expected(self, observation, quantiles=32, deterministic=False):
        if deterministic:
            taus = (
                (torch.arange(quantiles, device=observation.device) + 0.5) / quantiles
            ).expand(len(observation), -1)
        else:
            taus = torch.rand(len(observation), quantiles, device=observation.device)
        return self(observation, taus).mean(1)


def quantile_loss(prediction, target, taus):
    delta = target[:, None, :] - prediction[:, :, None]
    absolute = delta.abs()
    huber = torch.where(absolute <= 1, 0.5 * delta.square(), absolute - 0.5)
    weight = (taus[:, :, None] - (delta.detach() < 0).float()).abs()
    return (weight * huber).mean(-1).sum(-1)


def munchausen_target(
    current_q,
    next_quantiles,
    actions,
    reward,
    discount,
    alpha=0.9,
    temperature=0.03,
    floor=-1,
):
    log_pi_now = F.log_softmax(current_q / temperature, dim=-1)
    bonus = alpha * (
        temperature * log_pi_now.gather(1, actions[:, None]).squeeze(1)
    ).clamp(floor, 0)
    log_pi_next = F.log_softmax(next_quantiles.mean(1) / temperature, dim=-1)
    soft = (
        log_pi_next.exp()[:, None]
        * (next_quantiles - temperature * log_pi_next[:, None])
    ).sum(-1)
    return (reward + bonus)[:, None] + discount[:, None] * soft


class NStep:
    """One independent queue per environment; truncation bootstraps before reset."""

    def __init__(self, streams, n=3, gamma=0.997):
        if streams < 1 or n < 1 or not 0 < gamma <= 1:
            raise ValueError("Invalid n-step configuration")
        self.queues = [deque() for _ in range(streams)]
        self.n, self.gamma = n, gamma

    def append(self, stream, state, action, reward, successor, terminated, truncated):
        queue = self.queues[stream]
        queue.append(
            (
                state.copy(),
                int(action),
                float(reward),
                successor.copy(),
                bool(terminated),
            )
        )
        emitted = []
        if len(queue) >= self.n:
            emitted.append(self._pop(queue))
        if terminated or truncated:
            while queue:
                emitted.append(self._pop(queue))
        return emitted

    def _pop(self, queue):
        window = list(queue)[: self.n]
        reward = sum(self.gamma**i * item[2] for i, item in enumerate(window))
        state, action, *_ = queue.popleft()
        return (
            state,
            action,
            reward,
            window[-1][3],
            0.0 if window[-1][4] else self.gamma ** len(window),
        )

    def append_batch(self, states, actions, rewards, successors, terminated, truncated):
        """Append one transition per stream and return batched arrays ready for `Replay.add_batch`."""
        emitted_s, emitted_a, emitted_r, emitted_ns, emitted_d = [], [], [], [], []
        for i in range(len(actions)):
            for s, a, r, ns, d in self.append(
                i, states[i], int(actions[i]), float(rewards[i]),
                successors[i], bool(terminated[i]), bool(truncated[i]),
            ):
                emitted_s.append(s)
                emitted_a.append(a)
                emitted_r.append(r)
                emitted_ns.append(ns)
                emitted_d.append(d)
        if not emitted_a:
            return None
        return (
            np.asarray(emitted_s, dtype=states.dtype),
            np.asarray(emitted_a, dtype=np.int64),
            np.asarray(emitted_r, dtype=np.float32),
            np.asarray(emitted_ns, dtype=successors.dtype),
            np.asarray(emitted_d, dtype=np.float32),
        )


class Replay:
    """Stratified proportional PER with contiguous storage and batched tree updates."""

    def __init__(self, capacity, shape, dtype=np.float32, alpha=0.2, max_bytes=1024**3):
        if capacity < 2 or not 0 <= alpha <= 1:
            raise ValueError("Invalid replay configuration")
        self.base = 1 << (capacity - 1).bit_length()
        self.estimated_bytes = (
            capacity * (2 * math.prod(shape) * np.dtype(dtype).itemsize + 16)
            + 2 * self.base * np.dtype(np.float64).itemsize
        )
        if self.estimated_bytes > max_bytes:
            raise ValueError(
                f"Replay needs {self.estimated_bytes} bytes; lower capacity or raise max_bytes"
            )
        self.capacity, self.alpha = capacity, alpha
        self.states = np.empty((capacity, *shape), dtype=dtype)
        self.successors = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.discounts = np.empty(capacity, dtype=np.float32)
        self.tree = np.zeros(2 * self.base, dtype=np.float64)
        self.index, self.size, self.maximum = 0, 0, 1.0

    def add(self, transition):
        state, action, reward, successor, discount = transition
        i = self.index
        self.states[i], self.successors[i] = state, successor
        self.actions[i], self.rewards[i], self.discounts[i] = action, reward, discount
        self.priorities(np.array([i]), np.array([self.maximum]))
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(self, states, actions, rewards, successors, discounts):
        """Vectorized contiguous batch insertion with a single segment-tree priority update."""
        n = len(actions)
        if n == 0:
            return
        indices = (self.index + np.arange(n, dtype=np.int64)) % self.capacity
        self.states[indices] = states
        self.successors[indices] = successors
        self.actions[indices] = actions
        self.rewards[indices] = rewards
        self.discounts[indices] = discounts
        self.priorities(indices, np.full(n, self.maximum, dtype=np.float64))
        self.index = int((self.index + n) % self.capacity)
        self.size = min(self.size + n, self.capacity)

    def priorities(self, indices, errors):
        if not np.isfinite(errors).all():
            raise ValueError("Replay priorities must be finite")
        indices = np.asarray(indices, dtype=np.int64)
        if (
            indices.ndim != 1
            or not len(indices)
            or np.shape(errors) != indices.shape
            or (indices < 0).any()
            or (indices >= self.capacity).any()
        ):
            raise ValueError("Invalid priority indices")
        values = np.abs(errors) + 1e-6
        unique, inverse = np.unique(indices, return_inverse=True)
        combined = np.zeros(len(unique))
        np.maximum.at(combined, inverse, values)
        self.maximum = max(self.maximum, float(np.abs(errors).max()))
        nodes = self.base + unique
        self.tree[nodes] = combined**self.alpha
        while nodes[0] > 1:
            nodes = np.unique(nodes // 2)
            self.tree[nodes] = self.tree[nodes * 2] + self.tree[nodes * 2 + 1]

    def sample(self, count, beta, rng):
        if not self.size or count < 1 or not 0 <= beta <= 1:
            raise ValueError("Cannot sample an empty/invalid replay")
        mass = (np.arange(count) + rng.random(count)) * self.tree[1] / count
        node = np.ones(count, dtype=np.int64)
        while node[0] < self.base:
            left = node * 2
            choose_right = mass >= self.tree[left]
            mass -= np.where(choose_right, self.tree[left], 0)
            node = left + choose_right
        indices = node - self.base
        probability = self.tree[node] / self.tree[1]
        weights = (self.size * probability) ** -beta
        weights /= weights.max()
        return indices, (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.successors[indices],
            self.discounts[indices],
            weights.astype(np.float32),
        )


@dataclass
class ValueConfig:
    hidden: int = 256
    quantiles: int = 8
    cosines: int = 64
    gamma: float = 0.997
    lr: float = 5e-5
    batch_size: int = 64
    target_interval: int = 500
    munchausen: bool = True
    spectral: bool = True
    noisy: bool = True


class ValueAgent:
    def __init__(self, shape, actions, config=None, device="cpu"):
        self.config = config or ValueConfig()
        c = self.config
        if (
            min(c.hidden, c.quantiles, c.cosines, c.batch_size, c.target_interval) < 1
            or c.lr <= 0
        ):
            raise ValueError("Invalid learner configuration")
        self.device, self.updates = torch.device(device), 0
        self.online = QuantileQ(
            shape, actions, c.hidden, c.cosines, c.spectral, c.noisy
        ).to(self.device)
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        for layer in self.target.modules():
            if isinstance(layer, NoisyLinear):
                layer.train()
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=c.lr, eps=0.005 / c.batch_size
        )

    @torch.no_grad()
    def act(self, observations, deterministic=False):
        self.online.train(not deterministic)
        if not deterministic:
            self.online.reset_noise(len(observations))
        tensor = torch.as_tensor(observations, device=self.device)
        return (
            self.online.expected(tensor, deterministic=deterministic)
            .argmax(-1)
            .cpu()
            .numpy()
        )

    def update(self, replay, rng, beta=0.4):
        c = self.config
        indices, batch = replay.sample(c.batch_size, beta, rng)
        states, actions, rewards, successors, discounts, weights = [
            torch.as_tensor(v, device=self.device) for v in batch
        ]
        self.online.train()
        self.online.reset_noise()
        with torch.no_grad():
            # Freeze spectral buffers while retaining independently sampled
            # noisy target heads, as required by noisy Q-learning.
            self.target.reset_noise()
            tau_next = torch.rand(len(states), c.quantiles, device=self.device)
            next_z = self.target(successors, tau_next)
            if c.munchausen:
                current = self.target.expected(states, c.quantiles)
                target = munchausen_target(current, next_z, actions, rewards, discounts)
            else:
                greedy = self.online.expected(successors, c.quantiles).argmax(-1)
                target = rewards[:, None] + discounts[:, None] * next_z.gather(
                    2, greedy[:, None, None].expand(-1, c.quantiles, 1)
                ).squeeze(-1)
        taus = torch.rand(len(states), c.quantiles, device=self.device)
        prediction = (
            self.online(states, taus)
            .gather(2, actions[:, None, None].expand(-1, c.quantiles, 1))
            .squeeze(-1)
        )
        losses = quantile_loss(prediction, target, taus)
        loss = (weights * losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite quantile loss")
        self.optimizer.zero_grad()
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(
            self.online.parameters(), 10, error_if_nonfinite=True
        )
        self.optimizer.step()
        errors = (
            (target[:, None, :] - prediction.detach()[:, :, None])
            .abs()
            .mean((1, 2))
            .cpu()
            .numpy()
        )
        replay.priorities(indices, errors)
        self.updates += 1
        if self.updates % c.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {
            "loss": float(loss.detach()),
            "gradient_norm": float(gradient),
            "q_mean": float(prediction.detach().mean()),
        }

    def checkpoint(self):
        return {
            "config": asdict(self.config),
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
        }
