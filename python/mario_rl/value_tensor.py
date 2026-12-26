"""BTR learner whose experience never leaves its device.

It learns what `value_learning.ValueAgent` learns. There the replay lives in host memory, the n-step queues are Python
objects and every update copies a batch to the card and waits for its errors. Here the queues, the priorities and the
update are tensor work, so thousands of environments cost about as much per step as a few.
"""

from __future__ import annotations

import torch
from torch import nn

from .value_learning import ValueAgent, munchausen_target, quantile_loss


class TensorNStep:
    """`NStep` for all streams at once. Truncation bootstraps before the reset; streams never mix."""

    def __init__(self, streams, shape, n=3, gamma=0.997, device="cpu", dtype=torch.float32):
        if streams < 1 or n < 1 or not 0 < gamma <= 1:
            raise ValueError("Invalid n-step configuration")
        self.n, self.gamma, self.streams, self.head = n, gamma, streams, 0
        self.states = torch.zeros((n, streams, *shape), device=device, dtype=dtype)
        self.actions = torch.zeros((n, streams), device=device, dtype=torch.long)
        self.returns = torch.zeros((n, streams), device=device)
        self.length = torch.zeros((n, streams), device=device, dtype=torch.long)  # 0: free
        self.power = gamma ** torch.arange(n + 1, device=device, dtype=torch.float32)

    @torch.no_grad()
    def append(self, states, actions, rewards, successors, terminated, truncated):
        """Finished transitions (state, action, return, successor, discount), oldest first."""
        slot = self.head
        self.head = (slot + 1) % self.n
        self.states[slot], self.actions[slot] = states, actions
        self.returns[slot], self.length[slot] = 0, 0
        live = self.length > 0
        live[slot] = True
        self.returns += torch.where(live, self.power[self.length] * rewards, 0)
        self.length += live
        emit = live & ((self.length >= self.n) | terminated | truncated)
        order = [(slot + 1 + i) % self.n for i in range(self.n)]
        rows, streams = emit[order].nonzero(as_tuple=True)
        slots = torch.tensor(order, device=rows.device)[rows]
        discount = torch.where(terminated[streams], 0.0, self.power[self.length[slots, streams]])
        out = (self.states[slots, streams], self.actions[slots, streams], self.returns[slots, streams],
               successors[streams], discount)
        self.length[emit] = 0
        return out


class TensorReplay:
    """Stratified proportional PER. A running sum of all priorities replaces the tree: one pass of the card."""

    def __init__(self, capacity, shape, alpha=0.2, device="cpu", dtype=torch.float32, max_bytes=3 * 1024**3):
        if capacity < 2 or not 0 <= alpha <= 1:
            raise ValueError("Invalid replay configuration")
        each = 2 * torch.zeros((), dtype=dtype).element_size() * int(torch.tensor(shape).prod()) + 24
        self.estimated_bytes = capacity * each
        if self.estimated_bytes > max_bytes:
            raise ValueError(f"Replay needs {self.estimated_bytes} bytes; lower capacity or raise max_bytes")
        self.capacity, self.alpha, self.device = capacity, alpha, torch.device(device)
        self.states = torch.empty((capacity, *shape), device=device, dtype=dtype)
        self.successors = torch.empty_like(self.states)
        self.actions = torch.zeros(capacity, device=device, dtype=torch.long)
        self.rewards = torch.zeros(capacity, device=device)
        self.discounts = torch.zeros(capacity, device=device)
        self.mass = torch.zeros(capacity, device=device)  # priority ** alpha, 0 where nothing is stored
        self.maximum = torch.ones((), device=device)
        self.index = self.size = 0

    @torch.no_grad()
    def add(self, states, actions, returns, successors, discounts):
        n = len(actions)
        if n > self.capacity:
            raise ValueError("More transitions than the replay holds")
        at = (self.index + torch.arange(n, device=self.device)) % self.capacity
        self.states[at], self.successors[at] = states.to(self.states.dtype), successors.to(self.states.dtype)
        self.actions[at], self.rewards[at], self.discounts[at] = actions, returns, discounts
        self.mass[at] = (self.maximum + 1e-6) ** self.alpha
        self.index, self.size = (self.index + n) % self.capacity, min(self.size + n, self.capacity)

    @torch.no_grad()
    def sample(self, count, beta):
        """`beta` may be a tensor, so that a captured graph can follow its schedule."""
        # The whole array is summed so that the shapes of a captured graph hold while the replay fills up.
        total = self.mass.double().cumsum(0)
        points = (torch.arange(count, device=self.device) + torch.rand(count, device=self.device, dtype=torch.float64))
        below = torch.nextafter(total[-1], total.new_zeros(()))  # rounding must not reach past the last stored one
        at = torch.searchsorted(total, torch.minimum(points * total[-1] / count, below), right=True)
        weights = (self.mass[at] / total[-1]).double() ** -beta  # the size cancels in the division below
        weights = (weights / weights.max()).float()
        return at, (self.states[at].float(), self.actions[at], self.rewards[at], self.successors[at].float(),
                    self.discounts[at], weights)

    @torch.no_grad()
    def priorities(self, at, errors):
        """A transition drawn twice keeps its larger error."""
        errors = errors.abs()
        self.mass.scatter_reduce_(0, at, ((errors + 1e-6) ** self.alpha), "amax", include_self=False)
        self.maximum.copy_(torch.maximum(self.maximum, errors.max()))


class TensorValueAgent(ValueAgent):
    """`updates_per_call` updates run as one graph of the card, so the processor launches them all at once."""

    def __init__(self, shape, actions, config=None, device="cuda", graphs=True, updates_per_call=1,
                 precision="fp32"):
        super().__init__(shape, actions, config, device)
        self.dtype = {"fp32": None, "bf16": torch.bfloat16}[precision]
        c, cuda = self.config, self.device.type == "cuda"
        self.graphs, self.per_call, self.graph = graphs and cuda, updates_per_call, None
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=c.lr, eps=0.005 / c.batch_size,
                                          **(dict(capturable=True, foreach=True) if cuda else {}))
        self.beta = torch.zeros((), device=self.device, dtype=torch.float64)

    def quantiles(self, network, observations, taus):
        """Only the network runs in reduced precision. Spectral norms, targets and losses stay in float32."""
        if self.dtype is None:
            return network(observations, taus)
        with torch.nn.utils.parametrize.cached():
            for layer in network.modules():  # computed here, outside autocast, and reused below
                if torch.nn.utils.parametrize.is_parametrized(layer):
                    layer.weight
            with torch.autocast(self.device.type, self.dtype, cache_enabled=False):
                out = network(observations, taus)
        return out.float()

    @torch.no_grad()
    def act_tensor(self, observations, deterministic=False):
        self.online.train(not deterministic)
        if not deterministic:
            self.online.reset_noise(len(observations))
        return self.online.expected(observations, deterministic=deterministic).argmax(-1)

    def losses(self, batch, tau_now=None, tau_next=None, tau=None):
        """The loss of each transition and its mean error. The draws may be given, to compare implementations."""
        c = self.config
        states, actions, rewards, successors, discounts, _ = batch
        draw = lambda t: torch.rand(len(states), c.quantiles, device=self.device) if t is None else t
        with torch.no_grad():
            if c.munchausen:
                both = self.quantiles(self.target, torch.cat((states, successors)), torch.cat((draw(tau_now), draw(tau_next))))
                now, following = both.chunk(2)
                target = munchausen_target(now.mean(1), following, actions, rewards, discounts)
            else:
                following = self.quantiles(self.target, successors, draw(tau_next))
                greedy = self.online.expected(successors, c.quantiles).argmax(-1)
                target = rewards[:, None] + discounts[:, None] * following.gather(
                    2, greedy[:, None, None].expand(-1, c.quantiles, 1)).squeeze(-1)
        tau = draw(tau)
        prediction = self.quantiles(self.online, states, tau).gather(
            2, actions[:, None, None].expand(-1, c.quantiles, 1)).squeeze(-1)
        error = (target[:, None, :] - prediction.detach()[:, :, None]).abs().mean((1, 2))
        return quantile_loss(prediction, target, tau), error, prediction

    def _update(self, replay):
        at, batch = replay.sample(self.config.batch_size, self.beta)
        self.online.reset_noise()
        self.target.reset_noise()
        losses, error, prediction = self.losses(batch)
        loss = (batch[-1] * losses).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(self.online.parameters(), 10)
        self.optimizer.step()
        replay.priorities(at, error)
        return torch.stack((loss.detach(), gradient, prediction.detach().mean()))

    def learn(self, replay, beta=0.4):
        """Run `updates_per_call` updates. The report stays on the card: read it seldom."""
        self.online.train()
        self.beta.fill_(beta)
        work = lambda: torch.stack([self._update(replay) for _ in range(self.per_call)])
        if not self.graphs:
            report = work()
        else:
            if self.graph is None:
                self.replay = replay
                torch.cuda.synchronize(self.device)
                for _ in range(3):  # lazy state of the optimizer and of the allocator
                    work()
                self.updates += 3 * self.per_call
                torch.cuda.synchronize(self.device)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.report = work()
            if replay is not self.replay:
                raise ValueError("the captured update belongs to another replay")
            self.graph.replay()
            report = self.report
        before, self.updates = self.updates, self.updates + self.per_call
        if self.updates // self.config.target_interval > before // self.config.target_interval:
            with torch.no_grad():
                for old, new in zip(self.target.state_dict().values(), self.online.state_dict().values()):
                    old.copy_(new)
        return report

    @staticmethod
    def check(report):
        """Values of the last update; raises if any of them was not finite."""
        if not bool(torch.isfinite(report).all()):
            raise RuntimeError("Non-finite quantile loss")
        return dict(zip(("loss", "gradient_norm", "q_mean"), report[-1].tolist()))
