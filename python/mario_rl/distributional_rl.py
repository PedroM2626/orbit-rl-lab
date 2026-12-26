"""Distributional & Value-Based RL Suite: QR-DQN, IQN, Rainbow, BTR (Official), and BTR (smg-rl/mario64ds-rl).

Faithfully distinguishes the five major value-based families on matched environments:
1. `QRDQNLearner` (Dabney et al., AAAI 2018): Fixed N=32 quantile midpoints + Quantile Huber loss + Double-DQN.
2. `IQNLearner` (Dabney et al., ICML 2018): Cosine quantile embedding `cos(pi * i * tau)` + random `tau ~ U(0, 1)`.
3. `RainbowLearner` (Hessel et al., AAAI 2018): C51 51-atom categorical projection + Factorized NoisyNet +
   Dueling + Double-DQN + 3-step returns + Prioritized Experience Replay (PER).
4. `BTROfficialLearner` (Clark et al. 2024 / VIPTankz `third_party/btr/Agent.py`):
   Spectral Normalization + Factorized NoisyLinear (unclamped sigma) + Dueling IQN (`taus=8`) +
   Munchausen RL (`alpha=0.9, temp=0.03`) + 3-step PER (`alpha=0.2`) + Hard periodic target replacement + Adam.
5. `BTRProjectLearner` (`smg-rl` / `mario64ds-rl` `src/btr.py` recipe):
   LayerNorm on encoder & dueling heads + NoisyLinear with `sigma_min=0.05` floor + Double-IQN (`taus=16`) +
   Munchausen RL (`alpha=0.9, temp=0.03`) + 3-step PER (`alpha=0.2`) + Soft Polyak EMA target + AdamW.
"""

from __future__ import annotations

import copy
import math
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DistRLAlgo = Literal["qrdqn", "iqn", "rainbow", "btr_official", "btr_smg_ds"]


class FactorizedNoisyLinear(nn.Module):
    """Factorized Gaussian NoisyLinear (Fortunato et al. 2018) with optional sigma floor.

    `resample()` draws one noise for the whole batch, as an update uses. `resample(rows)` draws one for each row: with
    many environments, one noise would have all of them explore in the same way at the same time.
    """

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.w_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.w_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.b_mu = nn.Parameter(torch.empty(out_features))
        self.b_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("w_eps", torch.zeros(out_features, in_features))
        self.register_buffer("b_eps", torch.zeros(out_features))
        self.row_eps: tuple[torch.Tensor, torch.Tensor] | None = None
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.w_mu, -bound, bound)
        nn.init.uniform_(self.b_mu, -bound, bound)
        nn.init.constant_(self.w_sigma, std_init / math.sqrt(in_features))
        nn.init.constant_(self.b_sigma, std_init / math.sqrt(out_features))
        self.resample()

    @staticmethod
    def _scale(x: torch.Tensor) -> torch.Tensor:
        return x.sign() * x.abs().sqrt()

    @torch.no_grad()
    def resample(self, rows: int | None = None) -> None:
        if rows is not None:
            self.row_eps = tuple(self._scale(torch.randn(rows, k, device=self.w_mu.device))
                                 for k in (self.in_features, self.out_features))
            return
        self.row_eps = None
        e_in = self._scale(torch.randn(self.in_features, device=self.w_mu.device))
        e_out = self._scale(torch.randn(self.out_features, device=self.w_mu.device))
        self.w_eps.copy_(e_out.outer(e_in))
        self.b_eps.copy_(e_out)

    @torch.no_grad()
    def clamp_sigma(self, sigma_min: float) -> None:
        if sigma_min <= 0.0:
            return
        wf = sigma_min / math.sqrt(self.in_features)
        bf = sigma_min / math.sqrt(self.out_features)
        self.w_sigma.copy_(torch.where(self.w_sigma >= 0, self.w_sigma.clamp(min=wf), self.w_sigma.clamp(max=-wf)))
        self.b_sigma.copy_(torch.where(self.b_sigma >= 0, self.b_sigma.clamp(min=bf), self.b_sigma.clamp(max=-bf)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.row_eps is not None:
            # The noise of a weight is a product, so that no matrix per row is needed.
            e_in, e_out = (e.view(len(x), *[1] * (x.dim() - 2), -1) for e in self.row_eps)
            return F.linear(x, self.w_mu, self.b_mu) + e_out * F.linear(x * e_in, self.w_sigma, self.b_sigma)
        if self.training:
            return F.linear(x, self.w_mu + self.w_sigma * self.w_eps, self.b_mu + self.b_sigma * self.b_eps)
        return F.linear(x, self.w_mu, self.b_mu)


def quantile_huber_loss(pred: torch.Tensor, target: torch.Tensor, taus: torch.Tensor, kappa: float = 1.0) -> torch.Tensor:
    """Pairwise Quantile Huber loss. pred: `[B, N]`, target: `[B, N']`, taus: `[B, N]` -> `[B]`."""
    td = target.unsqueeze(1) - pred.unsqueeze(2)  # [B, N, N']
    abs_td = td.abs()
    huber = torch.where(abs_td <= kappa, 0.5 * td.square(), kappa * (abs_td - 0.5 * kappa))
    weight = (taus.unsqueeze(2) - (td < 0).float()).abs()
    return (weight * huber).mean(dim=2).sum(dim=1)


def c51_categorical_projection(
    next_probs: torch.Tensor,
    rewards: torch.Tensor,
    discounts: torch.Tensor,
    support: torch.Tensor,
) -> torch.Tensor:
    """Exact C51 Bellman distribution projection onto fixed support atoms `[Z]`."""
    vmin, vmax = float(support[0].item()), float(support[-1].item())
    n_atoms = support.shape[0]
    delta_z = (vmax - vmin) / (n_atoms - 1)
    tz = torch.nan_to_num(
        rewards.unsqueeze(1) + discounts.unsqueeze(1) * support.unsqueeze(0),
        nan=0.0,
        posinf=vmax,
        neginf=vmin,
    ).clamp(vmin, vmax)
    b = ((tz - vmin) / delta_z).clamp(0.0, float(n_atoms - 1))
    lo = b.floor().long().clamp(0, n_atoms - 1)
    hi = b.ceil().long().clamp(0, n_atoms - 1)
    m = torch.zeros_like(next_probs)
    m.scatter_add_(1, lo, next_probs * (hi.float() - b + (lo == hi).float()))
    m.scatter_add_(1, hi, next_probs * (b - lo.float()))
    return m


class NStepPERBuffer:
    """Vectorized N-step Prioritized Experience Replay (proportional PER, importance-weighted)."""

    def __init__(self, capacity: int, obs_dim: int, num_envs: int, n_step: int = 3, gamma: float = 0.99, alpha: float = 0.2):
        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.alpha = float(alpha)

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.discounts = np.zeros((capacity,), dtype=np.float32)
        self.prios = np.zeros((capacity,), dtype=np.float32)
        self.prios_pow = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.max_prio = 1.0
        self._queues: list[list[tuple]] = [[] for _ in range(num_envs)]

    def _push_one(self, o, a, r, no, d, disc) -> None:
        i = self.ptr
        self.obs[i] = o
        self.actions[i] = a
        self.rewards[i] = r
        self.next_obs[i] = no
        self.dones[i] = float(d)
        self.discounts[i] = float(disc)
        self.prios[i] = self.max_prio
        self.prios_pow[i] = self.max_prio ** self.alpha
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def _flush_queue(self, q: list[tuple]) -> None:
        while q:
            r_sum = 0.0
            disc = 1.0
            last_no = q[0][3]
            last_d = False
            for k in range(min(self.n_step, len(q))):
                _, _, rk, nok, dk = q[k]
                r_sum += disc * rk
                last_no = nok
                last_d = bool(dk)
                disc *= self.gamma
                if last_d:
                    break
            self._push_one(q[0][0], q[0][1], r_sum, last_no, last_d, 0.0 if last_d else disc)
            q.pop(0)

    def add_batch(self, obs, actions, rewards, next_obs, dones) -> None:
        for e in range(self.num_envs):
            q = self._queues[e]
            q.append((obs[e].copy(), int(actions[e]), float(rewards[e]), next_obs[e].copy(), bool(dones[e])))
            if dones[e]:
                self._flush_queue(q)
            elif len(q) >= self.n_step:
                r_sum = 0.0
                disc = 1.0
                for k in range(self.n_step):
                    r_sum += disc * q[k][2]
                    disc *= self.gamma
                self._push_one(q[0][0], q[0][1], r_sum, q[self.n_step - 1][3], False, disc)
                q.pop(0)

    def sample(self, batch_size: int, device: torch.device, beta: float = 0.4) -> dict[str, torch.Tensor | np.ndarray]:
        p = self.prios_pow[: self.size]
        cdf = np.cumsum(p, dtype=np.float64)
        total = cdf[-1]
        # Stratified proportional PER sampling (Schaul et al. 2015) -- O(N) float32/64 without np.random.choice overhead
        edges = (np.arange(batch_size, dtype=np.float64) + np.random.rand(batch_size)) * (total / batch_size)
        idx = np.clip(np.searchsorted(cdf, edges, side="right"), 0, self.size - 1)
        probs = np.maximum(p[idx] / total, 1e-12)
        weights = (self.size * probs) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)
        return {
            "idx": idx,
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "actions": torch.as_tensor(self.actions[idx], device=device),
            "rewards": torch.as_tensor(self.rewards[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "done": torch.as_tensor(self.dones[idx], device=device),
            "discount": torch.as_tensor(self.discounts[idx], device=device),
            "weights": torch.as_tensor(weights, device=device),
        }

    def update_priorities(self, idx: np.ndarray, prios: np.ndarray) -> None:
        p = np.maximum(np.asarray(prios, dtype=np.float32), 1e-6)
        self.prios[idx] = p
        self.prios_pow[idx] = p ** self.alpha
        self.max_prio = max(self.max_prio, float(p.max()))


class _QRDQNNet(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, num_quantiles: int = 32, hidden: int = 192):
        super().__init__()
        self.num_actions = num_actions
        self.num_quantiles = num_quantiles
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_actions * num_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, self.num_quantiles, self.num_actions)


class _RainbowC51Net(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, num_atoms: int = 51, hidden: int = 192):
        super().__init__()
        self.num_actions = num_actions
        self.num_atoms = num_atoms
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.v = nn.Sequential(FactorizedNoisyLinear(hidden, hidden), nn.ReLU(), FactorizedNoisyLinear(hidden, num_atoms))
        self.a = nn.Sequential(FactorizedNoisyLinear(hidden, hidden), nn.ReLU(), FactorizedNoisyLinear(hidden, num_actions * num_atoms))

    def resample_noise(self, rows: int | None = None) -> None:
        for m in self.modules():
            if isinstance(m, FactorizedNoisyLinear):
                m.resample(rows)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        v = self.v(h).view(-1, 1, self.num_atoms)
        a = self.a(h).view(-1, self.num_actions, self.num_atoms)
        return v + a - a.mean(dim=1, keepdim=True)  # [B, A, Z] logits


class _IQNDuelingNet(nn.Module):
    """Flexible IQN network supporting plain IQN, Official BTR (SpectralNorm), and smg/ds BTR (LayerNorm + sigma floor)."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: int = 192,
        n_cos: int = 64,
        noisy: bool = False,
        spectral_norm: bool = False,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.n_cos = n_cos
        self.noisy = noisy

        def _enc_lin(a: int, b: int) -> nn.Module:
            lin = nn.Linear(a, b)
            return nn.utils.parametrizations.spectral_norm(lin) if spectral_norm else lin

        enc_layers: list[nn.Module] = [_enc_lin(obs_dim, hidden), nn.ReLU(), _enc_lin(hidden, hidden)]
        if layer_norm:
            enc_layers.append(nn.LayerNorm(hidden))
        enc_layers.append(nn.ReLU())
        self.enc = nn.Sequential(*enc_layers)
        self.cos_embed = nn.Sequential(nn.Linear(n_cos, hidden), nn.ReLU())

        lin_cls = FactorizedNoisyLinear if noisy else nn.Linear
        if layer_norm:
            self.v = nn.Sequential(lin_cls(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), lin_cls(hidden, 1))
            self.a = nn.Sequential(lin_cls(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), lin_cls(hidden, num_actions))
        else:
            self.v = nn.Sequential(lin_cls(hidden, hidden), nn.ReLU(), lin_cls(hidden, 1))
            self.a = nn.Sequential(lin_cls(hidden, hidden), nn.ReLU(), lin_cls(hidden, num_actions))
        self.register_buffer("_i", torch.arange(1, n_cos + 1, dtype=torch.float32).view(1, 1, -1))

    def resample_noise(self, rows: int | None = None) -> None:
        for m in self.modules():
            if isinstance(m, FactorizedNoisyLinear):
                m.resample(rows)

    def clamp_sigma(self, sigma_min: float) -> None:
        for m in self.modules():
            if isinstance(m, FactorizedNoisyLinear):
                m.clamp_sigma(sigma_min)

    def forward(self, x: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
        feat = self.enc(x)  # [B, H]
        cos = torch.cos(math.pi * self._i * taus.unsqueeze(-1))  # [B, N, n_cos]
        h = feat.unsqueeze(1) * self.cos_embed(cos)  # [B, N, H]
        v, a = self.v(h), self.a(h)
        return v + a - a.mean(dim=-1, keepdim=True)  # [B, N, A]


class DistributionalRLLearner:
    """Unified learner for `qrdqn`, `iqn`, `rainbow`, `btr_official`, and `btr_smg_ds`."""

    def __init__(
        self,
        algo: DistRLAlgo,
        obs_dim: int,
        num_actions: int,
        hidden: int = 192,
        lr: float = 3e-4,
        gamma: float = 0.99,
        device: torch.device | str = "cpu",
        munchausen: bool = False,
        noisy: bool = False,
        layer_norm: bool = False,
    ):
        if (munchausen or noisy or layer_norm) and algo != "iqn":
            raise ValueError("a part of BTR can only be added to iqn")
        self.algo = algo
        self.num_actions = num_actions
        self.gamma = gamma
        self.device = torch.device(device)
        self._updates = 0

        if algo == "qrdqn":
            self.num_taus = 32
            self.net: nn.Module = _QRDQNNet(obs_dim, num_actions, self.num_taus, hidden).to(self.device)
            self.opt: torch.optim.Optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
            self.use_munchausen = False
            self.double_q = True
            self.hard_replace = 0
            self.ema_tau = 0.01
            self.sigma_min = 0.0
            self.register_taus = ((torch.arange(self.num_taus, device=self.device, dtype=torch.float32) + 0.5) / self.num_taus)
        elif algo == "iqn":
            self.num_taus = 16
            self.net = _IQNDuelingNet(obs_dim, num_actions, hidden, noisy=noisy, spectral_norm=False, layer_norm=layer_norm).to(self.device)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
            self.use_munchausen = munchausen
            self.double_q = True
            self.hard_replace = 0
            self.ema_tau = 0.01
            self.sigma_min = 0.0
        elif algo == "rainbow":
            self.num_atoms = 51
            self.support = torch.linspace(-20.0, 40.0, self.num_atoms, device=self.device)
            self.net = _RainbowC51Net(obs_dim, num_actions, self.num_atoms, hidden).to(self.device)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
            self.use_munchausen = False
            self.double_q = True
            self.hard_replace = 0
            self.ema_tau = 0.01
            self.sigma_min = 0.0
        elif algo == "btr_official":
            # Exact VIPTankz/BTR defaults: SpectralNorm, unclamped NoisyLinear, taus=8, Munchausen, hard replace, Adam
            self.num_taus = 8
            self.net = _IQNDuelingNet(obs_dim, num_actions, hidden, noisy=True, spectral_norm=True, layer_norm=False).to(self.device)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1.5e-4)
            self.use_munchausen = True
            self.double_q = False
            self.hard_replace = 100
            self.ema_tau = 0.0
            self.sigma_min = 0.0
        elif algo == "btr_smg_ds":
            # Exact smg-rl / mario64ds-rl BTR recipe: LayerNorm, clamped NoisyLinear sigma_min, Double-IQN taus=16, Munchausen, EMA, AdamW
            self.num_taus = 16
            self.net = _IQNDuelingNet(obs_dim, num_actions, hidden, noisy=True, spectral_norm=False, layer_norm=True).to(self.device)
            self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
            self.use_munchausen = True
            self.double_q = True
            self.hard_replace = 0
            self.ema_tau = 0.005
            self.sigma_min = 0.05
        else:
            raise ValueError(f"Unknown distributional RL algo: {algo}")

        self.target_net = copy.deepcopy(self.net).to(self.device)

    @torch.no_grad()
    def q_values(self, obs: torch.Tensor, target: bool = False, eval_mode: bool = False) -> torch.Tensor:
        net = self.target_net if target else self.net
        prev = net.training
        if eval_mode:
            net.eval()
        try:
            if self.algo == "qrdqn":
                return net(obs).mean(dim=1)
            if self.algo == "rainbow":
                probs = F.softmax(net(obs), dim=-1)
                return (probs * self.support.view(1, 1, -1)).sum(dim=-1)
            if eval_mode:  # a frozen policy is judged at fixed quantiles, not at drawn ones
                middle = (torch.arange(self.num_taus, device=obs.device) + 0.5) / self.num_taus
                taus = middle.expand(obs.shape[0], -1)
            else:
                taus = torch.rand((obs.shape[0], self.num_taus), device=obs.device)
            return net(obs, taus).mean(dim=1)
        finally:
            net.train(prev)

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float = 0.0, greedy: bool = False) -> np.ndarray:
        if hasattr(self.net, "resample_noise") and not greedy:
            self.net.resample_noise(len(obs))
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        q = self.q_values(x, target=False, eval_mode=greedy)
        acts = q.argmax(dim=-1).cpu().numpy()
        if not greedy and epsilon > 0.0 and self.algo in ("qrdqn", "iqn"):
            mask = np.random.rand(len(acts)) < epsilon
            acts = np.where(mask, np.random.randint(0, self.num_actions, size=len(acts)), acts)
        return acts

    def update(self, batch: dict[str, torch.Tensor | np.ndarray]) -> tuple[float, np.ndarray]:
        obs = batch["obs"]
        actions = batch["actions"].long()
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        discount = batch["discount"]
        weights = batch["weights"]
        bsz = obs.shape[0]

        if hasattr(self.net, "resample_noise"):
            self.net.resample_noise()
            self.target_net.resample_noise()

        if self.algo == "rainbow":
            logits = self.net(obs)  # [B, A, Z]
            log_p = F.log_softmax(logits, dim=-1)
            chosen_lp = log_p[torch.arange(bsz, device=self.device), actions]  # [B, Z]
            with torch.no_grad():
                next_a = self.q_values(next_obs, target=False).argmax(dim=-1)
                next_p = F.softmax(self.target_net(next_obs), dim=-1)[torch.arange(bsz, device=self.device), next_a]
                proj = c51_categorical_projection(next_p, rewards, discount, self.support)
            per_sample = -(proj * chosen_lp).sum(dim=-1)
        else:
            if self.algo == "qrdqn":
                taus = self.register_taus.unsqueeze(0).expand(bsz, -1)
                q_dist = self.net(obs)  # [B, N, A]
            else:
                taus = torch.rand((bsz, self.num_taus), device=self.device)
                q_dist = self.net(obs, taus)  # [B, N, A]

            pred = q_dist.gather(2, actions.view(bsz, 1, 1).expand(bsz, self.num_taus, 1)).squeeze(-1)  # [B, N]

            with torch.no_grad():
                if self.algo == "qrdqn":
                    next_dist = self.target_net(next_obs)
                    next_a = self.net(next_obs).mean(dim=1).argmax(dim=-1)
                    next_q_dist = next_dist.gather(2, next_a.view(bsz, 1, 1).expand(bsz, self.num_taus, 1)).squeeze(-1)
                    target = rewards.unsqueeze(1) + discount.unsqueeze(1) * next_q_dist
                else:
                    taus_p = torch.rand((bsz, self.num_taus), device=self.device)
                    next_dist_t = self.target_net(next_obs, taus_p)  # [B, N', A]
                    if self.use_munchausen:
                        # Munchausen RL (Vieillard et al. 2020; Clark et al. 2024 BTR)
                        m_alpha, m_tau, l_clip = 0.9, 0.03, -1.0
                        q_curr_t = self.target_net(obs, taus_p).mean(dim=1)  # [B, A]
                        v_curr = q_curr_t.max(dim=-1, keepdim=True).values
                        lp_curr = F.log_softmax((q_curr_t - v_curr) / m_tau, dim=-1)
                        m_rew = m_alpha * (m_tau * lp_curr.gather(1, actions.unsqueeze(1)).squeeze(1)).clamp(min=l_clip)

                        q_next_sel = self.net(next_obs, taus_p).mean(dim=1) if self.double_q else next_dist_t.mean(dim=1)
                        v_next = q_next_sel.max(dim=-1, keepdim=True).values
                        lp_next = F.log_softmax((q_next_sel - v_next) / m_tau, dim=-1)
                        pi_next = lp_next.exp()
                        soft_next = (pi_next.unsqueeze(1) * (next_dist_t - m_tau * lp_next.unsqueeze(1))).sum(dim=-1)
                        target = (rewards + m_rew).unsqueeze(1) + discount.unsqueeze(1) * soft_next
                    else:
                        next_a = self.net(next_obs, taus_p).mean(dim=1).argmax(dim=-1)
                        next_q_dist = next_dist_t.gather(2, next_a.view(bsz, 1, 1).expand(bsz, self.num_taus, 1)).squeeze(-1)
                        target = rewards.unsqueeze(1) + discount.unsqueeze(1) * next_q_dist

            per_sample = quantile_huber_loss(pred, target, taus)

        loss = (weights * per_sample).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()

        if self.sigma_min > 0.0 and hasattr(self.net, "clamp_sigma"):
            self.net.clamp_sigma(self.sigma_min)

        self._updates += 1
        with torch.no_grad():
            if self.hard_replace > 0:
                if self._updates % self.hard_replace == 0:
                    self.target_net.load_state_dict(self.net.state_dict())
            else:
                for p, tp in zip(self.net.parameters(), self.target_net.parameters()):
                    tp.data.mul_(1.0 - self.ema_tau).add_(p.data, alpha=self.ema_tau)

        return float(loss.item()), per_sample.detach().cpu().numpy()
