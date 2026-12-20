"""Value-decomposition & counterfactual MARL algorithms for Orbit's `MarlBatchEnv`.

Implements five canonical MARL algorithms with strict mathematical invariants:
1. `IDQN`: Independent Double-DQN (decentralized per-agent Q-learning).
2. `VDN`: Value-Decomposition Networks (`Q_tot = sum_i Q_i`, Sunehag et al. 2018).
3. `QMIX`: Monotonic Hypernetwork Mixing (`dQ_tot / dQ_i >= 0`, Rashid et al. 2018).
4. `QPLEX`: Duplex Dueling Multi-Agent Q-Learning satisfying IGM (`A_i <= 0`, `lambda_i > 0`, Wang et al. 2021).
5. `COMA`: Counterfactual Multi-Agent Policy Gradients (`A^a = Q(s, u) - sum_{a'} pi^a(a'|o^a) Q(s, u^{-a}, a')`, Foerster et al. 2018).
"""

from __future__ import annotations

import copy
import math
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MarlDecompAlgo = Literal["idqn", "vdn", "qmix", "qplex", "coma"]


def _ortho(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class AgentQNet(nn.Module):
    """Parameter-shared per-agent Q-network conditioned on local obs + one-hot agent ID."""

    def __init__(self, obs_dim: int, num_agents: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.num_agents = num_agents
        self.num_actions = num_actions
        self.net = nn.Sequential(
            _ortho(nn.Linear(obs_dim + num_agents, hidden)),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, num_actions), gain=0.01),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: [B, M, D] -> Q: [B, M, A]."""
        bsz, m, _ = obs.shape
        ids = torch.eye(m, device=obs.device, dtype=obs.dtype).unsqueeze(0).expand(bsz, m, m)
        return self.net(torch.cat((obs, ids), dim=-1))


class VDNMixer(nn.Module):
    """Additive value decomposition: Q_tot = sum_i Q_i."""

    def forward(self, chosen_q: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return chosen_q.sum(dim=-1)


class QMIXMixer(nn.Module):
    """Monotonic hypernetwork mixer (Rashid et al., ICML 2018).

    Enforces `W_1 = |h_1(s)| >= 0` and `W_2 = |h_2(s)| >= 0`, guaranteeing
    `dQ_tot / dQ_i >= 0` everywhere (sufficient condition for IGM).
    """

    def __init__(self, num_agents: int, state_dim: int, embed_dim: int = 32, hyper_hidden: int = 64):
        super().__init__()
        self.num_agents = num_agents
        self.embed_dim = embed_dim
        self.hyper_w1 = nn.Sequential(
            _ortho(nn.Linear(state_dim, hyper_hidden)),
            nn.ReLU(),
            _ortho(nn.Linear(hyper_hidden, num_agents * embed_dim)),
        )
        self.hyper_b1 = _ortho(nn.Linear(state_dim, embed_dim))
        self.hyper_w2 = nn.Sequential(
            _ortho(nn.Linear(state_dim, hyper_hidden)),
            nn.ReLU(),
            _ortho(nn.Linear(hyper_hidden, embed_dim)),
        )
        self.hyper_v = nn.Sequential(
            _ortho(nn.Linear(state_dim, embed_dim)),
            nn.ReLU(),
            _ortho(nn.Linear(embed_dim, 1)),
        )

    def forward(self, chosen_q: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """chosen_q: [B, M], state: [B, S] -> Q_tot: [B]."""
        bsz = chosen_q.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(bsz, self.num_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(bsz, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(chosen_q.unsqueeze(1), w1) + b1)  # [B, 1, E]
        w2 = torch.abs(self.hyper_w2(state)).view(bsz, self.embed_dim, 1)
        v = self.hyper_v(state).view(bsz, 1, 1)
        return (torch.bmm(hidden, w2) + v).squeeze(-1).squeeze(-1)


class QPLEXMixer(nn.Module):
    """Duplex Dueling Multi-Agent Q-Learning mixer (Wang et al., ICLR 2021).

    Decomposes each agent's Q_i into `V_i = max_a Q_i(a)` and non-positive advantage
    `A_i(u_i) = Q_i(u_i) - V_i <= 0` (with `A_i(u_i*) = 0`), then mixes:
      `Q_tot(s, u) = sum_i w_v(s)_i * V_i + b_v(s) + sum_i lambda_i(s, u) * A_i(u_i)`
    where `w_v(s) > 0` and `lambda_i(s, u) > 0` via multi-head duplex attention.
    Because `A_i <= 0` and `lambda_i > 0`, `Q_tot` is uniquely maximized at `u_i = argmax Q_i`
    (exact IGM equivalence across the full representable IGM function class).
    """

    def __init__(self, num_agents: int, num_actions: int, state_dim: int, num_heads: int = 4, hidden: int = 64):
        super().__init__()
        self.num_agents = num_agents
        self.num_actions = num_actions
        self.num_heads = num_heads
        self.v_weight = nn.Sequential(
            _ortho(nn.Linear(state_dim, hidden)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, num_agents)),
        )
        self.v_bias = nn.Sequential(
            _ortho(nn.Linear(state_dim, hidden)),
            nn.ReLU(),
            _ortho(nn.Linear(hidden, 1)),
        )
        # Duplex attention heads produce strictly positive action-dependent weights lambda_i(s, u) > 0
        joint_dim = state_dim + num_agents * num_actions
        self.key_net = nn.Sequential(_ortho(nn.Linear(state_dim, num_heads * num_agents)), nn.Sigmoid())
        self.val_net = nn.Sequential(_ortho(nn.Linear(joint_dim, num_heads * num_agents)), nn.Softplus())

    def forward(
        self,
        chosen_q: torch.Tensor,
        max_q: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """chosen_q, max_q: [B, M]; state: [B, S]; actions: [B, M] int -> Q_tot: [B]."""
        bsz = chosen_q.shape[0]
        adv = chosen_q - max_q  # <= 0, equals 0 iff actions == argmax Q_i
        w_v = F.softplus(self.v_weight(state)) + 1e-3  # [B, M] > 0
        b_v = self.v_bias(state).squeeze(-1)  # [B]
        v_tot = (w_v * max_q).sum(dim=-1) + b_v

        act_oh = F.one_hot(actions.long(), num_classes=self.num_actions).float().reshape(bsz, -1)
        keys = self.key_net(state).view(bsz, self.num_heads, self.num_agents)
        vals = self.val_net(torch.cat((state, act_oh), dim=-1)).view(bsz, self.num_heads, self.num_agents)
        lam = (keys * vals).mean(dim=1) + 1e-3  # [B, M] strictly positive
        adv_tot = (lam * adv).sum(dim=-1)
        return v_tot + adv_tot


class MarlReplayBuffer:
    """Flat vectorized transition replay buffer for multi-agent value-decomposition learners."""

    def __init__(self, capacity: int, num_agents: int, obs_dim: int, state_dim: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents), dtype=np.int64)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs, state, actions, rewards, next_obs, next_state, done) -> None:
        n = obs.shape[0]
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.obs[idx] = obs
        self.state[idx] = state
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.next_obs[idx] = next_obs
        self.next_state[idx] = next_state
        self.done[idx] = done.astype(np.float32)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "state": torch.as_tensor(self.state[idx], device=device),
            "actions": torch.as_tensor(self.actions[idx], device=device),
            "rewards": torch.as_tensor(self.rewards[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "next_state": torch.as_tensor(self.next_state[idx], device=device),
            "done": torch.as_tensor(self.done[idx], device=device),
        }


class ValueDecompMARLLearner:
    """Unified learner for `idqn`, `vdn`, `qmix`, and `qplex` with Double-DQN target updates."""

    def __init__(
        self,
        algo: Literal["idqn", "vdn", "qmix", "qplex"],
        obs_dim: int,
        state_dim: int,
        num_agents: int,
        num_actions: int,
        hidden: int = 128,
        lr: float = 5e-4,
        gamma: float = 0.99,
        tau: float = 0.01,
        device: torch.device | str = "cpu",
    ):
        self.algo = algo
        self.num_agents = num_agents
        self.num_actions = num_actions
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.q_net = AgentQNet(obs_dim, num_agents, num_actions, hidden).to(self.device)
        self.target_q_net = copy.deepcopy(self.q_net).to(self.device)

        if algo == "vdn":
            self.mixer: nn.Module | None = VDNMixer().to(self.device)
        elif algo == "qmix":
            self.mixer = QMIXMixer(num_agents, state_dim).to(self.device)
        elif algo == "qplex":
            self.mixer = QPLEXMixer(num_agents, num_actions, state_dim).to(self.device)
        elif algo == "idqn":
            self.mixer = None
        else:
            raise ValueError(f"Unsupported value decomposition algo: {algo}")

        self.target_mixer = copy.deepcopy(self.mixer).to(self.device) if self.mixer is not None else None
        params = list(self.q_net.parameters()) + (list(self.mixer.parameters()) if self.mixer is not None else [])
        self.optimizer = torch.optim.Adam(params, lr=lr)

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
        """obs: [B, M, D] -> actions: [B, M] int64."""
        q = self.q_net(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        greedy = q.argmax(dim=-1).cpu().numpy()
        if epsilon <= 0.0:
            return greedy
        rand_mask = np.random.rand(*greedy.shape) < epsilon
        rand_act = np.random.randint(0, self.num_actions, size=greedy.shape)
        return np.where(rand_mask, rand_act, greedy)

    def _mix(self, mixer: nn.Module, chosen_q: torch.Tensor, max_q: torch.Tensor, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.algo == "qplex":
            return mixer(chosen_q, max_q, state, actions)
        return mixer(chosen_q, state)

    def update(self, batch: dict[str, torch.Tensor]) -> float:
        obs, state, actions = batch["obs"], batch["state"], batch["actions"]
        rewards, next_obs, next_state, done = batch["rewards"], batch["next_obs"], batch["next_state"], batch["done"]

        q_all = self.q_net(obs)  # [B, M, A]
        chosen_q = q_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)  # [B, M]
        max_q = q_all.max(dim=-1).values  # [B, M]

        with torch.no_grad():
            next_online_q = self.q_net(next_obs)
            next_actions = next_online_q.argmax(dim=-1)  # Double-DQN action selection
            next_target_q = self.target_q_net(next_obs)
            next_chosen = next_target_q.gather(-1, next_actions.unsqueeze(-1)).squeeze(-1)
            next_max = next_target_q.max(dim=-1).values

        if self.algo == "idqn":
            target = rewards + self.gamma * (1.0 - done.unsqueeze(-1)) * next_chosen
            loss = F.smooth_l1_loss(chosen_q, target)
        else:
            assert self.mixer is not None and self.target_mixer is not None
            q_tot = self._mix(self.mixer, chosen_q, max_q, state, actions)
            with torch.no_grad():
                next_q_tot = self._mix(self.target_mixer, next_chosen, next_max, next_state, next_actions)
                team_reward = rewards.sum(dim=-1)
                target = team_reward + self.gamma * (1.0 - done) * next_q_tot
            loss = F.smooth_l1_loss(q_tot, target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.q_net.parameters()) + (list(self.mixer.parameters()) if self.mixer is not None else []),
            10.0,
        )
        self.optimizer.step()

        # Polyak target update
        with torch.no_grad():
            for p, tp in zip(self.q_net.parameters(), self.target_q_net.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
            if self.mixer is not None and self.target_mixer is not None:
                for p, tp in zip(self.mixer.parameters(), self.target_mixer.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        return float(loss.item())


class COMACritic(nn.Module):
    """Centralized COMA critic Q_phi(s, o^a, u^{-a}, id^a) -> [B, M, A]."""

    def __init__(self, obs_dim: int, state_dim: int, num_agents: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.num_agents = num_agents
        self.num_actions = num_actions
        in_dim = state_dim + obs_dim + num_agents * num_actions + num_agents
        self.net = nn.Sequential(
            _ortho(nn.Linear(in_dim, hidden)),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, num_actions), gain=1.0),
        )

    def forward(self, state: torch.Tensor, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Compute Q(s, u^{-a}, a') for every agent a and every candidate action a'."""
        bsz, m, _ = obs.shape
        act_oh = F.one_hot(actions.long(), num_classes=self.num_actions).float()  # [B, M, A]
        # Mask out agent i's own action so critic sees strictly u^{-a}
        eye_mask = (1.0 - torch.eye(m, device=obs.device, dtype=obs.dtype)).view(1, m, m, 1)
        u_minus = (act_oh.unsqueeze(1) * eye_mask).reshape(bsz, m, m * self.num_actions)
        s_exp = state.unsqueeze(1).expand(bsz, m, -1)
        ids = torch.eye(m, device=obs.device, dtype=obs.dtype).unsqueeze(0).expand(bsz, m, m)
        return self.net(torch.cat((s_exp, obs, u_minus, ids), dim=-1))


class COMALearner:
    """Counterfactual Multi-Agent Policy Gradients (Foerster et al., AAAI 2018)."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        num_agents: int,
        num_actions: int,
        hidden: int = 128,
        actor_lr: float = 3e-4,
        critic_lr: float = 5e-4,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        tau: float = 0.05,
        device: torch.device | str = "cpu",
    ):
        self.num_agents = num_agents
        self.num_actions = num_actions
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.tau = tau
        self.device = torch.device(device)

        self.actor = AgentQNet(obs_dim, num_agents, num_actions, hidden).to(self.device)
        self.critic = COMACritic(obs_dim, state_dim, num_agents, num_actions, hidden).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False) -> np.ndarray:
        logits = self.actor(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if greedy:
            return logits.argmax(dim=-1).cpu().numpy()
        dist = torch.distributions.Categorical(logits=logits)
        return dist.sample().cpu().numpy()

    def counterfactual_advantage(
        self,
        q_vals: torch.Tensor,
        probs: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact COMA counterfactual advantage `A^a = Q(s, u) - sum_{a'} pi(a'|o^a) Q(s, u^{-a}, a')`."""
        q_taken = q_vals.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        baseline = (probs * q_vals).sum(dim=-1)
        return q_taken - baseline

    def update(self, batch: dict[str, torch.Tensor]) -> tuple[float, float]:
        obs, state, actions = batch["obs"], batch["state"], batch["actions"]
        rewards, next_obs, next_state, done = batch["rewards"], batch["next_obs"], batch["next_state"], batch["done"]

        # 1. Centralized critic TD update using team reward
        q_all = self.critic(state, obs, actions)  # [B, M, A]
        q_taken = q_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)  # [B, M]
        with torch.no_grad():
            next_logits = self.actor(next_obs)
            next_actions = next_logits.argmax(dim=-1)
            next_q = self.target_critic(next_state, next_obs, next_actions)
            next_q_taken = next_q.gather(-1, next_actions.unsqueeze(-1)).squeeze(-1)
            team_r = rewards.sum(dim=-1, keepdim=True).expand_as(q_taken)
            target = team_r + self.gamma * (1.0 - done.unsqueeze(-1)) * next_q_taken

        critic_loss = F.mse_loss(q_taken, target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        # 2. Decentralized actor update with exact counterfactual advantage
        logits = self.actor(obs)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        with torch.no_grad():
            q_det = self.critic(state, obs, actions)
            adv = self.counterfactual_advantage(q_det, probs.detach(), actions)
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)

        chosen_logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        actor_loss = -(chosen_logp * adv).mean() - self.entropy_coef * entropy

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        return float(actor_loss.item()), float(critic_loss.item())
