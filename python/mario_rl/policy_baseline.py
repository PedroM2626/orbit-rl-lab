"""Small PPO control using the same collector/observations as the value learner.

This is a separate control experiment, not a modification of any active PPO run.
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .value_learning import encoder


def advantages(
    rewards, values, next_values, terminated, truncated, gamma=0.997, lam=0.95
):
    """Bootstrap truncations at their actual successor; never cross a reset."""
    result = np.empty_like(rewards)
    following = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * ~terminated[t] * next_values[t] - values[t]
        following = delta + gamma * lam * ~(terminated[t] | truncated[t]) * following
        result[t] = following
    return result


class ActorCritic(nn.Module):
    def __init__(self, shape, actions, hidden=256):
        super().__init__()
        self.shape = tuple(shape)
        self.encoder, features = encoder(shape, hidden, spectral=False)
        self.feature_size = features
        self.actor = nn.Linear(features, actions)
        self.critic = nn.Linear(features, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, observation):
        features = self.encode(observation)
        return self.actor(features), self.critic(features).squeeze(-1)

    def encode(self, observation):
        if len(self.shape) == 3:
            if observation.is_cuda and torch.is_autocast_enabled():
                x = observation.to(dtype=torch.bfloat16, memory_format=torch.channels_last) * (1.0 / 255.0)
            else:
                x = observation.float() * (1.0 / 255.0)
                if observation.is_cuda:
                    x = x.to(memory_format=torch.channels_last)
        else:
            x = observation.float().clamp(-20, 20)
        return self.encoder(x)


class RecurrentActorCritic(ActorCritic):
    def __init__(self, shape, actions, hidden=256):
        super().__init__(shape, actions, hidden)
        self.memory = nn.GRUCell(self.feature_size, hidden)
        self.actor = nn.Linear(hidden, actions)
        self.critic = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, observation, hidden):
        hidden = self.memory(self.encode(observation), hidden)
        return self.actor(hidden), self.critic(hidden).squeeze(-1), hidden

    def sequence(self, observations, hidden, reset):
        """Truncated BPTT with an explicit memory boundary before each input."""
        times, batch = observations.shape[:2]
        features = self.encode(observations.reshape(-1, *self.shape)).reshape(
            times, batch, -1
        )
        memories = []
        for t in range(times):
            hidden = self.memory(features[t], hidden * (~reset[t]).unsqueeze(-1))
            memories.append(hidden)
        memories = torch.stack(memories)
        return self.actor(memories), self.critic(memories).squeeze(-1)


@dataclass
class PolicyConfig:
    hidden: int = 256
    gamma: float = 0.997
    lam: float = 0.95
    lr: float = 3e-4
    rollout: int = 128
    epochs: int = 4
    minibatch: int = 128
    clip: float = 0.2
    entropy: float = 0.01
    recurrent: bool = False
    sequence_length: int = 16


class PolicyAgent:
    def __init__(self, shape, actions, config=None, device="cpu"):
        self.config = config or PolicyConfig()
        if (
            min(
                self.config.hidden,
                self.config.rollout,
                self.config.epochs,
                self.config.minibatch,
                self.config.sequence_length,
            )
            < 1
        ):
            raise ValueError("PPO sizes must be positive")
        self.device, self.updates = torch.device(device), 0
        self.shape = tuple(shape)
        self._use_amp = self.device.type == "cuda" and len(self.shape) == 3
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        model = RecurrentActorCritic if self.config.recurrent else ActorCritic
        self.model = model(shape, actions, self.config.hidden).to(self.device)
        if self.device.type == "cuda" and len(self.shape) == 3:
            self.model = self.model.to(memory_format=torch.channels_last)
        adam_kwargs = {"lr": self.config.lr, "eps": 1e-5}
        if self.device.type == "cuda":
            adam_kwargs["fused"] = True
        self.optimizer = torch.optim.Adam(self.model.parameters(), **adam_kwargs)
        self.buffer = []
        self.hidden = None

    def reset_memory(self, mask=None):
        if self.hidden is None:
            return
        if mask is None:
            self.hidden.zero_()
        else:
            self.hidden[torch.as_tensor(mask, dtype=torch.bool, device=self.device)] = 0

    @torch.no_grad()
    def act(self, observations, deterministic=False):
        inputs = torch.as_tensor(observations, device=self.device)
        if self.config.recurrent:
            if self.hidden is None or len(self.hidden) != len(inputs):
                self.hidden = torch.zeros(
                    (len(inputs), self.config.hidden), device=self.device
                )
            initial_hidden = self.hidden.cpu().numpy().copy()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_amp):
                logits, value, self.hidden = self.model(inputs, self.hidden)
            logits, value = logits.float(), value.float()
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_amp):
                logits, value = self.model(inputs)
            logits, value = logits.float(), value.float()
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else dist.sample()
        logp = dist.log_prob(action)
        self.last = logp.cpu().numpy(), value.cpu().numpy()
        if self.config.recurrent:
            self.last += (initial_hidden,)
        return action.cpu().numpy()

    def observe(self, state, action, reward, successor, terminated, truncated):
        if self.config.recurrent:
            with torch.no_grad():
                next_value = (
                    self.model(
                        torch.as_tensor(successor, device=self.device), self.hidden
                    )[1]
                    .cpu()
                    .numpy()
                )
            self.buffer.append(
                (
                    state,
                    action.copy(),
                    reward,
                    successor,
                    terminated,
                    truncated,
                    *self.last,
                    next_value,
                )
            )
            self.reset_memory(terminated | truncated)
            return
        self.buffer.append(
            (state, action.copy(), reward, successor, terminated, truncated, *self.last)
        )

    def update(self, rng, force=False):
        c = self.config
        if not self.buffer or (not force and len(self.buffer) < c.rollout):
            return None
        if c.recurrent:
            return self._update_recurrent(rng)
        (
            states,
            actions,
            rewards,
            successors,
            terminated,
            truncated,
            old_logp,
            values,
        ) = [np.stack(x) for x in zip(*self.buffer)]
        shape = states.shape[2:]
        # Reuse values[t + 1] for continuing transitions; only run the critic on
        # the final step and any truncated pre-reset successors (~98% fewer passes).
        next_values = np.zeros_like(values)
        if len(values) > 1:
            next_values[:-1] = values[1:]
        need_boot = np.zeros_like(truncated, dtype=bool)
        need_boot[-1] = ~terminated[-1]
        if len(values) > 1:
            need_boot[:-1] = truncated[:-1] & ~terminated[:-1]
        if need_boot.any():
            boot_obs = successors[need_boot]
            boot_chunk = max(c.minibatch, 512)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_amp):
                    boot_vals = torch.cat(
                        [
                            self.model(
                                torch.as_tensor(
                                    boot_obs[i : i + boot_chunk], device=self.device
                                )
                            )[1].float()
                            for i in range(0, len(boot_obs), boot_chunk)
                        ]
                    )
            next_values[need_boot] = boot_vals.cpu().numpy()
        adv = advantages(
            rewards, values, next_values, terminated, truncated, c.gamma, c.lam
        )
        returns = torch.as_tensor((adv + values).reshape(-1), device=self.device)
        advantage = torch.as_tensor(adv.reshape(-1), device=self.device)
        advantage = (advantage - advantage.mean()) / (
            advantage.std(unbiased=False) + 1e-8
        )
        states_flat = states.reshape(-1, *shape)
        preload_states = states_flat.nbytes <= 256 * 1024 * 1024
        states_t = (
            torch.as_tensor(states_flat, device=self.device) if preload_states else None
        )
        actions = torch.as_tensor(actions.reshape(-1), device=self.device)
        old_logp = torch.as_tensor(old_logp.reshape(-1), device=self.device)
        loss_sum = torch.zeros((), device=self.device)
        kl_sum = torch.zeros((), device=self.device)
        num_batches = 0
        n_total = len(states_flat)
        for _ in range(c.epochs):
            perm_np = rng.permutation(n_total)
            perm_t = torch.as_tensor(perm_np, dtype=torch.long, device=self.device)
            for start in range(0, n_total, c.minibatch):
                end = start + c.minibatch
                idx_t = perm_t[start:end]
                batch_obs = (
                    states_t[idx_t]
                    if preload_states
                    else torch.as_tensor(
                        states_flat[perm_np[start:end]], device=self.device
                    )
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_amp):
                    logits, value = self.model(batch_obs)
                logits, value = logits.float(), value.float()
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(actions[idx_t])
                ratio = (logp - old_logp[idx_t]).exp()
                adv_b = advantage[idx_t]
                actor = torch.maximum(
                    -adv_b * ratio,
                    -adv_b * ratio.clamp(1 - c.clip, 1 + c.clip),
                ).mean()
                loss = (
                    actor
                    + 0.5 * (value - returns[idx_t]).square().mean()
                    - c.entropy * dist.entropy().mean()
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 0.5, error_if_nonfinite=True
                )
                self.optimizer.step()
                self.updates += 1
                loss_sum = loss_sum + loss.detach()
                kl_sum = kl_sum + (old_logp[idx_t] - logp.detach()).mean()
                num_batches += 1
        if not torch.isfinite(loss_sum):
            raise RuntimeError("Non-finite PPO loss")
        self.buffer.clear()
        denom = max(1, num_batches)
        return {
            "loss": float((loss_sum / denom).item()),
            "approx_kl": float((kl_sum / denom).item()),
        }

    def _update_recurrent(self, rng):
        c = self.config
        (
            states,
            actions,
            rewards,
            _,
            term,
            trunc,
            old_logp,
            values,
            hidden,
            next_values,
        ) = [np.stack(x) for x in zip(*self.buffer)]
        adv = advantages(rewards, values, next_values, term, trunc, c.gamma, c.lam)
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        times, envs = actions.shape
        length = min(c.sequence_length, times)
        chunks = [
            (env, start, min(start + length, times))
            for env in range(envs)
            for start in range(0, times, length)
        ]
        per_batch = max(1, c.minibatch // length)
        losses, kls = [], []
        for _ in range(c.epochs):
            order = rng.permutation(len(chunks))
            for offset in range(0, len(chunks), per_batch):
                selected = [chunks[i] for i in order[offset : offset + per_batch]]
                n = len(selected)
                observations = np.zeros(
                    (length, n, *self.model.shape), dtype=states.dtype
                )
                labels = np.zeros((length, n), dtype=np.int64)
                logps = np.zeros((length, n), dtype=np.float32)
                advantages_batch = np.zeros_like(logps)
                return_batch = np.zeros_like(logps)
                valid = np.zeros((length, n), dtype=bool)
                reset = np.ones((length, n), dtype=bool)
                initial = np.empty((n, c.hidden), dtype=np.float32)
                for i, (env, start, end) in enumerate(selected):
                    count = end - start
                    observations[:count, i] = states[start:end, env]
                    labels[:count, i] = actions[start:end, env]
                    logps[:count, i] = old_logp[start:end, env]
                    advantages_batch[:count, i] = adv[start:end, env]
                    return_batch[:count, i] = returns[start:end, env]
                    valid[:count, i] = True
                    initial[i] = hidden[start, env]
                    reset[0, i] = False
                    reset[1:count, i] = (term | trunc)[start : end - 1, env]
                logits, predicted = self.model.sequence(
                    torch.as_tensor(observations, device=self.device),
                    torch.as_tensor(initial, device=self.device),
                    torch.as_tensor(reset, device=self.device),
                )
                dist = torch.distributions.Categorical(logits=logits)
                current = dist.log_prob(torch.as_tensor(labels, device=self.device))
                old = torch.as_tensor(logps, device=self.device)
                advantage = torch.as_tensor(advantages_batch, device=self.device)
                ratio = (current - old).exp()
                actor = torch.maximum(
                    -advantage * ratio, -advantage * ratio.clamp(1 - c.clip, 1 + c.clip)
                )
                loss = (
                    actor
                    + 0.5
                    * (
                        predicted - torch.as_tensor(return_batch, device=self.device)
                    ).square()
                    - c.entropy * dist.entropy()
                )[torch.as_tensor(valid, device=self.device)].mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite recurrent PPO loss")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 0.5, error_if_nonfinite=True
                )
                self.optimizer.step()
                self.updates += 1
                losses.append(float(loss.detach()))
                kls.append(
                    float(
                        (old - current.detach())[
                            torch.as_tensor(valid, device=self.device)
                        ].mean()
                    )
                )
        self.buffer.clear()
        return {
            "loss": float(np.mean(losses)),
            "approx_kl": float(np.mean(kls)),
            "sequence_length": length,
        }

    def checkpoint(self):
        return {
            "config": asdict(self.config),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
        }
