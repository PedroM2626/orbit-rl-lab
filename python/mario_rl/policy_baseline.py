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
        self.actor = nn.Linear(features, actions)
        self.critic = nn.Linear(features, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, observation):
        x = observation.float()
        x = x / 255 if len(self.shape) == 3 else x.clamp(-20, 20)
        features = self.encoder(x)
        return self.actor(features), self.critic(features).squeeze(-1)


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


class PolicyAgent:
    def __init__(self, shape, actions, config=None, device="cpu"):
        self.config = config or PolicyConfig()
        self.device, self.updates = torch.device(device), 0
        self.model = ActorCritic(shape, actions, self.config.hidden).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.lr, eps=1e-5
        )
        self.buffer = []

    @torch.no_grad()
    def act(self, observations, deterministic=False):
        logits, value = self.model(torch.as_tensor(observations, device=self.device))
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else dist.sample()
        self.last = dist.log_prob(action).cpu().numpy(), value.cpu().numpy()
        return action.cpu().numpy()

    def observe(self, state, action, reward, successor, terminated, truncated):
        self.buffer.append(
            (state, action.copy(), reward, successor, terminated, truncated, *self.last)
        )

    def update(self, rng, force=False):
        c = self.config
        if not self.buffer or (not force and len(self.buffer) < c.rollout):
            return None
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
        flat_next = successors.reshape(-1, *shape)
        with torch.no_grad():
            next_values = (
                torch.cat(
                    [
                        self.model(
                            torch.as_tensor(
                                flat_next[i : i + c.minibatch], device=self.device
                            )
                        )[1]
                        for i in range(0, len(flat_next), c.minibatch)
                    ]
                )
                .cpu()
                .numpy()
                .reshape(values.shape)
            )
        adv = advantages(
            rewards, values, next_values, terminated, truncated, c.gamma, c.lam
        )
        returns = torch.as_tensor((adv + values).reshape(-1), device=self.device)
        advantage = torch.as_tensor(adv.reshape(-1), device=self.device)
        advantage = (advantage - advantage.mean()) / (
            advantage.std(unbiased=False) + 1e-8
        )
        states = states.reshape(-1, *shape)
        actions = torch.as_tensor(actions.reshape(-1), device=self.device)
        old_logp = torch.as_tensor(old_logp.reshape(-1), device=self.device)
        losses, kls = [], []
        for _ in range(c.epochs):
            permutation = rng.permutation(len(states))
            for start in range(0, len(states), c.minibatch):
                index = permutation[start : start + c.minibatch]
                logits, value = self.model(
                    torch.as_tensor(states[index], device=self.device)
                )
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(actions[index])
                ratio = (logp - old_logp[index]).exp()
                actor = torch.maximum(
                    -advantage[index] * ratio,
                    -advantage[index] * ratio.clamp(1 - c.clip, 1 + c.clip),
                ).mean()
                loss = (
                    actor
                    + 0.5 * (value - returns[index]).square().mean()
                    - c.entropy * dist.entropy().mean()
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite PPO loss")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 0.5, error_if_nonfinite=True
                )
                self.optimizer.step()
                self.updates += 1
                losses.append(float(loss.detach()))
                kls.append(float((old_logp[index] - logp.detach()).mean()))
        self.buffer.clear()
        return {"loss": float(np.mean(losses)), "approx_kl": float(np.mean(kls))}

    def checkpoint(self):
        return {
            "config": asdict(self.config),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
        }
