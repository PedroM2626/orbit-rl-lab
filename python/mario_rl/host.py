"""The simulator on the processor behind the interface that a rollout on the graphics card uses.

A graphics card runs every environment of a batch at the pace of the slowest one. On a large course
whose places differ a lot in cost, a processor with many cores can be several times faster.
Only the policy and its training then use the card.
"""
import numpy as np
import torch

from .env import BatchEnv


class HostBatchEnv:
    # A finished course pays more than this in one decision; a collectible or a milestone never does.
    SUCCESS_REWARD = 20.0

    def __init__(self, level, num_envs, variant="", seed=0, library=None, device="cuda"):
        self.batch = BatchEnv(level, variant=variant, num_envs=num_envs, seed=seed, library=library)
        self.level, self.variant, self.num_envs = self.batch.level, variant, int(num_envs)
        self.library = self.batch.library_path
        self.device = torch.device(device, 0) if device == "cuda" else torch.device(device)
        n = self.num_envs
        self.observations = torch.empty((n, self.batch.obs_dim), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros(n, dtype=torch.float32, device=self.device)
        self._terminated = torch.zeros(n, dtype=torch.uint8, device=self.device)
        self._truncated = torch.zeros_like(self._terminated)
        self._success = torch.zeros_like(self._terminated)
        self._reached = torch.empty_like(self.observations)
        self.device_bytes = (0, 0)
        self._mirror = self._rays = None
        self._show()

    def _show(self):
        self.observations.copy_(torch.from_numpy(self.batch.observations))

    @property
    def terminated(self):
        return self._terminated.bool()

    @property
    def truncated(self):
        return self._truncated.bool()

    def _outcomes(self):
        return self._reached, self._success

    def reset(self, seed=0):
        self.batch.reset(seed)
        self._show()
        return self.observations

    def reset_done(self, mask, seed=0):
        self.batch.reset_done(mask.cpu().numpy(), seed)
        self._show()
        return self.observations

    def sense_body(self, directions, max_distance=20.0, out=None):
        self._directions = np.ascontiguousarray(directions, np.float32)
        self._rays = self.batch.sense_body(self._directions, max_distance)
        rays = torch.from_numpy(self._rays).to(self.device)
        return rays if out is None else out.copy_(rays)

    def step_autoreset(self, first, held, repeat, seed, ground_crouch=False):
        batch = self.batch
        controls = torch.stack((first, held)).cpu().numpy()
        obs, reward, term, trunc, _ = batch.step_repeat(controls[0], controls[1], repeat, ground_crouch)
        ended = term | trunc
        self._reached.copy_(torch.from_numpy(obs))
        self.rewards.copy_(torch.from_numpy(reward))
        self._terminated.copy_(torch.from_numpy(batch._terminated))
        self._truncated.copy_(torch.from_numpy(batch._truncated))
        self._success.copy_(torch.from_numpy((term & (reward > self.SUCCESS_REWARD)).astype(np.uint8)))
        if ended.any():
            batch.reset_done(ended.copy(), seed)
        self._show()
        return self.observations, self.rewards, self.terminated, self.truncated, self._success.bool(), self._reached

    def _rollout(self, steps, first, held, repeat, seed, rays, distance, replay):
        for i in range(steps):
            replay(i)
            self.step_autoreset(first, held, repeat, seed + i * self.num_envs)
            rays.copy_(torch.from_numpy(self.batch.sense_body(self._directions, distance, self._rays)))

    def cpu_mirror(self):
        if self._mirror is None:
            self._mirror = BatchEnv(self.level, variant=self.variant, num_envs=1, library=self.library)
        return self._mirror

    def upload(self, index, env, slot=0):
        with env.snapshot(slot) as snap:
            self.restore_many({index: snap})

    def snapshot(self, index=0):
        return self.batch.snapshot(index)

    def restore_many(self, snapshots):
        self.batch.restore_many(snapshots)
        self._show()
        return self.observations

    def weaken(self, indices, health=1):
        """Leave each of these environments at most `health` hits."""
        for index in indices:
            self.batch.set_health(health, index)
        self._show()
        return self.observations

    def close(self):
        self.batch.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
