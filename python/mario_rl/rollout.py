"""On-device vector rewards and recorded policy calls for a Rust-driven rollout."""
import torch


class Progress:
    """Only reward new grounded progress within the current episode."""

    def __init__(self, initial, goal, curriculum=False):
        self.goal = goal
        self.curriculum = curriculum
        self.start = self.distance(initial)
        self.best = self.start.clone()
        self.health = (initial[:, 13] * 8).round()
        self.target = self.start.new_tensor(0.2)
        self.reached = torch.zeros_like(self.start, dtype=torch.bool)
        self.closest = self.start.clone()

    def distance(self, obs):
        return torch.linalg.vector_norm(obs[:, :3] * 50 - self.goal, dim=1)

    def step(self, nxt, reward, term, trunc, success, terminal):
        ended = term | trunc
        grounded = ~ended & (terminal[:, 12] > 0.5)
        distance = self.distance(terminal)
        gain = torch.where(grounded, (self.best - distance).clamp(0, 4), 0)
        damage = ~ended & ((terminal[:, 13] * 8).round() < self.health)
        shaped = (reward + 3 * (term & ~success) - (trunc & ~term & ~success).float()
                  + 0.1 * gain - damage.float())
        landed = torch.where(grounded, torch.minimum(self.best, distance), self.best)
        self.closest.copy_(torch.minimum(self.closest, landed))
        reset = self.distance(nxt)
        if self.curriculum:
            # Unlock a more distant milestone once enough independent slots
            # reach this one. Never pay again for backtracking or for dying.
            limit = self.start * (1 - self.target)
            crossed = (self.best > limit) & (landed <= limit)
            self.reached.logical_or_(crossed | success)
            shaped = shaped + 1.0 * crossed
            self.start.copy_(torch.where(ended, reset, self.start))
        self.best.copy_(torch.where(ended, reset, landed))
        self.health.copy_((nxt[:, 13] * 8).round())
        return shaped, ended, success & term & ~trunc

    def advance(self):
        if self.curriculum:
            rate = self.reached.float().mean()
            self.target.add_(0.1 * (rate >= 0.1)).clamp_(max=0.9)
            self.reached.zero_()


class NativeRollout:
    """Capture two fixed-address graphs. Rust schedules physics and sensors
    between them, and checks the whole group before the optimizer can run.
    """

    @torch.no_grad()
    def __init__(self, env, actor, features, directions, starts, holds, progress, buffers,
                 actions, logps, values, rewards, done, wins):
        # Raw CUDA graph addresses must remain live even if the caller releases
        # its references to the policy or action tables.
        self.bindings = (actor, starts, holds, progress, buffers, actions, logps, values, rewards, done, wins)
        self.env = env
        self.steps, n = actions.shape
        self.features = features
        self.rays = env.sense_body(directions, 12.0)
        self.first = starts.new_empty((n, starts.shape[1]))
        self.held = torch.empty_like(self.first)
        self.index = actions.new_zeros(1)
        terminal, success = env._outcomes()
        terminal.copy_(env.observations)
        success.zero_()
        env.rewards.zero_()

        def store(dst, value):
            dst.index_copy_(0, self.index, value.unsqueeze(0))

        def act(obs):
            x = features.from_tensors(env.observations, self.rays)
            action, logp, value = actor._act(x)
            for dst, src in ((obs, x), (actions, action), (logps, logp), (values, value)):
                store(dst, src)
            torch.index_select(starts, 0, action, out=self.first)
            torch.index_select(holds, 0, action, out=self.held)

        def finish():
            result = progress.step(env.observations, env.rewards, env.terminated, env.truncated,
                                   success.bool(), terminal)
            for dst, src in zip((rewards, done, wins), result):
                store(dst, src)
            self.index.add_(1)

        # Warm up the kernels without advancing any environment or episode.
        side = torch.cuda.Stream(device=env.device)
        current = torch.cuda.current_stream(env.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(3):
                self.index.zero_()
                act(buffers[0])
                finish()
            self.index.zero_()
        current.wait_stream(side)
        self.before = []
        for buf in buffers:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                act(buf)
            self.before.append(graph)
        self.after = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.after, stream=side):
            finish()

    @torch.no_grad()
    def collect(self, slot, seed):
        self.index.zero_()
        before = self.before[slot]

        def replay(i):
            if i:
                self.after.replay()
            before.replay()

        self.env._rollout(self.steps, self.first, self.held, 2, seed, self.rays, 12.0, replay)
        self.after.replay()
        return self.features.from_tensors(self.env.observations, self.rays)
