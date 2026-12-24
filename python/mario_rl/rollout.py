"""On-device vector rewards and recorded policy calls for a Rust-driven rollout."""
import math
import torch


def crouch_masked_in_air(saved):
    """Whether a checkpoint was trained with the crouch button ignored in the air.

    Earlier files of `train_accelerated_ppo.py`, the only ones with `mask_clock`, say so by mistake:
    its rollout never did it.
    """
    return bool(saved.get("air_crouch_mask")) and "mask_clock" not in saved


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
        self.hit_cost = 1.0  # what losing health costs
        self.heal_pay = 0.0  # what getting health back pays, by coins and mushrooms
        # What dying costs beyond what the simulator takes for it (it takes more than these 3 give back). Were it
        # cheaper than the hits that lead to it, a policy would rather jump into the void.
        self.death_cost = -3.0
        self.route = None  # a RouteProgress also pays for new places of a route

    def distance(self, obs):
        return torch.linalg.vector_norm(obs[:, :3] * 50 - self.goal, dim=1)

    def step(self, nxt, reward, term, trunc, success, terminal):
        ended = term | trunc
        grounded = ~ended & (terminal[:, 12] > 0.5)
        distance = self.distance(terminal)
        gain = torch.where(grounded, (self.best - distance).clamp(0, 4), 0)
        damage = ~ended & ((terminal[:, 13] * 8).round() < self.health)
        shaped = (reward - self.death_cost * (term & ~success) - (trunc & ~term & ~success).float()
                  + 0.1 * gain - self.hit_cost * damage.float())
        if self.heal_pay:
            healed = ~ended & ((terminal[:, 13] * 8).round() > self.health)
            shaped = shaped + self.heal_pay * healed.float()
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
        if self.route is not None:
            shaped = shaped + self.route.step(terminal, ended, damage)
        return shaped, ended, success & term & ~trunc

    def advance(self):
        if self.curriculum:
            rate = self.reached.float().mean()
            self.target.add_(0.1 * (rate >= 0.1)).clamp_(max=0.9)
            self.reached.zero_()


def eight_way(control, error, cos, sin, across=None):
    """Replace the stick heading by one of eight directions of a camera turned by (cos, sin).

    Retail games read the stick from keys. `error` carries the rounding to the next control, as
    `Stick` in tools/dolphin_policies.py does, and is updated in place. `across` is the share of the
    side of a slanted stick that is left in each environment.
    """
    x, y = control[:, 0], control[:, 1]
    length = torch.sqrt(x * x + y * y)
    on = length > 0.1
    scale = 1.0 / length.clamp(min=0.1)
    target = torch.stack(((x * cos + y * sin) * scale, (y * cos - x * sin) * scale), 1) + error
    angle = torch.round(torch.atan2(target[:, 1], target[:, 0]) / (math.pi / 4)) * (math.pi / 4)
    chosen = torch.stack((torch.cos(angle), torch.sin(angle)), 1)
    if across is not None:
        side = chosen[:, 0] * across
        chosen = torch.stack((side, chosen[:, 1]), 1) / torch.sqrt(side * side + chosen[:, 1].square()).unsqueeze(1)
    error.copy_((target - chosen).clamp(-0.5, 0.5) * on.unsqueeze(1))
    control[:, 0].copy_((chosen[:, 0] * cos - chosen[:, 1] * sin) * on)
    control[:, 1].copy_((chosen[:, 0] * sin + chosen[:, 1] * cos) * on)


def keep_jump(pressed, observations):
    """Where the jump button stays down whatever the policy says: it was down and he still rises.

    Super Mario 64 cuts a jump when the button is let go, and a policy that has to choose the button
    again at every decision seldom finds a full jump.
    """
    return pressed & (observations[:, 12] < 0.5) & (observations[:, 4] * 20 > 0.5)


class NativeRollout:
    """Capture two fixed-address graphs. Rust schedules physics and sensors
    between them, and checks the whole group before the optimizer can run.
    """

    @torch.no_grad()
    def __init__(self, env, actor, features, directions, starts, holds, progress, buffers,
                 actions, logps, values, rewards, done, wins, *, obs_noise: float = 0.0, yaw_dr_deg: float = 0.0,
                 eight_way_stick: bool = False, action_slip: float = 0.0,
                 camera_yaw_deg: float | None = None, stick_across: float | None = None, jump_hold: bool = False):
        # Raw CUDA graph addresses must remain live even if the caller releases
        # its references to the policy or action tables.
        self.bindings = (actor, starts, holds, progress, buffers, actions, logps, values, rewards, done, wins)
        self.env = env
        self.steps, n = actions.shape
        self.features = features
        self.obs_noise = float(obs_noise)
        self.yaw_dr_rad = math.radians(float(yaw_dr_deg))
        self.eight_way = bool(eight_way_stick)
        # The heading of a camera that never turns; None draws one for each rollout.
        self.camera_yaw = None if camera_yaw_deg is None else math.radians(float(camera_yaw_deg))
        # What a run leaves of the side of a slanted stick (mStickMarginX in Super Mario Galaxy).
        self.stick_across = None if stick_across is None else float(stick_across)
        self.action_slip = float(action_slip)
        self.last_action = actions.new_zeros(n)
        self.jump_hold = bool(jump_hold)
        self.pressed = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.stick_error = torch.zeros((n, 2), dtype=torch.float32, device=env.device)
        self.cos_camera = torch.ones(n, dtype=torch.float32, device=env.device)
        self.sin_camera = torch.zeros(n, dtype=torch.float32, device=env.device)
        self.cos_y = torch.ones(n, dtype=torch.float32, device=env.device)
        self.sin_y = torch.zeros(n, dtype=torch.float32, device=env.device)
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

        def _rot2d(ctrl):
            ax = ctrl[:, 0].clone()
            ay = ctrl[:, 1].clone()
            ctrl[:, 0].copy_((ax * self.cos_y - ay * self.sin_y).clamp(-1.0, 1.0))
            ctrl[:, 1].copy_((ax * self.sin_y + ay * self.cos_y).clamp(-1.0, 1.0))

        def act(obs):
            x = features.from_tensors(env.observations, self.rays)
            if self.obs_noise > 0.0:
                x[:, 0:3].add_(torch.randn_like(x[:, 0:3]), alpha=0.025 * self.obs_noise / 50.0)
                x[:, 3:6].add_(torch.randn_like(x[:, 3:6]), alpha=0.06 * self.obs_noise / 20.0)
            action, logp, value = actor._act(x)
            for dst, src in ((obs, x), (actions, action), (logps, logp), (values, value)):
                store(dst, src)
            if self.action_slip > 0.0:
                # The last action goes on for one more decision; the policy learns from its own choice.
                slips = torch.rand(action.shape, device=action.device) < self.action_slip
                action = torch.where(slips, self.last_action, action)
                self.last_action.copy_(action)
            torch.index_select(starts, 0, action, out=self.first)
            torch.index_select(holds, 0, action, out=self.held)
            if self.jump_hold:
                keep = keep_jump(self.pressed, env.observations).float()
                self.first[:, 2].copy_(torch.maximum(self.first[:, 2], keep))
                self.held[:, 2].copy_(torch.maximum(self.held[:, 2], keep))
                self.pressed.copy_(self.held[:, 2] > 0.5)
            if self.yaw_dr_rad > 0.0:
                _rot2d(self.first)
                _rot2d(self.held)
            if self.eight_way:
                across = (None if self.stick_across is None else
                          torch.where(env.observations[:, 12] > 0.5, self.stick_across, 1.0))
                for control in (self.first, self.held):
                    eight_way(control, self.stick_error, self.cos_camera, self.sin_camera, across)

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
    def resample_yaw(self):
        if self.yaw_dr_rad > 0.0:
            ang = (torch.rand_like(self.cos_y) * 2.0 - 1.0) * self.yaw_dr_rad
            self.cos_y.copy_(torch.cos(ang))
            self.sin_y.copy_(torch.sin(ang))
        if self.eight_way:
            if self.camera_yaw is None:
                ang = torch.rand_like(self.cos_camera) * (2.0 * math.pi)
            else:
                ang = torch.full_like(self.cos_camera, self.camera_yaw)
            self.cos_camera.copy_(torch.cos(ang))
            self.sin_camera.copy_(torch.sin(ang))
            self.stick_error.zero_()

    @torch.no_grad()
    def collect(self, slot, seed):
        self.resample_yaw()
        self.index.zero_()
        before = self.before[slot]

        def replay(i):
            if i:
                self.after.replay()
            before.replay()

        self.env._rollout(self.steps, self.first, self.held, 2, seed, self.rays, 12.0, replay)
        self.after.replay()
        return self.features.from_tensors(self.env.observations, self.rays)
