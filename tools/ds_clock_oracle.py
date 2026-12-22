"""Independent integer port of the DS Tick Tock Clock mechanism methods.

Written from the pinned decompilation sources listed in `sm64ds_clock_source.py`, not from
the Rust module that the tests compare it with. One class per actor; `step(rng)` runs one
`Behavior` call and `rng` is the shared level RNG (`RandomIntInternal`), a list holding the
32-bit state. Angles are signed 16-bit like the game's `short` fields.
"""


def s16(value):
    value &= 0xFFFF
    return value - 0x10000 if value & 0x8000 else value


def next_random(rng):
    rng[0] = (rng[0] * 0x19660D + 0x3C6EF35F) & 0xFFFFFFFF
    return rng[0]


def upper16(rng):
    return next_random(rng) >> 16


def dec(timer):
    """DecIfAbove0_Short on a one-item list."""
    if timer[0] != 0:
        timer[0] -= 1
    return timer[0]


def approach(angle, target, step):
    """ApproachLinear(short &, short, short) on a one-item list; True on arrival."""
    if step != 0:
        step = s16(step)
        if s16(angle[0] - target) > 0:
            step = s16(-step)
        angle[0] = s16(angle[0] + step)
        if step * s16(angle[0] - target) >= 0:
            angle[0] = target
            return True
    elif angle[0] == target:
        return True
    return False


def approach_int(value, target, step):
    """ApproachLinear(int &, int, int)."""
    if step != 0:
        if value[0] > target:
            step = -step
        value[0] += step
        if step * (value[0] - target) >= 0:
            value[0] = target
            return True
    elif value[0] == target:
        return True
    return False


def fx_mul(a, b, rounds=True):
    """`FX_MUL`, rounded as the game rounds it; `rounds=False` cuts it short, as the simulator does
    without `ds_measured_clock`."""
    return (a * b + (0x800 if rounds else 0)) >> 12


class Gear:
    """d_a_obj_ct_kaitendai.cpp (CT_MECHA06)."""

    def __init__(self, clock, speed=0):
        self.clock, self.table = clock, speed
        self.speed, self.target, self.yaw = [0], [0], 0

    def step(self, rng):
        if self.clock in ("slow", "fast"):
            self.speed[0] = self.table
        elif self.clock == "random":
            if approach(self.speed, self.target[0], 0x32):
                roll = upper16(rng)
                self.target[0] = (roll % 7) * 0xC8
                if roll >= 0x7FFF:
                    self.target[0] *= -1
        else:
            self.speed[0] = 0
        self.yaw = s16(self.yaw + self.speed[0])

    def state(self):
        return {"angle": self.yaw, "offset_fixed": 0, "rate": self.speed[0]}


class Platform:
    """d_a_obj_ct_mecha11.cpp (CT_MECHA11)."""

    def __init__(self, clock, step=0):
        self.clock, self.table = clock, step
        self.timer, self.frames, self.direction, self.pitch, self.step_now = [0], 0, 0, 0, 0

    def step(self, rng):
        step = self.table
        if self.clock == "random":
            if dec(self.timer) == 0:
                roll = upper16(rng)
                self.direction = 1 if roll >= 0x7FFF else -1
                self.timer[0] = (roll % 4 + 1) * 30
                self.frames = self.timer[0]
            elif self.timer[0] < self.frames - 5:
                step *= self.direction
            else:
                step = 0
        self.step_now = step
        self.pitch = s16(self.pitch + step)

    def state(self):
        return {"angle": self.pitch, "offset_fixed": 0, "rate": self.step_now}


class Hand:
    """d_a_obj_ct_mecha10.cpp (CT_MECHA10)."""

    def __init__(self, clock, step=0, dwell=0, start=0):
        # The angle counts from the yaw it was placed at, `start`; the game's own goes from there to its first
        # target, zero.
        self.clock, self.speed, self.dwell = clock, step, dwell
        self.angle, self.target, self.step_timer = [0], s16(-start), [dwell]
        self.direction_timer, self.turn_step, self.rate = [0], step, 0

    def step(self, rng):
        self.rate = 0
        if self.clock == "stopped":
            return
        before = self.angle[0]
        if approach(self.angle, self.target, 0xC8) and dec(self.step_timer) == 0:
            self.target = s16(self.target + self.turn_step)
            self.step_timer[0] = self.dwell
            if self.clock == "random":
                roll = next_random(rng)
                if dec(self.direction_timer) == 0:
                    if roll % 3 != 0:
                        self.turn_step = self.speed
                        self.direction_timer[0] = (roll & 3) * 60 + 90
                    else:
                        self.turn_step = -self.speed
                        self.direction_timer[0] = ((roll % 3) + 1) * 30
                self.step_timer[0] = (roll % 3) * 20 + 10
        self.rate = s16(self.angle[0] - before)

    def state(self):
        return {"angle": self.angle[0], "offset_fixed": 0, "rate": self.rate}


class Cube:
    """d_a_obj_ct_rotate_block.cpp (CT_MECHA01 and CT_MECHA02)."""

    def __init__(self, clock, step=0x4000, wait=0):
        self.clock, self.step_size, self.wait = clock, step, wait
        self.state_, self.timer, self.speed, self.offset = 0, [wait], 0, 0
        self.angle, self.target, self.rate = [0], step, 0

    def step(self, rng):
        self.rate = 0
        if self.clock == "stopped":
            return
        before = self.angle[0]
        if self.state_ == 0:
            if dec(self.timer) == 0:
                self.state_, self.speed = 1, -0x5000
        elif self.state_ == 1:
            self.speed += 0x800
            self.offset += self.speed
            if self.offset >= 0:
                self.offset, self.timer[0], self.state_ = 0, 6, 2
        elif dec(self.timer) == 0 and approach(self.angle, self.target, 0x4B0):
            self.state_, self.timer[0] = 0, self.wait
            if self.clock == "random":
                self.timer[0] = next_random(rng) % 7 * 20 + 5
            self.target = s16(self.target + self.step_size)
        self.rate = s16(self.angle[0] - before)

    def state(self):
        return {"angle": self.angle[0], "offset_fixed": self.offset, "rate": self.rate}


class Pendulum:
    """d_a_obj_ct_mecha03.cpp (CT_MECHA03)."""

    def __init__(self, clock, accel=0):
        self.clock, self.accel = clock, accel
        self.direction, self.angle, self.speed, self.pause, self.rate = 1, 0x1964, 0, [0], 0

    def step(self, rng):
        self.rate = 0
        if self.clock == "stopped":
            return
        if dec(self.pause) == 0:
            if s16(self.angle) * self.direction > 0:
                self.direction = -self.direction
            self.speed += self.accel * self.direction
            if self.clock == "random" and self.speed == 0:
                roll = next_random(rng)
                self.accel = 0xD if roll % 3 != 0 else 0x2A
                if roll & 1 == 0:
                    self.pause[0] = (roll >> 0x1B) + 3
            self.angle = s16(self.angle + self.speed)
            self.rate = self.speed

    def state(self):
        return {"angle": self.angle, "offset_fixed": 0, "rate": self.rate}


class Plunger:
    """d_a_obj_ct_mecha05.cpp (CT_MECHA05). Its position is the travel plus this frame's speed."""

    DELAYS = (1, 12, 55, 100)

    def __init__(self, clock, wait=0, travel=0xFA000, rounds=True):
        self.clock, self.wait, self.end, self.rounds = clock, wait, travel, rounds
        self.state_, self.timer, self.speed, self.travel, self.previous = 0, [wait], 0, 0, 0
        self.stopped_at = travel if clock == "stopped" else None

    def reset(self, rng):
        self.state_, self.travel, self.speed = 0, 0, 0
        self.timer[0] = self.wait
        if self.clock == "random":
            self.timer[0] = self.DELAYS[upper16(rng) & 3]

    def step(self, rng):
        if self.clock == "stopped":
            return
        self.previous = self.travel
        self.travel += self.speed
        if self.state_ == 0:
            if dec(self.timer) == 0:
                if self.clock == "random":
                    roll = upper16(rng)
                    if roll % 2 == 0:
                        self.timer[0] = roll % 100 + 20
                self.state_, self.speed = 1, -0x8000
        elif self.state_ == 1:
            self.speed += 0xBAE
            if self.speed > 0:
                if dec(self.timer) != 0:
                    self.speed = 0
                else:
                    self.state_, self.speed = 2, 0x1D000
        elif self.state_ == 2:
            arrived = (self.travel == self.end
                       or fx_mul(self.end - self.travel, self.end - self.previous, self.rounds) < 0)
            if arrived and -0x8000 < self.speed < 0x8000:
                self.state_, self.speed, self.timer[0] = 3, 0, 30
            else:
                m = 0x6666 if self.travel < self.end else -0x6666
                self.speed += m if fx_mul(self.speed, m, self.rounds) >= 0 else fx_mul(m, 0x2599, self.rounds)
                if self.clock == "random" and fx_mul(self.travel, self.previous, self.rounds) < 0:
                    if next_random(rng) & 3 == 0:
                        self.reset(rng)
        elif dec(self.timer) == 0:
            self.speed = -0x5000
            if self.travel < 0:
                self.reset(rng)

    def state(self):
        if self.stopped_at is not None:
            return {"angle": 0, "offset_fixed": self.stopped_at, "rate": 0}
        return {"angle": 0, "offset_fixed": self.travel + self.speed, "rate": self.speed}


class Elevator:
    """d_a_obj_ct_mecha09.cpp (CT_MECHA09)."""

    def __init__(self, clock, speed=0, travel=0x1F4000):
        self.clock, self.table, self.travel = clock, speed, travel
        self.direction, self.height, self.timer, self.length, self.rate = 1, 0, [0], 0, 0

    def step(self, rng):
        speed = self.direction * self.table
        if self.clock == "random":
            if dec(self.timer) == 0:
                roll = upper16(rng)
                self.direction = 1 if roll >= 0x7FFF else -1
                self.timer[0] = (roll % 6 + 1) * 30
                self.length = self.timer[0]
            elif self.timer[0] >= self.length - 5:
                speed = 0
        self.height += speed
        self.rate = speed
        if not 0 <= self.height <= self.travel:
            self.height = min(max(self.height, 0), self.travel)
            self.direction = -self.direction

    def state(self):
        return {"angle": 0, "offset_fixed": self.height, "rate": self.rate}


class Belt:
    """d_a_obj_ct_mecha04.cpp (CT_MECHA04L/S), while the belt is on screen."""

    def __init__(self, clock, speed=0):
        self.clock, self.table = clock, speed
        self.speed, self.target, self.timer = [speed], [speed], [0]

    def step(self, rng):
        if self.clock == "stopped":
            return
        if self.clock == "random":
            if approach_int(self.speed, self.target[0], 0xCC) and dec(self.timer) == 0:
                roll = upper16(rng)
                self.timer[0] = (roll % 7) * 20 + 10
                self.target[0] = 0x1000 if roll >= 0x7FFF else -0x1000
        else:
            self.speed[0] = self.table

    def state(self):
        rate = 0 if self.clock == "stopped" else self.speed[0]
        return {"angle": 0, "offset_fixed": 0, "rate": rate}


class Thwomp:
    """d_a_dsn.cpp and d_a_dsn_base.cpp (DOSUN), untriggered: it draws in the same stream as the mechanisms and
    updates after them. Heights are above its floor, and its clock setting changes nothing."""

    def __init__(self, rise=0x190000, texture_frames=5):
        self.rise, self.end = rise, (texture_frames << 12) - 1
        self.height, self.speed, self.state_, self.timer, self.hold, self.texture = 0, 0, 0, [40], 0, 0

    def step(self, rng):
        if self.state_ == 0:
            if self.texture >> 12:
                self.texture = ((self.texture >> 12) - 1) << 12
                if not self.texture:
                    self.hold = 10
            elif self.hold:
                self.hold -= 1
            else:
                self.height += 0xA000
                if self.height >= self.rise:
                    self.height, self.state_, self.timer[0] = self.rise, 1, upper16(rng) % 30 + 10
        elif self.state_ == 1:
            if dec(self.timer) == 0:
                self.state_ = 2
        elif self.state_ == 2:
            self.texture = min(self.end, self.texture + 0x1000)
            if self.texture < self.end:
                self.hold = 5
            elif self.hold:
                self.hold -= 1
            else:
                self.speed -= 0x4000
                self.height += self.speed
                if self.height <= 0:
                    self.height, self.speed, self.state_, self.timer[0] = 0, 0, 3, 10
        elif dec(self.timer) == 0:
            if self.state_ == 3:
                self.state_, self.timer[0] = 4, upper16(rng) % 10 + 20
            else:
                self.state_, self.timer[0] = 0, 40


ACTORS = {"gear": Gear, "platform": Platform, "hand": Hand, "cube": Cube, "pendulum": Pendulum,
          "plunger": Plunger, "elevator": Elevator, "belt": Belt}
