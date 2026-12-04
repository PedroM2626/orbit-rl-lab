"""Mario's walk, turns, stops, jumps, air steering, landings, walls and slopes of Super Mario 64 DS, in its integers.

An independent port of the states of `daPly_c` in the pinned decompilation (`St_Wait_Main`, `St_Walk_Main` with
`UpdateWalkingSpeed`, `St_TurnAround_Main`, `St_Jump_Main`, `St_LongJump_Main`, `St_SideFlip_Main`, `St_Land_Main`,
their inits, `UpdateAirMovement`, the slope pull and the butt and stomach slides) for Mario with the directional pad.
Speeds are fx32 (4096 is one game unit per 30 Hz control) and angles are 16-bit turns.
`tests/test_ds_motion_oracle.py` checks it against controls recorded from the game (`measure_sm64ds_motion.py`).

The floor under Mario and the walls he meets are the collision's and are given to the port. Animation lengths are
read from the game, not ported. Ledges, attacks and the ground pound are not here.
"""
import math
from dataclasses import dataclass

WAIT, WALK, TURN_AROUND, CROUCH, FALL = "Wait", "Walk", "TurnAround", "Crouch", "Fall"
JUMP, LONG_JUMP, SIDE_FLIP, BACK_FLIP, LAND = "Jump", "LongJump", "SideFlip", "BackFlip", "Land"
CRAWL = "Crawl"
WALL_SLIDE, WALL_JUMP, ON_WALL, HURT = "WallSlide", "WallJump", "OnWall", "Hurt"
BUTT_SLIDE, STOMACH_SLIDE, SLIDE_RECOVER, SLOPE_JUMP = "ButtSlide", "StomachSlide", "SlideKickRecover", "SlopeJump"
# Luigi's slow spinning fall after a back flip.
SPIN = "Spin"
AIR = {JUMP, LONG_JUMP, SIDE_FLIP, BACK_FLIP, FALL, WALL_JUMP, WALL_SLIDE, SLIDE_RECOVER, SLOPE_JUMP, SPIN}
# How far ahead `func_ov002_020c19d0` looks for a wall before a jump, a slide and a push.
JUMP_REACH, SLIDE_REACH, PUSH_REACH = 0x64000, 0x3C000, 0x50000
# The same look of a character who does not slide down walls.
OTHERS_REACH = 0x64000
# The getting up from a knockdown, in controls.
GET_UP = 22
# The characters, as `param1` numbers them; `data_ov002_020ff170`, their speed factor, and `data_ov002_020ff140`,
# their jump factor.
MARIO, LUIGI, WARIO, YOSHI = 0, 1, 2, 3
SPEED_FACTOR = (0xE66, 0xCCC, 0xC00, 0xCCC)
JUMP_FACTOR = (0x1000, 0x1000, 0xD1E, 0xE66)
ONE = 0x1000
# The turning-around animation ends this many controls after the speed falls to 18 units.
AROUND_ANIMATION = 9
# A stopped brake becomes standing this many controls later.
BRAKE_ANIMATION = 19
# `GetSlopeDecel`: what each floor class leaves of a deceleration.
TRACTION = {0: 0x1000, 1: 0x1000, 2: 0x1000, 3: 0x599, 4: 0x199, 5: 0x199}
# What a slide keeps of the speed on each floor class (`func_ov002_020f030c`) and what the slope adds to it
# (`func_ov002_020f02c8`), read from the ROM.
SLIDE_KEEPS = {0: 0xEB8, 1: 0xEB8, 2: 0xEB8, 3: 0xF5C, 4: 0xFAE, 5: 0xFAE}
SLIDE_PULL = {0: 0x7000, 1: 0x5000, 2: 0x5000, 3: 0x8000, 4: 0xA000, 5: 0xA000}
# The flattest floor normal that still counts as a slope (`func_ov002_020f035c`), the flattest that slides Mario
# (`FloorIsSlippery`), what a walk gains or loses on it (`ApplySlopeAccel`) and the flattest that turns a jump
# uphill into the short one (`TrySteepJump`), by floor class.
SLOPE = {0: 0xF74, 1: 0xF08, 2: 0xF08, 3: 0xFC1, 4: 0xFF0, 5: 0xFFF}
SLIPPERY = {0: 0xC9B, 1: 0, 2: 0, 3: 0xF04, 4: 0xFC1, 5: 0xFFF}
SLOPE_ACCEL = {0: 0x1B33, 1: 0, 2: 0, 3: 0x2B33, 4: 0x54CC, 5: 0x54CC}
STEEP = {0: 0xDDB, 1: 0xDDB, 2: 0xDDB, 3: 0xF04, 4: 0xF74, 5: 0xF74}
# Getting up after a slide has stopped, on the seat and on the belly, in controls.
BUTT_UP, STOMACH_UP = 20, 18
# The crouching down and standing up animations, in controls.
CROUCH_DOWN, STAND_UP = 7, 10
# Getting down on all fours and back up from it.
CRAWL_DOWN, CRAWL_UP = 9, 6
# How far above the floor a walking Mario starts to fall.
FALL_HEIGHT = 0x28000
CROUCH_FALL = 0x32000
# `data_ov002_0210a59c`: the launch speed of each stage of the jump combo.
LAUNCH = (0x2A000, 0x34000, 0x45000)
# Landing animations: the one each stage of the combo and each flip lands with, and its length in controls.
STAGE_LANDING = (0x52, 0x51, 0x4C)
LANDING_ANIMATION = {LONG_JUMP: 0x1B, SIDE_FLIP: 0x4E, BACK_FLIP: 0x2B, FALL: 0x55, "WallJump": 0x52,
                     SLIDE_RECOVER: 0x52, SPIN: 0x60}
# 0x4c, the landing of a third jump, was not recorded: it takes the others' length.
ANIMATION_LENGTH = {0x52: 17, 0x51: 17, 0x4C: 17, 0x1B: 10, 0x2E: STAND_UP, 0x4E: 10, 0x2B: 28, 0x55: 16, 0x60: 12}
GRAVITY = -0x4000
TERMINAL = -0x4B000
GROUND_FALL = -0x8000
# How far above a flat floor Mario stands, within the 0.01 the collision leaves: a fall that ends there lands.
STANDING = 42


def s16(value):
    return (value + 0x8000 & 0xFFFF) - 0x8000


def angle_difference(a, b):
    return abs(s16(a - b))


def fx_mul(a, b):
    return (a * b + 0x800) >> 12


def sine(angle):
    """`FX_SinCosTable_`: 4096 entries a turn, in fx16."""
    return round(math.sin(2 * math.pi * ((angle & 0xFFFF) >> 4) / 4096) * 4096)


def cosine(angle):
    return round(math.cos(2 * math.pi * ((angle & 0xFFFF) >> 4) / 4096) * 4096)


# `gArctanTable`, Mario 64's: the 16-bit angle whose tangent is i/1024.
ARCTANGENT = tuple(round(math.atan(i / 1024) * 32768 / math.pi) for i in range(1025))


def atan2(y, x):
    """`cstd::atan2`: the octant looked up at the rounded fx32 ratio."""
    small, large = sorted((abs(y), abs(x)))
    if not large:
        return 0
    angle = ARCTANGENT[(((small << 32) // large + (1 << 19)) >> 20) >> 2]
    if abs(y) > abs(x):
        angle = 0x4000 - angle
    if x < 0:
        angle = 0x8000 - angle
    return s16(angle if y >= 0 else -angle)


def truncated(a, b):
    """Integer division rounding towards zero, as the ARM runtime's."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def length(x, z):
    """`Vec3_HorzLen`: the root rounded to nearest."""
    return (math.isqrt((x * x + z * z) << 2) + 1) >> 1


def approach_angle(current, target, divisor, largest, smallest):
    """`ApproachAngle`: a fraction of the way, at least `smallest` and at most `largest`."""
    if current == target:
        return current
    difference = s16(target - current)
    step = s16(truncated(difference, divisor))
    if step > smallest or step < -smallest:
        return s16(current + max(-largest, min(largest, step)))
    if difference >= 0:
        current = s16(current + smallest)
        return target if s16(target - current) <= 0 else current
    current = s16(current - smallest)
    return target if s16(target - current) >= 0 else current


def approach(value, target, step):
    """`ApproachLinear` on an int."""
    if step == 0:
        return value
    if value > target:
        step = -step
    value += step
    return target if step * (value - target) >= 0 else value


@dataclass
class Mario:
    heading: int = 0
    face: int = 0
    speed: int = 0
    state: str = WAIT
    timer: int = 900
    grace: int = 0
    ramp: int = 0
    braking: bool = False
    stopped: int = 0
    around: int = -1
    rise: int = GROUND_FALL
    height: int = STANDING
    gravity: int = GRAVITY
    airborne: bool = False
    stage: int = 0
    combo: int = 0
    buffered: bool = False
    landed_from: str = ""
    animation: int = 0
    age: int = 0
    held: str = ""
    step: int = 0
    crouch_timer: int = 0
    # What the last collision said about walls, and the distance ahead to one along the facing.
    wall: bool = False
    wall_angle: int = 0
    ahead: int = 1 << 30
    no_slide: bool = False
    reflected: int = 0
    gap: int = 0
    phase: int = 0
    prev_rise: int = 0
    wanted: int = 0
    pushing: bool = False
    # The floor the last collision found: its normal, class, whether it holds Mario and how far below it is.
    normal: tuple = (0, ONE, 0)
    floor_class: int = 0
    contact: bool = True
    drop: int = 0
    walk_timer: int = 0
    on_ground: bool = False
    work: int = 0
    # Whether the collision of this control lands him; None leaves it to the flat floor.
    lands: object = None
    character: int = MARIO
    terminal: int = TERMINAL
    # Whether the collision of the last control met a ceiling.
    ceiling: bool = False

    def scaled(self, speed):
        """`ScaleByCharFactor`."""
        return fx_mul(speed, SPEED_FACTOR[self.character])

    def launch(self, speed):
        """`SetVertSpeedByCharFactor`."""
        return fx_mul(speed, JUMP_FACTOR[self.character])

    def character_gravity(self, gravity):
        """`func_ov002_020bf27c`: what Yoshi and Luigi make of a gravity."""
        if self.character == YOSHI:
            return truncated(gravity * 90, 100)
        return gravity >> 2 if self.character == LUIGI else gravity

    def ground(self, normal, floor_class, contact, drop):
        self.normal, self.floor_class, self.contact, self.drop = normal, floor_class, contact, drop

    def slope_class(self):
        """`func_ov002_020c031c`: a crawl takes a class 0 floor for a class 2 one."""
        return 2 if self.state == CRAWL and self.normal[1] > 0x800 and self.floor_class == 0 else self.floor_class

    def downhill(self):
        return angle_difference(atan2(self.normal[0], self.normal[2]), self.face) <= 0x4000

    def slippery(self):
        """`FloorIsSlippery`, the state flag the collision leaves."""
        return self.contact and abs(self.drop) < 0x50000 and self.normal[1] <= SLIPPERY[self.slope_class()]

    def should_slide(self):
        return self.slippery() and (self.slope_class() == 5 or self.speed < 0 or self.downhill())

    def begin_sliding(self, how):
        if self.state in (BUTT_SLIDE, STOMACH_SLIDE):
            return
        if how == 3:
            butt = angle_difference(atan2(self.normal[0], self.normal[2]), self.face) < 0x4000
        else:
            butt = bool(how & 1)
        self.change(BUTT_SLIDE if butt else STOMACH_SLIDE, 6 if butt else 0)
        self.step, self.phase, self.age, self.work, self.prev_rise = 0, 0, 0, 0, self.rise
        self.on_ground = False

    def ground_speed(self, target, rate):
        """`UpdateGroundSpeed`: towards the target, and then the slope's pull."""
        self.speed = approach(self.speed, target, rate)
        if target or self.slippery():
            self.pull()

    def pull(self):
        """`ApplySlopeAccel`."""
        if self.walk_timer and self.floor_class == 0:
            return
        kind = self.slope_class()
        if self.normal[1] > SLOPE[kind]:
            return
        factor = max(ONE, min(0x1800, self.speed - 0x13000))
        gain = fx_mul(fx_mul(SLOPE_ACCEL[kind], factor), length(self.normal[0], self.normal[2]))
        down = angle_difference(atan2(self.normal[0], self.normal[2]), self.heading) < 0x4000
        self.speed += gain if down else -gain

    def control(self, buttons, wanted, floor_class=0):
        """One 30 Hz control: the buttons held (UDLR the pad, Y run, B jump, c crouch) and the wanted heading."""
        pressed = set(buttons) - set(self.held)
        self.held = buttons
        pad = any(c in buttons for c in "UDLR")
        self.wanted, self.pushing = wanted, pad
        self.timer = max(0, self.timer - 1)
        self.grace = max(0, self.grace - 1)
        self.combo = max(0, self.combo - 1)
        self.crouch_timer = max(0, self.crouch_timer - 1)
        self.walk_timer = max(0, self.walk_timer - 1)
        if self.state == WAIT:
            if self.slippery():
                self.begin_sliding(3)
            elif not self.leaves_ground(pressed, standing=True) and pad:
                self.start_walk(True, pad, wanted)
        elif self.state == WALK:
            if not self.leaves_ground(pressed):
                self.walk(pad, "Y" in buttons, wanted, floor_class)
        elif self.state == TURN_AROUND:
            self.turn_around(pad, "B" in pressed, wanted, floor_class)
        elif self.state == CROUCH:
            self.crouching(pad, pressed, wanted)
        elif self.state == CRAWL:
            self.crawling(pad, pressed, wanted)
        elif self.state == LAND:
            self.land(pad, pressed, wanted)
        elif self.state == ON_WALL:
            self.on_wall(pad, pressed, wanted)
        elif self.state == WALL_SLIDE:
            self.wall_slide(pressed)
        elif self.state == HURT:
            self.hurt(pad, wanted)
        elif self.state == BUTT_SLIDE:
            self.butt_slide(pad, pressed, wanted)
        elif self.state == STOMACH_SLIDE:
            self.stomach_slide(pad, pressed, wanted)
        elif self.state == SLOPE_JUMP:
            self.slope_jump()
        elif self.state == SPIN:
            self.spin(pad, wanted)
        else:
            self.fly(pad, pressed, wanted)
        self.move()

    def move(self):
        """The vertical part of the position update, over a flat floor unless the collision says where he lands."""
        self.rise = max(self.rise + self.gravity, self.terminal)
        self.height += self.rise
        if self.height <= STANDING if self.lands is None else self.lands:
            self.airborne, self.rise, self.height = False, GROUND_FALL, STANDING
        else:
            self.airborne = True

    def change(self, state, timer=0):
        self.state, self.timer, self.gravity, self.terminal = state, timer, GRAVITY, TERMINAL
        self.no_slide = False

    def leaves_ground(self, pressed, may_crouch=True, standing=False):
        """`CheckGroundCancels`: sliding, crouching, jumping and falling come before the walk."""
        if self.should_slide():
            self.begin_sliding(3)
        elif "c" in self.held and may_crouch:
            self.crouch(pressed)
            # `St_Wait_Main` goes on to advance the new animation on this control; `St_Walk_Main` returns.
            self.age += standing
        elif "B" in pressed:
            if self.crouch_timer:
                self.crouch_jump(pressed)
            else:
                self.jump()
        elif self.airborne and self.height >= FALL_HEIGHT:
            self.change(FALL)
            self.stage = 0
        else:
            return False
        return True

    def crouch(self, pressed):
        self.change(CROUCH, 30)
        self.step, self.age = 0, 0
        if not self.crouch_jump(pressed):
            self.heading = self.face

    def crouch_jump(self, pressed):
        """`CheckCrouchJump`."""
        if "B" not in pressed:
            return False
        if self.speed == 0:
            self.back_flip()
        elif self.timer != 0 and self.speed > 0xA000:
            self.long_jump()
        else:
            self.jump()
        return True

    def crouching(self, pad, pressed, wanted):
        """`St_Crouch_Main`, with nothing low overhead."""
        if self.airborne and self.height >= CROUCH_FALL:
            self.change(FALL)
            self.stage = 0
            return
        self.age += 1
        if self.step == 0:
            if self.age >= CROUCH_DOWN:
                self.step = 1
            self.crouch_jump(pressed)
        elif self.step == 1:
            if "c" in self.held or self.speed:
                if self.speed:
                    if not self.airborne:
                        self.slide(pad, wanted, 0x4000)
                    self.deflect()
                elif pad:
                    self.change(CRAWL)
                    self.step, self.age = 3, 0
                    return
                if self.slippery():
                    self.begin_sliding(1)
                    return
            else:
                self.step, self.age = 2, 0
            self.crouch_jump(pressed)
        elif self.age >= STAND_UP:
            self.start_walk(False, pad, wanted)
            self.crouch_timer = 10
        else:
            self.crouch_jump(pressed)

    def crawling(self, pad, pressed, wanted):
        """`St_Crawl_Main`: down on all fours, along, and up into the crouch again."""
        self.age += 1
        target = rate = 0
        if self.step == 3:
            if self.age >= CRAWL_DOWN:
                self.step = 4
        elif self.step == 4:
            if pad and "c" in self.held:
                if self.leaves_ground(pressed, may_crouch=False):
                    return
                self.heading = self.face = approach_angle(self.heading, wanted, 0x10, 0x2000, 0x100)
                target, rate = self.scaled(0x8000), 0x1000
            else:
                self.speed, self.step, self.age = 0, 5, 0
        elif self.age >= CRAWL_UP:
            self.change(CROUCH, 30)
            self.step, self.age = 1, 0
            self.crouch_jump(pressed)
        self.ground_speed(target, rate)

    def slide(self, pad, wanted, least):
        """`func_ov002_020c06fc`: the speed and the slope's pull together, turned a little towards the pad; a slide
        slower than `least` on a floor that is no slope stops."""
        if not self.normal[1] | self.speed:
            return
        along = side = 0
        if pad:
            along, side = cosine(s16(wanted - self.heading)), sine(s16(wanted - self.heading))
        keeps = SLIDE_KEEPS[self.slope_class()] + (fx_mul(along, 0x52) if pad else 0)
        downhill, steepness = atan2(self.normal[0], self.normal[2]), length(self.normal[0], self.normal[2])
        pull = SLIDE_PULL[self.slope_class()]
        px, pz = fx_mul(fx_mul(pull, sine(downhill)), steepness), fx_mul(fx_mul(pull, cosine(downhill)), steepness)
        if self.wall and not self.slippery() and self.speed <= 0x10000 \
                and self.reaches(atan2(px, pz), self.wall_angle, self.gap, 0x46000):
            px = pz = 0
        x = fx_mul(fx_mul(self.speed, sine(self.heading)) + px, keeps)
        z = fx_mul(fx_mul(self.speed, cosine(self.heading)) + pz, keeps)
        self.speed = min(length(x, z), 0x64000)
        self.heading = s16(atan2(x, z) + ((side << 8) + 0x800 >> 12))
        self.lean()
        if abs(self.speed) < least and self.normal[1] > SLOPE[self.slope_class()]:
            self.speed = 0

    def lean(self):
        """A sliding Mario faces along his slide, or back along it."""
        target = self.heading
        if angle_difference(target, self.face) >= 0x4000:
            target = s16(target + 0x8000)
        self.face = approach_angle(self.face, target, 8, 0x4000, 0x10)

    def deflect(self):
        """`DeflectSlideOffWall`: on a slippery floor a slide bounces off the wall it runs into."""
        if self.wall and angle_difference(self.wall_angle, self.heading) >= 0x6000 and self.slippery():
            self.speed = max(fx_mul(self.speed, 0xE66), 0x4000)
            self.heading = s16(self.wall_angle - s16(self.heading - self.wall_angle) + 0x8000)

    def air_slide(self, pad, wanted):
        """`func_ov002_020dc560`: steering a slide that has left the floor."""
        self.speed = approach(self.speed, 0, 0x599)
        if pad:
            off = s16(wanted - self.heading)
            self.speed = approach(self.speed, 0x30000, fx_mul(cosine(off), 0x1800))
            self.heading = s16(self.heading + fx_mul(sine(off), 0x200))
        self.lean()
        if self.speed > 0x30000:
            self.speed -= 0x1000
        if self.speed < -16:
            self.speed += 0x2000

    def close_to_floor(self):
        """`func_ov002_020c0688`: a slide that has been on the floor is put back on one less than 40 units below."""
        if not self.airborne:
            return True
        if self.on_ground and self.height < 0x28000:
            self.height = 0
            return True
        return False

    def butt_slide(self, pad, pressed, wanted):
        """`St_ButtSlide_Main`."""
        if self.phase == 0:
            if not self.airborne:
                self.on_ground = True
                self.slide(pad, wanted, 0x4000)
                self.deflect()
            if self.speed == 0:
                self.phase, self.work = 2, 0
            elif not self.close_to_floor():
                self.step, self.phase, self.work, self.airborne = 0, 1, 0, True
            elif "B" in pressed and not self.timer:
                self.stage = 0
                self.jump()
                return
        elif self.phase == 1:
            landed = not self.airborne
            if landed and self.work == 0 and self.normal[1] >= 0xFC1:
                self.rise, self.work = truncated(-self.prev_rise, 2), 1
            elif landed:
                self.phase, self.rise = 0, 0
            else:
                self.air_slide(pad, wanted)
            if not landed or self.phase == 1:
                self.step += 1
                if self.step > 30 and self.height > 0x1F4000:
                    self.change(FALL)
                    return
        elif not self.work:
            self.work, self.heading, self.age = 1, self.face, 0
        else:
            self.age += 1
            if self.age >= BUTT_UP:
                self.start_walk(False, pad, wanted)
                return
        self.prev_rise = self.rise

    def stomach_slide(self, pad, pressed, wanted):
        """`St_StomachSlide_Main`."""
        if self.phase == 0:
            if not self.airborne:
                self.on_ground = True
                self.slide(pad, wanted, 0x8000)
                self.deflect()
            if self.speed == 0:
                self.step, self.phase = 0, 2
            elif not self.close_to_floor():
                self.phase, self.step, self.airborne = 1, 0, True
            elif "B" in pressed and not self.slippery():
                self.take_off(SLIDE_RECOVER, 0x20000)
                self.stage = 0
        elif self.phase == 1:
            if not self.airborne:
                self.phase, self.rise, self.step = 0, 0, 0
                return
            self.air_slide(pad, wanted)
            self.step += 1
            if self.step > 30 and self.height > 0x1F4000:
                self.change(FALL)
        elif not self.step:
            self.step, self.heading, self.age = 1, self.face, 0
        else:
            self.age += 1
            if self.age >= STOMACH_UP:
                self.start_walk(False, pad, wanted)

    def try_steep_jump(self):
        """`TrySteepJump`: facing up a steep enough floor, a jump becomes `St_SlopeJump_Init`'s short one."""
        if self.downhill() or self.normal[1] > STEEP[self.slope_class()]:
            return False
        self.take_off(SLOPE_JUMP, 0x2A000)
        self.stage = 0
        if self.speed > 0:
            self.speed = fx_mul(self.speed, 0xC00)
        return True

    def slope_jump(self):
        """`St_SlopeJump_Main`, which lands straight into the walk."""
        self.speed = approach(self.speed, 0, 0x800)
        if not self.airborne:
            self.start_walk(False, False, 0)

    def take_off(self, state, rise):
        self.change(state)
        self.rise, self.airborne, self.buffered = rise, True, False

    def jump(self):
        if self.try_steep_jump():
            return
        stage = (self.stage + 1) % 3 if self.combo else 0
        if stage == 2 and self.speed <= self.scaled(0x14000):
            stage = 0
        self.take_off(JUMP, self.launch(LAUNCH[stage] + (self.speed >> 2)))
        self.stage = stage
        # Yoshi may flutter once a jump but the third of the combo.
        self.work, self.step = int(self.character == YOSHI and stage != 2), 0
        self.speed = fx_mul(min(self.speed, self.scaled(0x64000)), 0xCCC)
        if angle_difference(self.heading, self.face) >= 0x4000:
            self.speed >>= 2
        if self.ahead <= JUMP_REACH:
            self.speed, self.no_slide = 0, True

    def long_jump(self):
        if self.try_steep_jump():
            return
        self.take_off(LONG_JUMP, 0x1E000)
        self.stage, self.gravity = 0, -0x2000
        self.speed = min(fx_mul(self.speed, 0x1800), 0x3C000)

    def back_flip(self):
        if self.try_steep_jump():
            return
        self.take_off(BACK_FLIP, 0x4C000 if self.character == LUIGI else 0x3E000)
        self.stage, self.speed, self.heading = 0, 0x10000, s16(self.face + 0x8000)

    def side_flip(self, wanted):
        if self.try_steep_jump():
            return
        self.take_off(SIDE_FLIP, 0x3E000)
        self.stage, self.speed, self.heading, self.face = 0, 0x8000, wanted, s16(wanted + 0x8000)

    def steer(self, pad, wanted, acceleration, deceleration):
        """`UpdateAirMovement`."""
        if self.character == LUIGI:
            acceleration <<= 1
        if pad:
            if self.wall and angle_difference(s16(self.wall_angle + 0x8000), self.heading) < 0x2000:
                self.speed = min(self.speed, 0x3000)
            if self.state == LONG_JUMP:
                turn = s16(angle_difference(wanted, self.face) + 0x4000)
                target = max(abs(fx_mul(self.scaled(0x3C000), sine(turn))), 0xA000)
            else:
                target = max(self.scaled(0x21000), self.scaled(0xA000))
            yaw = wanted
            if self.speed == 0:
                self.heading = yaw
            else:
                if angle_difference(self.heading, yaw) > 0x6000:
                    yaw, target = s16(yaw + 0x8000), -target
                self.heading = approach_angle(self.heading, yaw, 0x10, 0x100, 0)
        else:
            target, acceleration = 0, deceleration
        self.speed = approach(self.speed, target, acceleration)
        if angle_difference(self.heading, self.face) >= 0x4000 and self.speed >= 0x10000:
            self.speed -= 0x2000

    def fly(self, pad, pressed, wanted):
        self.steer(pad, wanted, 0xD00 if self.state == JUMP else 0x1800, 0x800)
        if self.state == FALL and self.airborne:
            self.speed = min(self.speed, self.scaled(0x28000))
        if not self.airborne:
            self.buffered = self.state == JUMP and self.timer != 0
            self.start_landing()
            return
        if self.state in (JUMP, WALL_JUMP):
            if "B" in pressed and self.state == JUMP:
                self.timer = 5
            if self.state == JUMP and self.stage == 2:
                self.gravity = -0x3400 if self.rise >= 0 else GRAVITY
            elif self.character == YOSHI:
                self.flutter()
            else:
                self.gravity = GRAVITY
                if self.rise >= 0:
                    self.gravity = -0x3400 if "B" in self.held else -0x8000
                elif self.character == LUIGI and "B" in self.held:
                    # Luigi's scuttle.
                    self.gravity = self.character_gravity(GRAVITY)
        elif self.state in (SIDE_FLIP, BACK_FLIP, SLIDE_RECOVER):
            self.gravity = -0x3400 if self.rise >= 0 else GRAVITY
            if self.character == LUIGI and self.state == BACK_FLIP and self.rise < 0:
                self.change(SPIN)
                self.terminal = -0x10000

    def flutter(self):
        """Yoshi's part of a jump (`func_ov002_020e1c20`)."""
        if self.ceiling:
            self.change(FALL)
            return
        if self.step:
            if "B" in self.held:
                self.speed = fx_mul(self.speed, 0xF00)
                self.rise += 0xC00 if self.rise < 0 else 0x1000
                if self.rise < 0x11000:
                    return
            self.step = self.work = 0
            return
        self.gravity = self.character_gravity(GRAVITY)
        if self.rise >= 0:
            self.gravity = self.character_gravity(-0x3000) if "B" in self.held else -0x8000
        elif self.rise < -0x8000 and "B" in self.held and self.work == 1:
            self.step, self.gravity = 1, 0

    def spin(self, pad, wanted):
        """`St_Spin_Main`: the landing control still turns him once more."""
        self.steer(pad, wanted, 0x1000, 0x1000)
        if not self.airborne:
            self.face = self.heading
            self.start_landing()
        self.terminal = -0x9000 if "B" in self.held else -0xC000
        self.face = s16(self.face + (0x2000 if "B" in self.held else 0x1800))

    def start_landing(self):
        origin = self.state
        self.change(LAND, 2)
        self.landed_from, self.age = origin, 0
        if origin == JUMP:
            self.combo, self.animation = 8, STAGE_LANDING[self.stage]
        else:
            self.animation = LANDING_ANIMATION[origin]
        if origin == BACK_FLIP:
            self.heading, self.speed = self.face, 0

    def land(self, pad, pressed, wanted):
        if self.should_slide():
            self.begin_sliding(3)
            self.slide(pad, wanted, 0x4000)
            return
        if "B" in pressed or self.buffered:
            self.buffered = False
            if self.landed_from == LONG_JUMP and "c" in self.held and self.speed >= 0:
                self.long_jump()
                return
            if self.animation == 0x4E:
                self.face = self.heading
            self.jump()
            return
        self.speed = approach(self.speed, self.scaled(0x20000) if pad else 0, 0x4000)
        if self.landed_from == BACK_FLIP:
            self.speed = 0
        self.age += 1
        if self.timer:
            return
        if not pad and self.age < ANIMATION_LENGTH[self.animation]:
            if self.landed_from != JUMP:
                self.speed = 0
            return
        if self.animation == 0x1B:
            self.animation, self.age = 0x2E, 0
            return
        if self.animation == 0x4E:
            self.face = s16(self.face + 0x8000)
        if pad and angle_difference(self.face, self.heading) >= 0x4000:
            if angle_difference(wanted, self.face) >= 0x4000:
                self.face = self.heading
            else:
                self.speed = -self.speed
        self.heading = self.face
        self.start_walk(False, pad, wanted)

    def start_walk(self, from_wait, pad, wanted):
        self.speed = max(-0xE000, min(self.scaled(0x28000), self.speed))
        self.change(WALK, 60 if self.speed == 0 else 0)
        self.braking, self.stopped = False, 0
        if from_wait:
            self.walk_timer = 16
        if from_wait and pad:
            self.heading = self.face = wanted

    def walk(self, pad, run, wanted, floor_class):
        target, rate = 0, 0
        if pad:
            self.grace = 4
            target = self.scaled(0x28000) if run else self.scaled(0xA000) if self.timer else self.scaled(0x14000)
            rate = ONE
            difference = angle_difference(self.heading, wanted)
            if difference > 0x6000:
                if self.speed >= self.scaled(0x1C000):
                    self.change(TURN_AROUND)
                    self.around = -1
                    return
                self.heading = wanted if self.speed == 0 else approach_angle(self.heading, wanted, 4, 0x2000, 0x800)
            else:
                divisor = 4
                if difference >= 0x1000:
                    if self.ramp < 24:
                        self.ramp += 1
                        divisor = 0x10 - (self.ramp >> 1)
                else:
                    divisor = 0x10
                    if self.ramp >= 2:
                        self.ramp -= 2
                self.heading = approach_angle(self.heading, wanted, divisor, 0x2000, (0x10 - (divisor - 4)) << 3)
            self.braking = False
        else:
            if self.braking:
                rate = fx_mul(0x2000, TRACTION[floor_class])
            elif self.grace == 0:
                rate = ONE
                self.speed = max(self.speed, -0xA000)
                if self.speed > self.scaled(0x10000):
                    self.speed, self.braking = self.scaled(0x10000), True
            if self.speed < self.scaled(0xA000):
                self.timer = 60
        self.ground_speed(target, rate)
        self.face = self.heading if self.speed == 0 else approach_angle(self.face, self.heading, 4, 0x2000, 0x800)
        if self.braking:
            if self.speed == 0:
                self.stopped += 1
                if self.stopped >= BRAKE_ANIMATION:
                    self.braking = False
        elif self.speed == 0 and not pad:
            if self.stopped >= BRAKE_ANIMATION:
                self.stopped += 1
            if self.stopped == 0 or self.stopped > BRAKE_ANIMATION:
                self.change(WAIT, 900)
                self.stopped = 0
        else:
            self.stopped = 0

    def turn_around(self, pad, jump, wanted, floor_class):
        if not pad:
            self.start_walk(False, pad, wanted)
            return
        rate = fx_mul(0x1800 if self.speed < 0 else 0x8000, TRACTION[floor_class])
        self.heading = approach_angle(self.heading, s16(wanted + 0x8000), 0x10, 0x1000, 0x200)
        self.speed = approach(self.speed, -self.scaled(0x28000), rate)
        self.face = approach_angle(self.face, self.heading, 8, 0x2000, 0x800)
        if jump:
            self.side_flip(wanted)
        elif self.speed <= 0x12000:
            if self.around < 0:
                self.around = AROUND_ANIMATION
            else:
                self.around -= 1
            if self.around == 0:
                self.speed, self.face = -self.speed, s16(self.face + 0x8000)
                self.heading = self.face
                self.start_walk(False, pad, wanted)

    def collide(self, wall, angle=0, gap=0):
        """The wall half of the collision at the end of a control (`func_ov002_020c2138`): `angle` is the wall
        normal's heading and `gap` how far Mario's centre is from the wall along it."""
        self.wall, self.wall_angle, self.gap = wall, angle, gap
        if not wall or angle_difference(angle, self.heading) < 0x6000:
            return
        if self.state in (LONG_JUMP, BUTT_SLIDE, STOMACH_SLIDE) and self.speed > 0x10000:
            self.knock_down(angle)
        elif not self.slide_down(angle, gap):
            self.push(angle, gap)

    @staticmethod
    def reaches(face, angle, gap, reach):
        along = cosine(s16(face - angle - 0x8000))
        return along > 0 and fx_mul(reach, along) >= gap

    def knock_down(self, angle):
        """`func_ov002_020c1eb4` and `St_Hurt_Init` for a long jump into a wall."""
        face = s16(angle * 2 - self.heading)
        self.change(HURT)
        self.face, self.heading, self.speed = face, s16(face + 0x8000), 0xA000
        self.step, self.phase, self.age, self.prev_rise = 2 if self.airborne else 0, 0, 0, self.rise

    def slide_down(self, angle, gap):
        """`func_ov002_020c1c84`: Mario slides down the wall; the others fall back off it."""
        if self.no_slide or not self.airborne or self.state == HURT or self.speed < 0x3000 or self.rise > 0:
            return False
        into = s16(angle + 0x8000)
        self.reflected = s16(self.heading - s16(self.heading - into) * 2)
        self.face = self.heading = into
        if self.character != MARIO:
            if self.reaches(into, angle, gap, OTHERS_REACH):
                self.change(FALL)
                self.stage, self.speed = 0, -0x12000
            else:
                self.speed = 0
        elif self.reaches(into, angle, gap, SLIDE_REACH):
            self.change(WALL_SLIDE, 7)
            self.speed, self.rise = 0, min(self.rise, 0)
        return True

    def push(self, angle, gap):
        """`func_ov002_020c1ad8`: a walk straight enough into a wall leans on it."""
        if self.airborne:
            return
        if self.should_slide():
            self.begin_sliding(3)
            return
        if self.state not in (WALK, ON_WALL) or not self.reaches(self.face, angle, gap, PUSH_REACH):
            return
        into = s16(angle + 0x8000)
        off = angle_difference(self.wanted, into)
        if off >= 0x4000:
            return
        if off < 0x1555:
            if self.state == ON_WALL and self.step == 2 or not self.pushing:
                return
            step = 2
        else:
            if self.state == ON_WALL and self.step != 2:
                return
            step = 1 if into == s16(self.face + off) else 0
        self.face = into
        self.change(ON_WALL)
        self.step, self.speed = step, 0

    def on_wall(self, pad, pressed, wanted):
        """`St_OnWall_Main`."""
        if self.slippery():
            self.begin_sliding(3)
            return
        if self.leaves_ground(pressed):
            self.heading = self.face
            return
        if not self.wall:
            self.start_walk(False, pad, wanted)
            return
        into = s16(self.wall_angle + 0x8000)
        off = angle_difference(into, wanted)
        if self.step == 2:
            if not pad or off >= 0x4000:
                self.start_walk(False, pad, wanted)
                return
            if off >= 0x1555:
                self.step = 1 if into == s16(wanted + off) else 0
                self.speed = 0
                return
            self.face = approach_s16(self.face, into, 0x800)
            self.heading = into
            self.speed = 0xA000
        elif pad:
            if off >= 0x4000:
                self.start_walk(False, pad, wanted)
                return
            if off < 0x1555:
                self.step, self.speed = 2, 0
                return
            self.face = approach_s16(self.face, into, 0x800)
            self.heading = s16(self.wall_angle + (0x4000 if into == s16(wanted + off) else -0x4000))
            self.ground_speed(0x6000, 0x1000)
        else:
            self.speed = 0

    def wall_slide(self, pressed):
        """`St_WallSlide_Main`."""
        if not self.airborne:
            self.start_walk(False, False, 0)
        elif "B" in pressed:
            if self.timer:
                self.face = self.reflected
            self.wall_jump()
        elif not self.wall:
            self.change(FALL)

    def wall_jump(self):
        """`St_WallJump_Init`."""
        self.change(WALL_JUMP)
        self.combo, self.stage = 0, 0
        self.work, self.step = 1, 0
        self.rise = 0x2AA00 if self.character == WARIO else self.launch(0x3E000)
        self.airborne, self.speed = True, 0x18000
        self.face = self.heading = s16(self.face + 0x8000)

    def hurt(self, pad, wanted):
        """`St_Hurt_Main` after a wall: bounce, slide to a stop, get up and turn round."""
        if self.phase < 2:
            if not self.airborne:
                if self.step >= 2:
                    if self.prev_rise < 0:
                        up = -(self.prev_rise >> 2)
                        self.rise = 0 if up <= 0x1000 else min(up, 0xA000)
                        self.speed = min(self.speed, 0xA000)
                else:
                    self.speed = min(self.speed, 0x12000)
                self.speed = approach(self.speed, 0, 0x1800 if self.step >= 2 else 0x800)
                if self.phase == 0:
                    self.phase = 1
                elif self.speed == 0:
                    self.phase, self.age = 2, 0
        else:
            self.age += 1
            if self.age >= GET_UP:
                if not self.step & 1:
                    self.face = self.heading = s16(self.heading + 0x8000)
                self.start_walk(False, pad, wanted)
                return
        self.prev_rise = self.rise


def approach_s16(value, target, step):
    """`ApproachLinear` on a 16-bit angle."""
    difference = s16(target - value)
    return target if abs(difference) <= step else s16(value + (step if difference > 0 else -step))
