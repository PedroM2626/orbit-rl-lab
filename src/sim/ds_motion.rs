//! Mario's walk, turns, stops, crouch, crawl, jumps, air steering, falls, landings and walls of Super Mario 64 DS, in the
//! game's own integers: speeds are fx32 (4096 is one game unit per 30 Hz control) and angles 16-bit turns.
//! The states are `daPly_c`'s of the pinned decompilation; `tools/ds_motion_oracle.py` is an independent port
//! of the same ones, and both are checked against controls recorded from the game.

/// `data_ov002_020ff170[0]`, Mario's speed factor.
const MARIO: i32 = 0xE66;
const ONE: i32 = 0x1000;
/// The turning-around animation ends this many controls after the speed falls to 18 units.
const AROUND_ANIMATION: i32 = 9;
/// A stopped brake becomes standing this many controls later.
const BRAKE_ANIMATION: i32 = 19;
/// The crouching down and standing up animations, in controls.
const CROUCH_DOWN: i32 = 7;
const STAND_UP: i32 = 10;
/// Getting down on all fours and back up from it, in controls.
const CRAWL_DOWN: i32 = 9;
const CRAWL_UP: i32 = 6;
/// A stick pushed this far makes a still, crouching Mario crawl.
const CRAWL_PUSH: i32 = 0x200;
/// How far above the floor a walking Mario starts to fall, in fx32.
pub(super) const FALL_HEIGHT: i32 = 0x28000;
/// `data_ov002_0210a59c`: the launch speed of each stage of the jump combo.
const LAUNCH: [i32; 3] = [0x2A000, 0x34000, 0x45000];
const GRAVITY: i32 = -0x4000;
const TERMINAL: i32 = -0x4B000;
const GROUND_FALL: i32 = -0x8000;
/// How far ahead `func_ov002_020c19d0` looks for a wall before a jump, a slide and a push, in fx32.
pub(super) const JUMP_REACH: i32 = 0x64000;
pub(super) const SLIDE_REACH: i32 = 0x3C000;
pub(super) const PUSH_REACH: i32 = 0x50000;
/// Getting up from a knockdown, in controls.
const GET_UP: i32 = 22;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Action {
    #[default]
    Wait,
    Walk,
    TurnAround,
    Crouch,
    Crawl,
    Jump,
    LongJump,
    SideFlip,
    BackFlip,
    Fall,
    Land,
    OnWall,
    WallSlide,
    WallJump,
    Hurt,
}

impl Action {
    pub(super) fn flies(self) -> bool {
        matches!(
            self,
            Action::Jump
                | Action::LongJump
                | Action::SideFlip
                | Action::BackFlip
                | Action::Fall
                | Action::WallSlide
                | Action::WallJump
        )
    }
}

/// The landing animations that matter to the rules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Landing {
    #[default]
    Jump,
    Double,
    Triple,
    Long,
    /// The long jump's second animation, getting up.
    GetUp,
    Side,
    Back,
    Fall,
}

impl Landing {
    fn controls(self) -> i32 {
        match self {
            // The landing of a third jump was not recorded: it takes the others' length.
            Landing::Jump | Landing::Double | Landing::Triple => 17,
            Landing::Long | Landing::GetUp | Landing::Side => 10,
            Landing::Back => 28,
            Landing::Fall => 16,
        }
    }
}

/// What the player holds on one control, and what the floor left of the previous one.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Input {
    /// How far the stick or pad is pushed, in fx32: 0x1000 is the directional pad, which `run` makes run;
    /// anything less walks as the touch screen's stick does.
    pub magnitude: i32,
    pub run: bool,
    pub jump: bool,
    pub crouch: bool,
    /// The wanted heading.
    pub wanted: i32,
    pub floor_class: u8,
    pub grounded: bool,
    /// Off the floor and at least `FALL_HEIGHT` above whatever is under him.
    pub high: bool,
    /// How far ahead along the facing a wall stands, in fx32; `i32::MAX` where none does.
    pub ahead: i32,
}

/// What the collision at the end of a control met of a wall.
#[derive(Clone, Copy, Debug)]
pub(super) struct Wall {
    /// The heading of the wall's normal.
    pub angle: i32,
    /// How far Mario's centre is from the wall along it, at the heights a slide and a push look at.
    pub slide_gap: i32,
    pub push_gap: i32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Mario {
    pub action: Action,
    /// The direction of movement and the facing.
    pub heading: i32,
    pub face: i32,
    /// Forward speed along the heading and vertical speed.
    pub speed: i32,
    pub rise: i32,
    gravity: i32,
    airborne: bool,
    timer: i32,
    grace: i32,
    ramp: i32,
    braking: bool,
    stopped: i32,
    around: i32,
    stage: usize,
    combo: i32,
    buffered: bool,
    landed_from: Action,
    landing: Landing,
    age: i32,
    jump_held: bool,
    crouch_held: bool,
    step: u8,
    crouch_timer: i32,
    /// The wall the last collision met, and what the last control held.
    wall: Option<i32>,
    wanted: i32,
    pushing: bool,
    ahead: i32,
    /// A jump that left facing a close wall does not slide down it.
    no_slide: bool,
    /// The heading a quick wall jump leaves from: the approach mirrored in the wall.
    reflected: i32,
    /// How far a knockdown has got, and the vertical speed its last control saw.
    phase: u8,
    prev_rise: i32,
}

impl Default for Mario {
    fn default() -> Self {
        Self {
            action: Action::Wait,
            heading: 0,
            face: 0,
            speed: 0,
            rise: GROUND_FALL,
            gravity: GRAVITY,
            airborne: false,
            timer: 900,
            grace: 0,
            ramp: 0,
            braking: false,
            stopped: 0,
            around: -1,
            stage: 0,
            combo: 0,
            buffered: false,
            landed_from: Action::Wait,
            landing: Landing::Jump,
            age: 0,
            jump_held: false,
            crouch_held: false,
            step: 0,
            crouch_timer: 0,
            wall: None,
            wanted: 0,
            pushing: false,
            ahead: i32::MAX,
            no_slide: false,
            reflected: 0,
            phase: 0,
            prev_rise: GROUND_FALL,
        }
    }
}

fn s16(value: i32) -> i32 {
    i32::from(value as i16)
}

fn angle_difference(a: i32, b: i32) -> i32 {
    s16(a - b).abs()
}

fn fx_mul(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b) + 0x800) >> 12) as i32
}

fn scaled(speed: i32) -> i32 {
    fx_mul(speed, MARIO)
}

/// `FX_SinCosTable_`: 4096 entries a turn, in fx16.
fn table_angle(angle: i32) -> f64 {
    std::f64::consts::TAU * f64::from((angle & 0xFFFF) >> 4) / 4096.0
}

pub(super) fn sine(angle: i32) -> i32 {
    (table_angle(angle).sin() * 4096.0).round() as i32
}

pub(super) fn cosine(angle: i32) -> i32 {
    (table_angle(angle).cos() * 4096.0).round() as i32
}

/// `cstd::atan2`: the octant looked up in Mario 64's `gArctanTable` at the rounded fx32 ratio.
fn atan2(y: i32, x: i32) -> i32 {
    let (a, b) = (i64::from(y).abs(), i64::from(x).abs());
    let (small, large) = (a.min(b), a.max(b));
    if large == 0 {
        return 0;
    }
    let index = (((small << 32) / large + (1 << 19)) >> 20) >> 2;
    let mut angle =
        ((index as f64 / 1024.0).atan() * 32768.0 / std::f64::consts::PI).round() as i32;
    if a > b {
        angle = 0x4000 - angle;
    }
    if x < 0 {
        angle = 0x8000 - angle;
    }
    s16(if y >= 0 { angle } else { -angle })
}

/// `Vec3_HorzLen`: the root rounded to nearest.
fn length(x: i32, z: i32) -> i32 {
    let square = i64::from(x) * i64::from(x) + i64::from(z) * i64::from(z);
    (((square << 2) as u64).isqrt() as i32 + 1) >> 1
}

/// `ApproachAngle`: a fraction of the way, at least `smallest` and at most `largest`.
fn approach_angle(current: i32, target: i32, divisor: i32, largest: i32, smallest: i32) -> i32 {
    if current == target {
        return current;
    }
    let difference = s16(target - current);
    let step = s16(difference / divisor);
    if step > smallest || step < -smallest {
        return s16(current + step.clamp(-largest, largest));
    }
    if difference >= 0 {
        let next = s16(current + smallest);
        if s16(target - next) <= 0 {
            target
        } else {
            next
        }
    } else {
        let next = s16(current - smallest);
        if s16(target - next) >= 0 {
            target
        } else {
            next
        }
    }
}

/// `ApproachLinear` on an int.
fn approach(value: i32, target: i32, step: i32) -> i32 {
    if step == 0 {
        return value;
    }
    let step = if value > target { -step } else { step };
    let next = value + step;
    if i64::from(step) * i64::from(next - target) >= 0 {
        target
    } else {
        next
    }
}

/// `ApproachLinear` on a 16-bit angle.
fn approach_turn(value: i32, target: i32, step: i32) -> i32 {
    let difference = s16(target - value);
    if difference.abs() <= step {
        target
    } else {
        s16(value + step * difference.signum())
    }
}

/// Whether the probe `reach` long along `face` meets a wall `gap` away along its normal.
fn reaches(face: i32, wall: i32, gap: i32, reach: i32) -> bool {
    let along = cosine(s16(face - wall - 0x8000));
    along > 0 && fx_mul(reach, along) >= gap
}

/// `GetSlopeDecel`: what each floor class leaves of a deceleration.
fn traction(floor_class: u8) -> i32 {
    match floor_class {
        3 => 0x599,
        4 | 5 => 0x199,
        _ => ONE,
    }
}

/// `func_ov002_020f030c`: what a crouching slide keeps of the speed.
fn slide_keeps(floor_class: u8) -> i32 {
    match floor_class {
        3 => 0xF5C,
        4 | 5 => 0xFAE,
        _ => 0xEB8,
    }
}

impl Input {
    fn pad(&self) -> bool {
        self.magnitude > 0
    }
}

/// Below this the stick only turns a standing Mario, and walks no faster than nothing.
const STICK_LOW: i32 = 0x471;
const STICK_MIDDLE: i32 = 0x955;

/// `UpdateWalkingSpeed` for a stick short of its end.
fn stick_speed(magnitude: i32) -> i32 {
    if magnitude <= STICK_LOW {
        0
    } else if magnitude <= STICK_MIDDLE {
        ((((magnitude * 0x24) >> 12) - 0xA) << 15) / (0x15 - 0xA)
    } else {
        fx_mul(scaled(0x28000), magnitude).max(scaled(0xA000))
    }
}

impl Mario {
    /// Takes Mario over in the middle of whatever he was doing.
    pub(super) fn resume(
        heading: i32,
        face: i32,
        speed: i32,
        grounded: bool,
        rise: i32,
        jump_held: bool,
        crouch_held: bool,
    ) -> Self {
        let action = match (grounded, speed != 0) {
            (true, true) => Action::Walk,
            (true, false) => Action::Wait,
            (false, _) if rise > 0 => Action::Jump,
            (false, _) => Action::Fall,
        };
        Self {
            action,
            heading,
            face,
            speed,
            rise: if grounded { GROUND_FALL } else { rise },
            airborne: !grounded,
            timer: if action == Action::Wait { 900 } else { 0 },
            jump_held,
            crouch_held,
            ..Self::default()
        }
    }

    /// The stage of the jump combo, from 1, while a jump is in the air.
    pub(super) fn jump_stage(&self) -> Option<u32> {
        (self.action == Action::Jump).then_some(self.stage as u32 + 1)
    }

    /// One 30 Hz control. `rise` is left at the vertical speed this control moves with.
    pub(super) fn control(&mut self, input: Input) {
        let jumped = input.jump && !self.jump_held;
        self.jump_held = input.jump;
        self.crouch_held = input.crouch;
        self.wanted = input.wanted;
        self.pushing = input.pad();
        self.ahead = input.ahead;
        self.airborne = !input.grounded;
        if input.grounded {
            self.rise = GROUND_FALL;
        }
        self.timer = (self.timer - 1).max(0);
        self.grace = (self.grace - 1).max(0);
        self.combo = (self.combo - 1).max(0);
        self.crouch_timer = (self.crouch_timer - 1).max(0);
        match self.action {
            Action::Wait => {
                if !self.leaves_ground(jumped, input.high, true) && input.pad() {
                    if input.magnitude < STICK_LOW {
                        self.heading = input.wanted;
                        self.face = input.wanted;
                    } else {
                        self.start_walk(true, input);
                    }
                }
            }
            Action::Walk => {
                if !self.leaves_ground(jumped, input.high, false) {
                    self.walk(input);
                }
            }
            Action::TurnAround => self.turn_around(jumped, input),
            Action::Crouch => self.crouching(jumped, input),
            Action::Crawl => self.crawling(jumped, input),
            Action::Land => self.land(jumped, input),
            Action::OnWall => self.on_wall(jumped, input),
            Action::WallSlide => self.wall_slide(jumped, input),
            Action::Hurt => self.hurt(input),
            _ => self.fly(jumped, input),
        }
        self.rise = (self.rise + self.gravity).max(TERMINAL);
    }

    fn change(&mut self, action: Action, timer: i32) {
        self.action = action;
        self.timer = timer;
        self.gravity = GRAVITY;
        self.no_slide = false;
    }

    /// `CheckGroundCancels`: crouching, jumping and falling come before the walk.
    fn leaves_ground(&mut self, jumped: bool, high: bool, standing: bool) -> bool {
        if self.crouch_held && self.action != Action::Crawl {
            self.crouch(jumped);
            // `St_Wait_Main` goes on to advance the new animation on this control; `St_Walk_Main` returns.
            self.age += i32::from(standing);
        } else if jumped {
            if self.crouch_timer > 0 {
                self.crouch_jump(jumped);
            } else {
                self.jump();
            }
        } else if self.airborne && high {
            self.change(Action::Fall, 0);
            self.stage = 0;
        } else {
            return false;
        }
        true
    }

    fn crouch(&mut self, jumped: bool) {
        self.change(Action::Crouch, 30);
        self.step = 0;
        self.age = 0;
        if !self.crouch_jump(jumped) {
            self.heading = self.face;
        }
    }

    /// `CheckCrouchJump`.
    fn crouch_jump(&mut self, jumped: bool) -> bool {
        if !jumped {
            return false;
        }
        if self.speed == 0 {
            self.back_flip();
        } else if self.timer != 0 && self.speed > 0xA000 {
            self.long_jump();
        } else {
            self.jump();
        }
        true
    }

    /// `St_Crouch_Main` on a flat floor.
    fn crouching(&mut self, jumped: bool, input: Input) {
        self.age += 1;
        match self.step {
            0 => {
                if self.age >= CROUCH_DOWN {
                    self.step = 1;
                }
                self.crouch_jump(jumped);
            }
            1 => {
                if self.crouch_held || self.speed != 0 {
                    if self.speed != 0 {
                        self.slide(input);
                    } else if input.magnitude >= CRAWL_PUSH {
                        self.change(Action::Crawl, 0);
                        self.step = 3;
                        self.age = 0;
                        return;
                    }
                } else {
                    self.step = 2;
                    self.age = 0;
                }
                self.crouch_jump(jumped);
            }
            _ if self.age >= STAND_UP => {
                self.start_walk(false, input);
                self.crouch_timer = 10;
            }
            _ => {
                self.crouch_jump(jumped);
            }
        }
    }

    /// `St_Crawl_Main` on a flat floor: down on all fours (step 3), along (4) and up into the crouch again (5).
    fn crawling(&mut self, jumped: bool, input: Input) {
        self.age += 1;
        match self.step {
            3 => {
                if self.age >= CRAWL_DOWN {
                    self.step = 4;
                }
            }
            4 if self.crouch_held && input.magnitude >= CRAWL_PUSH => {
                if !self.leaves_ground(jumped, input.high, false) {
                    self.heading = approach_angle(self.heading, input.wanted, 0x10, 0x2000, 0x100);
                    self.face = self.heading;
                    let target = fx_mul(scaled(0x8000), input.magnitude).max(scaled(0x1000));
                    self.speed = approach(self.speed, target, 0x1000);
                }
            }
            4 => {
                self.speed = 0;
                self.step = 5;
                self.age = 0;
            }
            _ if self.age >= CRAWL_UP => {
                self.change(Action::Crouch, 30);
                self.step = 1;
                self.age = 0;
                self.crouch_jump(jumped);
            }
            _ => {}
        }
    }

    /// `func_ov002_020c06fc` on a flat floor, turned a little towards the pad.
    fn slide(&mut self, input: Input) {
        let (along, side) = if input.magnitude >= 0x200 {
            let turn = s16(input.wanted - self.heading);
            (cosine(turn), sine(turn))
        } else {
            (0, 0)
        };
        let keeps = slide_keeps(input.floor_class) + fx_mul(input.magnitude, fx_mul(along, 0x52));
        let x = fx_mul(fx_mul(self.speed, sine(self.heading)), keeps);
        let z = fx_mul(fx_mul(self.speed, cosine(self.heading)), keeps);
        self.speed = length(x, z).min(0x64000);
        self.heading = s16(atan2(x, z) + (((side << 8) + 0x800) >> 12));
        let mut target = self.heading;
        if angle_difference(target, self.face) >= 0x4000 {
            target = s16(target + 0x8000);
        }
        self.face = approach_angle(self.face, target, 8, 0x4000, 0x10);
        if self.speed.abs() < 0x4000 {
            self.speed = 0;
        }
    }

    fn take_off(&mut self, action: Action, rise: i32) {
        self.change(action, 0);
        self.rise = rise;
        self.airborne = true;
        self.buffered = false;
    }

    fn jump(&mut self) {
        let mut stage = if self.combo > 0 {
            (self.stage + 1) % 3
        } else {
            0
        };
        if stage == 2 && self.speed <= scaled(0x14000) {
            stage = 0;
        }
        self.take_off(Action::Jump, LAUNCH[stage] + (self.speed >> 2));
        self.stage = stage;
        self.speed = fx_mul(self.speed.min(scaled(0x64000)), 0xCCC);
        if angle_difference(self.heading, self.face) >= 0x4000 {
            self.speed >>= 2;
        }
        if self.ahead <= JUMP_REACH {
            self.speed = 0;
            self.no_slide = true;
        }
    }

    fn long_jump(&mut self) {
        self.take_off(Action::LongJump, 0x1E000);
        self.stage = 0;
        self.gravity = -0x2000;
        self.speed = fx_mul(self.speed, 0x1800).min(0x3C000);
    }

    fn back_flip(&mut self) {
        self.take_off(Action::BackFlip, 0x3E000);
        self.stage = 0;
        self.speed = 0x10000;
        self.heading = s16(self.face + 0x8000);
    }

    fn side_flip(&mut self, wanted: i32) {
        self.take_off(Action::SideFlip, 0x3E000);
        self.stage = 0;
        self.speed = 0x8000;
        self.heading = wanted;
        self.face = s16(wanted + 0x8000);
    }

    /// `UpdateAirMovement`.
    fn steer(&mut self, input: Input, mut acceleration: i32, deceleration: i32) {
        let target = if input.pad() {
            // Steering into the wall he is against takes the speed down to three units.
            if let Some(wall) = self.wall {
                if angle_difference(s16(wall + 0x8000), self.heading) < 0x2000 {
                    self.speed = self.speed.min(0x3000);
                }
            }
            let mut target = if self.action == Action::LongJump {
                let turn = s16(angle_difference(input.wanted, self.face) + 0x4000);
                fx_mul(scaled(0x3C000), sine(turn)).abs().max(0xA000)
            } else {
                fx_mul(scaled(0x21000), input.magnitude).max(scaled(0xA000))
            };
            let mut yaw = input.wanted;
            if self.speed == 0 {
                self.heading = yaw;
            } else {
                if angle_difference(self.heading, yaw) > 0x6000 {
                    yaw = s16(yaw + 0x8000);
                    target = -target;
                }
                self.heading = approach_angle(self.heading, yaw, 0x10, 0x100, 0);
            }
            target
        } else {
            acceleration = deceleration;
            0
        };
        self.speed = approach(self.speed, target, acceleration);
        if angle_difference(self.heading, self.face) >= 0x4000 && self.speed >= 0x10000 {
            self.speed -= 0x2000;
        }
    }

    fn fly(&mut self, jumped: bool, input: Input) {
        let acceleration = if self.action == Action::Jump {
            0xD00
        } else {
            0x1800
        };
        self.steer(input, acceleration, 0x800);
        if self.action == Action::Fall && self.airborne {
            self.speed = self.speed.min(scaled(0x28000));
        }
        if !self.airborne {
            self.buffered = self.action == Action::Jump && self.timer != 0;
            self.start_landing();
            return;
        }
        match self.action {
            Action::Jump | Action::WallJump => {
                if jumped && self.action == Action::Jump {
                    self.timer = 5;
                }
                self.gravity = GRAVITY;
                if self.rise >= 0 {
                    self.gravity = if self.stage == 2 || self.jump_held {
                        -0x3400
                    } else {
                        -0x8000
                    };
                }
            }
            Action::SideFlip | Action::BackFlip => {
                self.gravity = if self.rise >= 0 { -0x3400 } else { GRAVITY };
            }
            _ => {}
        }
    }

    fn start_landing(&mut self) {
        let origin = self.action;
        self.change(Action::Land, 2);
        self.landed_from = origin;
        self.age = 0;
        self.landing = match origin {
            Action::Jump => {
                self.combo = 8;
                [Landing::Jump, Landing::Double, Landing::Triple][self.stage]
            }
            Action::LongJump => Landing::Long,
            Action::SideFlip => Landing::Side,
            Action::BackFlip => Landing::Back,
            Action::WallJump => Landing::Jump,
            _ => Landing::Fall,
        };
        if origin == Action::BackFlip {
            self.heading = self.face;
            self.speed = 0;
        }
    }

    fn land(&mut self, jumped: bool, input: Input) {
        if jumped || self.buffered {
            self.buffered = false;
            if self.landed_from == Action::LongJump && self.crouch_held && self.speed >= 0 {
                self.long_jump();
                return;
            }
            if self.landing == Landing::Side {
                self.face = self.heading;
            }
            self.jump();
            return;
        }
        let target = fx_mul(scaled(0x20000), input.magnitude);
        self.speed = approach(self.speed, target, 0x4000);
        if self.landed_from == Action::BackFlip {
            self.speed = 0;
        }
        self.age += 1;
        if self.timer > 0 {
            return;
        }
        if !input.pad() && self.age < self.landing.controls() {
            if self.landed_from != Action::Jump {
                self.speed = 0;
            }
            return;
        }
        if self.landing == Landing::Long {
            self.landing = Landing::GetUp;
            self.age = 0;
            return;
        }
        if self.landing == Landing::Side {
            self.face = s16(self.face + 0x8000);
        }
        if input.pad() && angle_difference(self.face, self.heading) >= 0x4000 {
            if angle_difference(input.wanted, self.face) >= 0x4000 {
                self.face = self.heading;
            } else {
                self.speed = -self.speed;
            }
        }
        self.heading = self.face;
        self.start_walk(false, input);
    }

    fn start_walk(&mut self, from_wait: bool, input: Input) {
        self.speed = self.speed.clamp(-0xE000, scaled(0x28000));
        let timer = if self.speed == 0 { 60 } else { 0 };
        self.change(Action::Walk, timer);
        self.braking = false;
        self.stopped = 0;
        if from_wait && input.pad() {
            self.heading = input.wanted;
            self.face = input.wanted;
        }
    }

    fn walk(&mut self, input: Input) {
        let (mut target, mut rate) = (0, 0);
        if input.pad() {
            self.grace = 4;
            target = if input.magnitude < ONE {
                stick_speed(input.magnitude)
            } else {
                scaled(if input.run {
                    0x28000
                } else if self.timer > 0 {
                    0xA000
                } else {
                    0x14000
                })
            };
            rate = ONE;
            let difference = angle_difference(self.heading, input.wanted);
            if difference > 0x6000 {
                if self.speed >= scaled(0x1C000) {
                    self.change(Action::TurnAround, 0);
                    self.around = -1;
                    return;
                }
                self.heading = if self.speed == 0 {
                    input.wanted
                } else {
                    approach_angle(self.heading, input.wanted, 4, 0x2000, 0x800)
                };
            } else {
                let mut divisor = 4;
                if difference >= 0x1000 {
                    if self.ramp < 24 {
                        self.ramp += 1;
                        divisor = 0x10 - (self.ramp >> 1);
                    }
                } else {
                    divisor = 0x10;
                    if self.ramp >= 2 {
                        self.ramp -= 2;
                    }
                }
                self.heading = approach_angle(
                    self.heading,
                    input.wanted,
                    divisor,
                    0x2000,
                    (0x10 - (divisor - 4)) << 3,
                );
            }
            self.braking = false;
        } else {
            if self.braking {
                rate = fx_mul(0x2000, traction(input.floor_class));
            } else if self.grace == 0 {
                rate = ONE;
                self.speed = self.speed.max(-0xA000);
                if self.speed > scaled(0x10000) {
                    self.speed = scaled(0x10000);
                    self.braking = true;
                }
            }
            if self.speed < scaled(0xA000) {
                self.timer = 60;
            }
        }
        self.speed = approach(self.speed, target, rate);
        self.face = if self.speed == 0 {
            self.heading
        } else {
            approach_angle(self.face, self.heading, 4, 0x2000, 0x800)
        };
        if self.braking {
            if self.speed == 0 {
                self.stopped += 1;
                if self.stopped >= BRAKE_ANIMATION {
                    self.braking = false;
                }
            }
        } else if self.speed == 0 && !input.pad() {
            if self.stopped >= BRAKE_ANIMATION {
                self.stopped += 1;
            }
            if self.stopped == 0 || self.stopped > BRAKE_ANIMATION {
                self.change(Action::Wait, 900);
                self.stopped = 0;
            }
        } else {
            self.stopped = 0;
        }
    }

    fn turn_around(&mut self, jumped: bool, input: Input) {
        if !input.pad() {
            self.start_walk(false, input);
            return;
        }
        let rate = fx_mul(
            if self.speed < 0 { 0x1800 } else { 0x8000 },
            traction(input.floor_class),
        );
        self.heading = approach_angle(
            self.heading,
            s16(input.wanted + 0x8000),
            0x10,
            0x1000,
            0x200,
        );
        self.speed = approach(self.speed, -scaled(0x28000), rate);
        self.face = approach_angle(self.face, self.heading, 8, 0x2000, 0x800);
        if jumped {
            self.side_flip(input.wanted);
        } else if self.speed <= 0x12000 {
            if self.around < 0 {
                self.around = AROUND_ANIMATION;
            } else {
                self.around -= 1;
            }
            if self.around == 0 {
                self.speed = -self.speed;
                self.face = s16(self.face + 0x8000);
                self.heading = self.face;
                self.start_walk(false, input);
            }
        }
    }
}

impl Mario {
    /// The wall half of the collision at the end of a control (`func_ov002_020c2138`).
    pub(super) fn collide(&mut self, wall: Option<Wall>, airborne: bool) {
        self.wall = wall.map(|wall| wall.angle);
        self.airborne = airborne;
        let Some(wall) = wall else {
            return;
        };
        if angle_difference(wall.angle, self.heading) < 0x6000 {
            return;
        }
        if self.action == Action::LongJump && self.speed > 0x10000 {
            self.knock_down(wall.angle);
        } else if !self.slide_down(wall) {
            self.push(wall);
        }
    }

    /// `func_ov002_020c1eb4` and `St_Hurt_Init` for a long jump into a wall.
    fn knock_down(&mut self, wall: i32) {
        let face = s16(wall * 2 - self.heading);
        self.change(Action::Hurt, 0);
        self.face = face;
        self.heading = s16(face + 0x8000);
        self.speed = 0xA000;
        self.step = if self.airborne { 2 } else { 0 };
        self.phase = 0;
        self.age = 0;
        self.prev_rise = self.rise;
    }

    /// `func_ov002_020c1c84` for Mario.
    fn slide_down(&mut self, wall: Wall) -> bool {
        if self.no_slide
            || !self.airborne
            || self.action == Action::Hurt
            || self.speed < 0x3000
            || self.rise > 0
        {
            return false;
        }
        let into = s16(wall.angle + 0x8000);
        self.reflected = s16(self.heading - s16(self.heading - into) * 2);
        self.face = into;
        self.heading = into;
        if reaches(into, wall.angle, wall.slide_gap, SLIDE_REACH) {
            self.change(Action::WallSlide, 7);
            self.speed = 0;
            self.rise = self.rise.min(0);
        }
        true
    }

    /// `func_ov002_020c1ad8`: a walk straight enough into a wall leans on it.
    fn push(&mut self, wall: Wall) {
        if self.airborne
            || !matches!(self.action, Action::Walk | Action::OnWall)
            || !reaches(self.face, wall.angle, wall.push_gap, PUSH_REACH)
        {
            return;
        }
        let into = s16(wall.angle + 0x8000);
        let off = angle_difference(self.wanted, into);
        if off >= 0x4000 {
            return;
        }
        let step = if off < 0x1555 {
            if self.action == Action::OnWall && self.step == 2 || !self.pushing {
                return;
            }
            2
        } else {
            if self.action == Action::OnWall && self.step != 2 {
                return;
            }
            u8::from(into == s16(self.face + off))
        };
        self.face = into;
        self.change(Action::OnWall, 0);
        self.step = step;
        self.speed = 0;
    }

    /// `St_OnWall_Main`: head on he stands pushing (step 2), else he edges along it.
    fn on_wall(&mut self, jumped: bool, input: Input) {
        if self.leaves_ground(jumped, input.high, false) {
            self.heading = self.face;
            return;
        }
        let Some(wall) = self.wall else {
            self.start_walk(false, input);
            return;
        };
        let into = s16(wall + 0x8000);
        let off = angle_difference(into, input.wanted);
        if self.step == 2 {
            if !input.pad() || off >= 0x4000 {
                self.start_walk(false, input);
                return;
            }
            if off >= 0x1555 {
                self.step = u8::from(into == s16(input.wanted + off));
                self.speed = 0;
                return;
            }
            self.face = approach_turn(self.face, into, 0x800);
            self.heading = into;
            self.speed = fx_mul(0xA000, input.magnitude).max(0x2000);
        } else if input.pad() {
            if off >= 0x4000 {
                self.start_walk(false, input);
                return;
            }
            if off < 0x1555 {
                self.step = 2;
                self.speed = 0;
                return;
            }
            self.face = approach_turn(self.face, into, 0x800);
            let side = if into == s16(input.wanted + off) {
                0x4000
            } else {
                -0x4000
            };
            self.heading = s16(wall + side);
            let target = fx_mul(0x6000, input.magnitude).max(0x1000);
            self.speed = approach(self.speed, target, 0x1000);
        } else {
            self.speed = 0;
        }
    }

    /// `St_WallSlide_Main`.
    fn wall_slide(&mut self, jumped: bool, input: Input) {
        if !self.airborne {
            self.start_walk(false, input);
        } else if jumped {
            if self.timer > 0 {
                self.face = self.reflected;
            }
            self.wall_jump();
        } else if self.wall.is_none() {
            self.change(Action::Fall, 0);
        }
    }

    /// `St_WallJump_Init`.
    fn wall_jump(&mut self) {
        self.take_off(Action::WallJump, 0x3E000);
        self.combo = 0;
        self.stage = 0;
        self.speed = 0x18000;
        self.face = s16(self.face + 0x8000);
        self.heading = self.face;
    }

    /// `St_Hurt_Main` after a wall: bounce, slide to a stop, get up and turn round.
    fn hurt(&mut self, input: Input) {
        if self.phase < 2 {
            if !self.airborne {
                if self.step >= 2 {
                    if self.prev_rise < 0 {
                        let up = -(self.prev_rise >> 2);
                        self.rise = if up <= 0x1000 { 0 } else { up.min(0xA000) };
                        self.speed = self.speed.min(0xA000);
                    }
                } else {
                    self.speed = self.speed.min(0x12000);
                }
                let rate = if self.step >= 2 { 0x1800 } else { 0x800 };
                self.speed = approach(self.speed, 0, rate);
                if self.phase == 0 {
                    self.phase = 1;
                } else if self.speed == 0 {
                    self.phase = 2;
                    self.age = 0;
                }
            }
        } else {
            self.age += 1;
            if self.age >= GET_UP {
                if self.step & 1 == 0 {
                    self.heading = s16(self.heading + 0x8000);
                    self.face = self.heading;
                }
                self.start_walk(false, input);
                return;
            }
        }
        self.prev_rise = self.rise;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The controls recorded from the game, as `tests/test_ds_motion_oracle.py` writes them out.
    #[test]
    fn recorded_controls_of_the_game() {
        let moves: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/ds_motion_controls.json"))
                .unwrap();
        let mut compared = 0;
        for (name, entry) in moves.as_object().unwrap() {
            let number = |value: &serde_json::Value| value.as_i64().unwrap() as i32;
            let mut mario = Mario {
                heading: number(&entry["heading"]),
                face: number(&entry["face"]),
                ..Mario::default()
            };
            for (k, row) in entry["controls"].as_array().unwrap().iter().enumerate() {
                let buttons = row[0].as_str().unwrap();
                mario.control(Input {
                    magnitude: if buttons.contains(['U', 'D', 'L', 'R']) {
                        ONE
                    } else {
                        0
                    },
                    run: buttons.contains('Y'),
                    jump: buttons.contains('B'),
                    crouch: buttons.contains('c'),
                    wanted: number(&row[1]),
                    floor_class: number(&row[2]) as u8,
                    grounded: row[3].as_bool().unwrap(),
                    high: row[4].as_bool().unwrap(),
                    ahead: row[10].as_i64().map_or(i32::MAX, |v| v as i32),
                });
                // The wall the game's collision met at the end of the control, and whether he left the floor.
                let wall = row[11].as_array().map(|wall| Wall {
                    angle: number(&wall[0]),
                    slide_gap: number(&wall[1]),
                    push_gap: number(&wall[1]),
                });
                mario.collide(wall, row[12].as_bool().unwrap());
                let got = (
                    format!("{:?}", mario.action),
                    mario.speed,
                    mario.heading,
                    mario.face,
                );
                let want = (
                    row[5].as_str().unwrap().to_owned(),
                    number(&row[6]),
                    number(&row[7]),
                    number(&row[8]),
                );
                // A sample taken before the new state's init ran tells only the state.
                if row[13].as_bool() == Some(true) {
                    assert_eq!(got.0, want.0, "{name} control {k}");
                    continue;
                }
                assert_eq!(got, want, "{name} control {k}");
                if !row[9].is_null() {
                    assert_eq!(mario.rise, number(&row[9]), "{name} control {k}");
                }
                compared += 1;
            }
        }
        assert!(compared > 6000, "{compared}");
    }
}
