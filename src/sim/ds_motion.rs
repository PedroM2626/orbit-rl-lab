//! The walk, turns, stops, crouch, crawl, jumps, air steering, falls, landings, walls and slopes of Super Mario 64 DS's
//! Mario, Luigi, Wario and Yoshi, in the game's own integers: speeds are fx32 (4096 is one game unit per 30 Hz control)
//! and angles 16-bit turns.
//! The states are `daPly_c`'s of the pinned decompilation; `tools/ds_motion_oracle.py` is an independent port
//! of the same ones, and both are checked against controls recorded from the game.

use crate::avatar::Character;

mod special;
pub(super) use special::Around;

/// `data_ov002_020ff170`, each character's speed factor, and `data_ov002_020ff140`, its jump factor.
const SPEED_FACTOR: [i32; 4] = [0xE66, 0xCCC, 0xC00, 0xCCC];
const JUMP_FACTOR: [i32; 4] = [0x1000, 0x1000, 0xD1E, 0xE66];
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
/// How far below a pole's foot he can hang, and the controls catching it takes.
const POLE_BELOW: i32 = 0x64000;
const POLE_CATCH: i32 = 30;
const GRAVITY: i32 = -0x4000;
const TERMINAL: i32 = -0x4B000;
pub(super) const GROUND_FALL: i32 = -0x8000;
/// How far ahead `func_ov002_020c19d0` looks for a wall before a jump, a slide and a push, in fx32.
pub(super) const JUMP_REACH: i32 = 0x64000;
pub(super) const SLIDE_REACH: i32 = 0x3C000;
/// The same look of a character who does not slide down walls, and the height it looks from.
pub(super) const OTHERS_REACH: i32 = 0x64000;
pub(super) const OTHERS_HEIGHT: i32 = 0x96000;
pub(super) const PUSH_REACH: i32 = 0x50000;
/// Getting up from a knockdown, in controls.
const GET_UP: i32 = 22;
/// The get-up interval after sliding to a stop from a throw.
const THROW_GET_UP: i32 = 35;
const THROW_STEP: u8 = 4;
/// The falls that cost health, 1,150 units, and that also knock him down, 3,000.
const DAMAGE_FALL: i32 = 0x47E000;
const HARD_FALL: i32 = 0xBB8000;
/// The landing from Luigi's spin, in controls.
const SPIN_LANDING: i32 = 12;
/// Getting up after a slide has stopped, on the seat and on the belly, in controls.
const BUTT_UP: i32 = 20;
const STOMACH_UP: i32 = 18;
/// A slide that has been on the floor is put back on one less than this far below, in fx32.
pub(super) const SLIDE_HOLD: i32 = 0x28000;
/// A crouch this high above the floor becomes a fall.
const CROUCH_FALL: i32 = 0x32000;
/// `HasLowCeiling`: the height above Mario's feet a ceiling keeps him down within.
pub(super) const CEILING: i32 = 0x96000;
/// A slide this high above any floor, this long after leaving it, becomes a fall.
pub(super) const SLIDE_FALL: i32 = 0x1F4000;
const SLIDE_FALL_AFTER: u8 = 30;
/// `St_GroundPound_Main`: the hop before the drop and the pause after it, in controls.
const POUND_HOP: i32 = 12;
const POUND_PAUSE: i32 = 2;
/// How long a landed pound holds him before the pad moves him, and the getting up that follows.
const POUND_HOLD: i32 = 6;
const POUND_UP: i32 = 20;
/// Catching a ledge from above, pulling himself up onto it and jumping onto it, in controls.
const LEDGE_CATCH: i32 = 13;
const LEDGE_CLIMB: i32 = 35;
const LEDGE_JUMP: i32 = 20;
/// The flattest floor normal a ledge may have before he slips off it.
const LEDGE_SLIPS: i32 = 0xDDB;
/// How far back and down `func_ov002_020d0948` puts him when he lets a ledge go.
const LEDGE_BACK: i32 = 0x40;
const LEDGE_DOWN: i32 = -0x64000;
/// `data_ov002_02109dbc`: the controls after each punch and the kick before the next may start.
const PUNCH_WAIT: [i32; 3] = [6, 9, 15];
/// How long the two punches last from the control after the button, in controls.
const PUNCH_LASTS: [i32; 2] = [10, 18];
/// The controls for which he stands out a landed kick, and the sweep of a crouching kick.
const KICK_REST: i32 = 16;
const SWEEP_LASTS: i32 = 25;
/// The sliding kick once it has stopped: what is left of the kick, and getting up from it.
const SLIDE_KICK: i32 = 11;
const SLIDE_KICK_UP: i32 = 16;
/// A sliding kick this high above any floor, 30 controls after leaving it, becomes a fall.
const SLIDE_KICK_FALL: i32 = 0x64000;
/// The fastest a dive and a sliding kick start, and what they add to his speed.
const DIVE_SPEED: i32 = 0x28000;
const DIVE_GAIN: i32 = 0xF000;
/// Yoshi's tongue, from the button until he moves again, in controls.
const TONGUE_LASTS: i32 = 22;
/// It stops at a wall and is back after so many.
const TONGUE_BACK: i32 = 11;
/// The controls into the punches, the kick and the sweep at which they strike a wall ahead
/// (`data_ov002_0210a5cc`), and the speed it throws him back with.
const STRIKES: [i32; 3] = [5, 6, 2];
const SWEEP_STRIKES: i32 = 4;
const THROWN_BACK: i32 = 0xA000;
/// How far away a wall stops the tongue on each of its first controls, in the game's units. Measured: walls up to 115
/// stop it on the second, 150 to 220 on the fourth and 245 on the sixth, and none beyond.
const TONGUE_REACH: [f32; 6] = [0.0, 130.0, 130.0, 230.0, 230.0, 260.0];
/// A resting wall this close along the slope's pull stops the pull, in fx32.
const PULL_REACH: i32 = 0x46000;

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
    BurnFire,
    ButtSlide,
    StomachSlide,
    SlideKickRecover,
    SlopeJump,
    /// Luigi's slow spinning fall after a back flip.
    Spin,
    GroundPound,
    /// Hanging from a ledge, whose top his position is on, and getting up onto it.
    LedgeHang,
    LedgeClimb,
    /// Holding on to a pole.
    Climb,
    /// The two punches and the kick.
    PunchKick,
    /// The kick out of a crouch, and the one out of a crouch at speed.
    SweepKick,
    SlideKick,
    Dive,
    /// Yoshi puts out his tongue.
    Tongue,
    /// Under water, and the jump out of it.
    Swim,
    WaterJump,
    /// Metal Mario walks on the ground under water, and sinks or jumps there.
    MetalGround,
    MetalWater,
    /// Flying with the wings and floating as a balloon.
    Fly,
    Balloon,
    /// On his hands on top of a pole, and the jump off it.
    Handstand,
    HandstandJump,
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
                | Action::SlideKickRecover
                | Action::SlopeJump
                | Action::Spin
                | Action::WaterJump
                | Action::Fly
                | Action::Balloon
                | Action::HandstandJump
        )
    }

    pub(super) fn slides(self) -> bool {
        matches!(self, Action::ButtSlide | Action::StomachSlide)
    }

    /// Lying, crouched or sliding: what touches him finds him low.
    pub(super) fn low(self) -> bool {
        self.slides()
            || matches!(
                self,
                Action::Crouch
                    | Action::Crawl
                    | Action::Dive
                    | Action::SweepKick
                    | Action::SlideKick
            )
    }

    fn attacks(self) -> bool {
        matches!(
            self,
            Action::PunchKick
                | Action::SweepKick
                | Action::SlideKick
                | Action::Dive
                | Action::Tongue
        )
    }

    /// `mIsInAirState`, which the jumps and falls set: only they meet ceilings and catch ledges.
    fn in_air_state(self) -> bool {
        self.flies() && self != Action::WallSlide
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
    Spin,
}

impl Landing {
    fn controls(self) -> i32 {
        match self {
            // The landing of a third jump was not recorded: it takes the others' length.
            Landing::Jump | Landing::Double | Landing::Triple => 17,
            Landing::Long | Landing::GetUp | Landing::Side => 10,
            Landing::Back => 28,
            Landing::Fall => 16,
            Landing::Spin => SPIN_LANDING,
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
    pub attack: bool,
    /// What `strikes` asked for stands ahead.
    pub struck: bool,
    pub around: special::Around,
    /// The wanted heading.
    pub wanted: i32,
    pub floor: Floor,
    /// A ceiling within `CEILING` above him.
    pub low_ceiling: bool,
    /// The last collision met a ceiling.
    pub ceiling: bool,
    pub grounded: bool,
    /// Off the floor and at least `FALL_HEIGHT` above whatever is under him.
    pub high: bool,
    /// How far ahead along the facing a wall stands, in fx32; `i32::MAX` where none does.
    pub ahead: i32,
    /// The game's own collision moved him: `rise` is what it left.
    pub own_rise: bool,
    /// What surrounds the ledge he hangs from.
    pub ledge: Ledge,
    /// The pad's sideways and upward parts, in fx32, as a pole takes them.
    pub pad: [i32; 2],
}

/// What `St_LedgeHang_Main` finds around the ledge.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Ledge {
    /// Something behind him keeps him from climbing (`func_ov002_020cfaf0`).
    pub blocked: bool,
    /// Something makes him climb (`func_ov002_020cfea4`) or drop (`func_ov002_020cfbdc`).
    pub climbs: bool,
    pub drops: bool,
}

/// The floor a collision found under Mario.
#[derive(Clone, Copy, Debug)]
pub(super) struct Floor {
    /// Its normal, in fx32.
    pub normal: [i32; 3],
    /// `CLPS::GetFloorClass`, 0 to 5.
    pub class: u8,
    /// Whether it holds him, and how far below him it is, in fx32.
    pub contact: bool,
    pub drop: i32,
    /// What following it added to the fall it leaves him with, in fx32.
    pub follow: i32,
}

impl Default for Floor {
    /// Level ground on which nothing slides.
    fn default() -> Self {
        Self {
            normal: [0, ONE, 0],
            class: 2,
            contact: true,
            drop: 0,
            follow: 0,
        }
    }
}

/// What the collision at the end of a control met of a wall.
#[derive(Clone, Copy, Debug)]
pub(super) struct Wall {
    /// The heading of the wall's normal.
    pub angle: i32,
    /// How far Mario's centre is from the wall along it, at the heights a slide and a push look at.
    pub slide_gap: i32,
    pub push_gap: i32,
    /// Only an upright wall gets an answer (`func_ov002_020c2138`).
    pub upright: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Mario {
    /// Whose factors and rules the movement takes; the name is the state machine's.
    pub character: Character,
    pub action: Action,
    /// The direction of movement and the facing.
    pub heading: i32,
    pub face: i32,
    /// Forward speed along the heading and vertical speed.
    pub speed: i32,
    pub rise: i32,
    gravity: i32,
    /// The fastest this fall may get.
    terminal: i32,
    /// The last collision met a ceiling.
    ceiling: bool,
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
    attack_held: bool,
    /// The attack button went down on this control.
    attacked: bool,
    /// Which punch it is, 2 being the kick, and the controls before the next (`mPunchKickCooldown`).
    punch: u8,
    cooldown: i32,
    /// How long he still stands out a kick that landed.
    rest: i32,
    /// The nose up or down in the water and the air, and how fast it turns (`mPrevAngle.x`, `mAngleXSpeed`).
    pitch: i32,
    pitch_rate: i32,
    around_him: special::Around,
    /// Controls without air, and the health the surface gave back.
    breath: i32,
    pub healed: u32,
    /// The balloon is over.
    pub deflates: bool,
    /// An attack that began in the air of a jump or fall, which still meets ceilings and catches ledges.
    sprung: bool,
    step: u8,
    crouch_timer: i32,
    /// The wall the last collision met, and what the last control held.
    wall: Option<i32>,
    pub(super) wanted: i32,
    pushing: bool,
    ahead: i32,
    /// A jump that left facing a close wall does not slide down it.
    no_slide: bool,
    /// The heading a quick wall jump leaves from: the approach mirrored in the wall.
    reflected: i32,
    /// How far a knockdown has got, and the vertical speed its last control saw.
    phase: u8,
    prev_rise: i32,
    /// How far the wall is, where a push and a slope's pull look at it.
    wall_gap: i32,
    floor: Floor,
    /// The controls a walk started from standing leaves a class 0 slope without pull.
    walk_timer: i32,
    /// The controls after catching a ledge on which what he touches does not count.
    wait: i32,
    /// A slide's bounce in the air, its getting up once stopped, or the flutter Yoshi has left in a jump.
    work: bool,
    /// A slide has been on the floor.
    on_floor: bool,
    /// How far this control puts Mario down onto the floor before he moves, in fx32.
    pub snap: i32,
    /// What this control moves him by before anything else, in fx32: the drop from a ledge.
    pub shift: [i32; 3],
    low_ceiling: bool,
    /// On a pole: how far up it he is, how high it goes and how fast he turns about it.
    pub height: i32,
    pub pole_height: i32,
    /// Which way he faced as this control found him on the pole: Wario hangs out behind it.
    pub grip: Option<i32>,
    spin: i32,
    /// The controls after leaving a pole on which he takes no other (`mClimbCooldown`).
    let_go: i32,
    /// How high his feet are, and the highest they have been since he left the floor (`mPeakY`), in fx32.
    pub place: i32,
    pub peak: i32,
    /// The health a fall has just cost him.
    pub hurt: u32,
    /// What Luigi's and Yoshi's legs do in a jump; the pose of a fall ends the combo.
    legs: Legs,
}

impl Default for Mario {
    fn default() -> Self {
        Self {
            character: Character::Mario,
            action: Action::Wait,
            heading: 0,
            face: 0,
            speed: 0,
            rise: GROUND_FALL,
            gravity: GRAVITY,
            terminal: TERMINAL,
            ceiling: false,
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
            attack_held: false,
            attacked: false,
            punch: 0,
            cooldown: 0,
            rest: 0,
            grip: None,
            pitch: 0,
            pitch_rate: 0,
            around_him: special::Around::default(),
            breath: 0,
            healed: 0,
            deflates: false,
            sprung: false,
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
            wall_gap: i32::MAX,
            floor: Floor::default(),
            walk_timer: 0,
            wait: 0,
            work: false,
            on_floor: false,
            snap: 0,
            shift: [0; 3],
            low_ceiling: false,
            height: 0,
            pole_height: 0,
            spin: 0,
            place: 0,
            peak: 0,
            hurt: 0,
            legs: Legs::Still,
            let_go: 0,
        }
    }
}

/// The movement fields of the running game's player, in its own units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Player {
    pub action: i32,
    pub heading: i32,
    pub face: i32,
    pub speed: i32,
    pub rise: i32,
    pub gravity: i32,
    pub terminal: i32,
    pub timer: i32,
    pub stage: i32,
    pub combo: i32,
    pub crouch_timer: i32,
    pub walk_timer: i32,
    pub airborne: bool,
    pub no_slide: bool,
    pub hidden: Option<Hidden>,
}

/// What a control's own numbers do not show.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hidden {
    /// `mTurnRamp`, `mStateStep`, `mStateWork` and `mStatePhase`.
    pub ramp: i32,
    pub step: i32,
    pub work: i32,
    pub phase: i32,
    /// `mPeakY` and `mPrevVertSpeed`.
    pub peak: i32,
    pub prev_rise: i32,
    pub animation: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Legs {
    Still,
    Kicking,
    Falling,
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

pub(super) fn fixed_heading(yaw: i32) -> glam::Vec3 {
    glam::Vec3::new(sine(yaw) as f32, 0.0, cosine(yaw) as f32) / 4096.0
}

pub(super) fn bearing_to(offset: glam::Vec3, unit: f32) -> i32 {
    let offset = offset * (4096.0 / unit);
    atan2(offset.x.round() as i32, offset.z.round() as i32)
}

/// `cstd::atan2`: the octant looked up in Mario 64's `gArctanTable` at the rounded fx32 ratio.
pub(super) fn atan2(y: i32, x: i32) -> i32 {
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

/// `ApproachLinear` for angles.
fn approach_linear_angle(current: i32, target: i32, step: i32) -> i32 {
    let difference = s16(target - current);
    if difference.abs() <= step {
        s16(target)
    } else {
        s16(current + step * difference.signum())
    }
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
pub(super) fn approach_turn(value: i32, target: i32, step: i32) -> i32 {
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

/// `func_ov002_020f030c`: what a slide keeps of the speed.
fn slide_keeps(floor_class: u8) -> i32 {
    match floor_class {
        3 => 0xF5C,
        4 | 5 => 0xFAE,
        _ => 0xEB8,
    }
}

/// `func_ov002_020f02c8`: what the slope adds to a slide.
fn slide_pull(floor_class: u8) -> i32 {
    match floor_class {
        0 => 0x7000,
        3 => 0x8000,
        4 | 5 => 0xA000,
        _ => 0x5000,
    }
}

/// `func_ov002_020f035c`: the flattest floor normal that still counts as a slope.
fn slope_limit(floor_class: u8) -> i32 {
    match floor_class {
        0 => 0xF74,
        3 => 0xFC1,
        4 => 0xFF0,
        5 => 0xFFF,
        _ => 0xF08,
    }
}

/// `FloorIsSlippery`: the flattest floor normal that slides Mario.
fn slippery_limit(floor_class: u8) -> i32 {
    match floor_class {
        0 => 0xC9B,
        3 => 0xF04,
        4 => 0xFC1,
        5 => 0xFFF,
        _ => 0,
    }
}

/// `ApplySlopeAccel`: what a walk gains or loses on a slope.
fn slope_accel(floor_class: u8) -> i32 {
    match floor_class {
        0 => 0x1B33,
        3 => 0x2B33,
        4 | 5 => 0x54CC,
        _ => 0,
    }
}

/// `TrySteepJump`: the flattest floor normal that cuts a jump facing up it short.
fn steep_limit(floor_class: u8) -> i32 {
    match floor_class {
        3 => 0xF04,
        4 | 5 => 0xF74,
        _ => 0xDDB,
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

impl Mario {
    /// `UpdateWalkingSpeed` for a stick short of its end.
    fn stick_speed(&self, magnitude: i32) -> i32 {
        if magnitude <= STICK_LOW {
            0
        } else if magnitude <= STICK_MIDDLE {
            ((((magnitude * 0x24) >> 12) - 0xA) << 15) / (0x15 - 0xA)
        } else {
            fx_mul(self.scaled(0x28000), magnitude).max(self.scaled(0xA000))
        }
    }

    /// Takes Mario over in the middle of whatever he was doing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resume(
        character: Character,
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
            character,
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

    /// The launch installed by `func_ov002_020db674` before the next movement update.
    pub(super) fn thrown(character: Character, facing: i32) -> Self {
        Self {
            character,
            action: Action::Hurt,
            heading: s16(facing + 0x8000),
            face: facing,
            speed: 0x28000,
            rise: 0x70000,
            airborne: true,
            step: THROW_STEP,
            ..Self::default()
        }
    }

    pub(super) fn is_thrown(&self) -> bool {
        self.action == Action::Hurt && self.step == THROW_STEP
    }

    pub(super) fn burned(character: Character, facing: i32, planted: bool) -> Self {
        Self {
            character,
            action: Action::BurnFire,
            heading: facing,
            face: facing,
            timer: 81,
            rise: if planted { GROUND_FALL } else { 0x1e000 },
            airborne: !planted,
            ..Self::default()
        }
    }

    pub(super) fn fire_damage_due(&self) -> bool {
        self.action == Action::BurnFire && matches!(self.timer, 80 | 50 | 20)
    }

    pub(super) fn burn_status(&self) -> Option<(i32, i32, u8)> {
        (self.action == Action::BurnFire).then_some((self.timer, self.age, self.step))
    }

    /// One 30 Hz control. `rise` is left at the vertical speed this control moves with.
    pub(super) fn control(&mut self, input: Input) {
        let jumped = input.jump && !self.jump_held;
        self.jump_held = input.jump;
        let crouched = input.crouch && !self.crouch_held;
        self.crouch_held = input.crouch;
        self.attacked = input.attack && !self.attack_held;
        self.attack_held = input.attack;
        self.sprung &= !input.grounded;
        self.wanted = input.wanted;
        self.pushing = input.pad();
        self.ahead = input.ahead;
        self.floor = input.floor;
        self.low_ceiling = input.low_ceiling;
        self.ceiling = input.ceiling;
        self.snap = 0;
        self.shift = [0; 3];
        self.airborne = !input.grounded;
        self.around_him = input.around;
        if input.grounded && !input.own_rise {
            // The game's collision leaves him falling as fast again as the floor led him down.
            self.rise = GROUND_FALL + input.floor.follow;
        }
        self.timer = (self.timer - 1).max(0);
        self.grace = (self.grace - 1).max(0);
        self.let_go = (self.let_go - 1).max(0);
        self.combo = (self.combo - 1).max(0);
        self.crouch_timer = (self.crouch_timer - 1).max(0);
        self.walk_timer = (self.walk_timer - 1).max(0);
        self.cooldown = (self.cooldown - 1).max(0);
        self.enters_water();
        if input.around.balloon && self.action != Action::Balloon && !self.action.submerged() {
            self.inflate();
        }
        match self.action {
            Action::Climb => self.on_pole(jumped, crouched, input),
            Action::Wait => {
                if self.slippery() {
                    self.begin_sliding(3);
                } else {
                    if input.pad() && input.magnitude < STICK_LOW {
                        self.heading = input.wanted;
                        self.face = input.wanted;
                    }
                    // `func_ov002_020d22ec`: he sets off before the buttons count, so a jump pressed with the
                    // stick on the same control is lost.
                    if input.magnitude >= STICK_LOW {
                        self.start_walk(true, input);
                    } else {
                        self.leaves_ground(jumped, input.high, true);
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
            Action::BurnFire => self.burn_fire(jumped, input),
            Action::ButtSlide => self.butt_slide(jumped, input),
            Action::StomachSlide => self.stomach_slide(jumped, input),
            Action::SlopeJump => self.slope_jump(input),
            Action::Spin => self.spin(input),
            Action::GroundPound => self.ground_pound(jumped, input),
            Action::LedgeHang => self.ledge_hang(jumped, crouched, input),
            Action::LedgeClimb => self.ledge_climb(input),
            Action::PunchKick => self.punch_kick(input),
            Action::SweepKick => self.sweep_kick(jumped, input),
            Action::SlideKick => self.slide_kick(jumped, input),
            Action::Dive => self.stomach_slide(jumped, input),
            Action::Tongue => self.tongue(input),
            Action::Swim => self.swim(jumped, &input),
            Action::MetalGround => self.metal_ground(jumped, &input),
            Action::MetalWater => self.metal_water(&input),
            Action::Fly => self.wing_flight(crouched, &input),
            Action::Balloon => self.float(jumped, crouched, &input),
            Action::Handstand => self.handstand(jumped, &input),
            _ => self.fly(jumped, crouched, input),
        }
        if !self.airborne || self.peak < self.place {
            self.peak = self.place;
        }
        self.rise = (self.rise + self.gravity).max(self.terminal);
    }

    fn change(&mut self, action: Action, timer: i32) {
        self.sprung = action.attacks() && self.in_air_state();
        self.action = action;
        self.timer = timer;
        self.gravity = GRAVITY;
        self.terminal = TERMINAL;
        self.no_slide = false;
        if matches!(action, Action::Fall | Action::Walk) {
            self.peak = self.place;
        }
    }

    /// `CheckFallDamage`: a long fall costs him health, and one longer still knocks him down.
    fn check_fall(&mut self) {
        let fallen = self.peak - self.place;
        self.peak = self.place;
        if fallen > HARD_FALL {
            self.hurt = 4;
            self.change(Action::Hurt, 0);
            self.step = 2;
            self.phase = 0;
            self.age = 0;
            self.prev_rise = self.rise;
        } else if fallen > DAMAGE_FALL && !self.slippery() {
            self.hurt = 2;
            self.rise = 0;
        }
    }

    /// `ScaleByCharFactor`.
    fn scaled(&self, speed: i32) -> i32 {
        fx_mul(speed, SPEED_FACTOR[self.character as usize])
    }

    /// `SetVertSpeedByCharFactor`.
    fn launch(&self, speed: i32) -> i32 {
        fx_mul(speed, JUMP_FACTOR[self.character as usize])
    }

    /// `func_ov002_020bf27c`: what Yoshi and Luigi make of a gravity.
    fn character_gravity(&self, gravity: i32) -> i32 {
        match self.character {
            Character::Yoshi => gravity * 90 / 100,
            Character::Luigi => gravity >> 2,
            _ => gravity,
        }
    }

    /// `func_ov002_020c031c`: a crawl takes a class 0 floor for a class 2 one.
    fn slope_class(&self) -> u8 {
        if self.action == Action::Crawl && self.floor.normal[1] > 0x800 && self.floor.class == 0 {
            2
        } else {
            self.floor.class
        }
    }

    /// The heading down the floor.
    fn downhill(&self) -> i32 {
        atan2(self.floor.normal[0], self.floor.normal[2])
    }

    fn faces_downhill(&self) -> bool {
        angle_difference(self.downhill(), self.face) <= 0x4000
    }

    /// `FloorIsSlippery`, the state flag the collision leaves.
    fn slippery(&self) -> bool {
        self.floor.contact
            && self.floor.drop.abs() < 0x50000
            && self.floor.normal[1] <= slippery_limit(self.slope_class())
    }

    fn should_slide(&self) -> bool {
        self.slippery() && (self.slope_class() == 5 || self.speed < 0 || self.faces_downhill())
    }

    /// `BeginSliding`: on the seat going down it, else on the belly.
    fn begin_sliding(&mut self, how: u8) {
        if self.action.slides() {
            return;
        }
        let seat = if how == 3 {
            angle_difference(self.downhill(), self.face) < 0x4000
        } else {
            how & 1 != 0
        };
        if seat {
            self.change(Action::ButtSlide, 6);
        } else {
            self.change(Action::StomachSlide, 0);
        }
        self.step = 0;
        self.phase = 0;
        self.age = 0;
        self.work = false;
        self.on_floor = false;
        self.prev_rise = self.rise;
    }

    /// `UpdateGroundSpeed`: towards the target, and then the slope's pull.
    fn ground_speed(&mut self, target: i32, rate: i32) {
        self.speed = approach(self.speed, target, rate);
        if target != 0 || self.slippery() {
            self.slope_pulls();
        }
    }

    /// `ApplySlopeAccel`.
    fn slope_pulls(&mut self) {
        if self.walk_timer > 0 && self.floor.class == 0 {
            return;
        }
        let class = self.slope_class();
        if self.floor.normal[1] > slope_limit(class) {
            return;
        }
        let factor = (self.speed - 0x13000).clamp(ONE, 0x1800);
        let level = length(self.floor.normal[0], self.floor.normal[2]);
        let gain = fx_mul(fx_mul(slope_accel(class), factor), level);
        if angle_difference(self.downhill(), self.heading) < 0x4000 {
            self.speed += gain;
        } else {
            self.speed -= gain;
        }
    }

    /// `CheckGroundCancels`: sliding, crouching, jumping and falling come before the walk.
    fn leaves_ground(&mut self, jumped: bool, high: bool, standing: bool) -> bool {
        if self.should_slide() {
            self.begin_sliding(3);
        } else if self.attacked {
            self.attack();
        } else if self.crouch_held && !matches!(self.action, Action::Crawl | Action::GroundPound) {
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

    /// `BeginAttack`: fast enough he dives, and else he punches, or kicks in the air.
    fn attack(&mut self) {
        if self.character == Character::Yoshi {
            self.put_out_tongue();
            return;
        }
        let dives = self.speed >= self.scaled(0x20000)
            || self.action == Action::SideFlip
            || self.action == Action::Jump && self.stage == 2;
        if dives && !self.jump_held {
            self.speed = self.speed.max(self.scaled(0x24000));
            self.dive();
        } else {
            self.punch = if self.airborne { 2 } else { 0 };
            self.change(Action::PunchKick, 0);
            self.start_punch();
        }
    }

    /// `St_PunchKick_Init`.
    fn start_punch(&mut self) {
        self.peak = self.place;
        self.timer = 2;
        self.phase = 0;
    }

    /// `St_PunchKick_Main`.
    fn punch_kick(&mut self, input: Input) {
        if self.timer == 1 {
            // `StartPunchKickStep`: with jump held it is the kick at once.
            if self.jump_held {
                self.punch = 2;
            }
            self.age = 0;
            self.cooldown = PUNCH_WAIT[usize::from(self.punch)];
            if self.punch == 2 {
                (self.rise, self.gravity) = if self.jump_held || self.airborne {
                    (0x20000, GRAVITY)
                } else {
                    (0xC000, -0x1800)
                };
                self.airborne = true;
            }
        }
        if self.timer > 0 {
            return;
        }
        if self.cooldown == 0 && self.attacked && self.punch < 2 {
            self.punch += 1;
            self.start_punch();
            return;
        }
        self.age += 1;
        self.strike(input);
        if self.airborne {
            return;
        }
        let kick = self.punch == 2;
        if kick && self.phase == 0 {
            self.phase = 1;
            // A long fall costs health here without knocking him down: the walk that follows takes the fall's place.
            self.check_fall();
        }
        self.speed = approach(self.speed, 0, 0x800);
        if self.should_slide() {
            self.begin_sliding(3);
        } else if kick || self.age >= PUNCH_LASTS[usize::from(self.punch)] {
            self.start_walk(false, input);
            self.cooldown = 16;
            if !kick || self.heading != self.face {
                self.speed = 0;
                self.heading = self.face;
            }
            if kick && input.magnitude == 0 {
                self.speed = 0;
                self.rest = KICK_REST;
            }
        }
    }

    /// What this control's attack could strike ahead: how far it reaches, in the game's units, and whether it is the
    /// tongue. Asked before `control`.
    pub(super) fn strikes(&self) -> Option<(f32, bool)> {
        let wario = self.character == Character::Wario;
        let reach = if wario { 130.0 } else { 150.0 };
        match self.action {
            Action::PunchKick
                if self.timer == 0 && self.age + 1 == STRIKES[usize::from(self.punch)] =>
            {
                let punch = self.punch < 2 && !wario;
                Some((if punch { 100.0 } else { reach }, false))
            }
            Action::SweepKick if self.age + 1 == SWEEP_STRIKES => Some((reach, false)),
            Action::Tongue if self.phase == 0 => TONGUE_REACH
                .get(self.age as usize)
                .map(|&reach| (reach, true)),
            _ => None,
        }
    }

    fn strike(&mut self, input: Input) {
        if input.struck {
            self.speed = THROWN_BACK;
            self.heading = s16(self.face + 0x8000);
        }
    }

    /// `TryCrouchAttack`.
    fn crouch_attack(&mut self) -> bool {
        if !self.attacked {
            return false;
        }
        if self.speed >= self.scaled(0xA000) {
            self.change(Action::SlideKick, 0);
            self.rise = 0x14000;
            self.speed = (self.speed + DIVE_GAIN).min(DIVE_SPEED);
            self.airborne = true;
            self.work = false;
            self.on_floor = false;
            self.phase = 0;
        } else {
            self.change(Action::SweepKick, 0);
            self.speed = 0;
        }
        // `mStateStep` stays what it was in the crouch.
        self.age = 0;
        true
    }

    /// The crouch the two low kicks end in, already down.
    fn back_to_crouch(&mut self, jumped: bool) {
        self.change(Action::Crouch, 30);
        self.step = 1;
        self.age = 0;
        self.crouch_jump(jumped);
    }

    /// `St_SweepKick_Main`.
    fn sweep_kick(&mut self, jumped: bool, input: Input) {
        self.age += 1;
        if jumped {
            self.jump();
        }
        self.strike(input);
        if jumped {
            return;
        }
        if self.age >= SWEEP_LASTS {
            self.back_to_crouch(false);
        }
    }

    /// `St_SlideKick_Main`.
    fn slide_kick(&mut self, jumped: bool, input: Input) {
        if !self.airborne {
            self.on_floor = true;
            self.slide(input, 0x4000);
            self.deflect();
        }
        self.age += 1;
        if self.speed == 0 {
            if self.phase == 0 {
                if self.age >= SLIDE_KICK {
                    self.phase = 1;
                    self.age = 0;
                }
            } else if self.age >= SLIDE_KICK_UP {
                self.heading = self.face;
                self.back_to_crouch(jumped);
                return;
            }
        } else if self.close_to_floor() {
            if !self.work && self.prev_rise < 0 && !self.slippery() {
                // It bounces once.
                self.rise = (-self.prev_rise).min(0x14000);
                self.work = true;
            }
            if jumped || self.attacked {
                self.recover();
                return;
            }
            self.step = 0;
        } else {
            self.step = self.step.saturating_add(1);
            if self.step > SLIDE_FALL_AFTER && self.floor.drop > SLIDE_KICK_FALL {
                self.change(Action::Fall, 0);
                return;
            }
        }
        self.prev_rise = self.rise;
    }

    /// `St_SlideKickRecover_Init`.
    fn recover(&mut self) {
        self.take_off(Action::SlideKickRecover, 0x20000);
        self.stage = 0;
    }

    /// `St_Dive_Init`. What follows is `St_StomachSlide_Main`, which a dive shares.
    fn dive(&mut self) {
        self.change(Action::Dive, 0);
        self.rise = 0x1E000;
        self.speed = (self.speed + DIVE_GAIN).min(DIVE_SPEED);
        self.airborne = true;
        self.step = 0;
        self.phase = 0;
        self.age = 0;
        self.work = false;
        self.on_floor = false;
    }

    /// `St_YoshiPower_Init` with nothing in his mouth and no eggs.
    fn put_out_tongue(&mut self) {
        self.change(Action::Tongue, 0);
        self.no_slide = true;
        self.speed = self.speed.min(0x1C000);
        self.age = 0;
        self.phase = 0;
    }

    fn tongue(&mut self, input: Input) {
        if !self.airborne {
            self.speed = approach(self.speed, 0, 0x1000);
        }
        self.age += 1;
        if input.struck {
            self.phase = 1;
            self.age = TONGUE_LASTS - TONGUE_BACK;
        }
        if self.age >= TONGUE_LASTS {
            if self.airborne {
                self.change(Action::Fall, 0);
                self.stage = 0;
            } else {
                self.start_walk(false, input);
            }
        }
    }

    /// The attack button in the air (`CheckAirCancels`).
    fn air_attack(&mut self) -> bool {
        if !self.attacked {
            return false;
        }
        match self.action {
            Action::Jump if self.stage != 2 => self.attack(),
            Action::Jump | Action::SideFlip | Action::WallJump => {
                if self.action == Action::SideFlip {
                    self.face = s16(self.face + 0x8000);
                }
                self.heading = self.face;
                if self.character == Character::Yoshi {
                    self.put_out_tongue();
                } else {
                    self.dive();
                }
            }
            _ => return false,
        }
        true
    }

    /// `St_Crouch_Main`, with nothing low overhead.
    fn crouching(&mut self, jumped: bool, input: Input) {
        if self.airborne && self.floor.drop >= CROUCH_FALL {
            self.change(Action::Fall, 0);
            self.stage = 0;
            return;
        }
        self.age += 1;
        match self.step {
            0 => {
                if self.age >= CROUCH_DOWN {
                    self.step = 1;
                }
                if !self.crouch_attack() {
                    self.crouch_jump(jumped);
                }
            }
            1 => {
                if self.crouch_held || self.speed != 0 || self.low_ceiling {
                    if self.speed != 0 {
                        if !self.airborne {
                            self.slide(input, 0x4000);
                        }
                        self.deflect();
                    } else if input.magnitude >= CRAWL_PUSH {
                        self.change(Action::Crawl, 0);
                        self.step = 3;
                        self.age = 0;
                        return;
                    }
                    if self.slippery() {
                        self.begin_sliding(1);
                        return;
                    }
                } else {
                    self.step = 2;
                    self.age = 0;
                }
                if !self.crouch_attack() {
                    self.crouch_jump(jumped);
                }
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

    /// `St_Crawl_Main`: down on all fours (step 3), along (4) and up into the crouch again (5).
    fn crawling(&mut self, jumped: bool, input: Input) {
        self.age += 1;
        let (mut target, mut rate) = (0, 0);
        match self.step {
            3 => {
                if self.age >= CRAWL_DOWN {
                    self.step = 4;
                }
            }
            4 if (self.crouch_held || self.low_ceiling) && input.magnitude >= CRAWL_PUSH => {
                if !self.leaves_ground(jumped, input.high, false) {
                    self.heading = approach_angle(self.heading, input.wanted, 0x10, 0x2000, 0x100);
                    self.face = self.heading;
                    target = fx_mul(self.scaled(0x8000), input.magnitude).max(self.scaled(0x1000));
                    rate = 0x1000;
                } else {
                    return;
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
        self.ground_speed(target, rate);
    }

    /// `func_ov002_020c06fc`: the speed and the slope's pull together, turned a little towards the pad. A slide
    /// slower than `least` on a floor that is no slope stops.
    fn slide(&mut self, input: Input, least: i32) {
        if self.floor.normal[1] == 0 && self.speed == 0 {
            return;
        }
        let (along, side) = if input.magnitude >= 0x200 {
            let turn = s16(input.wanted - self.heading);
            (cosine(turn), sine(turn))
        } else {
            (0, 0)
        };
        let class = self.slope_class();
        let keeps = slide_keeps(class) + fx_mul(input.magnitude, fx_mul(along, 0x52));
        let (down, level) = (
            self.downhill(),
            length(self.floor.normal[0], self.floor.normal[2]),
        );
        let mut pull_x = fx_mul(fx_mul(slide_pull(class), sine(down)), level);
        let mut pull_z = fx_mul(fx_mul(slide_pull(class), cosine(down)), level);
        if let Some(wall) = self.wall {
            if !self.slippery()
                && self.speed <= 0x10000
                && reaches(atan2(pull_x, pull_z), wall, self.wall_gap, PULL_REACH)
            {
                pull_x = 0;
                pull_z = 0;
            }
        }
        let x = fx_mul(fx_mul(self.speed, sine(self.heading)) + pull_x, keeps);
        let z = fx_mul(fx_mul(self.speed, cosine(self.heading)) + pull_z, keeps);
        self.speed = length(x, z).min(0x64000);
        self.heading = s16(atan2(x, z) + (((side << 8) + 0x800) >> 12));
        self.lean();
        if self.speed.abs() < least && self.floor.normal[1] > slope_limit(self.slope_class()) {
            self.speed = 0;
        }
    }

    /// A sliding Mario faces along his slide, or back along it.
    fn lean(&mut self) {
        let mut target = self.heading;
        if angle_difference(target, self.face) >= 0x4000 {
            target = s16(target + 0x8000);
        }
        self.face = approach_angle(self.face, target, 8, 0x4000, 0x10);
    }

    /// `DeflectSlideOffWall`: on a slippery floor a slide bounces off the wall it runs into.
    fn deflect(&mut self) {
        let Some(wall) = self.wall else {
            return;
        };
        if angle_difference(wall, self.heading) >= 0x6000 && self.slippery() {
            self.speed = fx_mul(self.speed, 0xE66).max(0x4000);
            self.heading = s16(wall - s16(self.heading - wall) + 0x8000);
        }
    }

    /// `func_ov002_020dc560`: steering a slide that has left the floor.
    fn air_slide(&mut self, input: Input) {
        self.speed = approach(self.speed, 0, 0x599);
        if input.pad() {
            let off = s16(input.wanted - self.heading);
            let step = fx_mul(fx_mul(cosine(off), 0x1800), input.magnitude);
            self.speed = approach(self.speed, 0x30000, step);
            self.heading = s16(self.heading + fx_mul(fx_mul(sine(off), 0x200), input.magnitude));
        }
        self.lean();
        if self.speed > 0x30000 {
            self.speed -= 0x1000;
        }
        if self.speed < -16 {
            self.speed += 0x2000;
        }
    }

    /// `func_ov002_020c0688`.
    fn close_to_floor(&mut self) -> bool {
        if !self.airborne {
            return true;
        }
        if self.on_floor && self.floor.drop < SLIDE_HOLD {
            self.snap = self.floor.drop;
            self.floor.drop = 0;
            return true;
        }
        false
    }

    /// `St_ButtSlide_Main`: sliding (phase 0), off the floor (1) and getting up (2).
    fn butt_slide(&mut self, jumped: bool, input: Input) {
        match self.phase {
            0 => {
                if !self.airborne {
                    self.on_floor = true;
                    self.slide(input, 0x4000);
                    self.deflect();
                }
                if self.speed == 0 {
                    self.phase = 2;
                    self.work = false;
                } else if !self.close_to_floor() {
                    self.step = 0;
                    self.phase = 1;
                    self.work = false;
                    self.airborne = true;
                } else if jumped && self.timer == 0 {
                    self.stage = 0;
                    self.jump();
                    return;
                }
            }
            1 => {
                let landed = !self.airborne;
                if landed && !self.work && self.floor.normal[1] >= 0xFC1 {
                    // It bounces once off level ground.
                    self.rise = -self.prev_rise / 2;
                    self.work = true;
                } else if landed {
                    self.phase = 0;
                    self.rise = 0;
                } else {
                    self.air_slide(input);
                }
                if !landed || self.phase == 1 {
                    self.step = self.step.saturating_add(1);
                    if self.step > SLIDE_FALL_AFTER && self.floor.drop > SLIDE_FALL {
                        self.change(Action::Fall, 0);
                        return;
                    }
                }
            }
            _ if !self.work => {
                self.work = true;
                self.heading = self.face;
                self.age = 0;
            }
            _ => {
                self.age += 1;
                if self.age >= BUTT_UP {
                    self.start_walk(false, input);
                    return;
                }
            }
        }
        self.prev_rise = self.rise;
    }

    /// `St_StomachSlide_Main`, in the same phases.
    fn stomach_slide(&mut self, jumped: bool, input: Input) {
        match self.phase {
            0 => {
                if !self.airborne {
                    self.on_floor = true;
                    self.slide(input, 0x8000);
                    self.deflect();
                    if self.action == Action::Dive && self.slippery() {
                        self.begin_sliding(2);
                    }
                }
                if self.speed == 0 {
                    self.step = 0;
                    self.phase = 2;
                } else if !self.close_to_floor() {
                    if self.action == Action::StomachSlide {
                        self.phase = 1;
                        self.step = 0;
                        self.airborne = true;
                    }
                } else if (jumped || self.attacked) && !self.slippery() {
                    self.recover();
                }
            }
            1 => {
                if !self.airborne {
                    self.phase = 0;
                    self.rise = 0;
                    self.step = 0;
                    return;
                }
                self.air_slide(input);
                self.step = self.step.saturating_add(1);
                if self.step > SLIDE_FALL_AFTER && self.floor.drop > SLIDE_FALL {
                    self.change(Action::Fall, 0);
                }
            }
            _ if self.step == 0 => {
                self.step = 1;
                self.heading = self.face;
                self.age = 0;
            }
            _ => {
                self.age += 1;
                if self.age >= STOMACH_UP {
                    self.start_walk(false, input);
                }
            }
        }
    }

    /// `TrySteepJump`: facing up a steep enough floor, a jump becomes `St_SlopeJump_Init`'s short one.
    fn try_steep_jump(&mut self) -> bool {
        if self.faces_downhill() || self.floor.normal[1] > steep_limit(self.slope_class()) {
            return false;
        }
        self.take_off(Action::SlopeJump, 0x2A000);
        self.stage = 0;
        if self.speed > 0 {
            self.speed = fx_mul(self.speed, 0xC00);
        }
        true
    }

    /// `St_SlopeJump_Main`, which lands straight into the walk.
    fn slope_jump(&mut self, input: Input) {
        self.speed = approach(self.speed, 0, 0x800);
        if !self.airborne {
            self.start_walk(false, input);
        }
        if self.attacked {
            self.heading = self.face;
            if self.character == Character::Yoshi {
                self.put_out_tongue();
            } else {
                self.dive();
            }
        }
    }

    fn take_off(&mut self, action: Action, rise: i32) {
        self.change(action, 0);
        self.rise = rise;
        self.airborne = true;
        self.buffered = false;
    }

    fn jump(&mut self) {
        if self.try_steep_jump() {
            return;
        }
        let mut stage = if self.combo > 0 {
            (self.stage + 1) % 3
        } else {
            0
        };
        if stage == 2 && self.around_him.wings {
            self.take_wing();
            return;
        }
        if stage == 2 && self.speed <= self.scaled(0x14000) {
            stage = 0;
        }
        self.take_off(Action::Jump, self.launch(LAUNCH[stage] + (self.speed >> 2)));
        self.stage = stage;
        // Yoshi may flutter once in any jump but the third of the combo.
        self.work = self.character == Character::Yoshi && stage != 2;
        self.legs = Legs::Still;
        self.step = 0;
        self.speed = fx_mul(self.speed.min(self.scaled(0x64000)), 0xCCC);
        if angle_difference(self.heading, self.face) >= 0x4000 {
            self.speed >>= 2;
        }
        if self.ahead <= JUMP_REACH {
            self.speed = 0;
            self.no_slide = true;
        }
    }

    fn long_jump(&mut self) {
        if self.try_steep_jump() {
            return;
        }
        self.take_off(Action::LongJump, 0x1E000);
        self.stage = 0;
        self.gravity = -0x2000;
        self.speed = fx_mul(self.speed, 0x1800).min(0x3C000);
    }

    fn back_flip(&mut self) {
        if self.try_steep_jump() {
            return;
        }
        let rise = if self.character == Character::Luigi {
            0x4C000
        } else {
            0x3E000
        };
        self.take_off(Action::BackFlip, rise);
        self.stage = 0;
        self.speed = 0x10000;
        self.heading = s16(self.face + 0x8000);
    }

    fn side_flip(&mut self, wanted: i32) {
        if self.try_steep_jump() {
            return;
        }
        self.take_off(Action::SideFlip, 0x3E000);
        self.stage = 0;
        self.speed = 0x8000;
        self.heading = wanted;
        self.face = s16(wanted + 0x8000);
    }

    /// `UpdateAirMovement`.
    fn steer(&mut self, input: Input, mut acceleration: i32, deceleration: i32) {
        if self.character == Character::Luigi {
            acceleration <<= 1;
        }
        let target = if input.pad() {
            // Steering into the wall he is against takes the speed down to three units.
            if let Some(wall) = self.wall {
                if angle_difference(s16(wall + 0x8000), self.heading) < 0x2000 {
                    self.speed = self.speed.min(0x3000);
                }
            }
            let mut target = if self.action == Action::LongJump {
                let turn = s16(angle_difference(input.wanted, self.face) + 0x4000);
                fx_mul(self.scaled(0x3C000), sine(turn)).abs().max(0xA000)
            } else {
                fx_mul(self.scaled(0x21000), input.magnitude).max(self.scaled(0xA000))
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

    /// `CheckAirCancels`: whether the crouch button starts a ground pound.
    fn pounds(&mut self, crouched: bool) -> bool {
        if !crouched
            || !matches!(
                self.action,
                Action::Jump
                    | Action::SideFlip
                    | Action::BackFlip
                    | Action::WallJump
                    | Action::Fall
                    | Action::WaterJump
                    | Action::HandstandJump
            )
        {
            return false;
        }
        if self.action == Action::SideFlip {
            self.face = s16(self.face + 0x8000);
        }
        self.pound();
        true
    }

    /// `St_GroundPound_Init`.
    fn pound(&mut self) {
        self.change(Action::GroundPound, 0);
        self.stage = 0;
        self.rise = 0;
        self.speed = 0;
        self.heading = self.face;
        self.step = 2;
        self.age = 0;
    }

    /// `St_GroundPound_Main`: the hop (step 2), the pause (1), the drop and its landing (0) and getting up (3).
    fn ground_pound(&mut self, jumped: bool, input: Input) {
        match self.step {
            2 => {
                self.rise = 0xA000;
                self.age += 1;
                if self.age >= POUND_HOP {
                    self.step = 1;
                    self.age = 0;
                }
            }
            1 => {
                self.rise = 0;
                self.age += 1;
                if self.age >= POUND_PAUSE {
                    self.step = 0;
                    self.rise = -0x32000;
                    self.peak = self.place;
                }
            }
            0 if self.timer > 0 => {
                if self.timer == 1 {
                    self.step = 3;
                    self.age = 0;
                }
                if self.slippery() {
                    self.begin_sliding(1);
                }
            }
            0 => {
                if !self.airborne {
                    self.timer = POUND_HOLD;
                    self.check_fall();
                }
            }
            _ => {
                self.age += 1;
                if input.pad() || self.age >= POUND_UP {
                    self.start_walk(false, input);
                } else {
                    self.leaves_ground(jumped, input.high, false);
                }
            }
        }
    }

    /// Whether he has lain on the floor after a pound for longer than the control that follows its landing.
    pub(super) fn rests_from_pound(&self) -> bool {
        self.action == Action::GroundPound
            && self.step == 0
            && (1..POUND_HOLD).contains(&self.timer)
    }

    /// Whether a pound is falling on what is below.
    pub(super) fn is_pounding(&self) -> bool {
        self.action == Action::GroundPound && self.step == 0 && self.airborne
    }

    /// Goes on from what the game's own player holds; what it does not tell stays while the action does.
    pub(super) fn adopt(&mut self, player: &Player) {
        const ACTIONS: [Action; 38] = [
            Action::Wait,
            Action::Walk,
            Action::TurnAround,
            Action::Crouch,
            Action::Crawl,
            Action::Jump,
            Action::LongJump,
            Action::SideFlip,
            Action::BackFlip,
            Action::Fall,
            Action::Land,
            Action::OnWall,
            Action::WallSlide,
            Action::WallJump,
            Action::Hurt,
            Action::BurnFire,
            Action::ButtSlide,
            Action::StomachSlide,
            Action::SlideKickRecover,
            Action::SlopeJump,
            Action::Spin,
            Action::GroundPound,
            Action::LedgeHang,
            Action::LedgeClimb,
            Action::Climb,
            Action::PunchKick,
            Action::SweepKick,
            Action::SlideKick,
            Action::Dive,
            Action::Tongue,
            Action::Swim,
            Action::WaterJump,
            Action::MetalGround,
            Action::MetalWater,
            Action::Fly,
            Action::Balloon,
            Action::Handstand,
            Action::HandstandJump,
        ];
        let action = ACTIONS[player.action.clamp(0, 37) as usize];
        let new = action != self.action;
        if new {
            if action == Action::Land && self.action.flies() {
                self.start_landing();
            }
            self.change(action, 0);
            self.age = 0;
            self.phase = 0;
            self.step = match action {
                Action::GroundPound if !player.airborne || player.rise < 0 => 0,
                Action::GroundPound if player.rise == 0 => 1,
                Action::GroundPound => 2,
                Action::LedgeHang | Action::Climb => 1,
                _ => 0,
            };
            self.around = -1;
            self.braking = false;
            self.stopped = 0;
            self.work = self.character == Character::Yoshi && player.stage != 2;
        }
        self.heading = player.heading;
        self.face = player.face;
        self.speed = player.speed;
        self.rise = player.rise;
        self.gravity = player.gravity;
        self.terminal = player.terminal;
        self.timer = player.timer;
        self.stage = player.stage.clamp(0, 2) as usize;
        self.combo = player.combo;
        self.crouch_timer = player.crouch_timer;
        self.walk_timer = player.walk_timer;
        self.airborne = player.airborne;
        self.no_slide = player.no_slide;
        self.prev_rise = player.rise;
        self.hurt = 0;
        if let Some(hidden) = player.hidden {
            self.ramp = hidden.ramp;
            self.peak = hidden.peak;
            match action {
                Action::Jump => {
                    self.step = (hidden.step & 7) as u8;
                    self.work = hidden.work == 1;
                    self.legs = match hidden.animation {
                        0x3F => Legs::Kicking,
                        0x54 => Legs::Falling,
                        _ => Legs::Still,
                    };
                }
                // The recording gives the pitch for the ramp, and the two rates for the work and the phase.
                Action::Swim | Action::Fly => {
                    self.step = hidden.step.clamp(0, 9) as u8;
                    self.pitch = hidden.ramp;
                    self.spin = hidden.work;
                    self.pitch_rate = hidden.phase;
                    self.prev_rise = hidden.prev_rise;
                    if new {
                        self.work = false;
                    }
                }
                Action::MetalWater => {
                    self.step = hidden.step.clamp(0, 1) as u8;
                    self.work = hidden.work != 0;
                }
                Action::Balloon | Action::Handstand => {
                    self.step = hidden.step.clamp(0, 4) as u8;
                    self.spin = hidden.work;
                    self.prev_rise = hidden.prev_rise;
                }
                // The recording gives the punch's number for the step.
                Action::PunchKick => {
                    self.punch = hidden.step.clamp(0, 2) as u8;
                    self.phase = hidden.phase as u8;
                    if new {
                        self.cooldown = PUNCH_WAIT[usize::from(self.punch)];
                    }
                }
                Action::SlideKick | Action::Dive => {
                    self.step = hidden.step.clamp(0, 255) as u8;
                    self.work = hidden.work != 0;
                    self.phase = if action == Action::Dive {
                        hidden.phase as u8
                    } else {
                        u8::from(hidden.animation == 0x66)
                    };
                    self.prev_rise = hidden.prev_rise;
                }
                Action::Hurt => {
                    self.step = (hidden.step & 7) as u8;
                    self.phase = hidden.phase as u8;
                    self.prev_rise = hidden.prev_rise;
                }
                _ => {}
            }
        }
    }

    /// The floor turned him by `turn`.
    pub(super) fn turn(&mut self, turn: i32) {
        self.heading = s16(self.heading + turn);
        self.face = s16(self.face + turn);
    }

    /// The floor under the place he has been put.
    pub(super) fn floor_moved(&mut self, floor: Floor) {
        self.floor = floor;
    }

    /// Whether he may catch a ledge he has flown into.
    pub(super) fn may_catch(&self) -> bool {
        self.airborne && self.in_air_state() && self.action != Action::Balloon && self.rise <= 0
    }

    /// Whether he is falling slowly enough to catch a ledge behind him.
    pub(super) fn may_catch_behind(&self) -> bool {
        self.action == Action::Fall && self.airborne && self.speed <= self.scaled(0x14000)
    }

    /// `St_LedgeHang_Init`, facing the wall: at once when he flew into it, or lowering himself from the edge above.
    pub(super) fn catch_ledge(&mut self, face: i32, behind: bool) {
        self.change(Action::LedgeHang, 0);
        self.step = u8::from(!behind);
        self.age = 0;
        self.face = face;
        self.heading = face;
        self.rise = 0;
        self.speed = 0;
        self.airborne = false;
        self.crouch_timer = 0;
        self.wait = 2;
    }

    /// The buttons the last control held.
    pub(super) fn hold(&mut self, jump: bool, crouch: bool, attack: bool) {
        self.jump_held = jump;
        self.crouch_held = crouch;
        self.attack_held = attack;
    }

    pub(super) fn just_caught(&self) -> bool {
        self.wait > 0
    }

    pub(super) fn in_air_state(&self) -> bool {
        self.action.in_air_state() || self.sprung
    }

    pub(super) fn is_airborne(&self) -> bool {
        self.airborne
    }

    fn ledge_hang(&mut self, jumped: bool, crouched: bool, input: Input) {
        self.wait = (self.wait - 1).max(0);
        if self.floor.drop.abs() < FALL_HEIGHT {
            self.snap = self.floor.drop;
            self.airborne = false;
            if self.floor.normal[1] < LEDGE_SLIPS {
                self.let_go();
                return;
            }
        }
        if self.airborne {
            self.let_go();
        } else if self.step == 0 {
            self.age += 1;
            if self.age >= LEDGE_CATCH {
                self.step = 1;
            }
        } else if (jumped && !input.ledge.blocked) || input.ledge.climbs {
            self.climb(1);
        } else if input.ledge.drops || crouched {
            self.let_go();
        } else if input.pad() {
            if angle_difference(input.wanted, self.face) >= 0x4000 {
                self.let_go();
            } else if !input.ledge.blocked {
                self.climb(0);
            }
        }
    }

    fn climb(&mut self, step: u8) {
        self.change(Action::LedgeClimb, 0);
        self.step = step;
        self.age = 0;
    }

    /// `func_ov002_020d0948`.
    fn let_go(&mut self) {
        let back = s16(self.face + 0x8000);
        self.shift = [
            sine(back) * LEDGE_BACK,
            LEDGE_DOWN,
            cosine(back) * LEDGE_BACK,
        ];
        self.speed = -0x8000;
        self.change(Action::Fall, 0);
        self.airborne = true;
        self.stage = 0;
    }

    /// `St_LedgeGrab_Main`: the animation, and then the walk.
    fn ledge_climb(&mut self, input: Input) {
        self.age += 1;
        let controls = if self.step == 0 {
            LEDGE_CLIMB
        } else {
            LEDGE_JUMP
        };
        if self.age >= controls {
            self.start_walk(false, input);
        }
    }

    fn fly(&mut self, jumped: bool, crouched: bool, input: Input) {
        let acceleration = match self.action {
            Action::Jump => 0xD00,
            // Out of the water he keeps his speed while the pad is held.
            Action::WaterJump => 0,
            _ => 0x1800,
        };
        if self.action == Action::WaterJump && self.rise < 0 {
            self.speed = 0x12000;
        }
        self.steer(input, acceleration, 0x800);
        if self.action == Action::Fall && self.airborne {
            self.speed = self.speed.min(self.scaled(0x28000));
        }
        if !self.airborne {
            self.buffered = self.action == Action::Jump && self.timer != 0;
            self.start_landing();
            self.check_fall();
            return;
        }
        if jumped && self.action == Action::Jump {
            self.timer = 5;
        }
        if self.pounds(crouched) || self.air_attack() {
            return;
        }
        match self.action {
            Action::Jump | Action::WallJump => {
                if self.action == Action::Jump && self.stage == 2 {
                    self.gravity = if self.rise >= 0 { -0x3400 } else { GRAVITY };
                } else if self.character == Character::Yoshi {
                    self.flutter();
                } else {
                    self.gravity = GRAVITY;
                    self.terminal = TERMINAL;
                    if self.rise >= 0 {
                        self.gravity = if self.jump_held { -0x3400 } else { -0x8000 };
                    } else if self.around_him.wings
                        && self.character == Character::Mario
                        && self.jump_held
                    {
                        self.gravity = -0x2000;
                        self.terminal = -0x25800;
                    } else if self.character == Character::Luigi && self.jump_held {
                        // Luigi's scuttle.
                        self.gravity = self.character_gravity(GRAVITY);
                        self.legs = Legs::Kicking;
                    } else if self.legs == Legs::Kicking {
                        self.legs = Legs::Falling;
                    }
                }
            }
            Action::SideFlip
            | Action::BackFlip
            | Action::SlideKickRecover
            | Action::WaterJump
            | Action::HandstandJump => {
                let held = self.jump_held
                    || !matches!(self.action, Action::WaterJump | Action::HandstandJump);
                self.gravity = if self.rise >= 0 && held {
                    -0x3400
                } else {
                    GRAVITY
                };
                if self.character == Character::Luigi
                    && self.action == Action::BackFlip
                    && self.rise < 0
                {
                    self.change(Action::Spin, 0);
                    self.terminal = -0x10000;
                }
            }
            _ => {}
        }
    }

    /// Yoshi's part of a jump (`func_ov002_020e1c20`): holding jump as he comes down, he flutters up once.
    fn flutter(&mut self) {
        if self.ceiling {
            self.change(Action::Fall, 0);
            return;
        }
        if self.step != 0 {
            if self.jump_held {
                self.speed = fx_mul(self.speed, 0xF00);
                self.rise += if self.rise < 0 { 0xC00 } else { 0x1000 };
                if self.rise < 0x11000 {
                    return;
                }
            }
            self.step = 0;
            self.work = false;
            self.legs = Legs::Falling;
            return;
        }
        self.gravity = self.character_gravity(GRAVITY);
        if self.rise >= 0 {
            self.gravity = if self.jump_held {
                self.character_gravity(-0x3000)
            } else {
                -0x8000
            };
        } else if self.rise < -0x8000 && self.jump_held && self.work {
            self.step = 1;
            self.gravity = 0;
            self.legs = Legs::Kicking;
        }
    }

    /// `St_Spin_Main`: holding jump he falls slower and turns faster. The landing control still turns him once more.
    fn spin(&mut self, input: Input) {
        self.steer(input, 0x1000, 0x1000);
        if !self.airborne {
            self.face = self.heading;
            self.start_landing();
            self.check_fall();
            if self.action == Action::Hurt {
                return;
            }
        }
        self.terminal = if self.jump_held { -0x9000 } else { -0xC000 };
        self.face = s16(self.face + if self.jump_held { 0x2000 } else { 0x1800 });
    }

    fn start_landing(&mut self) {
        let origin = self.action;
        self.change(Action::Land, 2);
        self.landed_from = origin;
        self.age = 0;
        self.landing = match origin {
            Action::Jump => {
                if self.legs != Legs::Falling {
                    self.combo = 8;
                }
                [Landing::Jump, Landing::Double, Landing::Triple][self.stage]
            }
            Action::LongJump => Landing::Long,
            Action::SideFlip => Landing::Side,
            Action::BackFlip => Landing::Back,
            Action::WallJump | Action::SlideKickRecover => Landing::Jump,
            Action::Spin => Landing::Spin,
            _ => Landing::Fall,
        };
        if origin == Action::BackFlip {
            self.heading = self.face;
            self.speed = 0;
        }
    }

    fn land(&mut self, jumped: bool, input: Input) {
        if self.should_slide() {
            self.begin_sliding(3);
            self.slide(input, 0x4000);
            return;
        }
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
        if self.attacked {
            self.attack();
            return;
        }
        let target = fx_mul(self.scaled(0x20000), input.magnitude);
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
        self.speed = self.speed.clamp(-0xE000, self.scaled(0x28000));
        let timer = if self.speed == 0 { 60 } else { 0 };
        self.change(Action::Walk, timer);
        self.braking = false;
        self.stopped = 0;
        self.rest = 0;
        if from_wait {
            self.walk_timer = 16;
        }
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
                self.stick_speed(input.magnitude)
            } else {
                self.scaled(if input.run {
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
                if self.speed >= self.scaled(0x1C000) {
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
                rate = fx_mul(0x2000, traction(self.slope_class()));
            } else if self.grace == 0 {
                rate = ONE;
                self.speed = self.speed.max(-0xA000);
                if self.speed > self.scaled(0x10000) {
                    self.speed = self.scaled(0x10000);
                    self.braking = true;
                }
            }
            if self.speed < self.scaled(0xA000) {
                self.timer = 60;
            }
        }
        self.ground_speed(target, rate);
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
        } else if self.speed == 0 && !input.pad() && self.rest > 0 {
            self.rest -= 1;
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
            self.rest = 0;
        }
    }

    fn turn_around(&mut self, jumped: bool, input: Input) {
        if !input.pad() {
            self.start_walk(false, input);
            return;
        }
        let rate = fx_mul(
            if self.speed < 0 { 0x1800 } else { 0x8000 },
            traction(self.slope_class()),
        );
        self.heading = approach_angle(
            self.heading,
            s16(input.wanted + 0x8000),
            0x10,
            0x1000,
            0x200,
        );
        self.speed = approach(self.speed, -self.scaled(0x28000), rate);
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
    pub(super) fn collide(&mut self, wall: Option<Wall>, airborne: bool, floor: Floor) {
        self.touch(wall, airborne, floor);
        if let Some(wall) = wall {
            self.meet(wall);
        }
    }

    /// Notes what the collision met.
    pub(super) fn touch(&mut self, wall: Option<Wall>, airborne: bool, floor: Floor) {
        self.wall = wall.map(|wall| wall.angle);
        self.airborne = airborne;
        self.floor = floor;
        if let Some(wall) = wall {
            self.wall_gap = wall.push_gap;
        }
    }

    /// Answers the wall met.
    pub(super) fn meet(&mut self, wall: Wall) {
        if self.action == Action::BurnFire || !wall.upright {
            return;
        }
        if self.action.submerged()
            || matches!(self.action, Action::Balloon | Action::Handstand)
            || angle_difference(wall.angle, self.heading) < 0x6000
        {
            return;
        }
        if (matches!(self.action, Action::LongJump | Action::Dive | Action::Fly)
            || self.action.slides())
            && self.speed > 0x10000
        {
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

    /// `func_ov002_020c1c84`: Mario slides down the wall; the others fall back off it.
    fn slide_down(&mut self, wall: Wall) -> bool {
        if self.no_slide
            || !self.airborne
            || matches!(self.action, Action::Hurt | Action::Fly | Action::WaterJump)
            || self.speed < 0x3000
            || self.rise > 0
        {
            return false;
        }
        let into = s16(wall.angle + 0x8000);
        self.reflected = s16(self.heading - s16(self.heading - into) * 2);
        self.face = into;
        self.heading = into;
        if self.character != Character::Mario {
            if reaches(into, wall.angle, wall.slide_gap, OTHERS_REACH) {
                self.change(Action::Fall, 0);
                self.stage = 0;
                self.speed = -0x12000;
            } else {
                self.speed = 0;
            }
        } else if reaches(into, wall.angle, wall.slide_gap, SLIDE_REACH) {
            self.change(Action::WallSlide, 7);
            self.speed = 0;
            self.rise = self.rise.min(0);
        }
        true
    }

    /// `func_ov002_020c1ad8`: a walk straight enough into a wall leans on it.
    fn push(&mut self, wall: Wall) {
        if self.airborne {
            return;
        }
        if self.should_slide() {
            self.begin_sliding(3);
            return;
        }
        if !matches!(self.action, Action::Walk | Action::OnWall)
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
        if self.slippery() {
            self.begin_sliding(3);
            return;
        }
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
            self.ground_speed(target, 0x1000);
        } else {
            self.speed = 0;
        }
    }

    /// `St_WallSlide_Main`.
    fn wall_slide(&mut self, jumped: bool, input: Input) {
        self.peak = self.place;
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

    /// `daPly_c::StartClimb`: whether he takes a pole he touches.
    pub(super) fn may_climb(&self) -> bool {
        self.let_go == 0 && self.airborne && self.in_air_state()
    }

    /// `St_Climb_Init`: `height` up a pole `pole_height` tall.
    pub(super) fn climb_on(&mut self, height: i32, pole_height: i32) {
        let speed = self.speed;
        self.change(Action::Climb, 0);
        self.height = height.max(-POLE_BELOW);
        self.pole_height = pole_height;
        self.grip = Some(self.face);
        self.step = u8::from(speed <= 0xA000);
        self.spin = if self.step == 1 {
            0
        } else {
            s16(speed / 16).min(0x3000)
        };
        self.age = 0;
        self.speed = 0;
        self.rise = 0;
        self.gravity = 0;
        self.stage = 0;
        self.combo = 0;
    }

    /// `St_Climb_Main`.
    fn on_pole(&mut self, jumped: bool, crouched: bool, input: Input) {
        self.grip = Some(self.face);
        if self.step == 0 {
            self.spin = approach_angle(self.spin, 0, 8, 0x2000, 0x200);
            self.age += 1;
            if self.age > POLE_CATCH {
                self.step = 1;
            }
        } else {
            let [across, up] = input.pad;
            if crouched {
                let back = s16(self.face + 0x8000);
                self.shift = [
                    fx_mul(sine(back), 0x64000),
                    0,
                    fx_mul(cosine(back), 0x64000),
                ];
                self.leave_pole();
                self.change(Action::Fall, 0);
                return;
            }
            if up > 0x400 {
                self.spin = 0;
                self.face = approach_linear_angle(self.face, input.wanted + 0x8000, 0x200);
                if self.pole_height <= self.height {
                    if self.around_him.handstand && self.rise == 0 && up > 0xC00 && self.work {
                        self.stand_on_hands();
                        return;
                    }
                    self.height = self.pole_height;
                    self.rise = 0;
                } else {
                    let most = fx_mul(if input.run { 0xC000 } else { 0x6660 }, up);
                    self.rise = (self.rise + 0x800).clamp(-most, most);
                    self.work = false;
                }
            } else if up < -0x200 {
                let most = fx_mul(if input.run { 0x1E000 } else { 0xFFF0 }, -up);
                self.rise = (self.rise - 0x800).clamp(-most, most);
                self.spin = (self.spin - 0x40).min(-up);
                if self.height < -POLE_BELOW {
                    self.leave_pole();
                    self.change(Action::Fall, 0);
                    return;
                }
            } else {
                self.rise = 0;
                let most = fx_mul(across.abs(), 0x480);
                self.spin = (self.spin + fx_mul(across, 0x80)).clamp(-most, most);
            }
            if !self.airborne {
                self.leave_pole();
                self.start_walk(false, input);
                return;
            }
            if jumped {
                self.leave_pole();
                self.wall_jump();
                self.work = true;
                return;
            }
        }
        self.height = self.height.max(-POLE_BELOW).min(self.pole_height);
        self.face = s16(self.face + self.spin);
        self.height += self.rise;
        self.gravity = 0;
        self.airborne = true;
        // Only a push begun anew at the top lifts him onto his hands.
        self.work |= input.pad[1] == 0;
    }

    /// `St_Climb_Cleanup`.
    fn leave_pole(&mut self) {
        self.let_go = 8;
        self.heading = self.face;
        self.combo = 0;
    }

    /// `St_WallJump_Init`.
    fn wall_jump(&mut self) {
        let rise = if self.character == Character::Wario {
            0x2AA00
        } else {
            self.launch(0x3E000)
        };
        self.take_off(Action::WallJump, rise);
        self.work = true;
        self.step = 0;
        self.combo = 0;
        self.stage = 0;
        self.speed = 0x18000;
        self.face = s16(self.face + 0x8000);
        self.heading = self.face;
    }

    /// Fire starts with a hop and then forces a run until the burn work expires.
    fn burn_fire(&mut self, jumped: bool, input: Input) {
        if self.age >= 160 {
            self.start_walk(false, input);
            return;
        }
        self.age += 2;
        let mut target_speed = 0;
        if self.step == 0 {
            // A jump out of the run plays the faster-burning hop animation.
            self.age += i32::from(self.phase != 0);
            // Burn starts airborne even on class 1, where collision plants him without a hop.
            if !self.airborne && self.timer < 80 {
                self.step = 1;
                self.phase = 0;
            }
        } else if jumped || self.airborne {
            self.step = 0;
            self.phase = u8::from(jumped);
            if jumped {
                self.rise = 0x1e000;
            }
        } else {
            target_speed = 0x28000;
            if input.pad() {
                self.face = approach_angle(self.face, input.wanted, 8, 0x4000, 0x10);
            }
            self.heading = self.face;
        }
        self.speed = approach(self.speed, target_speed, 0x1000);
    }

    /// `St_Hurt_Main` after a wall: bounce, slide to a stop, get up and turn round.
    fn hurt(&mut self, input: Input) {
        if self.phase < 2 {
            if !self.airborne {
                if self.step >= 2 {
                    if self.prev_rise < 0 {
                        if self.step != THROW_STEP {
                            let up = -(self.prev_rise >> 2);
                            self.rise = if up <= 0x1000 { 0 } else { up.min(0xA000) };
                        }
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
            let get_up = if self.step == THROW_STEP {
                THROW_GET_UP
            } else {
                GET_UP
            };
            if self.age >= get_up {
                if self.step & 1 == 0 {
                    self.heading = s16(self.heading + 0x8000);
                    self.face = self.heading;
                }
                self.start_walk(false, input);
                return;
            }
        }
        self.prev_rise = self.rise;
        if !self.airborne {
            self.check_fall();
        }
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
        // [class, normal x, y, z, drop]
        let floor = |value: &serde_json::Value, contact: bool| {
            let part = |i: usize| value[i].as_i64().unwrap() as i32;
            Floor {
                class: part(0) as u8,
                normal: [part(1), part(2), part(3)],
                contact,
                drop: part(4),
                follow: 0,
            }
        };
        for (name, entry) in moves.as_object().unwrap() {
            let number = |value: &serde_json::Value| value.as_i64().unwrap() as i32;
            let mut mario = Mario {
                character: [
                    Character::Mario,
                    Character::Luigi,
                    Character::Wario,
                    Character::Yoshi,
                ][number(&entry["character"]) as usize],
                heading: number(&entry["heading"]),
                face: number(&entry["face"]),
                ..Mario::default()
            };
            for (k, row) in entry["controls"].as_array().unwrap().iter().enumerate() {
                let buttons = row[0].as_str().unwrap();
                let mut underfoot = floor(&row[2], row[3].as_bool().unwrap());
                // On a ramp the collision leaves the vertical speed, following the floor.
                if !row[15].is_null() {
                    underfoot.follow = number(&row[15]) - GROUND_FALL;
                }
                mario.control(Input {
                    magnitude: if buttons.contains(['U', 'D', 'L', 'R']) {
                        ONE
                    } else {
                        0
                    },
                    run: buttons.contains('Y'),
                    jump: buttons.contains('B'),
                    crouch: buttons.contains('c'),
                    attack: false,
                    struck: false,
                    around: special::Around::default(),
                    wanted: number(&row[1]),
                    floor: underfoot,
                    low_ceiling: false,
                    ceiling: false,
                    grounded: row[3].as_bool().unwrap(),
                    high: row[4].as_bool().unwrap(),
                    ahead: row[10].as_i64().map_or(i32::MAX, |v| v as i32),
                    ..Input::default()
                });
                // The wall the game's collision met at the end of the control, and whether he left the floor.
                let wall = row[11].as_array().map(|wall| Wall {
                    angle: number(&wall[0]),
                    slide_gap: number(&wall[1]),
                    push_gap: number(&wall[1]),
                    upright: true,
                });
                let airborne = row[12].as_bool().unwrap();
                mario.collide(wall, airborne, floor(&row[14], !airborne));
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
        assert!(compared > 10500, "{compared}");
    }
}
