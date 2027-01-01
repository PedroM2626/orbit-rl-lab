//! Super Mario Sunshine's Mario: what he does each 120 Hz update, in the game's own units and angles.
//!
//! This follows `src/Player/Mario*.cpp` of the decompilation function by function: the names of the statuses and
//! animations are the game's, and so is the order in which it does things. Lengths are its units (a hundredth of a
//! metre), speeds a quarter of what an update moves, and angles 16-bit turns. What he touches comes from a
//! [`World`], which `sun_body` makes of the level.
use super::n64_motion::{atan2s as matan, coss, sins};
use super::Support;
use crate::level::GoopKind;
use glam::Vec3;

mod goop;
mod gun;
mod harm;
mod jumping;
mod names;
mod running;
mod special;
mod swimming;
mod waiting;
mod wires;
pub(super) mod yoshi;

pub(super) use gun::{Gun, Nozzle};
pub(super) use harm::{Harm, ENEMY_HARM, STU_HARM};
pub(super) use names::*;

/// One triangle he touches: `TBGCheckData`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plane {
    pub normal: Vec3,
    /// `mPlaneDistance`.
    pub offset: f32,
    /// `mBGType` and `mData`.
    pub kind: u16,
    pub data: i16,
    /// What moves it, if anything does.
    pub object: Option<Support>,
    /// `isIllegalData` is not so: there is something there.
    pub legal: bool,
}

impl Default for Plane {
    fn default() -> Self {
        Self {
            normal: Vec3::Y,
            offset: 0.0,
            kind: 0,
            data: 0,
            object: None,
            legal: true,
        }
    }
}

impl Plane {
    /// `mIllegalCheckData`: what a search answers when it finds nothing.
    pub(super) fn illegal() -> Self {
        Self {
            legal: false,
            ..Self::default()
        }
    }
    /// `isUnk1`: always slipping, no jump.
    fn forced(&self) -> bool {
        self.kind & 0x3FFF == 0x0001
    }
    fn slider(&self) -> bool {
        matches!(self.kind, 0x000C | 0x800C | 0xA00C)
    }
    /// `isUnk2`.
    fn steep(&self) -> bool {
        matches!(self.kind, 0x0002 | 0x8002)
    }
    fn wet(&self) -> bool {
        self.kind & 0x3FFF == 0x0004
    }
    fn no_wall_jump(&self) -> bool {
        matches!(self.kind, 0x0005 | 0x8005)
    }
    fn no_ledge_grab(&self) -> bool {
        self.kind & 0x3FFF == 0x0006
    }
    fn bounces(&self) -> bool {
        matches!(self.kind, 0x0007 | 0x8007)
    }
    /// `isThing2`: a jump off it has the surface's own speed.
    fn fixed_jump(&self) -> bool {
        matches!(self.kind, 0x0008 | 0x8008 | 0x0108)
    }
    /// `isThing3`: a trampoline.
    fn trampoline(&self) -> bool {
        matches!(self.kind, 0x0009 | 0x8009)
    }
    /// `isThing4`: a fall on it does not hurt.
    fn soft(&self) -> bool {
        matches!(self.kind, 0x000A | 0x800A)
            || self.bounces()
            || self.fixed_jump()
            || self.trampoline()
    }
    fn fence(&self) -> bool {
        self.kind == 0x010A
    }
    /// `isMarioThrough`.
    fn passable(&self) -> bool {
        matches!(
            self.kind,
            0x0400 | 0x8400 | 0x0100..=0x0103 | 0x0800 | 0x0801 | 0x0201 | 0x0203
        )
    }
    /// `getGroundJumpPower`.
    fn jump_power(&self) -> f32 {
        0.01 * f32::from(self.data)
    }
}

/// What a search for walls found: `TBGWallCheckRecord`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Walls {
    /// The point, pushed out of them.
    pub at: Vec3,
    pub found: [Plane; 4],
    pub count: usize,
}

/// A pole or a tree: which one, its foot, how tall and how thick it is.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pole {
    pub index: usize,
    pub foot: Vec3,
    pub height: f32,
    pub radius: f32,
}

/// The searches of `TMap`.
pub(super) trait World {
    /// `checkGround`: the floor under a point, whose own height may be up to 78 units below the floor's.
    fn any_ground(&self, at: Vec3) -> (f32, Plane);
    /// `checkGroundPlane`: the same, through what Mario falls through.
    fn ground(&self, at: Vec3) -> (f32, Plane) {
        let (height, floor) = self.any_ground(at);
        if floor.passable() {
            return self.any_ground(Vec3::new(at.x, height - 1.0, at.z));
        }
        (height, floor)
    }
    /// `checkRoof`.
    fn roof(&self, at: Vec3) -> (f32, Plane);
    /// `isTouchedWallsAndMoveXZ`: up to `most` walls nearer to `at` than `radius`.
    fn walls(&self, at: Vec3, radius: f32, most: usize) -> Walls;
    /// The height of the water under or over a point, if it is water that a search from there meets first.
    fn water(&self, at: Vec3) -> Option<f32>;
    /// Whether anything in the level hurts to touch.
    fn has_harm(&self) -> bool;
    /// `checkActorsHit`: a pole within `reach` (its radius and height) of Mario.
    fn pole(&self, feet: Vec3, reach: [f32; 2]) -> Option<Pole>;
    /// `TCubeManagerBase::getInCubeNo` of the wires: the ends of the one whose box a point is in.
    fn wire(&self, at: Vec3) -> Option<[Vec3; 2]>;
    /// Whether an object is the panel of a fence that turns (`ACTOR_TYPE_FENCE_REVOLVE_INNER`).
    fn turns(&self, object: Support) -> bool;
    /// Whether an object is an `ACTOR_TYPE_MOVE_BLOCK`, which can crush him.
    fn is_block(&self, object: Support) -> bool;
    /// `getPollutionType`: the goop that could lie at a point.
    fn goop(&self, at: Vec3) -> Option<GoopKind>;
    /// `isPolluted`.
    fn goopy(&self, at: Vec3) -> bool;
    /// `getRidingMtx`: a point in the frame of a moving object, and back, and `mRotation.y` as a turn.
    fn to_object(&self, object: Support, at: Vec3) -> Vec3;
    fn out_of_object(&self, object: Support, at: Vec3) -> Vec3;
    fn object_yaw(&self, object: Support) -> i16;
}

/// `unk2C0`, `unk2F4` and `unk30C`: what he rides on, where on it, and how it was turned.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ride {
    pub object: Support,
    place: Vec3,
    yaw: i16,
}

/// `mFloorPosition.y` and `.x` where there is no floor, and no roof.
pub(super) const NO_FLOOR: f32 = -32767.0;
pub(super) const NO_ROOF: f32 = 9_999_999.0;

/// The controller during one update.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pad {
    /// How far the stick is out, from 0 to 1, and where in the world it points.
    pub stick: f32,
    pub yaw: i16,
    pub a: bool,
    pub b: bool,
    pub l: bool,
    /// How far the right shoulder button is in, from 0 to 1.
    pub r: f32,
    pub x: bool,
    /// The first of the frame's updates, the one that sees a button go down.
    pub first: bool,
    /// The last, before which the game looks for what touches what (`checkActorsHit`).
    pub last: bool,
}

/// How far the right shoulder button has to be in to click.
const CLICK: f32 = 0.95;

/// `mInput`.
const IN_STICK: u16 = 0x0001;
const IN_A: u16 = 0x0002;
const IN_OFF_FLOOR: u16 = 0x0004;
const IN_SLIP: u16 = 0x0008;
const IN_NEUTRAL: u16 = 0x0020;
const IN_A_HELD: u16 = 0x0080;
/// L or R held, with FLUDD and no dash.
const IN_SHOULDERS: u16 = 0x0200;
/// B pressed.
const IN_B: u16 = 0x2000;
const IN_B_HELD: u16 = 0x4000;
/// B pressed, or L in the air.
const IN_BACK: u16 = 0x8000;

const FLAG_JUMPING: u32 = 0x0800;
const FLAG_SWIMMING: u32 = 0x2000;
const FLAG_DEMO: u32 = 0x1000;
const FLAG_DOWN: u32 = 0x0002_0000;
const FLAG_CUTS_JUMP: u32 = 0x0200_0000;
/// He hangs on a wall or a fence, and goes with it.
const FLAG_ON_WALL: u32 = 0x2000_0000;

const TYPE_MASK: u32 = 0x01C0;
const TYPE_WAITING: u32 = 0x0000;
const TYPE_RUNNING: u32 = 0x0040;
const TYPE_JUMPING: u32 = 0x0080;
const TYPE_SWIMMING: u32 = 0x00C0;
const TYPE_DEMO: u32 = 0x0100;
const TYPE_SPECIAL: u32 = 0x0140;
const TYPE_ACTION: u32 = 0x0180;

/// `unk15C`: how thick he is. `mStickRotateTime` turns of the stick are remembered.
/// `mAttackRadius` and `mAttackHeight` by what he does: how far he touches other objects.
const HOLD_REACH: [f32; 2] = [80.0, 50.0];
const TRAMPLE_REACH: [f32; 2] = [100.0, 50.0];
const PUSH_UP_REACH: [f32; 2] = [60.0, 180.0];
const KICK_ROOF_REACH: [f32; 2] = [200.0, 250.0];
const FENCE_PUNCH_REACH: [f32; 2] = [250.0, 200.0];
const STICK_ROTATE_TIME: usize = 40;
/// `mDeParams`.
const RUNNING_MAX: f32 = 80.0;
const CLASH_SPEED: f32 = 40.0;
const SLIP_START: f32 = 0.4;
const DAMAGE_FALL_HEIGHT: f32 = 1500.0;
pub(super) const HP_MAX: i32 = 8;
/// `mJumpParams`.
const GRAVITY: f32 = 1.0;
const SPIN_JUMP_GRAVITY: f32 = 0.35;
const JUMPING_MAX: f32 = 80.0;
const CLASH_ANGLE: i16 = 12_000;
const FALL_MAX: f32 = -75.0;
pub(super) const TALL: f32 = 160.0;

/// Which of the `TSlipParams` a floor has.
#[derive(Clone, Copy, PartialEq)]
enum Slipping {
    Normal,
    Forced,
    Slider,
    Steep,
    WetSlope,
    WetGround,
}

/// `TSlipParams`: pairs are along the way down, and against it.
struct SlipParams {
    friction: f32,
    slope: [f32; 2],
    slide: [f32; 2],
    stop: f32,
    turn: f32,
    stick: f32,
}

impl Slipping {
    const fn params(self) -> SlipParams {
        let (friction, slope, slide, stop, turn, stick) = match self {
            Self::Normal => (0.97, [0.0, 0.0], [0.0, 1.5], 1.0, 100.0, 0.005),
            Self::Forced => (0.95, [4.5, 2.0], [4.0, 5.0], 1.0, 0.0, 0.0),
            Self::Slider => (0.975, [0.0, 0.0], [4.5, 2.0], 3.0, 512.0, 0.025),
            Self::Steep => (0.93, [1.0, 0.021_973], [0.0, 0.0], 0.0, 512.0, 0.05),
            Self::WetSlope => (0.98, [0.0, 0.0], [5.0, 2.0], 5.0, 512.0, 0.1),
            Self::WetGround => (0.985, [0.0, 0.0], [5.0, 2.0], 5.0, 512.0, 0.0),
        };
        SlipParams {
            friction,
            slope,
            slide,
            stop,
            turn,
            stick,
        }
    }
}

/// `IConverge`.
fn converge(value: i32, target: i32, step: i32) -> i32 {
    if value < target {
        (value + step).min(target)
    } else {
        (value - step).max(target)
    }
}

/// `FConverge` towards rest.
fn brake(value: f32, step: f32) -> f32 {
    if value < 0.0 {
        (value + step).min(0.0)
    } else {
        (value - step).max(0.0)
    }
}

fn wrapped(angle: i32) -> i16 {
    angle as i16
}

/// `(s16)` of a float: the console cuts it to a whole number of 32 bits first.
fn turn_of(angle: f32) -> i16 {
    angle as i32 as i16
}

/// A plane's yaw.
fn yaw_of(normal: Vec3) -> i16 {
    matan(normal.z, normal.x)
}

/// What a step along the ground met: `checkGroundAtWalking`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Walk {
    Left,
    Ground,
    Blocked,
}

/// What a step through the air met: `checkGroundAtJumping`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Air {
    Nothing,
    Landed,
    Wall,
    Ledge,
    RoofFence,
}

/// `param_2` of `checkGroundAtJumping`.
const GRABS_LEDGES: u8 = 1;
const GRABS_ROOFS: u8 = 2;

#[derive(Clone, Copy, Debug)]
pub(super) struct Mario {
    pub status: u32,
    pub prev_status: u32,
    pub state: u16,
    pub timer: u16,
    arg: u32,
    input: u16,
    /// The buttons at the last update: A, B, L, R, X.
    pub held: [bool; 5],
    /// L went down at this update.
    presses_l: bool,
    changes_nozzle: bool,
    /// `mIntendedMag`, from 0 to 32, and `mIntendedYaw`.
    pub mag: f32,
    pub stick_yaw: i16,
    /// `mFaceAngle.y`.
    pub face: i16,
    pub pos: Vec3,
    prev_pos: Vec3,
    pub vel: Vec3,
    pub forward_vel: f32,
    /// `mSlideVelX`, `mSlideVelZ` and where they point, `unk9E`.
    slide: [f32; 2],
    slide_yaw: i16,
    /// `mFloorPosition.y`, `.x` and `.z`: the floor's, the roof's and the water's heights.
    pub floor_y: f32,
    pub roof_y: f32,
    pub water_y: f32,
    pub floor: Plane,
    pub roof: Plane,
    pub wall: Option<Plane>,
    slope_yaw: i16,
    pub ride: Option<Ride>,
    /// `mHolder`, a pole he climbs, and `mHolderHeightDiff`, how far up it he is.
    pub pole: Option<Pole>,
    pole_height: f32,
    wire: wires::Wire,
    /// The turning fence he struck in this update, and where he was.
    pub struck_fence: Option<(Support, Vec3)>,
    /// `mAttackRadius` and `mAttackHeight`.
    reach: [f32; 2],
    /// `unkBC`: the speed at which he met the floor, which a trampoline gives back.
    landing_speed: f32,
    /// `unk78 & 0x100`: letting A go cuts the jump.
    cuts_jump: bool,
    /// `unk2A8.y`: the height he last stood at.
    fall_from: f32,
    pub anim: Anim,
    pub frame: f32,
    rate: f32,
    /// `unk530`: where the stick has pointed.
    turns: [i16; STICK_ROTATE_TIME],
    turned: usize,
    /// `mFlag`: he stands in water, and that much of it is deep.
    pub in_water: bool,
    pub health: i32,
    pub invincible: i16,
    /// `mAir`.
    pub air: f32,
    /// `unk366`: updates he still sinks for after a stroke down.
    sinks: u16,
    pub gun: Option<Gun>,
    /// `MARIO_FLAG_FLUDD_EMITTING`: the turbo nozzle drives him.
    dashes: bool,
    goop: goop::Goop,
    pub yoshi: Option<yoshi::Yoshi>,
    /// `unk15C`: how thick he is.
    thick: f32,
}

impl Mario {
    /// Standing at `pos`, which the first search of the floor corrects.
    pub(super) fn new(pos: Vec3, yaw: i16) -> Self {
        Self {
            status: WAIT,
            prev_status: 0,
            state: 0,
            timer: 0,
            arg: 0,
            input: 0,
            held: [false; 5],
            presses_l: false,
            changes_nozzle: false,
            mag: 0.0,
            stick_yaw: yaw,
            face: yaw,
            pos,
            prev_pos: pos,
            vel: Vec3::ZERO,
            forward_vel: 0.0,
            slide: [0.0; 2],
            slide_yaw: yaw,
            floor_y: pos.y,
            roof_y: NO_ROOF,
            water_y: pos.y,
            floor: Plane::default(),
            roof: Plane::illegal(),
            wall: None,
            slope_yaw: 0,
            ride: None,
            pole: None,
            pole_height: 0.0,
            wire: wires::Wire::default(),
            struck_fence: None,
            reach: HOLD_REACH,
            landing_speed: 0.0,
            cuts_jump: false,
            fall_from: pos.y,
            anim: ANIM_WAIT,
            frame: 0.0,
            rate: 0.5,
            turns: [0; STICK_ROTATE_TIME],
            turned: 0,
            in_water: false,
            health: HP_MAX,
            invincible: 0,
            air: HP_MAX as f32 + 0.999,
            sinks: 0,
            gun: None,
            dashes: false,
            goop: goop::Goop::default(),
            yoshi: None,
            thick: 50.0,
        }
    }

    /// `checkStatusType`.
    pub(super) fn does(&self, flag: u32) -> bool {
        self.status & flag != 0
    }

    pub(super) fn in_air(&self) -> bool {
        self.does(FLAG_JUMPING)
    }

    fn input(&self, bits: u16) -> bool {
        self.input & bits != 0
    }

    /// `isTouchGround4cm`.
    pub(super) fn touches_ground(&self) -> bool {
        self.pos.y <= self.floor_y + 4.0
    }

    /// `marioHipAttack`: his pound goes through the floor in the next update.
    pub(super) fn pounds_floor(&self) -> bool {
        self.status == HIP_DROP && self.pos.y + self.vel.y < self.floor_y
    }

    /// `setAnimation`: it starts over only when it is another.
    fn animate(&mut self, anim: Anim, rate: f32) {
        if anim.id != self.anim.id {
            self.anim = anim;
            self.frame = 0.0;
        }
        self.rate = rate * 0.5;
    }

    /// `isLast1AnimeFrame`.
    fn animation_ends(&self) -> bool {
        self.frame >= self.anim.end - 1.0
    }

    /// `isAnimeLoopOrStop` of an animation that does not repeat, played forwards or backwards.
    fn animation_stops(&self) -> bool {
        if self.rate < 0.0 {
            self.frame <= 0.0
        } else {
            self.frame >= self.anim.end - 0.001
        }
    }

    /// `checkPass`: this update's step takes the animation over `frame`.
    fn passes(&self, frame: f32) -> bool {
        self.frame <= frame && frame < self.frame + self.rate
    }

    /// `J3DFrameCtrl::update`.
    fn next_frame(&mut self) {
        self.frame = (self.frame + self.rate).max(0.0);
        if self.frame >= self.anim.end {
            if self.anim.repeats {
                self.frame -= self.anim.end;
            } else {
                self.frame = self.anim.end - 0.001;
            }
        }
    }

    /// `setPlayerVelocity`.
    pub(super) fn set_velocity(&mut self, speed: f32) {
        self.forward_vel = speed;
        self.set_slide([speed * sins(self.face), speed * coss(self.face)]);
    }

    /// `mVel.x = mSlideVelX`, and z.
    fn set_slide(&mut self, slide: [f32; 2]) {
        self.slide = slide;
        self.vel.x = slide[0];
        self.vel.z = slide[1];
    }

    /// `isForceSlip`.
    fn force_slips(&self) -> bool {
        self.floor.forced() || self.floor.normal.y < SLIP_START || self.slips_on_goop()
    }

    /// `isSlipStart`.
    fn slips(&self) -> bool {
        self.force_slips()
            || self.floor.slider()
            || self.floor.steep() && self.floor.normal.y < 0.866_025_4
    }

    /// The slip parameters most of the getters choose. `sloping`: only a slope of thirty degrees counts as steep.
    fn slipping(&self, sloping: bool) -> Slipping {
        if self.force_slips() {
            Slipping::Forced
        } else if self.floor.slider() {
            Slipping::Slider
        } else if self.floor.steep() && (!sloping || self.floor.normal.y < 0.866_025_4) {
            Slipping::Steep
        } else if !self.floor.wet() {
            Slipping::Normal
        } else if self.floor.normal.y > 0.99 {
            Slipping::WetGround
        } else {
            Slipping::WetSlope
        }
    }

    /// `isFrontSlip`: the floor falls the way he faces.
    fn faces_down(&self) -> bool {
        self.within(self.slope_yaw)
    }

    /// Less than a quarter turn from where he faces.
    fn within(&self, yaw: i16) -> bool {
        let apart = yaw.wrapping_sub(self.face);
        apart > -0x4000 && apart < 0x4000
    }

    /// `checkWallPlane`: the point pushed out of the walls at `offset` over it, and the nearest of them.
    fn wall_plane(
        &self,
        world: &impl World,
        at: &mut Vec3,
        offset: f32,
        radius: f32,
    ) -> Option<Plane> {
        let record = world.walls(*at + Vec3::Y * offset, radius, 4);
        let mut nearest = radius;
        let mut wall = None;
        for found in &record.found[..record.count] {
            // The first of what he rides on is the one; without a ride, the first of the map itself. A fence is always an
            // object of its own, also one that stays where it is.
            let maps = found.object.is_none() && found.fence();
            if found.object == self.ride.map(|ride| ride.object) && !maps {
                wall = Some(*found);
                break;
            }
            let apart = (found.normal.dot(*at) + found.offset).abs();
            if apart < nearest {
                wall = Some(*found);
                nearest = apart;
            }
        }
        at.x = record.at.x;
        at.z = record.at.z;
        wall
    }

    /// `checkGroundAtWalking` and the rest of `walkProcess`.
    fn walk(&mut self, world: &impl World) -> Walk {
        if !self.floor.legal {
            return Walk::Blocked;
        }
        let along = self.floor.normal.y;
        let mut to = Vec3::new(
            self.pos.x + self.vel.x / 4.0 * along,
            self.pos.y,
            self.pos.z + self.vel.z / 4.0 * along,
        );
        self.wall_plane(world, &mut to, 30.0, 0.5 * self.thick);
        let wall = self.wall_plane(world, &mut to, 60.0, self.thick);
        let (floor_y, floor) = world.ground(to + Vec3::Y * 30.0);
        let (roof_y, _) = world.roof(Vec3::new(to.x, self.pos.y + 80.0, to.z));
        self.wall = wall;
        if !floor.legal || to.y + TALL >= roof_y {
            return Walk::Blocked;
        }
        self.floor = floor;
        self.floor_y = floor_y;
        if to.y > floor_y + 100.0 {
            self.pos = to;
            return Walk::Left;
        }
        self.pos = Vec3::new(to.x, floor_y, to.z);
        if let Some(wall) = wall.filter(|wall| !wall.passable()) {
            let apart = i32::from(yaw_of(wall.normal).wrapping_sub(self.face));
            if !(0x2AAA..=0x5555).contains(&apart.abs()) {
                return Walk::Blocked;
            }
        }
        Walk::Ground
    }

    /// `waitProcess`.
    fn stand(&mut self, world: &impl World) -> Walk {
        self.set_velocity(0.0);
        self.pos.y = self.floor_y;
        self.walk(world)
    }

    /// `hangonCheck`: he takes hold of the edge over a wall.
    fn grabs_ledge(&mut self, world: &impl World, wall: &Plane, before: Vec3, after: Vec3) -> bool {
        if self.vel.y > 0.0 {
            return false;
        }
        if (after.x - before.x) * self.vel.x + (after.z - before.z) * self.vel.z > 0.0 {
            return false;
        }
        let mut edge = after - wall.normal * 60.0;
        let (height, floor) = world.ground(Vec3::new(edge.x, after.y + 160.0, edge.z));
        edge.y = height;
        if edge.y - after.y <= 100.0
            || self.roof_y < edge.y + TALL
            || floor.forced()
            || floor.no_ledge_grab()
        {
            return false;
        }
        self.pos = edge;
        self.floor = floor;
        self.floor_y = edge.y;
        self.slope_yaw = yaw_of(floor.normal);
        self.face = yaw_of(wall.normal).wrapping_add(i16::MIN);
        true
    }

    /// `checkGroundAtJumping`.
    fn fly_to(&mut self, world: &impl World, target: Vec3, grabs: u8) -> Air {
        let mut at = target;
        let high = self.wall_plane(world, &mut at, 150.0, self.thick);
        let low = self.wall_plane(world, &mut at, 30.0, self.thick);
        (self.floor_y, self.floor) = world.ground(at + Vec3::Y * 30.0);
        (self.roof_y, self.roof) = world.roof(Vec3::new(at.x, self.pos.y + 160.0, at.z));
        self.pos = at;
        let mut landed = None;
        if !self.floor.legal {
            self.pos = self.prev_pos;
            landed = Some(Air::Wall);
        } else if at.y <= self.floor_y
            && !self.floor.passable()
            && !(self.status == HIP_DROP && self.floor.kind == 0x0107)
        {
            self.pos.y = self.floor_y;
            landed = Some(Air::Landed);
            self.landing_speed = self.vel.y;
        }
        let mut bumped = None;
        if self.roof.legal && !self.roof.passable() && TALL + at.y > self.roof_y {
            self.pos.y = self.roof_y - TALL;
            self.set_velocity(0.0);
            if self.vel.y >= 0.0 {
                self.vel.y = 0.0;
                if grabs & GRABS_ROOFS != 0 {
                    bumped = Some(if self.roof.fence() {
                        Air::RoofFence
                    } else {
                        Air::Nothing
                    });
                }
            }
        }
        self.wall = None;
        let solid = |wall: Option<Plane>| wall.filter(|wall| !wall.passable());
        let mut hit = None;
        match (solid(high), solid(low)) {
            (None, Some(low)) if grabs & GRABS_LEDGES != 0 => {
                self.wall = Some(low);
                hit = Some(if self.grabs_ledge(world, &low, target, at) {
                    Air::Ledge
                } else {
                    Air::Nothing
                });
            }
            (None, None) => {}
            _ => {
                self.wall = high.or(low);
                let normal = self.wall.unwrap_or_default().normal;
                let apart = yaw_of(normal).wrapping_sub(self.face.wrapping_add(i16::MIN));
                if -CLASH_ANGLE < apart && apart < CLASH_ANGLE {
                    hit = Some(Air::Wall);
                }
            }
        }
        landed.or(bumped).or(hit).unwrap_or(Air::Nothing)
    }

    /// `fallProcess`.
    fn fall(&mut self) {
        let cut = self.cuts_jump
            && !self.does(0x0002_1000)
            && !self.input(IN_A_HELD)
            && self.vel.y > 20.0;
        if cut {
            self.vel.y *= 0.75;
        } else if matches!(self.status, LEFT_ROTATE_JUMP | RIGHT_ROTATE_JUMP) && self.vel.y < 0.0 {
            self.vel.y -= SPIN_JUMP_GRAVITY;
        } else {
            self.vel.y -= GRAVITY;
        }
        self.hold_out();
        self.vel.y = self.vel.y.max(FALL_MAX);
    }

    /// `jumpProcess`.
    fn fly(&mut self, world: &impl World, grabs: u8) -> Air {
        let grabs = if self.rides() { 0 } else { grabs };
        let speed = (self.vel.x * self.vel.x + self.vel.z * self.vel.z).sqrt();
        if speed > JUMPING_MAX {
            self.vel.x *= JUMPING_MAX / speed;
            self.vel.z *= JUMPING_MAX / speed;
        }
        let met = self.fly_to(world, self.pos + 0.25 * self.vel, grabs);
        self.fall();
        met
    }

    /// `playerRefrection`.
    fn reflect(&mut self, backwards: bool) {
        if let Some(wall) = self.wall {
            let yaw = yaw_of(wall.normal);
            self.face = yaw.wrapping_sub(self.face.wrapping_sub(yaw));
        }
        if backwards {
            self.set_velocity(-self.forward_vel);
        } else {
            self.face = self.face.wrapping_add(i16::MIN);
        }
    }

    /// `setPlayerJumpSpeed`.
    fn leap(&mut self, share: f32, speed: f32) {
        self.vel.y = self.forward_vel * share + speed;
    }

    /// `setStatusToJumping`.
    fn start_jump(&mut self, status: u32, arg: u32) -> u32 {
        self.splashes_goop();
        let mut next = status;
        match status {
            JUMP | KNOCKED_OFF => {
                self.leap(0.25, 42.0);
                self.forward_vel *= 0.8;
                if self.floor.legal && self.floor.fixed_jump() {
                    self.vel.y = self.floor.jump_power();
                    next = FORCE_JUMP;
                } else if self.floor.legal && self.floor.trampoline() {
                    self.vel.y += self.floor.jump_power() - self.landing_speed;
                    next = FORCE_JUMP;
                }
            }
            SECOND_JUMP => {
                self.leap(0.25, 52.0);
                self.forward_vel *= 0.8;
            }
            ULTRA_JUMP => self.leap(0.15, 75.0),
            FORCE_JUMP => self.vel.y = self.floor.jump_power(),
            LEFT_ROTATE_JUMP | RIGHT_ROTATE_JUMP => {
                self.leap(0.25, 70.0);
                self.forward_vel *= 0.8;
            }
            FIRE_JUMP => {
                self.vel.y = 31.5;
                self.forward_vel = 8.0;
            }
            BACK_JUMP => {
                self.forward_vel = -18.0;
                self.vel.y = 70.0;
            }
            WALL_JUMP => {
                self.vel.y = 62.0;
                self.forward_vel = 24.0;
            }
            U_TURN_JUMP => {
                self.vel.y = 70.0;
                self.forward_vel = 8.0;
                self.face = self.stick_yaw;
            }
            MISS_JUMP => self.leap(0.25, 42.0),
            ROCKET if self.gun.is_some() => self.leap(0.0, 10.0),
            FIRE_DOWN if self.arg != 2 => {
                self.vel.y = 50.0;
                if self.arg == 0 {
                    self.forward_vel = -8.0;
                }
            }
            JUMP_CATCH => {
                let speed = (15.0 + self.forward_vel).min(48.0);
                self.set_velocity(speed);
            }
            BROAD_JUMP => {
                self.forward_vel = 60.0;
                self.vel.y = 70.0;
            }
            ROTATE_BROAD_JUMP => {
                self.forward_vel = 55.0;
                self.vel.y = 38.0;
            }
            TRAMPLE => {
                let speed = if self.anim.id == ANIM_STEP2.id {
                    45.0
                } else if self.anim.id == ANIM_STEP3.id {
                    70.0
                } else {
                    35.0
                };
                self.leap(0.25, speed);
                self.forward_vel *= 0.8;
            }
            WIRE_JUMP | WIRE_ROLL_JUMP => self.jumps_off_wire(status, arg),
            _ => {}
        }
        self.jumps_on_yoshi();
        self.cuts_jump = next & FLAG_CUTS_JUMP != 0;
        next
    }

    /// `changePlayerStatus`: whether it changed.
    pub(super) fn change(&mut self, status: u32, arg: u32) -> bool {
        if status == self.status || self.does(FLAG_DEMO) {
            return false;
        }
        self.force(status, arg);
        true
    }

    /// `changePlayerStatus` with `force`.
    pub(super) fn force(&mut self, status: u32, arg: u32) {
        let next = match status & TYPE_MASK {
            TYPE_RUNNING => match status {
                RUN => {
                    let mag = self.mag.min(8.0);
                    if 0.0 <= self.forward_vel && self.forward_vel < mag {
                        self.forward_vel = mag;
                    }
                    status
                }
                SLIP if self.faces_down() => SLIP_FORE,
                SLIP => SLIP_BACK,
                _ => status,
            },
            TYPE_JUMPING => self.start_jump(status, arg),
            _ => status,
        };
        self.prev_status = self.status;
        self.status = next;
        self.arg = arg;
        self.state = 0;
        self.timer = 0;
    }

    /// `setMissJumping`: the ground is too slippery to jump off well.
    fn miss_jump(&mut self) -> bool {
        if self.forward_vel > 0.0 {
            let up = self.slope_yaw.wrapping_add(i16::MIN);
            let apart = self.face.wrapping_sub(up);
            let x = self.forward_vel * sins(apart);
            let z = self.forward_vel * coss(apart) * 0.75;
            self.set_velocity((x * x + z * z).sqrt());
            self.face = up.wrapping_add(matan(z, x));
        }
        self.change(MISS_JUMP, 0);
        true
    }

    /// `changePlayerJumping`.
    fn jump(&mut self, status: u32) -> bool {
        if self.force_slips() {
            return self.miss_jump();
        }
        if !self.jumps_rotating() {
            self.change(status, 0);
        }
        true
    }

    /// `checkStickRotate`: where the stick has been turning.
    fn stick_turns(&self) -> Option<u32> {
        let turns = &self.turns[..self.turned];
        let mut quarters = [false; 4];
        let mut up = 0;
        for pair in turns.windows(2) {
            let angle = i32::from(pair[0]);
            let quarter = match angle {
                -24_576..=-8_192 => 1,
                -8_191..=8_191 => 2,
                8_192..=24_576 => 3,
                _ => 0,
            };
            quarters[quarter] = true;
            up += if pair[0] < pair[1] { 1 } else { -1 };
        }
        (quarters == [true; 4]).then_some(if up > 0 {
            RIGHT_ROTATE_JUMP
        } else {
            LEFT_ROTATE_JUMP
        })
    }

    /// `considerRotateJumpStart`.
    fn jumps_rotating(&mut self) -> bool {
        let Some(status) = self.stick_turns() else {
            return false;
        };
        self.change(status, 0);
        true
    }

    /// `checkAllMotions`.
    fn any_motion(&mut self) -> bool {
        if self.input(IN_A) {
            return self.jumps_rotating() || self.change(JUMP, 0);
        }
        if self.input(IN_OFF_FLOOR) {
            return self.change(LANDING, 0);
        }
        if self.input(IN_STICK) {
            return self.change(RUN, 0);
        }
        if self.input(IN_SLIP) {
            return self.change(SLIP, 0);
        }
        false
    }

    /// `checkController`.
    fn read(&mut self, pad: &Pad) {
        let [had_a, had_b, had_l, _, had_x] = self.held;
        let pressed = |now: bool, before: bool| pad.first && now && !before;
        let clicks = pad.r >= CLICK;
        self.held = [pad.a, pad.b, pad.l, clicks, pad.x];
        self.changes_nozzle = pressed(pad.x, had_x);
        self.presses_l = pressed(pad.l, had_l);
        self.mag = 32.0 * pad.stick * pad.stick;
        self.stick_yaw = if self.mag > 0.0 { pad.yaw } else { self.face };
        self.read_dash(pad.r);
        let rides = self.rides();
        let (has_gun, dashes) = (self.has_gun() || rides, self.dashes);
        let mut set = |on: bool, bits: u16| self.input |= if on { bits } else { 0 };
        set(self.mag > 0.0, IN_STICK);
        set(pressed(pad.a, had_a), IN_A);
        set(pad.a, IN_A_HELD);
        set(pad.b, IN_B_HELD);
        set((pad.l || clicks) && has_gun && !dashes, IN_SHOULDERS);
        set(
            pressed(pad.b, had_b),
            if rides { IN_B } else { IN_BACK | IN_B },
        );
        set(self.presses_l && self.status & FLAG_JUMPING != 0, IN_BACK);
    }

    /// `makeHistory`.
    fn remember_stick(&mut self) {
        if self.mag <= 0.0 {
            self.turned = 0;
            return;
        }
        self.turns[self.turned] = self.stick_yaw;
        self.turned += 1;
        if self.turned == STICK_ROTATE_TIME {
            self.turns.copy_within(1.., 0);
            self.turned -= 1;
        }
    }

    /// `checkCurrentPlane`.
    fn look_around(&mut self, world: &impl World) {
        if self.does(FLAG_DEMO) {
            return;
        }
        self.thick = self.thickness();
        (self.floor_y, self.floor) = world.ground(self.pos + Vec3::Y * 25.0);
        (self.roof_y, self.roof) = world.roof(self.pos + Vec3::Y * 80.0);
        self.meet_harm(world);
        if self.floor.legal {
            self.slope_yaw = yaw_of(self.floor.normal);
            if self.slips() {
                self.input |= IN_SLIP;
            }
            if self.pos.y > self.floor_y + 100.0 {
                self.input |= IN_OFF_FLOOR;
            }
        }
    }

    /// `checkRideMovement`: what moves him.
    fn ride_along(&mut self, world: &impl World) {
        let mut object = None;
        if let Some(under) = self.floor.object {
            let pounds = self.status == HIP_DROP && matches!(self.state, 2 | 3);
            if pounds || !self.in_air() && self.touches_ground() {
                object = Some(under);
            }
        }
        if self.does(FLAG_ON_WALL) {
            let mut ahead = self.pos + 40.0 * Vec3::new(sins(self.face), 0.0, coss(self.face));
            let wall = self.wall_plane(world, &mut ahead, 50.0, self.thick);
            object = wall.and_then(|wall| wall.object).or(object);
        }
        let Some(object) = object else {
            self.ride = None;
            return;
        };
        match self.ride {
            Some(ride) if ride.object == object => {
                self.pos = world.out_of_object(object, ride.place);
                let yaw = world.object_yaw(object);
                self.face = self.face.wrapping_add(yaw.wrapping_sub(ride.yaw));
                self.ride = Some(Ride { yaw, ..ride });
            }
            _ => self.board(world, object),
        }
    }

    /// `receiveMessage(HIT_MESSAGE_SUPER_HIP_DROP)` to what may be a fence. Whether it turns with him.
    fn strikes_fence(&mut self, world: &impl World, object: Option<Support>) -> bool {
        self.struck_fence = object.map(|object| (object, self.pos));
        object.is_some_and(|object| world.turns(object))
    }

    fn board(&mut self, world: &impl World, object: Support) {
        self.ride = Some(Ride {
            object,
            place: world.to_object(object, self.pos),
            yaw: world.object_yaw(object),
        });
    }

    /// `checkReturn`, and `checkEnforceJump`: springy ground.
    fn stands(&mut self) {
        if self.invincible == 0 && self.floor.legal {
            self.fall_from = self.pos.y;
        }
        if self.floor.legal
            && self.floor.bounces()
            && self.touches_ground()
            && self.prev_status & FLAG_JUMPING != 0
        {
            self.change(FORCE_JUMP, 0);
        }
    }

    /// Whether he stands on something, to the simulator.
    pub(super) fn grounded(&self) -> bool {
        !self.does(FLAG_JUMPING | FLAG_SWIMMING)
            && self.status & TYPE_MASK != TYPE_SPECIAL
            && self.touches_ground()
    }

    /// Which jump of the three this is.
    pub(super) fn jump_stage(&self) -> u32 {
        match self.status {
            JUMP | JUMP_SLIP | LAND_SLIP => 1,
            SECOND_JUMP | SEC_JUMP_SLIP => 2,
            ULTRA_JUMP | ULTRA_JUMP_SLIP => 3,
            _ => 0,
        }
    }

    /// `playerControl`: one update, and whether he fell out of the world.
    pub(super) fn tick(&mut self, world: &impl World, pad: &Pad) -> bool {
        let touched = pad.last.then(|| world.pole(self.pos, self.reach)).flatten();
        self.prev_pos = self.pos;
        self.struck_fence = None;
        self.goop.smears = None;
        self.input = 0;
        self.read(pad);
        self.remember_stick();
        self.look_around(world);
        self.ride_along(world);
        self.meet_yoshi(world);
        if let Some(pole) = touched {
            self.meet_pole(world, pole);
        }
        self.steer_yoshi(world);
        if !self.input(IN_STICK | IN_A) {
            self.input |= IN_NEUTRAL;
        }
        // Each status may hand over to the next within the update.
        for _ in 0..16 {
            let again = match self.status & TYPE_MASK {
                TYPE_WAITING => self.wait_main(world),
                TYPE_RUNNING => self.move_main(world),
                TYPE_JUMPING => self.jump_main(world),
                TYPE_SWIMMING => self.swim_main(world),
                TYPE_SPECIAL => self.special_main(world),
                TYPE_ACTION => self.action_main(world),
                TYPE_DEMO => self.demo_main(),
                _ => false,
            };
            if !again {
                break;
            }
        }
        self.move_arms(pad.r);
        // `thinkSituation`: a trampoline forgets how hard he fell.
        self.landing_speed = (self.landing_speed + 1.0).min(0.0);
        let (abyss, under) = world.any_ground(self.pos - Vec3::Y * self.vel.y);
        if under.kind == 0x0800 && abyss > self.pos.y {
            self.health = 0;
            return true;
        }
        self.meet_water(world);
        self.invincible = (self.invincible - 1).max(0);
        // `checkRideReCalc`.
        if let Some(ride) = &mut self.ride {
            ride.place = world.to_object(ride.object, self.pos);
        }
        self.meet_goop(world);
        self.work_gun(pad.r, self.changes_nozzle);
        self.move_yoshi(world);
        self.next_frame();
        if pad.last {
            self.meet_wire(world);
        }
        false
    }
}
