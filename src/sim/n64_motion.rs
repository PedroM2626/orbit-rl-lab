//! Super Mario 64's Mario: what he does each 30 Hz control, in the game's own units and angles.
//!
//! This follows `mario.c`, `mario_step.c` and the `mario_actions_*.c` of the decompilation function by function: the
//! names of the actions, inputs and animations are the game's, and so is the order in which it does things. Lengths
//! are its units (a hundredth of a metre), speeds units per control, and angles 16-bit turns. What he touches comes
//! from a [`World`], which `n64_body` makes of the level.
use super::Support;
use glam::Vec3;

mod airborne;
mod automatic;
mod moving;
mod names;
mod stationary;

pub(super) use names::*;

/// `gLevelLimits`: what a search of the course answers where there is no floor, and no ceiling.
pub(super) const NO_FLOOR: f32 = -11000.0;
pub(super) const NO_CEILING: f32 = 20000.0;

/// One triangle he touches.
#[derive(Clone, Copy, Debug)]
pub(super) struct Surface {
    pub normal: Vec3,
    /// The game's surface type and force.
    pub kind: u16,
    pub force: i16,
    /// What moves it, if anything does.
    pub object: Option<Support>,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            normal: Vec3::Y,
            kind: 0,
            force: 0,
            object: None,
        }
    }
}

/// A pole or a tree: which one, its foot and how tall it is.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pole {
    pub index: usize,
    pub foot: Vec3,
    pub height: f32,
}

/// The searches of `surface_collision.c`.
pub(super) trait World {
    /// `find_floor`: the floor under a point, whose own height may be up to 78 units below the floor's.
    fn floor(&self, at: Vec3) -> (f32, Option<Surface>);
    /// `find_ceil`: the ceiling above a point.
    fn ceiling(&self, at: Vec3) -> (f32, Option<Surface>);
    /// `f32_find_wall_collision`: the point pushed out of the walls near it, and the last of them.
    fn walls(&self, at: Vec3, offset: f32, radius: f32) -> (Vec3, Option<Surface>);
    /// `detect_object_collisions`: a pole that Mario, `height` tall, touches.
    fn pole(&self, feet: Vec3, height: f32) -> Option<Pole>;
}

/// The controller during one control.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Buttons {
    /// The stick, from -64 to 64, right and up.
    pub stick: [f32; 2],
    /// Where in the world it points.
    pub yaw: i16,
    pub a: bool,
    pub b: bool,
    pub z: bool,
}

const INPUT_NONZERO_ANALOG: u16 = 0x0001;
const INPUT_A_PRESSED: u16 = 0x0002;
const INPUT_OFF_FLOOR: u16 = 0x0004;
const INPUT_ABOVE_SLIDE: u16 = 0x0008;
const INPUT_UNKNOWN_5: u16 = 0x0020;
const INPUT_SQUISHED: u16 = 0x0040;
const INPUT_A_DOWN: u16 = 0x0080;
const INPUT_B_PRESSED: u16 = 0x2000;
const INPUT_Z_DOWN: u16 = 0x4000;
const INPUT_Z_PRESSED: u16 = 0x8000;

const MARIO_UNKNOWN_08: u32 = 0x0000_0100;
const MARIO_PUNCHING: u32 = 0x0010_0000;
const MARIO_KICKING: u32 = 0x0020_0000;
const MARIO_TRIPPING: u32 = 0x0040_0000;

pub(super) const ACT_GROUP_MASK: u32 = 0x1C0;
const ACT_GROUP_STATIONARY: u32 = 0x000;
const ACT_GROUP_MOVING: u32 = 0x040;
const ACT_GROUP_AIRBORNE: u32 = 0x080;
pub(super) const ACT_GROUP_CUTSCENE: u32 = 0x100;
const ACT_GROUP_AUTOMATIC: u32 = 0x140;
const ACT_GROUP_OBJECT: u32 = 0x180;
const ACT_FLAG_MOVING: u32 = 1 << 10;
pub(super) const ACT_FLAG_AIR: u32 = 1 << 11;
const ACT_FLAG_INTANGIBLE: u32 = 1 << 12;
const ACT_FLAG_SHORT_HITBOX: u32 = 1 << 15;
const ACT_FLAG_ON_POLE: u32 = 1 << 20;
const ACT_FLAG_HANGING: u32 = 1 << 21;
const ACT_FLAG_INVULNERABLE: u32 = 1 << 17;
const ACT_FLAG_ALLOW_VERTICAL_WIND_ACTION: u32 = 1 << 24;
const ACT_FLAG_CONTROL_JUMP_HEIGHT: u32 = 1 << 25;

const SURFACE_BURNING: u16 = 0x0001;
const SURFACE_HANGABLE: u16 = 0x0005;
const SURFACE_SLOW: u16 = 0x0009;
const SURFACE_DEATH_PLANE: u16 = 0x000A;
const SURFACE_VERY_SLIPPERY: u16 = 0x0013;
const SURFACE_SLIPPERY: u16 = 0x0014;
const SURFACE_NOT_SLIPPERY: u16 = 0x0015;
const SURFACE_SHALLOW_QUICKSAND: u16 = 0x0021;
const SURFACE_DEEP_QUICKSAND: u16 = 0x0022;
const SURFACE_INSTANT_QUICKSAND: u16 = 0x0023;
const SURFACE_DEEP_MOVING_QUICKSAND: u16 = 0x0024;
const SURFACE_SHALLOW_MOVING_QUICKSAND: u16 = 0x0025;
const SURFACE_QUICKSAND: u16 = 0x0026;
const SURFACE_MOVING_QUICKSAND: u16 = 0x0027;
const SURFACE_HORIZONTAL_WIND: u16 = 0x002C;
const SURFACE_INSTANT_MOVING_QUICKSAND: u16 = 0x002D;
const SURFACE_VERTICAL_WIND: u16 = 0x0038;

pub(super) const TERRAIN_SNOW: u8 = 2;
pub(super) const TERRAIN_SAND: u8 = 3;
pub(super) const TERRAIN_SLIDE: u8 = 6;

/// The simulator's stick is the world's: up on it points along yaw 0, away from a camera that looks that way.
const CAMERA_YAW: i16 = i16::MIN;

/// What one step on the ground, and one in the air, met.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroundStep {
    LeftGround,
    None,
    HitWall,
    /// Met a wall that ends only this quarter of the step.
    HitWallGoesOn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AirStep {
    None,
    Landed,
    HitWall,
    GrabbedLedge,
    GrabbedCeiling,
    HitLavaWall,
}

/// `struct MarioState`, and of his object what the actions read.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mario {
    pub action: u32,
    pub prev_action: u32,
    pub action_state: u16,
    pub action_timer: u16,
    pub action_arg: u32,
    pub input: u16,
    pub flags: u32,
    /// The buttons held at the last control.
    pub held: [bool; 3],
    stick: [f32; 2],
    intended_mag: f32,
    intended_yaw: i16,
    pub invinc_timer: i16,
    /// Another object hurts him: the yaw towards it, and the damage.
    pub hit: Option<(i16, u16)>,
    frames_since_a: u8,
    frames_since_b: u8,
    pub wall_kick_timer: u8,
    pub double_jump_timer: u8,
    pub face_angle: [i16; 3],
    pub slide_yaw: i16,
    pub pos: Vec3,
    pub vel: Vec3,
    pub forward_vel: f32,
    pub slide_vel: [f32; 2],
    pub wall: Option<Surface>,
    pub ceil: Option<Surface>,
    pub floor: Surface,
    pub floor_found: bool,
    pub ceil_height: f32,
    pub floor_height: f32,
    floor_angle: i16,
    pub peak_height: f32,
    pub squish_timer: u8,
    pub hurt_counter: u16,
    pub heal_counter: u16,
    pub health: i32,
    pub quicksand_depth: f32,
    /// `animInfo`: the animation and its frame, one short of the first until it has been shown.
    pub anim: i16,
    pub anim_frame: i16,
    long_jump_is_slow: bool,
    steep_jump_yaw: i16,
    burn_timer: i32,
    /// The pole he holds or held last, `oMarioPolePos` and `oMarioPoleYawVel`.
    pub pole: Option<Pole>,
    pub pole_pos: f32,
    pole_yaw_vel: i32,
    /// `gGlobalTimer`.
    pub timer: u32,
    /// `curTerrain`.
    pub terrain: u8,
}

/// `sins`: a 16-bit turn's sine from the game's table of 4,096 steps.
pub(super) fn sins(angle: i16) -> f32 {
    let step = u32::from(angle as u16 >> 4);
    let (quarter, part) = (step >> 10, step & 0x3FF);
    let part = if quarter & 1 == 1 { 1024 - part } else { part };
    let value = (f64::from(part) * core::f64::consts::PI / 2048.0).sin() as f32;
    if quarter >= 2 {
        -value
    } else {
        value
    }
}

pub(super) fn coss(angle: i16) -> f32 {
    sins(angle.wrapping_add(0x4000))
}

/// `atan2_lookup`, whose table has 1,025 steps of the smaller part over the larger.
fn atan2_lookup(y: f32, x: f32) -> i32 {
    let step = if x == 0.0 {
        0
    } else {
        (y / x * 1024.0 + 0.5) as i32
    };
    let turns = (f64::from(step) / 1024.0).atan() / core::f64::consts::PI;
    (turns * 32768.0 + 0.5) as i32
}

/// `atan2s`: with (z, x) it gives a yaw.
pub(super) fn atan2s(y: f32, x: f32) -> i16 {
    let angle = if x >= 0.0 {
        if y >= 0.0 {
            if y >= x {
                atan2_lookup(x, y)
            } else {
                0x4000 - atan2_lookup(y, x)
            }
        } else if -y < x {
            0x4000 + atan2_lookup(-y, x)
        } else {
            0x8000 - atan2_lookup(x, -y)
        }
    } else if y < 0.0 {
        if -y >= -x {
            0x8000 + atan2_lookup(-x, -y)
        } else {
            0xC000 - atan2_lookup(-y, -x)
        }
    } else if y < -x {
        0xC000 + atan2_lookup(y, -x)
    } else {
        -atan2_lookup(-x, y)
    };
    angle as i16
}

fn approach_s32(current: i32, target: i32, up: i32, down: i32) -> i32 {
    if current < target {
        (current + up).min(target)
    } else {
        (current - down).max(target)
    }
}

fn approach_f32(current: f32, target: f32, up: f32, down: f32) -> f32 {
    if current < target {
        (current + up).min(target)
    } else {
        (current - down).max(target)
    }
}

/// Whether a 16-bit turn lies within a quarter of straight ahead.
fn ahead(angle: i16) -> bool {
    angle > -0x4000 && angle < 0x4000
}

/// An animation's first frame, the one after its last, and whether it starts again.
fn animation(id: i16) -> (i16, i16, bool) {
    match id {
        0 => (0, 34, false),
        1 | 44 => (0, 80, false),
        4 => (0, 33, false),
        5 => (0, 90, true),
        6 | 77 => (0, 12, false),
        8 => (1, 20, false),
        9 => (0, 52, true),
        10 => (0, 36, false),
        11 | 26 | 203 => (0, 17, false),
        12 => (16, 17, false),
        13 => (0, 112, true),
        16 => (1, 18, false),
        17 | 52 | 59 => (0, 16, false),
        18 | 75 => (0, 18, false),
        19 => (0, 23, false),
        20 | 40 | 144 => (0, 15, false),
        21 => (0, 15, true),
        25 => (0, 86, false),
        27 | 127 | 128 => (0, 64, true),
        28 | 105 | 150 | 190 => (0, 10, false),
        41 | 111 | 112 => (0, 10, true),
        133 => (0, 40, true),
        51 | 135 | 198 | 199 => (0, 50, true),
        53 => (0, 54, false),
        57 | 62 => (0, 155, false),
        58 | 80 | 151 => (0, 6, false),
        60 => (0, 11, false),
        61 => (10, 11, false),
        72 => (0, 77, true),
        76 => (0, 9, false),
        78 => (22, 38, false),
        79 | 201 => (0, 21, false),
        83 => (0, 25, false),
        85 => (0, 152, false),
        87 => (9, 24, false),
        90 => (0, 38, false),
        92 | 136 => (0, 20, false),
        93 => (0, 19, false),
        102 => (0, 26, false),
        103 => (0, 5, false),
        104 => (0, 4, false),
        106 => (0, 13, false),
        108 => (0, 27, true),
        113 | 116 | 117 | 191 => (0, 24, false),
        114 => (0, 72, true),
        118 => (0, 100, false),
        119 => (0, 100, true),
        120 => (0, 149, true),
        123 | 124 | 195..=197 => (0, 30, false),
        126 | 152 => (0, 90, true),
        129 => (0, 50, false),
        130 => (0, 67, false),
        131 => (0, 59, false),
        132 => (0, 64, false),
        134 | 138 => (0, 40, false),
        137 => (20, 20, false),
        140 | 154 | 155 => (0, 8, false),
        141 => (0, 14, false),
        143 => (1, 20, false),
        145 => (0, 8, true),
        146 => (27, 116, true),
        153 => (0, 92, true),
        186 => (0, 20, true),
        189 => (1, 18, false),
        192 => (0, 32, false),
        193 => (0, 36, false),
        200 => (6, 20, false),
        202 => (25, 30, true),
        207 => (0, 42, false),
        // 2, 7, 14, 15, 45, 86, 148, 188, 204: a single pose.
        _ => (0, 1, false),
    }
}

/// The two that play from their last frame to their first.
fn backwards(id: i16) -> bool {
    matches!(id, 12 | 112)
}

impl Mario {
    /// `init_mario`: standing at `pos`, which the first search of the floor corrects.
    pub(super) fn new(pos: Vec3, yaw: i16) -> Self {
        Self {
            action: ACT_IDLE,
            prev_action: 0,
            action_state: 0,
            action_timer: 0,
            action_arg: 0,
            input: 0,
            flags: 0,
            held: [false; 3],
            stick: [0.0; 2],
            intended_mag: 0.0,
            intended_yaw: yaw,
            invinc_timer: 0,
            hit: None,
            frames_since_a: 0xFF,
            frames_since_b: 0xFF,
            wall_kick_timer: 0,
            double_jump_timer: 0,
            face_angle: [0, yaw, 0],
            slide_yaw: 0,
            pos,
            vel: Vec3::ZERO,
            forward_vel: 0.0,
            slide_vel: [0.0; 2],
            wall: None,
            ceil: None,
            floor: Surface::default(),
            floor_found: true,
            ceil_height: NO_CEILING,
            floor_height: pos.y,
            floor_angle: 0,
            peak_height: pos.y,
            squish_timer: 0,
            hurt_counter: 0,
            heal_counter: 0,
            health: 0x880,
            quicksand_depth: 0.0,
            anim: ANIM_IDLE_HEAD_LEFT,
            anim_frame: 0,
            long_jump_is_slow: false,
            steep_jump_yaw: 0,
            burn_timer: 0,
            pole: None,
            pole_pos: 0.0,
            pole_yaw_vel: 0,
            timer: 0,
            terrain: 0,
        }
    }

    fn has(&self, input: u16) -> bool {
        self.input & input != 0
    }

    pub(super) fn does(&self, flag: u32) -> bool {
        self.action & flag != 0
    }

    pub(super) fn yaw(&self) -> i16 {
        self.face_angle[1]
    }

    /// `set_mario_animation`: goes on with the animation he is in, or starts another.
    fn set_animation(&mut self, id: i16) -> i16 {
        if self.anim != id {
            self.anim = id;
            let (start, _, _) = animation(id);
            self.anim_frame = if backwards(id) { start + 1 } else { start - 1 };
        }
        self.anim_frame
    }

    /// `set_anim_to_frame`.
    fn set_animation_frame(&mut self, frame: i16) {
        self.anim_frame = if backwards(self.anim) {
            frame + 1
        } else {
            frame - 1
        };
    }

    fn is_anim_at_end(&self) -> bool {
        self.anim_frame + 1 == animation(self.anim).1
    }

    fn is_anim_past_end(&self) -> bool {
        self.anim_frame >= animation(self.anim).1 - 2
    }

    /// `geo_update_animation_frame`, when the frame is drawn.
    fn advance_animation(&mut self) {
        let (_, end, loops) = animation(self.anim);
        if backwards(self.anim) {
            self.anim_frame -= 1;
            if self.anim_frame < 0 {
                self.anim_frame = if loops { end - 1 } else { 0 };
            }
        } else {
            self.anim_frame += 1;
            if self.anim_frame >= end {
                // Every loop of his begins again at frame 0, even that of an animation that starts later.
                self.anim_frame = if loops { 0 } else { end - 1 };
            }
        }
    }

    pub(super) fn set_forward_vel(&mut self, speed: f32) {
        self.forward_vel = speed;
        self.slide_vel = [sins(self.yaw()) * speed, coss(self.yaw()) * speed];
        self.vel.x = self.slide_vel[0];
        self.vel.z = self.slide_vel[1];
    }

    fn slides(&self) -> bool {
        self.terrain == TERRAIN_SLIDE
    }

    /// `mario_get_floor_class`.
    fn floor_class(&self) -> u16 {
        let mut class = if self.slides() {
            SURFACE_VERY_SLIPPERY
        } else {
            0
        };
        match self.floor.kind {
            SURFACE_NOT_SLIPPERY | 0x37 | 0x7A => class = SURFACE_NOT_SLIPPERY,
            SURFACE_SLIPPERY | 0x2A | 0x35 | 0x79 => class = SURFACE_SLIPPERY,
            SURFACE_VERY_SLIPPERY | 0x2E | 0x36 | 0x73..=0x75 | 0x78 => {
                class = SURFACE_VERY_SLIPPERY;
            }
            _ => {}
        }
        if self.action == ACT_CRAWLING && self.floor.normal.y > 0.5 && class == 0 {
            class = SURFACE_NOT_SLIPPERY;
        }
        class
    }

    fn facing_downhill(&self) -> bool {
        ahead(self.floor_angle.wrapping_sub(self.yaw()))
    }

    fn floor_is_slippery(&self) -> bool {
        if self.slides() && self.floor.normal.y < 0.999_847_7 {
            return true;
        }
        let limit = match self.floor_class() {
            SURFACE_VERY_SLIPPERY => 0.984_807_7,
            SURFACE_SLIPPERY => 0.939_692_6,
            SURFACE_NOT_SLIPPERY => 0.0,
            _ => 0.788_010_8,
        };
        self.floor.normal.y <= limit
    }

    fn floor_is_slope(&self) -> bool {
        if self.slides() && self.floor.normal.y < 0.999_847_7 {
            return true;
        }
        let limit = match self.floor_class() {
            SURFACE_VERY_SLIPPERY => 0.996_194_7,
            SURFACE_SLIPPERY => 0.984_807_7,
            SURFACE_NOT_SLIPPERY => 0.939_692_6,
            _ => 0.965_925_8,
        };
        self.floor.normal.y <= limit
    }

    fn floor_is_steep(&self) -> bool {
        let limit = match self.floor_class() {
            SURFACE_VERY_SLIPPERY => 0.965_925_8,
            SURFACE_SLIPPERY => 0.939_692_6,
            _ => 0.866_025_4,
        };
        !self.facing_downhill() && self.floor.normal.y <= limit
    }

    /// `find_floor_height_relative_polar`.
    fn floor_height_at(&self, w: &impl World, yaw: i16, distance: f32) -> f32 {
        let yaw = self.yaw().wrapping_add(yaw);
        w.floor(self.pos + Vec3::new(sins(yaw) * distance, 100.0, coss(yaw) * distance))
            .0
    }

    fn set_steep_jump_action(&mut self) {
        self.steep_jump_yaw = self.yaw();
        if self.forward_vel > 0.0 {
            let up = self.floor_angle.wrapping_add(i16::MIN);
            let off = self.yaw().wrapping_sub(up);
            let y = sins(off) * self.forward_vel;
            let x = coss(off) * self.forward_vel * 0.75;
            self.forward_vel = (y * y + x * x).sqrt();
            self.face_angle[1] = atan2s(x, y).wrapping_add(up);
        }
        self.set_action(ACT_STEEP_JUMP, 0);
    }

    /// `set_mario_y_vel_based_on_fspeed`.
    fn launch(&mut self, speed: f32, share: f32) {
        self.vel.y = speed + self.forward_vel * share;
        if self.squish_timer != 0 || self.quicksand_depth > 1.0 {
            self.vel.y *= 0.5;
        }
    }

    fn set_action_airborne(&mut self, mut action: u32, arg: u32) -> u32 {
        if (self.squish_timer != 0 || self.quicksand_depth >= 1.0) && action == ACT_DOUBLE_JUMP {
            action = ACT_JUMP;
        }
        match action {
            ACT_DOUBLE_JUMP => {
                self.launch(52.0, 0.25);
                self.forward_vel *= 0.8;
            }
            ACT_BACKFLIP => {
                self.anim = -1;
                self.forward_vel = -16.0;
                self.launch(62.0, 0.0);
            }
            ACT_TRIPLE_JUMP => {
                self.launch(69.0, 0.0);
                self.forward_vel *= 0.8;
            }
            ACT_BURNING_JUMP => {
                self.vel.y = 31.5;
                self.forward_vel = 8.0;
            }
            ACT_JUMP => {
                self.anim = -1;
                self.launch(42.0, 0.25);
                self.forward_vel *= 0.8;
            }
            ACT_WALL_KICK_AIR | ACT_TOP_OF_POLE_JUMP => {
                self.launch(62.0, 0.0);
                if self.forward_vel < 24.0 {
                    self.forward_vel = 24.0;
                }
                self.wall_kick_timer = 0;
            }
            ACT_SIDE_FLIP => {
                self.launch(62.0, 0.0);
                self.forward_vel = 8.0;
                self.face_angle[1] = self.intended_yaw;
            }
            ACT_STEEP_JUMP => {
                self.anim = -1;
                self.launch(42.0, 0.25);
                self.face_angle[0] = -0x2000;
            }
            ACT_LAVA_BOOST => {
                self.vel.y = 84.0;
                if arg == 0 {
                    self.forward_vel = 0.0;
                }
            }
            ACT_DIVE => {
                let speed = self.forward_vel + 15.0;
                self.set_forward_vel(if speed > 48.0 { 48.0 } else { speed });
            }
            ACT_LONG_JUMP => {
                self.anim = -1;
                self.launch(30.0, 0.0);
                self.long_jump_is_slow = self.forward_vel <= 16.0;
                self.forward_vel *= 1.5;
                if self.forward_vel > 48.0 {
                    self.forward_vel = 48.0;
                }
            }
            ACT_SLIDE_KICK => {
                self.vel.y = 12.0;
                if self.forward_vel < 32.0 {
                    self.forward_vel = 32.0;
                }
            }
            ACT_JUMP_KICK => self.vel.y = 20.0,
            _ => {}
        }
        self.peak_height = self.pos.y;
        self.flags |= MARIO_UNKNOWN_08;
        action
    }

    fn set_action_moving(&mut self, action: u32) -> u32 {
        match action {
            ACT_WALKING => {
                let least = if self.intended_mag < 8.0 {
                    self.intended_mag
                } else {
                    8.0
                };
                if self.floor_class() != SURFACE_VERY_SLIPPERY
                    && 0.0 <= self.forward_vel
                    && self.forward_vel < least
                {
                    self.forward_vel = least;
                }
                action
            }
            ACT_BEGIN_SLIDING if self.facing_downhill() => ACT_BUTT_SLIDE,
            ACT_BEGIN_SLIDING => ACT_STOMACH_SLIDE,
            _ => action,
        }
    }

    /// `set_mario_action`. Like the game's, it always answers that the action changed.
    pub(super) fn set_action(&mut self, action: u32, arg: u32) -> bool {
        let action = match action & ACT_GROUP_MASK {
            ACT_GROUP_MOVING => self.set_action_moving(action),
            ACT_GROUP_AIRBORNE => self.set_action_airborne(action, arg),
            _ => action,
        };
        self.prev_action = self.action;
        self.action = action;
        self.action_arg = arg;
        self.action_state = 0;
        self.action_timer = 0;
        true
    }

    fn set_jump_from_landing(&mut self) -> bool {
        if self.quicksand_depth >= 11.0 {
            return self.set_action(ACT_QUICKSAND_JUMP_LAND, 0);
        }
        if self.floor_is_steep() {
            self.set_steep_jump_action();
        } else {
            let fresh = self.double_jump_timer != 0 && self.squish_timer == 0;
            let action = match self.prev_action {
                ACT_JUMP_LAND | ACT_FREEFALL_LAND | ACT_SIDE_FLIP_LAND_STOP if fresh => {
                    ACT_DOUBLE_JUMP
                }
                ACT_DOUBLE_JUMP_LAND if fresh && self.forward_vel > 20.0 => ACT_TRIPLE_JUMP,
                _ => ACT_JUMP,
            };
            self.set_action(action, 0);
        }
        self.double_jump_timer = 0;
        true
    }

    fn set_jumping_action(&mut self, action: u32, arg: u32) -> bool {
        if self.quicksand_depth >= 11.0 {
            return self.set_action(ACT_QUICKSAND_JUMP_LAND, 0);
        }
        if self.floor_is_steep() {
            self.set_steep_jump_action();
        } else {
            self.set_action(action, arg);
        }
        true
    }

    fn check_common_action_exits(&mut self) -> bool {
        if self.has(INPUT_A_PRESSED) {
            return self.set_action(ACT_JUMP, 0);
        }
        if self.has(INPUT_OFF_FLOOR) {
            return self.set_action(ACT_FREEFALL, 0);
        }
        if self.has(INPUT_NONZERO_ANALOG) {
            return self.set_action(ACT_WALKING, 0);
        }
        if self.has(INPUT_ABOVE_SLIDE) {
            return self.set_action(ACT_BEGIN_SLIDING, 0);
        }
        false
    }

    /// `update_mario_inputs`.
    fn update_inputs(&mut self, w: &impl World, buttons: &Buttons, crushes: bool) {
        self.input = 0;
        let [a, b, z] = self.held;
        if buttons.a {
            self.input |= INPUT_A_DOWN;
            if !a {
                self.input |= INPUT_A_PRESSED;
            }
        }
        if self.squish_timer == 0 {
            if buttons.b && !b {
                self.input |= INPUT_B_PRESSED;
            }
            if buttons.z {
                self.input |= INPUT_Z_DOWN;
                if !z {
                    self.input |= INPUT_Z_PRESSED;
                }
            }
        }
        self.held = [buttons.a, buttons.b, buttons.z];
        let since = |pressed: bool, frames: u8| {
            if pressed {
                0
            } else {
                frames.saturating_add(1)
            }
        };
        self.frames_since_a = since(self.has(INPUT_A_PRESSED), self.frames_since_a);
        self.frames_since_b = since(self.has(INPUT_B_PRESSED), self.frames_since_b);

        self.stick = buttons.stick;
        let push = self.stick_mag() / 64.0;
        let mag = push * push * 64.0;
        self.intended_mag = if self.squish_timer == 0 {
            mag / 2.0
        } else {
            mag / 8.0
        };
        if self.intended_mag > 0.0 {
            self.intended_yaw = buttons.yaw;
            self.input |= INPUT_NONZERO_ANALOG;
        } else {
            self.intended_yaw = self.yaw();
        }

        let shown = self.pos;
        self.pos = w.walls(self.pos, 60.0, 50.0).0;
        self.pos = w.walls(self.pos, 30.0, 24.0).0;
        let (mut height, mut floor) = w.floor(self.pos);
        if floor.is_none() {
            self.pos = shown;
            (height, floor) = w.floor(self.pos);
        }
        self.floor_height = height;
        self.floor_found = floor.is_some();
        (self.ceil_height, self.ceil) = w.ceiling(self.pos.with_y(height + 80.0));
        if let Some(floor) = floor {
            self.floor = floor;
            self.floor_angle = atan2s(floor.normal.z, floor.normal.x);
            if self.floor_is_slippery() {
                self.input |= INPUT_ABOVE_SLIDE;
            }
            if crushes
                && (floor.object.is_some() || self.ceil.is_some_and(|ceil| ceil.object.is_some()))
            {
                let room = self.ceil_height - self.floor_height;
                if (0.0..=150.0).contains(&room) {
                    self.input |= INPUT_SQUISHED;
                }
            }
            if self.pos.y > self.floor_height + 100.0 {
                self.input |= INPUT_OFF_FLOOR;
            }
        }
        if !self.has(INPUT_NONZERO_ANALOG | INPUT_A_PRESSED) {
            self.input |= INPUT_UNKNOWN_5;
        }
        self.wall_kick_timer = self.wall_kick_timer.saturating_sub(1);
        self.double_jump_timer = self.double_jump_timer.saturating_sub(1);
    }

    fn stick_mag(&self) -> f32 {
        let [x, y] = self.stick;
        (x * x + y * y).sqrt().min(64.0)
    }

    /// `mario_handle_special_floors`; answers whether the floor kills him.
    fn handle_special_floors(&mut self) -> bool {
        if self.action & ACT_GROUP_MASK == ACT_GROUP_CUTSCENE {
            return false;
        }
        match self.floor.kind {
            SURFACE_DEATH_PLANE | SURFACE_VERTICAL_WIND => {
                return self.pos.y < self.floor_height + 2048.0;
            }
            SURFACE_BURNING
                if !self.does(ACT_FLAG_AIR) && self.pos.y < self.floor_height + 10.0 =>
            {
                self.hurt_counter += 12;
                self.set_action(ACT_LAVA_BOOST, 0);
            }
            _ => {}
        }
        false
    }

    /// `execute_mario_action`: one control of his. Answers whether a floor that kills took him.
    /// `crushes`: moving floors and ceilings crush, which libsm64 has not.
    pub(super) fn tick(&mut self, w: &impl World, buttons: &Buttons, crushes: bool) -> bool {
        self.timer = self.timer.wrapping_add(1);
        self.flags &= 0x00FF_FFFF;
        self.update_inputs(w, buttons, crushes);
        let dies = self.floor_found && self.handle_special_floors();
        self.process_interactions(w);
        if !self.floor_found {
            return dies;
        }
        // Two actions never send him back and forth; the bound is for a bad level.
        for _ in 0..32 {
            let again = match self.action & ACT_GROUP_MASK {
                ACT_GROUP_STATIONARY => self.execute_stationary_action(w),
                ACT_GROUP_MOVING => self.execute_moving_action(w),
                ACT_GROUP_AIRBORNE => self.execute_airborne_action(w),
                ACT_GROUP_AUTOMATIC => self.execute_automatic_action(w),
                ACT_GROUP_OBJECT => self.execute_object_action(w),
                _ => self.execute_cutscene_action(w),
            };
            if !again {
                break;
            }
        }
        // `squish_mario_model`.
        if self.squish_timer != 0xFF {
            self.squish_timer = self.squish_timer.saturating_sub(1);
        }
        self.update_health();
        self.advance_animation();
        dies
    }

    /// `update_mario_health`, out of the water.
    fn update_health(&mut self) {
        if self.health >= 0x100 {
            if self.heal_counter > 0 {
                self.health += 0x40;
                self.heal_counter -= 1;
            }
            if self.hurt_counter > 0 {
                self.health -= 0x40;
                self.hurt_counter -= 1;
            }
            self.health = self.health.min(0x880);
            if self.health < 0x100 {
                self.health = 0xFF;
            }
        }
    }

    /// Of `mario_process_interactions` and `check_kick_or_punch_wall` what needs no other object.
    fn process_interactions(&mut self, w: &impl World) {
        self.interact_pole(w);
        if let Some((to, damage)) = self.hit.take() {
            if self.invinc_timer == 0 && !self.does(ACT_FLAG_INVULNERABLE | ACT_FLAG_INTANGIBLE) {
                self.take_damage_and_knock_back(to, damage);
            }
        }
        if self.invinc_timer > 0 {
            self.invinc_timer -= 1;
        }
        if self.flags & (MARIO_PUNCHING | MARIO_KICKING | MARIO_TRIPPING) != 0 {
            let yaw = self.yaw();
            let reach = Vec3::new(sins(yaw), 0.0, coss(yaw)) * 50.0;
            let probe = self.pos + reach;
            if w.walls(probe, 80.0, 5.0).1.is_some() {
                if self.action != ACT_MOVE_PUNCHING || self.forward_vel >= 0.0 {
                    if self.action == ACT_PUNCHING {
                        self.action = ACT_MOVE_PUNCHING;
                    }
                    self.set_forward_vel(-48.0);
                } else if self.does(ACT_FLAG_AIR) {
                    self.set_forward_vel(-16.0);
                }
            }
        }
        self.flags &= !(MARIO_PUNCHING | MARIO_KICKING | MARIO_TRIPPING);
    }

    /// `take_damage_and_knock_back`, out of the water and with his cap on.
    fn take_damage_and_knock_back(&mut self, to: i16, damage: u16) {
        self.hurt_counter += 4 * damage;
        let left = self.health - 0x40 * i32::from(self.hurt_counter);
        let strength = if left < 0x100 || damage >= 4 {
            2
        } else {
            usize::from(damage >= 2)
        };
        let air = self.does(ACT_FLAG_AIR | ACT_FLAG_ON_POLE | ACT_FLAG_HANGING);
        let faces = (-0x4000..=0x4000).contains(&to.wrapping_sub(self.yaw()));
        self.face_angle[1] = to;
        if self.forward_vel < 16.0 {
            self.set_forward_vel(16.0);
        }
        let action = if faces {
            self.forward_vel *= -1.0;
            [
                [
                    ACT_SOFT_BACKWARD_GROUND_KB,
                    ACT_BACKWARD_GROUND_KB,
                    ACT_HARD_BACKWARD_GROUND_KB,
                ],
                [
                    ACT_BACKWARD_AIR_KB,
                    ACT_BACKWARD_AIR_KB,
                    ACT_HARD_BACKWARD_AIR_KB,
                ],
            ]
        } else {
            self.face_angle[1] = to.wrapping_add(i16::MIN);
            [
                [
                    ACT_SOFT_FORWARD_GROUND_KB,
                    ACT_FORWARD_GROUND_KB,
                    ACT_HARD_FORWARD_GROUND_KB,
                ],
                [
                    ACT_FORWARD_AIR_KB,
                    ACT_FORWARD_AIR_KB,
                    ACT_HARD_FORWARD_AIR_KB,
                ],
            ]
        }[usize::from(air)][strength];
        self.set_action(action, u32::from(damage));
    }

    /// Whether he is on a floor or holds the edge of one.
    pub(super) fn grounded(&self) -> bool {
        !self.does(ACT_FLAG_AIR | ACT_FLAG_ON_POLE | ACT_FLAG_HANGING)
    }

    /// The pole he is on.
    pub(super) fn held_pole(&self) -> Option<usize> {
        self.pole
            .filter(|_| self.does(ACT_FLAG_ON_POLE))
            .map(|pole| pole.index)
    }

    /// Which jump of three he makes, or has just landed from.
    pub(super) fn jump_stage(&self) -> u32 {
        match self.action {
            ACT_JUMP => 1,
            ACT_DOUBLE_JUMP => 2,
            ACT_TRIPLE_JUMP => 3,
            _ if self.double_jump_timer == 0 => 0,
            ACT_JUMP_LAND | ACT_FREEFALL_LAND | ACT_SIDE_FLIP_LAND => 1,
            ACT_DOUBLE_JUMP_LAND => 2,
            _ => 0,
        }
    }

    /// Whether he lies dead or sinks: nothing brings him back.
    pub(super) fn is_dying(&self) -> bool {
        self.action & ACT_GROUP_MASK == ACT_GROUP_CUTSCENE
            && !matches!(
                self.action,
                ACT_SQUISHED
                    | ACT_HEAD_STUCK_IN_GROUND
                    | ACT_BUTT_STUCK_IN_GROUND
                    | ACT_FEET_STUCK_IN_GROUND
            )
    }

    /// `mario_bonk_reflection`.
    fn bonk_reflection(&mut self, turn_back: bool) {
        if let Some(wall) = self.wall {
            let wall = atan2s(wall.normal.z, wall.normal.x);
            self.face_angle[1] = wall.wrapping_sub(self.yaw().wrapping_sub(wall));
        }
        if turn_back {
            self.set_forward_vel(-self.forward_vel);
        } else {
            self.face_angle[1] = self.yaw().wrapping_add(i16::MIN);
        }
    }

    /// `mario_update_quicksand`; answers whether the sand has him.
    fn update_quicksand(&mut self, sinking: f32) -> bool {
        if self.quicksand_depth < 1.1 {
            self.quicksand_depth = 1.1;
        }
        let deepest = match self.floor.kind {
            SURFACE_SHALLOW_QUICKSAND => 10.0,
            SURFACE_SHALLOW_MOVING_QUICKSAND => 25.0,
            SURFACE_QUICKSAND | SURFACE_MOVING_QUICKSAND => 60.0,
            SURFACE_DEEP_QUICKSAND | SURFACE_DEEP_MOVING_QUICKSAND => {
                self.quicksand_depth += sinking;
                return self.quicksand_depth >= 160.0 && self.set_action(ACT_QUICKSAND_DEATH, 0);
            }
            SURFACE_INSTANT_QUICKSAND | SURFACE_INSTANT_MOVING_QUICKSAND => {
                return self.set_action(ACT_QUICKSAND_DEATH, 0);
            }
            _ => {
                self.quicksand_depth = 0.0;
                return false;
            }
        };
        self.quicksand_depth = (self.quicksand_depth + sinking).min(deepest);
        false
    }

    fn push_off_steep_floor(&mut self, action: u32) -> bool {
        if ahead(self.floor_angle.wrapping_sub(self.yaw())) {
            self.forward_vel = 16.0;
            self.face_angle[1] = self.floor_angle;
        } else {
            self.forward_vel = -16.0;
            self.face_angle[1] = self.floor_angle.wrapping_add(i16::MIN);
        }
        self.set_action(action, 0)
    }

    fn update_moving_sand(&mut self) -> bool {
        if !matches!(
            self.floor.kind,
            SURFACE_DEEP_MOVING_QUICKSAND
                | SURFACE_SHALLOW_MOVING_QUICKSAND
                | SURFACE_MOVING_QUICKSAND
                | SURFACE_INSTANT_MOVING_QUICKSAND
        ) {
            return false;
        }
        let angle = self.floor.force << 8;
        let speed = match self.floor.force >> 8 {
            0 => 12.0,
            1 => 8.0,
            2 => 4.0,
            _ => 0.0,
        };
        self.vel.x += speed * sins(angle);
        self.vel.z += speed * coss(angle);
        true
    }

    fn update_windy_ground(&mut self) -> bool {
        if self.floor.kind != SURFACE_HORIZONTAL_WIND {
            return false;
        }
        let angle = self.floor.force << 8;
        let speed = if self.does(ACT_FLAG_MOVING) {
            let off = self.yaw().wrapping_sub(angle);
            let mut speed = if self.forward_vel > 0.0 {
                -self.forward_vel * 0.5
            } else {
                -8.0
            };
            if ahead(off) {
                speed *= -1.0;
            }
            speed * coss(off)
        } else {
            3.2 + (self.timer % 4) as f32
        };
        self.vel.x += speed * sins(angle);
        self.vel.z += speed * coss(angle);
        true
    }

    fn stop_and_set_height_to_floor(&mut self) {
        self.set_forward_vel(0.0);
        self.vel.y = 0.0;
        self.pos.y = self.floor_height;
    }

    fn stationary_ground_step(&mut self, w: &impl World) -> GroundStep {
        self.set_forward_vel(0.0);
        let sand = self.update_moving_sand();
        if self.update_windy_ground() || sand {
            return self.perform_ground_step(w);
        }
        self.pos.y = self.floor_height;
        GroundStep::None
    }

    fn ground_quarter_step(&mut self, w: &impl World, to: Vec3) -> GroundStep {
        let to = w.walls(to, 30.0, 24.0).0;
        let (to, upper) = w.walls(to, 60.0, 50.0);
        let (height, floor) = w.floor(to);
        let (ceil, _) = w.ceiling(to.with_y(height + 80.0));
        self.wall = upper;
        let Some(floor) = floor else {
            return GroundStep::HitWall;
        };
        if to.y > height + 100.0 {
            if to.y + 160.0 >= ceil {
                return GroundStep::HitWall;
            }
            self.pos = to;
            self.floor = floor;
            self.floor_height = height;
            return GroundStep::LeftGround;
        }
        if height + 160.0 >= ceil {
            return GroundStep::HitWall;
        }
        self.pos = to.with_y(height);
        self.floor = floor;
        self.floor_height = height;
        if let Some(wall) = upper {
            let off = atan2s(wall.normal.z, wall.normal.x).wrapping_sub(self.yaw());
            if (0x2AAA..=0x5555).contains(&off) || (-0x5555..=-0x2AAA).contains(&off) {
                return GroundStep::None;
            }
            return GroundStep::HitWallGoesOn;
        }
        GroundStep::None
    }

    fn perform_ground_step(&mut self, w: &impl World) -> GroundStep {
        let mut result = GroundStep::None;
        for _ in 0..4 {
            let along = self.floor.normal.y;
            let to = Vec3::new(
                self.pos.x + along * (self.vel.x / 4.0),
                self.pos.y,
                self.pos.z + along * (self.vel.z / 4.0),
            );
            result = self.ground_quarter_step(w, to);
            if matches!(result, GroundStep::LeftGround | GroundStep::HitWall) {
                break;
            }
        }
        if result == GroundStep::HitWallGoesOn {
            GroundStep::HitWall
        } else {
            result
        }
    }

    /// `check_ledge_grab`: `to` is where the walls let him go of `intended`.
    fn check_ledge_grab(
        &mut self,
        w: &impl World,
        wall: Surface,
        intended: Vec3,
        to: Vec3,
    ) -> bool {
        if self.vel.y > 0.0 {
            return false;
        }
        let [x, z] = [to.x - intended.x, to.z - intended.z];
        // Only a wall that pushes him back.
        if x * self.vel.x + z * self.vel.z > 0.0 {
            return false;
        }
        let over = Vec3::new(
            to.x - wall.normal.x * 60.0,
            to.y + 160.0,
            to.z - wall.normal.z * 60.0,
        );
        let (height, Some(floor)) = w.floor(over) else {
            return false;
        };
        if height - to.y <= 100.0 {
            return false;
        }
        self.pos = over.with_y(height);
        self.floor = floor;
        self.floor_height = height;
        self.floor_angle = atan2s(floor.normal.z, floor.normal.x);
        self.face_angle[0] = 0;
        self.face_angle[1] = atan2s(wall.normal.z, wall.normal.x).wrapping_add(i16::MIN);
        true
    }

    fn air_quarter_step(
        &mut self,
        w: &impl World,
        intended: Vec3,
        ledges: bool,
        hangs: bool,
    ) -> AirStep {
        let (to, upper) = w.walls(intended, 150.0, 50.0);
        let (to, lower) = w.walls(to, 30.0, 50.0);
        let (height, floor) = w.floor(to);
        let (ceil, _) = w.ceiling(to.with_y(height + 80.0));
        self.wall = None;
        let Some(floor) = floor else {
            if to.y <= self.floor_height {
                self.pos.y = self.floor_height;
                return AirStep::Landed;
            }
            self.pos.y = to.y;
            return AirStep::HitWall;
        };
        if to.y <= height {
            if ceil - height > 160.0 {
                self.pos.x = to.x;
                self.pos.z = to.z;
                self.floor = floor;
                self.floor_height = height;
            }
            self.pos.y = height;
            return AirStep::Landed;
        }
        if to.y + 160.0 > ceil {
            if self.vel.y >= 0.0 {
                self.vel.y = 0.0;
                if hangs && self.ceil.is_some_and(|ceil| ceil.kind == SURFACE_HANGABLE) {
                    return AirStep::GrabbedCeiling;
                }
                return AirStep::None;
            }
            if to.y <= self.floor_height {
                self.pos.y = self.floor_height;
                return AirStep::Landed;
            }
            self.pos.y = to.y;
            return AirStep::HitWall;
        }
        if let (true, None, Some(wall)) = (ledges, upper, lower) {
            if self.check_ledge_grab(w, wall, intended, to) {
                return AirStep::GrabbedLedge;
            }
            self.pos = to;
            self.floor = floor;
            self.floor_height = height;
            return AirStep::None;
        }
        self.pos = to;
        self.floor = floor;
        self.floor_height = height;
        if let Some(wall) = upper.or(lower) {
            self.wall = Some(wall);
            let off = atan2s(wall.normal.z, wall.normal.x).wrapping_sub(self.yaw());
            if wall.kind == SURFACE_BURNING {
                return AirStep::HitLavaWall;
            }
            if !(-0x6000..=0x6000).contains(&off) {
                return AirStep::HitWall;
            }
        }
        AirStep::None
    }

    /// `should_strengthen_gravity_for_jump_ascent`.
    fn cuts_jump(&self) -> bool {
        self.flags & MARIO_UNKNOWN_08 != 0
            && !self.does(ACT_FLAG_INTANGIBLE | ACT_FLAG_INVULNERABLE)
            && !self.has(INPUT_A_DOWN)
            && self.vel.y > 20.0
            && self.does(ACT_FLAG_CONTROL_JUMP_HEIGHT)
    }

    fn apply_gravity(&mut self) {
        let (by, terminal) = match self.action {
            ACT_LONG_JUMP | ACT_SLIDE_KICK => (2.0, -75.0),
            ACT_LAVA_BOOST => (3.2, -65.0),
            _ if self.cuts_jump() => {
                self.vel.y /= 4.0;
                return;
            }
            _ => (4.0, -75.0),
        };
        self.vel.y -= by;
        if self.vel.y < terminal {
            self.vel.y = terminal;
        }
    }

    fn apply_vertical_wind(&mut self) {
        let off = self.pos.y + 1500.0;
        if self.action != ACT_GROUND_POUND
            && self.floor.kind == SURFACE_VERTICAL_WIND
            && -3000.0 < off
            && off < 2000.0
        {
            let most = if off >= 0.0 {
                10000.0 / (off + 200.0)
            } else {
                50.0
            };
            if self.vel.y < most {
                self.vel.y = (self.vel.y + most / 8.0).min(most);
            }
        }
    }

    fn perform_air_step(&mut self, w: &impl World, ledges: bool, hangs: bool) -> AirStep {
        let mut result = AirStep::None;
        self.wall = None;
        for _ in 0..4 {
            let step = self.air_quarter_step(w, self.pos + self.vel / 4.0, ledges, hangs);
            if step != AirStep::None {
                result = step;
            }
            if !matches!(step, AirStep::None | AirStep::HitWall) {
                break;
            }
        }
        if self.vel.y >= 0.0 {
            self.peak_height = self.pos.y;
        }
        self.apply_gravity();
        self.apply_vertical_wind();
        result
    }
}
