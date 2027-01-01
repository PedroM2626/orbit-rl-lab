//! Super Mario Galaxy 2 (`SB4E01`) Yoshi movement, tongue, and flutter physics.
//!
//! Legacy `measured_flutter` interpolates two 60-frame Dolphin captures from Double Time.
//! Opt-in `source_laws` implements the exact Ghidra-decompiled `SB4E01` equations:
//! - `Mario::procYoshiFlutter` (`0x803b12b0`) & `YoshiHolder` getters (`0x8041bae0..0x8041bdb0`):
//!   `timer = 60..1`, `rate = timer / 60`, `v *= 0.95 * rate`, and for `rate < 0.65`,
//!   `v += ((0.65 - rate) / 0.65) * 13.0`, followed by `procJump` gravity (`0.9` / `1.8`).
//!   Reproduces both Dolphin captures to `< 0.0006 u/frame` (`< 0.0004 m/s`) and generalizes to
//!   arbitrary fall entry speeds.
//! - `MarioConstTable[2]` (`0x8072ac18` vs Mario `0x80729c68`): `mWalkSpeed = 18.0 u/f` (`10.8 m/s`),
//!   `mInertiaSquat = 0.90`, `mInertiaTurnSlip = 0.95`, `mInertiaTurning = 0.50`,
//!   `mSpinJumpHeight = 4.0`, `mSpinJumpGravity = 0.01`.
//! - Dash Pepper (`0x803ae800`, `0x8040f180`): target walk multiplier `1.8` (`19.44 m/s`),
//!   inertia `0.9` (`0x807dfa18`), landing speed cap `2.0` (`21.6 m/s`, `0x803a02f0`).
//! - Jump combo (`0x80399e60`): capped at 2 jumps (`22.0 u/f = 13.2 m/s`, `26.0 u/f = 15.6 m/s`).
//! - Midair dismount jump (`0x803b0ef0`, `0x8041bd80`, `0x8041bd90`): `26.0 u/f = 15.6 m/s` up
//!   plus `3.5 u/f = 2.1 m/s` lateral kick.

use glam::Vec3;

/// `MarioConstTable[2]+0x224`: `mWalkSpeed = 18.0 u/f` (`10.8 m/s`).
pub(super) const YOSHI_WALK_SPEED: f32 = 18.0 * 0.6;
/// `0x8040f180`: Dash Pepper walk speed multiplier (`1.8 * 10.8 = 19.44 m/s`).
pub(super) const YOSHI_DASH_MULT: f32 = 1.8;
/// `0x80399e60`: Yoshi single jump (`22.0 u/f = 13.2 m/s`) and double jump (`26.0 u/f = 15.6 m/s`).
pub(super) const YOSHI_SINGLE_JUMP: f32 = 22.0;
pub(super) const YOSHI_DOUBLE_JUMP: f32 = 26.0;
/// `0x803b0ef0`, `0x8041bd80`, `0x8041bd90`: midair dismount jump (`15.6 m/s` up, `2.1 m/s` lateral).
pub(super) const YOSHI_DISMOUNT_UP: f32 = 26.0 * 0.6;
pub(super) const YOSHI_DISMOUNT_LATERAL: f32 = 3.5 * 0.6;

/// Jumping off puts him 0.514 m higher, and the hop begins with the next frame, half a control
/// later than here: what the flight of the first control takes away from that rise, and the speed
/// of the frame it is ahead.
pub(super) const YOSHI_DISMOUNT_RISE: f32 = 0.235;
pub(super) const YOSHI_DISMOUNT_EARLY: f32 = 1.08;
/// 0.9 units a frame whatever the button does, as a share of the 28 m/s^2 of a level.
pub(super) const YOSHI_DISMOUNT_GRAVITY: f32 = 32.4 / 28.0;
/// The share of the run that a jump keeps: 12.5 units of Yoshi's 18 (`Mario::tryJump`).
pub(super) const YOSHI_JUMP_SHARE: f32 = 12.5 / 18.0;
/// A spin in the air rises with `mSpinJumpHeight` units a frame, `mSpinJumpGravity` less each frame.
const SPIN_LIFT: f32 = 4.0;
const SPIN_GRAVITY: f32 = 0.01;
const SPIN_FRAMES: u8 = 19;
/// The button counts as let go on the third frame.
const RELEASE_FRAMES: u8 = 3;

/// `0x8041bae0`: 60 Hz frames of Yoshi flutter.
const FLUTTER_FRAMES: u8 = 60;
/// `0x803b12b0`: per-frame speed damping multiplier (`0.95 * rate`).
const FLUTTER_DECAY: f32 = 0.95;
/// `0x807e0788`: `rate` threshold below which upward flutter lift activates (`0.65`).
const FLUTTER_THRESHOLD: f32 = 0.65;
/// `0x807e0784`: peak upward flutter lift constant (`13.0 u/frame`).
const FLUTTER_LIFT_MAX: f32 = 13.0;

#[derive(Clone, Copy)]
pub(super) struct Panic {
    pub elapsed: f32,
    pub heading: Vec3,
}

/// Phase boundaries for a B press with no target in Double Time.
#[derive(Clone, Copy)]
pub(super) struct Tongue(u8, bool);

impl Tongue {
    pub const START: Self = Self(0, false);

    pub fn reach(self) -> f32 {
        match self.0 {
            0..=1 => 0.0,
            2..=6 => self.0 as f32 * 0.6,
            frame => (20 - frame) as f32 * (3.6 / 14.0),
        }
    }

    pub fn can_catch(self) -> bool {
        !self.1 && (2..=6).contains(&self.0)
    }

    pub fn caught(&mut self) {
        self.1 = true;
    }

    pub fn advance(self) -> Option<Self> {
        let frame = self.0 + 2;
        (frame < 20).then_some(Self(frame, self.1))
    }

    pub fn phase(self) -> &'static str {
        match self.0 {
            0..=1 => "windup",
            2..=7 => "extend",
            _ => "retract",
        }
    }
}

const FLUTTER_HELD: [f32; 60] = [
    -1.330, -2.083, -2.740, -3.285, -3.710, -4.015, -4.202, -4.282, -4.266, -4.172, -4.015, -3.813,
    -3.582, -3.335, -3.085, -2.839, -2.605, -2.386, -2.185, -2.003, -1.839, -1.691, -1.226, -0.579,
    0.157, 0.922, 1.678, 2.407, 3.097, 3.745, 4.351, 4.918, 5.448, 5.944, 6.410, 6.848, 7.260,
    7.649, 8.018, 8.367, 8.698, 9.013, 9.312, 9.598, 9.870, 10.130, 10.379, 10.618, 10.846, 11.066,
    11.276, 11.479, 11.673, 11.861, 12.041, 12.215, 12.383, 12.545, 12.702, 12.854,
];
const FLUTTER_REPRESS: [f32; 60] = [
    -5.605, -6.077, -6.407, -6.595, -6.645, -6.571, -6.387, -6.115, -5.776, -5.391, -4.980, -4.562,
    -4.151, -3.759, -3.393, -3.059, -2.758, -2.490, -2.255, -2.048, -1.867, -1.709, -1.236, -0.585,
    0.154, 0.421, 0.924, 1.542, 2.203, 2.864, 3.506, 4.116, 4.694, 5.237, 5.748, 6.229, 6.683,
    7.112, 7.517, 7.901, 8.265, 8.612, 8.941, 9.255, 9.555, 9.842, 10.116, 10.378, 10.630, 10.871,
    11.103, 11.326, 11.540, 11.746, 11.945, 12.136, 12.321, 12.500, 12.672, 12.839,
];

#[derive(Clone, Copy)]
struct Flutter {
    frame: usize,
    entry: f32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Flight {
    frame: u16,
    speed: f32,
    /// The speed of the frame before.
    before: f32,
    flutter: Option<Flutter>,
    flutter_used: bool,
    held_frames: u8,
    /// 60 Hz frames since the button was let go (`source_laws`).
    free_frames: u8,
    /// Frames that the spin still lifts him.
    spin: u8,
    released_ascent: bool,
    /// Closed-form `SB4E01` mode (`YoshiConfig::source_laws`).
    source_laws: bool,
    /// Takeoff speed in source units/frame (`22.0` single, `26.0` double).
    launch: f32,
    /// True if entered by walking off a ledge rather than jumping.
    from_fall: bool,
    /// Remaining 60 Hz flutter frames (`60..=1`, `0` when inactive).
    source_timer: u8,
}

impl Flight {
    /// Start a `source_laws` jump (`22.0 u/f` single or `26.0 u/f` double).
    pub(super) fn new_source(double_jump: bool) -> Self {
        Self {
            source_laws: true,
            launch: if double_jump {
                YOSHI_DOUBLE_JUMP
            } else {
                YOSHI_SINGLE_JUMP
            },
            ..Self::default()
        }
    }

    /// Start a `source_laws` airborne state from walking off a ledge (enables midair flutter).
    pub(super) fn from_fall_source(vertical_mps: f32) -> Self {
        Self {
            frame: 3,
            speed: (vertical_mps / 0.6).clamp(-50.0, 50.0),
            source_laws: true,
            from_fall: true,
            ..Self::default()
        }
    }

    /// How fast he rose in the frame before, in m/s.
    pub(super) fn rose(&self) -> f32 {
        self.before * 0.6
    }

    /// A spin in the air (`source_laws`) ends a flutter and lifts him for a while.
    pub(super) fn spins(&mut self) {
        self.spin = SPIN_FRAMES;
        self.source_timer = 0;
    }

    pub(super) fn landed(self, grounded: bool) -> bool {
        grounded && (self.frame > 2 || self.from_fall) && self.speed <= 0.0
    }

    pub(super) fn advance(&mut self, held: bool) -> f32 {
        self.frame = self.frame.saturating_add(1);
        self.before = self.speed;
        self.held_frames = if held {
            self.held_frames.saturating_add(1)
        } else {
            0
        };
        self.free_frames = if held {
            0
        } else {
            self.free_frames.saturating_add(1)
        };
        if self.source_laws {
            return self.advance_source(held);
        }
        if self.frame == 2 {
            self.speed = YOSHI_SINGLE_JUMP;
        } else if self.frame > 2 {
            self.released_ascent |= self.speed > 0.0 && !held;
            if self.speed < 0.0 && self.held_frames >= 3 && !self.flutter_used {
                self.flutter = Some(Flutter {
                    frame: 0,
                    entry: self.speed,
                });
                self.flutter_used = true;
            }
            if let Some(flutter) = self.flutter.as_mut().filter(|_| held) {
                let blend = ((-flutter.entry - 0.5) / 4.5).clamp(0.0, 1.0);
                let low = FLUTTER_HELD[flutter.frame];
                let high = FLUTTER_REPRESS[flutter.frame];
                self.speed = low + (high - low) * blend;
                flutter.frame += 1;
                if flutter.frame == FLUTTER_HELD.len() {
                    self.flutter = None;
                }
            } else {
                self.flutter = None;
                let gravity = if self.frame > 3 && self.speed > 0.0 && self.released_ascent {
                    1.8
                } else {
                    0.9
                };
                self.speed = (self.speed - gravity).max(-50.0);
            }
        }
        // Source units are centimetres per Wii frame.
        self.speed * 0.6
    }

    /// Exact closed-form 60 Hz step from `SB4E01` `Mario::procYoshiFlutter` (`0x803b12b0`)
    /// and `YoshiHolder` getters (`0x8041bae0..0x8041bdb0`).
    fn advance_source(&mut self, held: bool) -> f32 {
        if self.frame == 2 && !self.from_fall {
            self.speed = self.launch;
            return self.speed * 0.6;
        }
        if self.frame > 2 || self.from_fall {
            if self.spin > 0 {
                self.speed =
                    SPIN_LIFT - SPIN_GRAVITY * f32::from(SPIN_FRAMES.saturating_sub(self.spin));
                self.spin -= 1;
                // What follows is the fall of a jump whose button is free.
                self.released_ascent = true;
                return self.speed * 0.6;
            }
            self.released_ascent |= self.speed > 0.0 && self.free_frames >= RELEASE_FRAMES;
            if self.speed < 0.0 && self.held_frames >= 3 && !self.flutter_used {
                self.source_timer = FLUTTER_FRAMES;
                self.flutter_used = true;
            }
            let gravity = if self.speed > 0.0 && self.released_ascent {
                1.8
            } else {
                0.9
            };
            self.speed = (self.speed - gravity).max(-50.0);
            if self.source_timer > 0 && held {
                let rate = self.source_timer as f32 / FLUTTER_FRAMES as f32;
                self.speed *= FLUTTER_DECAY * rate;
                if rate < FLUTTER_THRESHOLD {
                    self.speed +=
                        ((FLUTTER_THRESHOLD - rate) / FLUTTER_THRESHOLD) * FLUTTER_LIFT_MAX;
                }
                self.source_timer -= 1;
            } else {
                self.source_timer = 0;
            }
        }
        self.speed * 0.6
    }

    pub(super) fn remaining_seconds(self) -> f32 {
        if self.source_laws {
            return self.source_timer as f32 / 60.0;
        }
        self.flutter.map_or(0.0, |state| {
            (FLUTTER_HELD.len() - state.frame) as f32 / 60.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_flutter_equation(v0: f32, released_ascent: bool) -> [f32; 60] {
        let mut f = Flight {
            frame: 10,
            speed: v0,
            held_frames: 2,
            released_ascent,
            source_laws: true,
            from_fall: true,
            ..Flight::default()
        };
        let mut out = [0.0; 60];
        for slot in &mut out {
            *slot = f.advance(true) / 0.6;
        }
        out
    }

    #[test]
    fn source_flutter_matches_dolphin_held_table_to_sub_millimetre() {
        let sim = run_flutter_equation(-0.5, false);
        let max_err = sim
            .iter()
            .zip(FLUTTER_HELD.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.001,
            "FLUTTER_HELD max_err={max_err} u/frame (expected < 0.001)"
        );
    }

    #[test]
    fn source_flutter_matches_dolphin_repress_table_to_sub_millimetre() {
        let sim = run_flutter_equation(-5.0, true);
        let max_err = sim
            .iter()
            .zip(FLUTTER_REPRESS.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.001,
            "FLUTTER_REPRESS max_err={max_err} u/frame (expected < 0.001)"
        );
    }

    #[test]
    fn source_flutter_generalizes_to_arbitrary_fall_entry_speeds() {
        // Falling fast (-20 u/frame = -12 m/s) off a ledge still converges smoothly to ~+12.8 u/frame.
        let sim = run_flutter_equation(-20.0, false);
        assert!(
            sim[0] < -15.0 && sim[59] > 12.0 && sim[59] < 13.5,
            "{:?}",
            (sim[0], sim[59])
        );
    }
}
