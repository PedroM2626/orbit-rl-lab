//! Super Mario 64 actors that keep their own state, advanced at the source's 30 Hz:
//! the facing of `bhvPlatformOnTrack`, `bhvLLLVolcanoFallingTrap` and the block of
//! `bhvLLLRotatingBlockWithFireBars`. Angles are the source's 65536 units per turn.
use crate::level::{Motion, Sm64Motion};
use glam::{Quat, Vec3};

const UNIT: f32 = std::f32::consts::TAU / 65536.0;
/// Frames a distant actor takes to come awake before it moves.
pub(super) const WAKE_FRAMES: i32 = 2;
/// `bhv_volcano_trap_loop`: once Mario comes near it falls ever faster, rests flat for
/// 50 frames and is ready again 200 frames after it starts to rise.
const TRAP_ACCEL: i32 = 4;
const TRAP_FLAT: i32 = -0x4000;
const TRAP_REST: u32 = 50;
const TRAP_RISE: i32 = 0x90;
const TRAP_RISEN: u32 = 200;
/// The shake of the fallen wall: ten units for eight frames.
const SHAKE: f32 = 0.1;

#[derive(Clone, Copy, Default)]
pub(super) struct Actor {
    pub action: u8,
    pub timer: u32,
    /// The falling wall's pitch and pitch speed, and its growing acceleration.
    pitch: i32,
    pitch_speed: i32,
    accel: i32,
    /// A track platform's turn from its resting yaw, and its roll.
    turned: u16,
    roll: u16,
    /// Frames a woken block has turned; negative while it wakes.
    frames: i32,
    awake: bool,
}

/// `approach_s16_symmetric`: the short way round, by at most `step`.
fn approach(current: u16, target: u16, step: i32) -> u16 {
    let ahead = target.wrapping_sub(current) as i16 as i32;
    current.wrapping_add(ahead.clamp(-step, step) as u16)
}
fn units(radians: f32) -> u16 {
    (radians / UNIT).round() as i32 as u16
}

impl Actor {
    /// One frame of a falling wall or of a block that wakes near Mario, `distance`
    /// metres from the actor.
    pub fn tick(&mut self, spec: &Sm64Motion, distance: f32) {
        match *spec {
            Sm64Motion::Track { .. } => {}
            Sm64Motion::NearSpin { start, stop, .. } => {
                if !self.awake && distance < start {
                    self.awake = true;
                    self.frames = -WAKE_FRAMES;
                } else if self.awake && distance > stop {
                    // It rests where it is and starts over when woken again.
                    self.awake = false;
                } else if self.awake {
                    self.frames = self.frames.saturating_add(1);
                }
            }
            Sm64Motion::FallingWall { radius } => {
                let before = self.action;
                match self.action {
                    0 => {
                        if distance < radius {
                            self.action = 1;
                        }
                    }
                    1 => {
                        self.accel += TRAP_ACCEL;
                        self.pitch_speed += self.accel;
                        self.pitch -= self.pitch_speed;
                        if self.pitch < TRAP_FLAT {
                            self.pitch = TRAP_FLAT;
                            self.pitch_speed = 0;
                            self.accel = 0;
                            self.action = 2;
                        }
                    }
                    2 => {
                        if self.timer == TRAP_REST {
                            self.action = 3;
                        }
                    }
                    _ => {
                        self.pitch = (self.pitch + TRAP_RISE).min(0);
                        if self.timer == TRAP_RISEN {
                            self.action = 0;
                        }
                    }
                }
                self.timer = if self.action == before {
                    self.timer.saturating_add(1)
                } else {
                    0
                };
            }
        }
    }
    /// One frame of a travelling track platform that moved by `step`: it turns across
    /// its path and rolls with its slope, a twentieth of the way each frame.
    pub fn steer(&mut self, spec: &Sm64Motion, step: Vec3) {
        let Sm64Motion::Track { yaw, turn, tilt } = *spec else {
            return;
        };
        if step.length_squared() < 1e-10 {
            return;
        }
        let pace = |ahead: u16, current: u16| {
            let far = (ahead.wrapping_sub(current) as i16 as i32).abs();
            (far / 20).clamp(100, 500)
        };
        if turn {
            let target = units(step.x.atan2(step.z)).wrapping_add(0x4000);
            let current = units(yaw).wrapping_add(self.turned);
            let next = approach(current, target, pace(target, current));
            self.turned = next.wrapping_sub(units(yaw));
        }
        if tilt {
            let target = units((-step.y).atan2(step.x.hypot(step.z)));
            self.roll = approach(self.roll, target, pace(target, self.roll));
        }
    }
    /// The pose of an actor resting at `position` with the authored rotation `base`.
    pub fn pose(&self, motion: &Motion, position: Vec3, base: Quat) -> (Vec3, Quat) {
        match motion.sm64 {
            Some(Sm64Motion::Track { yaw, .. }) => (
                position,
                Quat::from_rotation_y(yaw + self.turned as f32 * UNIT)
                    * Quat::from_rotation_z(self.roll as f32 * UNIT),
            ),
            Some(Sm64Motion::NearSpin { rate, .. }) => (
                position,
                Quat::from_rotation_y(rate * self.frames.max(0) as f32) * base,
            ),
            Some(Sm64Motion::FallingWall { .. }) => (
                position + Vec3::Y * self.shake(),
                base * Quat::from_rotation_x(self.pitch as f32 * UNIT),
            ),
            None => (position, base),
        }
    }
    pub fn shake(&self) -> f32 {
        if self.action == 2 && self.timer < 8 {
            (self.timer as f32 * 0x1000 as f32 * UNIT).sin() * SHAKE
        } else {
            0.0
        }
    }
}
