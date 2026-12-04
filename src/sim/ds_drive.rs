//! Runs `ds_motion` in a `ds_motion` level: it takes Mario over while he walks, jumps and lands on dry
//! ground, and hands him back for water, poles, the ground pound, knockbacks and wall jumps.
use super::{ds_motion, CompiledLevel, State, CONTROL_DT};
use crate::level::PlayerPhysics;
use glam::Vec3;

/// A game unit in metres.
const UNIT: f32 = 0.01;
/// An fx32 speed in units per control, in metres per second.
const SPEED: f32 = UNIT / 4096.0 / CONTROL_DT;
/// A velocity this far from the one handed out, in metres per second plus a share of it, came from outside.
const NUDGE: f32 = 0.3;
const NUDGE_SHARE: f32 = 0.25;
/// The share of a velocity that must lie along the heading for the heading to survive an outside change.
const KEEPS_HEADING: f32 = 0.5;

/// The machine and the velocity it last handed out.
#[derive(Clone, Copy)]
pub(super) struct Driven {
    mario: ds_motion::Mario,
    planar: Vec3,
    vertical: Option<f32>,
}

/// What one control moves with.
#[derive(Clone, Copy)]
pub(super) struct Drive {
    pub planar: Vec3,
    /// Set in the air, where the machine's gravity replaces the level's.
    pub vertical: Option<f32>,
    pub facing: Vec3,
    pub long_jump: bool,
    /// The stage of the jump combo, from 1, while a jump is in the air.
    pub stage: Option<u32>,
    /// A jump leaves the floor on this control.
    pub takes_off: bool,
}

/// The 16-bit heading of a level direction, and back.
fn angle(direction: Vec3) -> i32 {
    let turns = direction.x.atan2(direction.z) / std::f32::consts::TAU;
    i32::from((turns * 65536.0).round() as i32 as i16)
}

fn direction(angle: i32) -> Vec3 {
    let radians = angle as f32 / 65536.0 * std::f32::consts::TAU;
    Vec3::new(radians.sin(), 0.0, radians.cos())
}

fn speed(metres: f32) -> i32 {
    (metres / SPEED).round() as i32
}

impl State {
    /// One control of the ported movement, or `None` where the level's own rules move Mario.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ds_drive(
        &mut self,
        c: &CompiledLevel,
        physics: &PlayerPhysics,
        action: &[f32],
        jumped_before: bool,
        crouched_before: bool,
        desired: Vec3,
        planar: Vec3,
        vertical: Vec3,
    ) -> Option<Drive> {
        let jump = action[2] > 0.5;
        let crouch = action[3] > 0.5;
        let eligible = physics.ds_motion
            && self.avatar.character == crate::avatar::Character::Mario
            && self.avatar.power == crate::avatar::PowerUp::None
            && !self.riding_yoshi
            && !self.cloud_form
            && !self.in_water
            && !self.diving
            && !self.ground_pound
            && !c.slide
            && self.pole.is_none()
            && self.up.y > 0.999
            && !self.npc_throw.busy()
            // A reaction someone else started, and the kick off a wall, move him their own way.
            && self.air_reaction.is_none()
            && !(jump && !jumped_before && !self.grounded && self.wall_timer > 0.0);
        if !eligible {
            self.ds_driven = None;
            return None;
        }
        let along = Vec3::new(planar.x, 0.0, planar.z);
        let rising = vertical.y;
        let mut driven = match self.ds_driven {
            Some(driven) => driven,
            None => {
                let heading = if along.length_squared() > 0.01 {
                    angle(along)
                } else {
                    angle(self.facing)
                };
                let mario = ds_motion::Mario::resume(
                    heading,
                    angle(self.facing),
                    speed(along.length()),
                    self.grounded,
                    speed(rising),
                    jumped_before,
                    crouched_before,
                );
                Driven {
                    mario,
                    planar: along,
                    vertical: None,
                }
            }
        };
        // Walls, ceilings and bumps change the velocity under the machine's feet.
        if (along - driven.planar).length() > NUDGE + NUDGE_SHARE * driven.planar.length() {
            let forward = direction(driven.mario.heading);
            let projected = along.dot(forward);
            if projected.abs() >= KEEPS_HEADING * along.length() {
                driven.mario.speed = speed(projected);
            } else {
                driven.mario.heading = angle(along);
                driven.mario.speed = speed(along.length());
            }
        }
        if let Some(expected) = driven.vertical.filter(|_| !self.grounded) {
            if (rising - expected).abs() > NUDGE + NUDGE_SHARE * expected.abs() {
                driven.mario.rise = speed(rising);
            }
        }
        let magnitude = (desired.length().min(1.0) * 4096.0).round() as i32;
        let high = !self.grounded && {
            let reach = self.body_radius() + ds_motion::FALL_HEIGHT as f32 / 4096.0 * UNIT;
            self.source_floor_distance(c, self.position, reach) >= reach
        };
        let grounded = self.grounded;
        driven.mario.control(ds_motion::Input {
            magnitude,
            run: true,
            jump,
            crouch,
            wanted: if magnitude > 0 {
                angle(desired)
            } else {
                driven.mario.heading
            },
            floor_class: 2,
            grounded,
            high,
        });
        let mario = &driven.mario;
        let takes_off = grounded && mario.action.flies();
        let airborne = !grounded || takes_off;
        // On a slope the game moves him by the level speed times the floor normal's upward part.
        let level = if airborne {
            1.0
        } else {
            self.floor_normal.y.clamp(0.0, 1.0)
        };
        let drive = Drive {
            planar: direction(mario.heading) * (mario.speed as f32 * SPEED * level),
            vertical: airborne.then_some(mario.rise as f32 * SPEED),
            facing: direction(mario.face),
            long_jump: mario.action == ds_motion::Action::LongJump,
            stage: mario.jump_stage(),
            takes_off,
        };
        driven.planar = drive.planar;
        driven.vertical = drive.vertical;
        self.ds_driven = Some(driven);
        Some(drive)
    }
}
