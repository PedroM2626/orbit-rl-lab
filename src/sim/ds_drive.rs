//! Runs `ds_motion` in a `ds_motion` level: it takes Mario over while he walks, jumps and lands on dry
//! ground or against a wall, and hands him back for water, poles, the ground pound and knockbacks.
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
/// Mario's collision radius in the game, and the heights its wall probes look from, in metres.
const RADIUS: f32 = 0.5;
const LOW: f32 = 0.5;
const HIGH: f32 = 1.2;
/// How much farther than the body a probe may find the wall Mario leans on, in metres.
const LEAN: f32 = 0.05;

/// The machine and the velocity it last handed out.
#[derive(Clone, Copy)]
pub(super) struct Driven {
    mario: ds_motion::Mario,
    planar: Vec3,
    vertical: Option<f32>,
    /// The wall the last control met.
    wall: Option<Vec3>,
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

/// A length in metres as the game's fx32.
fn fx(metres: f32) -> i32 {
    (metres / UNIT * 4096.0).round() as i32
}

fn speed(metres: f32) -> i32 {
    (metres / SPEED).round() as i32
}

impl State {
    /// How far along the level `direction` a wall stands, `height` above Mario's feet and within `reach`.
    fn ds_wall_within(
        &self,
        c: &CompiledLevel,
        direction: Vec3,
        height: f32,
        reach: f32,
    ) -> Option<f32> {
        let along = Vec3::new(direction.x, 0.0, direction.z).normalize_or_zero();
        let origin = self.position + Vec3::Y * height;
        let distance = self.ray_distance(c, origin, along, reach);
        (distance < reach).then_some(distance)
    }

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
        let touched = self.ds_touch.take();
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
            // A reaction someone else started moves him its own way.
            && self.air_reaction.is_none();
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
                    wall: None,
                }
            }
        };
        // A wall he leans on or slides down need not push back on every control.
        let leaning = matches!(
            driven.mario.action,
            ds_motion::Action::OnWall | ds_motion::Action::WallSlide
        );
        let met = touched.or_else(|| {
            driven.wall.filter(|&normal| {
                leaning
                    && self
                        .ds_wall_within(c, -normal, LOW, self.body_radius() + LEAN)
                        .is_some()
            })
        });
        driven.wall = met;
        let wall = met.map(|normal| {
            // The distance the game's probes would see, with his own radius in place of the body's.
            let gap = |height: f32| {
                let reach = self.body_radius() + 2.0 * LEAN;
                match self.ds_wall_within(c, -normal, height, reach) {
                    Some(_) => fx(RADIUS),
                    None => i32::MAX,
                }
            };
            ds_motion::Wall {
                angle: angle(normal),
                slide_gap: gap(HIGH),
                push_gap: gap(LOW),
            }
        });
        driven.mario.collide(wall, !self.grounded);
        // The machine answers walls itself; ceilings and bumps change the velocity under its feet.
        if wall.is_none()
            && (along - driven.planar).length() > NUDGE + NUDGE_SHARE * driven.planar.length()
        {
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
        // Only a jump looks ahead for a wall.
        let ahead = if jump || driven.mario.action == ds_motion::Action::Land {
            let radius = self.body_radius();
            let reach = radius + ds_motion::JUMP_REACH as f32 / 4096.0 * UNIT - RADIUS;
            self.ds_wall_within(c, direction(driven.mario.face), LOW, reach.max(0.0))
                .map_or(i32::MAX, |distance| fx(distance - radius + RADIUS))
        } else {
            i32::MAX
        };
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
            ahead,
        });
        let mario = &driven.mario;
        // A knockdown that lands bounces off the floor again.
        let bounces = mario.action == ds_motion::Action::Hurt && mario.rise > 0;
        let takes_off = grounded && (mario.action.flies() || bounces);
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
