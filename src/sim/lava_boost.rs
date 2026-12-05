//! Super Mario 64's lava: `check_lava_boost`, `act_lava_boost` and
//! `lava_boost_on_wall` throw Mario up, burn him and let him steer the flight.
use super::{AirReaction, CompiledLevel, State, COLLISION_SKIN};
use crate::avatar::Character;
use crate::collision::Shape;
use glam::{Quat, Vec3};

/// Each burn throws him up at 84 units/frame; he then loses 3.2 a frame, down to 65.
const RISE: f32 = 25.2;
const GRAVITY: f32 = 0.96;
const FALL: f32 = 19.5;
/// A burning wall throws him off at 24 units/frame or more.
const WALL_SPEED: f32 = 7.2;
/// With the stick at rest the flight loses 0.35 units/frame of speed.
const IDLE_DRAG: f32 = 0.105;
/// A full stick adds a unit/frame along it and turns him by 1024 angle units; above
/// 32 units/frame the flight loses two.
const STEER: f32 = 0.3;
const TURN: f32 = 1024.0 * std::f32::consts::TAU / 65536.0;
const FAST: f32 = 9.6;
const BRAKE: f32 = 0.6;
/// He burns standing less than ten units above the lava.
const REACH: f32 = 0.1;
/// Health wedges a burn takes with the cap on.
const BURN: u32 = 3;

impl State {
    /// Whether this level's lava throws the character up instead of only hurting.
    pub(super) fn lava_boosts(&self, c: &CompiledLevel) -> bool {
        c.level.player_physics.is_some_and(|p| p.n64_lava_boost)
            && self.avatar.character == Character::Mario
            && !self.riding_yoshi
    }
    /// What touching a damaging triangle does.
    pub(super) fn touch_damage(&mut self, c: &CompiledLevel, shape: &Shape, normal: Vec3) {
        let Shape::Triangle {
            damage: true,
            props,
            ..
        } = shape
        else {
            return;
        };
        if props.burning && self.lava_boosts(c) {
            // Floors burn at the next control; only a flight burns on a wall.
            if !self.grounded && normal.dot(self.up).abs() < 0.25 {
                self.lava_wall = Some(normal);
            }
        } else {
            self.damage(normal);
        }
    }
    fn burn(&mut self) {
        if self.avatar.invincible() {
            return;
        }
        self.health = self.health.saturating_sub(BURN);
        if self.health == 0 {
            self.terminated = true;
        }
    }
    /// Heading, forward speed and rise of the flight.
    pub(super) fn lava_flight(&self) -> Option<(Vec3, f32, f32)> {
        match self.air_reaction {
            Some(AirReaction::LavaBoost {
                heading,
                forward,
                rise,
                ..
            }) => Some((heading, forward, rise)),
            _ => None,
        }
    }
    /// At the start of a control: burns him, bounces or ends his flight, and steers it.
    /// Returns whether the lava flies him on this control.
    pub(super) fn lava_boost_control(
        &mut self,
        c: &CompiledLevel,
        desired: Vec3,
        planar: Vec3,
    ) -> bool {
        let wall = self.lava_wall.take();
        if !self.lava_boosts(c) {
            return false;
        }
        let flight = match self.lava_landing.take().or(self.air_reaction) {
            Some(AirReaction::LavaBoost {
                heading,
                forward,
                rise,
                bounces,
            }) => Some((heading, forward, rise, bounces)),
            _ => None,
        };
        if self.pole.is_some() || self.in_water {
            if flight.is_some() {
                self.air_reaction = None;
            }
            return false;
        }
        let reach = self.body_radius() + REACH + 2.0 * COLLISION_SKIN;
        let burning = self.grounded && self.floor_burns(c, self.position, reach);
        let (mut heading, mut forward, rise, bounces) =
            if let Some(normal) = wall.filter(|_| !self.grounded) {
                let flat = (normal - self.up * normal.dot(self.up)).normalize_or_zero();
                let speed = flight.map_or_else(|| planar.dot(self.facing), |f| f.1);
                self.burn();
                (flat, speed.max(WALL_SPEED), RISE, 0)
            } else if burning {
                // Walking into lava drops the speed; a flight that lands in it keeps it.
                let (heading, speed) = flight.map_or((self.facing, 0.0), |f| (f.0, f.1));
                self.burn();
                (heading, speed, RISE, 0)
            } else if let Some((heading, speed, rise, bounces)) = flight {
                if !self.grounded {
                    (heading, speed, rise, bounces)
                } else if bounces < 2 && rise < 0.0 {
                    (heading, speed * 0.5, -rise * 0.4, bounces + 1)
                } else {
                    // `ACT_LAVA_BOOST_LAND`: the stick walks on, a resting one stands.
                    self.air_reaction = None;
                    if desired.length_squared() < 1e-6 {
                        self.velocity = self.up * self.velocity.dot(self.up);
                    }
                    return false;
                }
            } else {
                return false;
            };
        let strength = desired.length_squared().min(1.0);
        if strength > 1e-6 {
            let stick = desired.normalize();
            let across = stick.cross(heading).dot(-self.up);
            forward += stick.dot(heading) * strength * STEER;
            heading = Quat::from_axis_angle(self.up, across * strength * TURN) * heading;
            if forward < 0.0 {
                heading = -heading;
                forward = -forward;
            }
            if forward > FAST + 1e-5 {
                forward -= BRAKE;
            }
        } else {
            forward = (forward.abs() - IDLE_DRAG).max(0.0).copysign(forward);
        }
        self.air_reaction = Some(AirReaction::LavaBoost {
            heading,
            forward,
            rise,
            bounces,
        });
        self.facing = heading;
        self.velocity = heading * forward + self.up * rise;
        self.grounded = false;
        self.support = None;
        self.coyote = 0.0;
        self.long_jump = false;
        self.ground_pound = false;
        self.n64_jump_ascent = false;
        self.n64_turnaround = Default::default();
        self.jump_combo = 0;
        self.n64_peak = self.position.dot(self.up);
        true
    }
    /// The source's gravity, applied after the flight's step.
    pub(super) fn lava_boost_fall(&mut self) {
        let vertical = self.velocity.dot(self.up);
        let up = self.up;
        if let Some(AirReaction::LavaBoost { rise, .. }) = &mut self.lava_landing {
            // A landing keeps the speed it came down with.
            *rise = (*rise - GRAVITY).max(-FALL);
        } else if let Some(AirReaction::LavaBoost { rise, .. }) = &mut self.air_reaction {
            // A ceiling stops the rise.
            *rise = (vertical - GRAVITY).max(-FALL);
            let change = *rise - vertical;
            self.velocity += up * change;
        }
    }
}
