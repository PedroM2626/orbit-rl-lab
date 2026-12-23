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
/// Health wedges a burn takes with the cap on, and raw `hurtCounter` ticks (`12 * 0x40 = 0x300`).
const BURN: u32 = 3;
const BURN_HURT_TICKS: u16 = 12;
const HEALTH_FULL_RAW: i32 = 0x880;
const HEALTH_DEATH_RAW: i32 = 0x100;
const HURT_TICK_RAW: i32 = 0x40;
/// `ACT_BURNING_JUMP` / `ACT_BURNING_GROUND` constants (`mario.c:812`, `mario_actions_moving.c:1300`).
const FLAME_JUMP_RISE: f32 = 31.5 * 0.3;
const FLAME_MIN_SPEED: f32 = 8.0 * 0.3;
const FLAME_TARGET_SPEED: f32 = 32.0 * 0.3;
const FLAME_MAX_SPEED: f32 = 48.0 * 0.3;
const FLAME_ACCEL: f32 = 4.0 * 0.3;
const FLAME_DECEL: f32 = 1.0 * 0.3;
const FLAME_TURN: f32 = 0x600 as f32 * std::f32::consts::TAU / 65536.0;
const FLAME_GRAVITY: f32 = 4.0 * 0.3;
const FLAME_TERMINAL: f32 = 75.0 * 0.3;
const FLAME_HEALTH_DRAIN: i32 = 10;
const FLAME_TIMER_MAX: u16 = 160;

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
        if self.n64_driven.is_some() {
            // The game's own Mario burns by the floor and the walls he finds.
        } else if props.burning && self.lava_boosts(c) {
            // Floors burn at the next control; only a flight burns on a wall.
            if !self.grounded && normal.dot(self.up).abs() < 0.25 {
                self.lava_wall = Some(normal);
            }
        } else if !(props.burning && self.galaxy_ignites(c)) {
            self.damage(normal);
        }
    }
    /// The lava floor under his foot (Mario::damageFloorCheck). His body does not reach it.
    pub(super) fn galaxy_floor_burns(&mut self, c: &CompiledLevel) {
        if self.foot_rules.is_some() && self.grounded && self.ground_props.burning {
            self.galaxy_ignites(c);
        }
    }
    /// Lava and fire throw Galaxy's Mario straight up (Mario::doFireDance).
    fn galaxy_ignites(&mut self, c: &CompiledLevel) -> bool {
        let rule = c.level.player_physics.and_then(|p| p.galaxy_blow);
        if !rule.is_some_and(|rule| rule.fire) {
            return false;
        }
        if self.galaxy_burn.is_none() && self.invulnerable <= 0.0 {
            self.galaxy_blow = None;
            self.galaxy_wall_reset();
            self.start_galaxy_burn(0.01);
        }
        true
    }
    fn burn(&mut self, c: &CompiledLevel) {
        if self.avatar.invincible() {
            return;
        }
        if c.level.player_physics.is_some_and(|p| p.n64_hurt_counter) {
            self.n64_hurt_counter = self.n64_hurt_counter.saturating_add(BURN_HURT_TICKS);
            return;
        }
        self.health = self.health.saturating_sub(BURN);
        if self.health == 0 {
            self.terminated = true;
        }
    }
    /// Advances N64 `update_mario_health` (`mario.c:1484-1494`) once per control.
    pub(super) fn tick_n64_hurt_counter(&mut self, c: &CompiledLevel) {
        if !c
            .level
            .player_physics
            .is_some_and(|p| p.n64_hurt_counter || p.n64_flame_burn)
        {
            return;
        }
        // Sync upward healing from coins/hearts if `health` rose above the raw counter.
        let wedge_raw = if self.health == 0 {
            0xFF
        } else {
            ((self.health as i32) << 8) + 0x80
        }
        .min(HEALTH_FULL_RAW);
        if (self.n64_health_raw >> 8) < self.health as i32 {
            self.n64_health_raw = wedge_raw;
        }
        if self.n64_hurt_counter > 0 && self.n64_health_raw >= HEALTH_DEATH_RAW {
            self.n64_health_raw -= HURT_TICK_RAW;
            self.n64_hurt_counter -= 1;
        }
        if self.n64_health_raw < HEALTH_DEATH_RAW {
            self.n64_health_raw = 0xFF;
            self.health = 0;
            self.terminated = true;
        } else {
            self.health = (self.n64_health_raw >> 8) as u32;
        }
    }
    /// Handles flame contact (`fire_bar`, `flame_jet`, `bouncing_fireball`).
    pub(super) fn flame_damage(&mut self, c: &CompiledLevel, direction: Vec3) {
        if !c.level.player_physics.is_some_and(|p| p.n64_flame_burn) {
            if !self.galaxy_ignites(c) {
                self.damage(direction);
            }
            return;
        }
        if self.invulnerable > 0.0
            || self.avatar.invincible()
            || matches!(self.air_reaction, Some(AirReaction::N64Burn { .. }))
        {
            return;
        }
        if self.in_water {
            return;
        }
        let heading = (self.facing - self.up * self.facing.dot(self.up))
            .normalize_or_zero()
            .try_normalize()
            .unwrap_or(Vec3::Z);
        let vy = self.velocity.dot(self.up);
        let falling = !self.grounded && vy <= 0.0;
        let rise = if falling { vy } else { FLAME_JUMP_RISE };
        let forward = if falling {
            (self.velocity - self.up * vy).length()
        } else {
            FLAME_MIN_SPEED
        };
        self.air_reaction = Some(AirReaction::N64Burn {
            timer: 0,
            airborne: true,
            heading,
            forward,
            rise,
        });
        self.grounded = false;
        self.support = None;
        self.coyote = 0.0;
        self.long_jump = false;
        self.ground_pound = false;
        self.n64_jump_ascent = false;
        self.velocity = heading * forward + self.up * rise;
    }
    /// One 30 Hz control of `ACT_BURNING_JUMP`, `ACT_BURNING_FALL`, and `ACT_BURNING_GROUND`.
    pub(super) fn n64_burn_control(
        &mut self,
        desired: Vec3,
        jump_edge: bool,
    ) -> Option<(Vec3, f32, Option<f32>)> {
        let Some(AirReaction::N64Burn {
            mut timer,
            mut airborne,
            mut heading,
            mut forward,
            mut rise,
        }) = self.air_reaction
        else {
            return None;
        };
        if self.in_water || self.pole.is_some() {
            self.air_reaction = None;
            return None;
        }
        if airborne && self.grounded {
            airborne = false;
        } else if !airborne && !self.grounded {
            airborne = true;
            rise = self.velocity.dot(self.up);
        }

        if airborne {
            timer = timer.saturating_add(3);
            self.n64_health_raw = (self.n64_health_raw - FLAME_HEALTH_DRAIN).max(0xFF);
            if self.n64_health_raw < HEALTH_DEATH_RAW {
                self.health = 0;
                self.terminated = true;
            } else {
                self.health = (self.n64_health_raw >> 8) as u32;
            }
            self.air_reaction = Some(AirReaction::N64Burn {
                timer,
                airborne: true,
                heading,
                forward,
                rise,
            });
            return Some((heading, forward, Some(rise)));
        }

        // `ACT_BURNING_GROUND`
        if jump_edge {
            rise = FLAME_JUMP_RISE;
            forward = FLAME_MIN_SPEED;
            self.grounded = false;
            self.support = None;
            self.air_reaction = Some(AirReaction::N64Burn {
                timer: timer.saturating_add(3),
                airborne: true,
                heading,
                forward,
                rise,
            });
            return Some((heading, forward, Some(rise)));
        }
        timer = timer.saturating_add(2);
        if timer > FLAME_TIMER_MAX {
            self.air_reaction = None;
            return None;
        }
        forward = forward.clamp(FLAME_MIN_SPEED, FLAME_MAX_SPEED);
        forward = if forward < FLAME_TARGET_SPEED {
            (forward + FLAME_ACCEL).min(FLAME_TARGET_SPEED)
        } else {
            (forward - FLAME_DECEL).max(FLAME_TARGET_SPEED)
        };
        if desired.length_squared() > 1e-6 {
            let target_yaw = desired.x.atan2(desired.z);
            let cur_yaw = heading.x.atan2(heading.z);
            let mut diff = target_yaw - cur_yaw;
            while diff > std::f32::consts::PI {
                diff -= std::f32::consts::TAU;
            }
            while diff < -std::f32::consts::PI {
                diff += std::f32::consts::TAU;
            }
            let next_yaw = cur_yaw + diff.clamp(-FLAME_TURN, FLAME_TURN);
            heading = Vec3::new(next_yaw.sin(), 0.0, next_yaw.cos());
        }
        self.n64_health_raw = (self.n64_health_raw - FLAME_HEALTH_DRAIN).max(0xFF);
        if self.n64_health_raw < HEALTH_DEATH_RAW {
            self.health = 0;
            self.terminated = true;
        } else {
            self.health = (self.n64_health_raw >> 8) as u32;
        }
        self.air_reaction = Some(AirReaction::N64Burn {
            timer,
            airborne: false,
            heading,
            forward,
            rise: 0.0,
        });
        Some((heading, forward, None))
    }
    pub(super) fn n64_burn_fall(&mut self) {
        if let Some(AirReaction::N64Burn {
            airborne: true,
            rise,
            ..
        }) = &mut self.air_reaction
        {
            let vertical = self.velocity.dot(self.up);
            *rise = (vertical - FLAME_GRAVITY).max(-FLAME_TERMINAL);
            let change = *rise - vertical;
            self.velocity += self.up * change;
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
                self.burn(c);
                (flat, speed.max(WALL_SPEED), RISE, 0)
            } else if burning {
                // Walking into lava drops the speed; a flight that lands in it keeps it.
                let (heading, speed) = flight.map_or((self.facing, 0.0), |f| (f.0, f.1));
                self.burn(c);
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
