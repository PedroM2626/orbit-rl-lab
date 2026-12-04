//! Sunshine's dive and what follows it, from doldecomp/sms: the launch (`JUMP_CATCH` in
//! MarioMove.cpp and MarioJump.cpp), the slide on the belly (`catching` and `slippingBasic` in
//! MarioRun.cpp), the ways out of it, the knockdown after a wall (`downingCommon`) and the
//! get-up (`catchLost`). Figures are the European disc's `mario/*.prm`; the knockdowns and the
//! get-up last as long as their animations (`ma_lost`, `ma_sdown` and `ma_sldwn.bck`) at half a
//! frame per update. One call per Mario update; speeds are in the game's units inside.
use super::{CompiledLevel, State, SUN_RUN_CAP, SUN_UNIT, WALL_CONTACT_GRACE};
use glam::Vec3;
use serde::Serialize;

/// `mJumpCatchSp` is added to the speed carried into a dive, up to the fastest one.
const BOOST: f32 = 15.0;
const FASTEST_DIVE: f32 = 48.0;
/// The upward speed of a dive off the ground.
const LIFT: f32 = 20.0;
/// run.prm `mDoJumpCatchSp`: slower than this, the button does not dive from a run.
const LEAST_RUN: f32 = 15.0;
/// jump.prm: leaving the belly faster than `mRotBroadEnableV` is the long somersault.
const SOMERSAULT_ABOVE: f32 = 15.0;
const SOMERSAULT_SPEED: f32 = 55.0;
const SOMERSAULT_LIFT: f32 = 38.0;
/// `catchStop`'s hop.
const HOP_LIFT: f32 = 30.0;
/// jump.prm, `doJumping`.
const AIR_BRAKE: f32 = 0.999;
const AIR_ACCEL: f32 = 0.008;
const AIR_SIDE: f32 = 0.3;
const AIR_CAP: f32 = 80.0;
/// jump.prm `mClashAngle`: a wall this close to head on stops a flight.
const AIR_HEAD_ON: f32 = 0.408_9; // cos of 12000/65536 of a turn
/// `checkGroundAtWalking`: within sixty degrees of head on stops a walk or a slide.
const GROUND_HEAD_ON: f32 = 0.5;
/// `slippingBasic`: faster than this, a wall knocks a sliding Mario down.
const KNOCKDOWN_ABOVE: f32 = 16.0;
/// `jumpShortBackDown` and `jumpShortForeDown`.
const KNOCKED_SPEED: f32 = 16.0;
/// Updates the `ma_lost`, `ma_sdown` and `ma_sldwn` animations take to reach their last frame.
const GET_UP: u16 = 109;
const SHORT_DOWN: u16 = 117;
const SLIDE_DOWN: u16 = 157;

/// What a diving Sunshine Mario is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SunDive {
    #[default]
    None,
    /// In the air, head first.
    Flight,
    /// Sliding on the belly.
    Slide,
    /// The hop or somersault out of the slide.
    Hop,
    /// Thrown back through the air by a wall.
    Knocked,
    /// Down on the floor.
    Down { updates: u16, length: u16 },
    /// Getting to his feet after the slide has stopped.
    GettingUp { updates: u16 },
}

impl SunDive {
    pub fn is_none(&self) -> bool {
        *self == Self::None
    }
    /// Head first: the states the `dive` attack and the unusable FLUDD belong to.
    pub(super) fn diving(self) -> bool {
        matches!(self, Self::Flight | Self::Slide)
    }
    /// States that read neither the nozzle, the jump button in the air nor the ground pound.
    pub(super) fn locks(self) -> bool {
        matches!(
            self,
            Self::Hop | Self::Knocked | Self::Down { .. } | Self::GettingUp { .. }
        )
    }
    pub(super) fn airborne(self) -> bool {
        matches!(self, Self::Flight | Self::Hop | Self::Knocked)
    }
}

impl State {
    pub(super) fn set_sun_dive(&mut self, dive: SunDive) {
        self.sun_dive = dive;
        self.diving = dive.diving();
    }

    fn level_velocity(&self) -> Vec3 {
        let planar = self.velocity - self.up * self.velocity.dot(self.up);
        match self.slope_walk {
            Some(floor) if self.velocity.dot(floor).abs() < 1e-3 => planar / floor.dot(self.up),
            _ => planar,
        }
    }

    /// A new press of the dive button, once per control.
    pub(super) fn sunshine_dive_press(&mut self, stick: bool) {
        let level = self.level_velocity();
        let forward = level.dot(self.facing) / SUN_UNIT;
        match self.sun_dive {
            SunDive::None | SunDive::Slide if self.grounded => {
                let slipping = self.sun_dive == SunDive::Slide || self.sun_slide.is_some();
                if slipping || stick && forward > LEAST_RUN {
                    self.launch_dive(forward + BOOST, Some(LIFT));
                }
            }
            // `checkBackTrig` sets a speed of 80 before the dive adds its boost.
            SunDive::None if self.pole.is_none() && !self.ground_pound => {
                self.launch_dive(FASTEST_DIVE, None);
            }
            _ => {}
        }
    }

    fn launch_dive(&mut self, forward: f32, lift: Option<f32>) {
        let rising = lift.map_or_else(|| self.velocity.dot(self.up), |lift| lift * SUN_UNIT);
        self.velocity = self.facing * (forward.min(FASTEST_DIVE) * SUN_UNIT) + self.up * rising;
        self.leave_floor();
        self.sun_slide = None;
        self.slope_walk = None;
        self.ground_pound = false;
        self.long_jump = false;
        self.air_reaction = None;
        self.n64_jump_ascent = false;
        self.end_hover();
        self.set_sun_dive(SunDive::Flight);
    }

    fn leave_floor(&mut self) {
        self.grounded = false;
        self.support = None;
        self.coyote = 0.0;
    }

    /// `doJumping`: the stick nudges the speed along the facing and leans him to the side.
    fn dive_air(&self, planar: Vec3, stick: Vec3) -> Vec3 {
        let right = self.up.cross(self.facing).normalize_or_zero();
        let mut forward = planar.dot(self.facing) / SUN_UNIT * AIR_BRAKE;
        let push = stick.length_squared().min(1.0) * 32.0;
        let direction = stick.normalize_or_zero();
        forward += push * direction.dot(self.facing) * AIR_ACCEL;
        let side = push * direction.dot(right) * AIR_SIDE;
        if forward > 32.0 {
            forward -= 0.2;
        }
        if forward < -16.0 {
            forward += 0.4;
        }
        (self.facing * forward + right * side).clamp_length_max(AIR_CAP) * SUN_UNIT
    }

    /// One update of a diving Mario before he moves. Returns whether the level velocity is
    /// already settled, so that the ordinary movement leaves it alone.
    pub(super) fn sunshine_dive_update(
        &mut self,
        c: &CompiledLevel,
        stick: Vec3,
        jump: &mut bool,
        planar: &mut Vec3,
        vertical: &mut Vec3,
    ) -> bool {
        if self.in_water || self.pole.is_some() {
            self.set_sun_dive(SunDive::None);
            return false;
        }
        // What the last contacts left behind.
        if !self.grounded {
            match self.sun_dive {
                SunDive::Slide | SunDive::GettingUp { .. } => self.set_sun_dive(SunDive::None),
                SunDive::Down { .. } => self.set_sun_dive(SunDive::Knocked),
                _ => {}
            }
        }
        // The ground pound is the one way out of a flight (`jumpCatch`); other states ignore it.
        if self.ground_pound {
            if self.sun_dive == SunDive::Flight {
                self.set_sun_dive(SunDive::None);
            } else if !self.sun_dive.is_none() {
                self.ground_pound = false;
            }
        }
        match self.sun_dive {
            SunDive::None => false,
            SunDive::Flight | SunDive::Hop => {
                *jump = false;
                *planar = self.dive_air(*planar, stick);
                true
            }
            SunDive::Knocked => {
                *jump = false;
                let back = planar.dot(self.facing) < 0.0;
                *planar = self.facing * (KNOCKED_SPEED * SUN_UNIT * if back { -1.0 } else { 1.0 });
                true
            }
            SunDive::Slide => {
                let slips = self.sunshine_slips(c);
                if *jump && !slips {
                    // `catching`: out of the slide, with a somersault if he is still fast.
                    let forward = planar.dot(self.facing) / SUN_UNIT;
                    if forward > SOMERSAULT_ABOVE {
                        *planar = self.facing * (SOMERSAULT_SPEED * SUN_UNIT);
                        *vertical = self.up * (SOMERSAULT_LIFT * SUN_UNIT);
                    } else {
                        *vertical = self.up * (HOP_LIFT * SUN_UNIT);
                    }
                    *jump = false;
                    self.leave_floor();
                    self.sun_slide = None;
                    self.last_jump = self.time;
                    self.set_sun_dive(SunDive::Hop);
                    return true;
                }
                if *jump {
                    // A slip floor that allows a jump gives an ordinary one.
                    self.set_sun_dive(SunDive::None);
                    return false;
                }
                *planar = self.sunshine_slide(c, *planar, stick, true);
                if self.sun_slide.is_none() {
                    self.set_sun_dive(SunDive::GettingUp { updates: 0 });
                }
                true
            }
            SunDive::Down { updates, length } => {
                *jump = false;
                *planar = self.facing * self.sunshine_down_speed(c, *planar);
                self.coyote = 0.0;
                self.set_sun_dive(if updates + 1 >= length {
                    SunDive::None
                } else {
                    SunDive::Down {
                        updates: updates + 1,
                        length,
                    }
                });
                true
            }
            SunDive::GettingUp { updates } => {
                // `catchLost`: only a jump or the floor itself interrupts.
                if *jump || self.sunshine_slips(c) {
                    self.set_sun_dive(SunDive::None);
                    return false;
                }
                *planar = Vec3::ZERO;
                self.set_sun_dive(if updates + 1 >= GET_UP {
                    SunDive::None
                } else {
                    SunDive::GettingUp {
                        updates: updates + 1,
                    }
                });
                true
            }
        }
    }

    /// `slopeProcess` and the knockdown's braking: the speed along the facing.
    fn sunshine_down_speed(&self, c: &CompiledLevel, planar: Vec3) -> f32 {
        let mut forward = planar.dot(self.facing) / SUN_UNIT;
        if self.sunshine_forced_slip(c) {
            let downhill = self.floor_normal - self.up * self.floor_normal.dot(self.up);
            forward += downhill.length()
                * if self.facing.dot(downhill) > 0.0 {
                    4.5
                } else {
                    -2.0
                };
        }
        forward = forward.min(SUN_RUN_CAP / SUN_UNIT) * 0.96;
        if forward * forward < 1.0 {
            forward = 0.0;
        }
        forward * SUN_UNIT
    }

    /// The level direction out of the wall met on this update, if `speed` runs into it.
    fn wall_met(&self, speed: Vec3) -> Option<Vec3> {
        if self.wall_timer != WALL_CONTACT_GRACE {
            return None;
        }
        let normal =
            (self.wall_normal - self.up * self.wall_normal.dot(self.up)).normalize_or_zero();
        (speed.dot(normal) < 0.0).then_some(normal)
    }

    /// `checkGroundAtWalking` stops a walk or a slide at a wall unless Mario faces along it.
    pub(super) fn sunshine_wall_ahead(&self, speed: Vec3) -> Option<Vec3> {
        self.wall_met(speed)
            .filter(|normal| self.facing.dot(*normal).abs() > GROUND_HEAD_ON)
    }

    /// `playerRefrection(1)`: the facing mirrored about the wall and the speed reversed.
    fn rebound(&mut self, normal: Vec3, speed: f32) -> Vec3 {
        let wall = -normal;
        let mirrored = wall * (2.0 * self.facing.dot(wall)) - self.facing;
        // Mirroring the angle about the wall's normal keeps the part along the normal.
        self.facing = (mirrored - self.up * mirrored.dot(self.up)).normalize_or_zero();
        self.facing * -speed
    }

    /// After a substep's contacts: lands a flight, or throws it back off a wall. `speed` is the
    /// level velocity this update moved with.
    pub(super) fn sunshine_dive_contacts(&mut self, speed: Vec3) {
        if !self.sun_dive.airborne() {
            return;
        }
        if self.grounded {
            match self.sun_dive {
                SunDive::Flight => {
                    self.set_sun_dive(SunDive::Slide);
                    self.sun_slide = Some(speed);
                }
                SunDive::Knocked => self.set_sun_dive(SunDive::Down {
                    updates: 0,
                    length: SHORT_DOWN,
                }),
                _ => self.set_sun_dive(SunDive::None),
            }
            self.velocity =
                speed - self.up * speed.dot(self.up) + self.up * self.velocity.dot(self.up);
            return;
        }
        // `checkGroundAtJumping`: only a flight facing the wall is stopped by it.
        let Some(normal) = self
            .wall_met(speed)
            .filter(|normal| -self.facing.dot(*normal) > AIR_HEAD_ON)
        else {
            return;
        };
        let rising = self.velocity.dot(self.up).min(0.0);
        let level = match self.sun_dive {
            SunDive::Flight => {
                let level = self.rebound(normal, speed.dot(self.facing));
                self.set_sun_dive(SunDive::Knocked);
                level
            }
            SunDive::Hop => Vec3::ZERO,
            _ => return,
        };
        self.velocity = level + self.up * rising;
        self.wall_timer = 0.0;
    }

    /// `slippingBasic` at a wall ahead, on a floor that does not start slips: a fast slide
    /// knocks Mario down, a slow one just ends. Returns the level velocity.
    pub(super) fn sunshine_knockdown(&mut self, normal: Vec3, speed: Vec3) -> Vec3 {
        let forward = speed.dot(self.facing);
        self.sun_slide = None;
        if forward > KNOCKDOWN_ABOVE * SUN_UNIT {
            let level = self.rebound(normal, forward);
            self.set_sun_dive(SunDive::Down {
                updates: 0,
                length: SLIDE_DOWN,
            });
            return level;
        }
        if self.sun_dive == SunDive::Slide {
            self.set_sun_dive(SunDive::GettingUp { updates: 0 });
        }
        Vec3::ZERO
    }

    /// The gravity of `fallProcess`, which none of the dive's states changes.
    pub(super) fn sunshine_dive_gravity(&self) -> Option<f32> {
        self.sun_dive.airborne().then_some(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_knockdowns_last_as_long_as_their_animations() {
        // 55, 59 and 79 frames at half a frame per update, tested against the last but one.
        for (frames, updates) in [(55, GET_UP), (59, SHORT_DOWN), (79, SLIDE_DOWN)] {
            assert_eq!(updates, (frames - 1) * 2 + 1);
        }
    }
}
