//! Sunshine slipping: `isSlipStart`, `doSliding` and `slideProcess` from doldecomp/sms
//! MarioMove.cpp and MarioRun.cpp, with the `slipparam*.prm` figures of the European disc.
//! One call per Mario update; speeds are in the game's units inside.
use super::{CompiledLevel, State, SUN_SLIP_COS, SUN_UNIT, WALL_CONTACT_GRACE};
use crate::collision::Slip;
use glam::Vec3;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

struct Figures {
    friction: f32,
    /// Acceleration down the slope per unit of its steepness, facing down it and up it.
    facing_down: f32,
    facing_up: f32,
    /// Speed below which the slip ends, and below which a dive's slide ends; sliders and type 1
    /// floors never end either.
    stop: Option<f32>,
    catch_stop: Option<f32>,
    /// How fast the facing swings to the slide, in 65536ths of a turn per 32 units of speed.
    turn: f32,
    stick: f32,
}

const fn figures(
    friction: f32,
    down: f32,
    up: f32,
    stops: Option<(f32, f32)>,
    turn: f32,
    stick: f32,
) -> Figures {
    let (stop, catch_stop) = match stops {
        Some((slip, catch)) => (Some(slip), Some(catch)),
        None => (None, None),
    };
    Figures {
        friction,
        facing_down: down,
        facing_up: up,
        stop,
        catch_stop,
        turn,
        stick,
    }
}

const FORCED: Figures = figures(0.95, 4.0, 5.0, None, 0.0, 0.0);
const SLIDER: Figures = figures(0.975, 4.5, 2.0, None, 512.0, 0.025);
/// `getSlideStopNormal` gives ordinary floors the water slope's stopping speed;
/// `getSlideStopCatch` gives them their own.
const ORDINARY: Figures = figures(0.97, 0.0, 1.5, Some((5.0, 1.0)), 100.0, 0.005);
/// `getSlideStickMult` does not look at water: wet floors steer like ordinary ones.
const WET_GROUND: Figures = figures(0.985, 5.0, 2.0, Some((5.0, 5.0)), 512.0, 0.005);
const WET_SLOPE: Figures = figures(0.98, 5.0, 2.0, Some((5.0, 5.0)), 512.0, 0.005);

/// The fastest slide, in units per update.
const FASTEST: f32 = 100.0;

impl State {
    /// `isSlipStart` for the floor under Mario, where the level lets him slide.
    pub(super) fn sunshine_slips(&self, c: &CompiledLevel) -> bool {
        c.sunshine_slip && self.floor_slips()
    }
    /// `isForceSlip`: a floor Mario cannot jump from.
    pub(super) fn sunshine_forced_slip(&self, c: &CompiledLevel) -> bool {
        c.sunshine_slip && self.floor_forced()
    }
    /// Whether the floor under Mario is one that starts a slip.
    pub(super) fn floor_slips(&self) -> bool {
        match self.ground_props.slip {
            Slip::Forced | Slip::Slider => true,
            Slip::Steep => self.floor_normal.dot(self.up) < 30f32.to_radians().cos(),
            Slip::Ordinary | Slip::Wet => self.floor_normal.dot(self.up) < SUN_SLIP_COS,
        }
    }
    fn floor_forced(&self) -> bool {
        self.ground_props.slip == Slip::Forced || self.floor_normal.dot(self.up) < SUN_SLIP_COS
    }
    fn slide_figures(&self) -> Figures {
        if self.floor_forced() {
            return FORCED;
        }
        match self.ground_props.slip {
            Slip::Slider => SLIDER,
            Slip::Wet if self.floor_normal.dot(self.up) > 0.99 => WET_GROUND,
            Slip::Wet => WET_SLOPE,
            _ => ORDINARY,
        }
    }
    /// One update of a slipping Mario, or of one sliding on his belly after a dive (`catching`):
    /// returns the level velocity, zero when the slide ends.
    pub(super) fn sunshine_slide(
        &mut self,
        c: &CompiledLevel,
        planar: Vec3,
        stick: Vec3,
        catching: bool,
    ) -> Vec3 {
        // Where the level keeps Mario from slipping, a dive slides on a slip floor as on any.
        let figures = if !c.sunshine_slip && self.floor_slips() {
            ORDINARY
        } else {
            self.slide_figures()
        };
        let up = self.up;
        let yaw = |v: Vec3| v.x.atan2(v.z);
        let mut slide = self.sun_slide.unwrap_or(planar);
        slide -= up * slide.dot(up);
        let speed = slide.length() / SUN_UNIT;
        let forward = if slide.dot(self.facing) < 0.0 {
            -speed
        } else {
            speed
        };
        // The stick, whose magnitude counts squared as in running.
        let push = stick.length_squared().min(1.0);
        let (mut side, mut along) = (0.0, 0.0);
        if push > 0.0 && speed > 0.0 {
            (side, along) = (yaw(stick) - yaw(slide)).sin_cos();
            if along < 0.0 && forward >= 0.0 {
                along *= 0.01 * (0.5 * forward) + 0.5;
            }
        }
        let friction = 0.02 * (push * along) + figures.friction;
        // `doSliding` turns the slide by the stick without changing its speed.
        let x = slide.x + side * (slide.z * push) * figures.stick;
        let z = slide.z - side * (x * push) * figures.stick;
        let turned = Vec3::new(x, slide.y, z);
        slide = turned.normalize_or_zero() * slide.length();
        // `slideProcess`: down the slope, harder for one of the two facings, then friction.
        let downhill = self.floor_normal - up * self.floor_normal.dot(up);
        let steepness = downhill.length();
        if steepness > 1e-6 {
            let accelerate = if self.facing.dot(downhill) > 0.0 {
                figures.facing_down
            } else {
                figures.facing_up
            };
            // `downhill` is as long as the slope is steep.
            slide += downhill * (accelerate * SUN_UNIT);
        }
        slide *= friction;
        let wrap = |a: f32| (a + PI).rem_euclid(TAU) - PI;
        let mut turn = 0.0;
        if slide.x.abs() >= 0.1 * SUN_UNIT || slide.z.abs() >= 0.1 * SUN_UNIT {
            let to = yaw(slide);
            turn = wrap(yaw(self.facing) - to);
            let swing = 0.03125 * (figures.turn * forward) * TAU / 65536.0;
            if turn > 0.0 && turn <= FRAC_PI_2 {
                turn = (turn - swing).max(0.0);
            } else if turn < 0.0 && turn > -FRAC_PI_2 {
                turn = (turn + swing).min(0.0);
            } else if turn > FRAC_PI_2 {
                turn = (turn + swing).min(PI);
            } else if turn < -FRAC_PI_2 {
                turn = (turn - swing).max(-PI);
            }
            self.facing = Vec3::new((to + turn).sin(), 0.0, (to + turn).cos());
        }
        slide = slide.clamp_length_max(FASTEST * SUN_UNIT);
        let backward = turn.abs() > FRAC_PI_2;
        let new_speed = slide.length() / SUN_UNIT * if backward { -1.0 } else { 1.0 };
        let stop = if catching {
            figures.catch_stop
        } else {
            figures.stop
        };
        if stop.is_some_and(|stop| new_speed * new_speed < stop * stop) {
            self.sun_slide = None;
            return Vec3::ZERO;
        }
        self.sun_slide = Some(slide);
        slide
    }
    /// `slippingBasic` at a wall: a slipping floor throws the slide back off it at nine tenths
    /// of the speed; elsewhere the slip ends. Returns the level velocity and whether it bounced.
    pub(super) fn sunshine_slide_wall(&mut self, c: &CompiledLevel, speed: Vec3) -> (Vec3, bool) {
        debug_assert!(self.wall_timer == WALL_CONTACT_GRACE);
        let normal =
            (self.wall_normal - self.up * self.wall_normal.dot(self.up)).normalize_or_zero();
        let into = speed.dot(normal);
        if into >= 0.0 {
            return (speed, false);
        }
        // With the knockdowns on, a wall Mario faces along does not stop the slide.
        let ahead = self.sunshine_wall_ahead(speed);
        if c.sunshine_dive && ahead.is_none() {
            return (speed, false);
        }
        if !self.sunshine_slips(c) {
            if let Some(ahead) = ahead.filter(|_| c.sunshine_dive) {
                return (self.sunshine_knockdown(ahead, speed), true);
            }
            self.sun_slide = None;
            return (Vec3::ZERO, true);
        }
        let magnitude = (speed.length() * 0.9).max(4.0 * SUN_UNIT);
        let bounced = (speed - normal * (2.0 * into)).normalize_or_zero() * magnitude;
        self.sun_slide = Some(bounced);
        (bounced, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_figures_follow_the_floor_class() {
        assert_eq!((ORDINARY.stop, ORDINARY.catch_stop), (Some(5.0), Some(1.0)));
        assert!(SLIDER.stop.is_none() && FORCED.stop.is_none());
    }
}
