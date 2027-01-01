//! The air control of Super Mario Galaxy 1 and 2, frame by frame, as the Petari decompilation
//! gives it (Mario::doAirWalk, tryJump, trySquatJump, tryDrop and doEnforceJump). Frame traces of
//! both games match it (tools/check_petari_air.py). The heights keep their own laws.
//!
//! Galaxy 2 also shortens the stick by the camera's pitch along the way the camera looks. The
//! simulator has no camera, so its stick keeps the full length there.
use super::galaxy_turn::seen_pad;
use super::{AirReaction, CompiledLevel, State, Support};
use crate::level::{GalaxyAir, GalaxyFlight};
use glam::Vec3;

/// The moving floor under him: its velocity at his feet and which one it is.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ride {
    pub(super) velocity: Vec3,
    pub(super) support: Support,
}

/// What kind of frame it is.
#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    long: bool,
    spin: bool,
    /// A fall close to a floor.
    near_floor: bool,
    square: Square,
}

/// One flight, from the frame he leaves the floor.
#[derive(Clone, Copy, Debug)]
pub(super) struct Flight {
    /// Level part of the jump vector (Mario + 0x2D4). It moves him on the next frame.
    speed: Vec3,
    /// The velocity handed out on the last frame. What contacts changed since goes into `speed`.
    out: Vec3,
    /// The way he faced at takeoff, and the speed of the run he left.
    front: Vec3,
    run: f32,
    /// Frames since takeoff or since the spin (Mario + 0x3BC).
    frames: u32,
    /// Frames with the stick pulled back (Mario + 0x3CA).
    pulls: u32,
    /// The stick was pulled back close to a floor: he lands slipping (+ 0x8, bit 0x10).
    pub(super) slips: bool,
    /// Frames after takeoff in which the stick does nothing (a wall jump).
    still: u32,
    /// The moving floor he jumped from, while it is the last floor seen below him.
    ride: Option<Support>,
    /// A jump that turned him right round. He stops where it lands.
    pub(super) turns: bool,
    /// The rise that steering along a slope gave him in the last frame. It moves him on the next.
    lift: f32,
}

/// Share of a stick pulled back that counts after a jump that turned him right round.
const TURNED_PULL: f32 = 0.1;

/// How a stick square to his front counts, to his left and to his right: ahead of him or behind.
/// The game measures the angle of the stick from the right of the controller a hair too long, so
/// it comes out behind him unless the way round from his front to the stick passes that right.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct Square {
    left_ahead: bool,
    right_ahead: bool,
}

impl Square {
    /// For a stick pushed this far to the right and up on the controller.
    pub(super) fn of(right: f32, up: f32) -> Self {
        const HAIR: f32 = 1e-4;
        Self {
            left_ahead: right > HAIR && up > -HAIR,
            right_ahead: up < -HAIR && right > -HAIR,
        }
    }
}

/// Whether the stick points behind his front.
pub(super) fn behind(up: Vec3, front: Vec3, stick: Vec3, square: Square) -> bool {
    const HAIR: f32 = 1e-3;
    let ahead = if up.cross(front).dot(stick) > 0.0 {
        square.left_ahead
    } else {
        square.right_ahead
    };
    let hair = if ahead { HAIR } else { -HAIR };
    stick != Vec3::ZERO && stick.dot(front) + hair <= 0.0
}

impl Flight {
    /// The flight of a throw that has already moved him for one frame.
    pub(super) fn thrown(speed: Vec3, front: Vec3, still: u32) -> Self {
        Self {
            speed,
            out: speed,
            front,
            run: 0.0,
            frames: 1,
            pulls: 0,
            slips: false,
            still,
            ride: None,
            turns: false,
            lift: 0.0,
        }
    }
    /// The jump that turns him right round (Mario::tryTurnJump) from a floor that moves him with
    /// `ride`. He hangs in the air for the frame of the press, which already steers.
    pub(super) fn turning(
        law: &GalaxyFlight,
        back: Vec3,
        ride: Vec3,
        stick: Vec3,
        up: Vec3,
        rise: f32,
        square: Square,
    ) -> Self {
        // The game's 5 units per frame.
        const BACK: f32 = 3.0;
        let mut flight = Self {
            frames: 0,
            turns: true,
            ..Self::thrown(back * BACK + ride, back, 0)
        };
        let frame = Frame {
            square,
            ..Frame::default()
        };
        flight.control(law, stick, up, rise, frame, back);
        flight.out = flight.speed;
        flight
    }
    /// The level part of the jump vector.
    pub(super) fn level(&self) -> Vec3 {
        self.speed
    }
    /// Mario::doAirWalk for a jump vector whose vertical part is `rise`; returns the stick it used.
    fn control(
        &mut self,
        law: &GalaxyFlight,
        stick: Vec3,
        up: Vec3,
        rise: f32,
        frame: Frame,
        front: Vec3,
    ) -> Vec3 {
        self.lift = 0.0;
        if self.still > 0 && !frame.spin {
            if self.frames > self.still {
                self.still = 0;
            }
            self.frames += 1;
            return Vec3::ZERO;
        }
        let mut stick = stick;
        if !frame.spin {
            let along = stick.dot(front);
            if !behind(up, front, stick, frame.square) {
                let kind = !frame.long as usize;
                let begin = if self.ride.is_some() {
                    law.carried_drag_after
                } else {
                    law.drag_after[kind]
                };
                if self.frames > begin {
                    self.speed *= law.drag[kind];
                }
            } else {
                if rise > 0.0 || !frame.near_floor {
                    self.pulls = if self.turns { 0 } else { self.pulls + 1 };
                } else {
                    self.slips = true;
                }
                let left = law.pull_frames.saturating_sub(self.pulls) as f32;
                let pull = if self.turns {
                    TURNED_PULL
                } else {
                    law.pull * left / law.pull_frames as f32
                };
                stick += front * (along * (pull - 1.0));
            }
            let against = stick
                .normalize_or_zero()
                .dot((self.speed + up * rise).normalize_or_zero());
            if against < 0.0 {
                self.speed *= 1.0 + law.against * against;
            }
        }
        let gain = if frame.spin {
            law.spin_acceleration
        } else {
            law.acceleration * law.fade_frames / (law.fade_frames + self.frames as f32)
        };
        let cap = if frame.spin {
            law.spin_speed
        } else {
            law.top_speed
        };
        self.lift = stick.dot(up) * gain;
        let level = stick - up * stick.dot(up);
        self.speed = (self.speed + level * gain).clamp_length_max(cap);
        self.frames += 1;
        level
    }
}

/// Share of the floor's velocity that a jump keeps (doEnforceJump).
fn kept_ride(front: Vec3, ride: Vec3, speed: f32, stick: bool) -> f32 {
    // The game's limits are 4 and 14 units per frame.
    const SLOW: f32 = 2.4;
    const RANGE: f32 = 6.0;
    if !stick {
        return 1.0;
    }
    let ahead = 1.0 - front.angle_between(ride) / std::f32::consts::FRAC_PI_2;
    (ahead.max(0.0) + (1.0 - (speed - SLOW) / RANGE).clamp(0.0, 1.0)).min(1.0)
}

impl State {
    /// The speed at which a jump goes on after its landing, when the run before it does not
    /// (Mario::doLanding). `None` leaves the run as it was.
    pub(super) fn galaxy_lands_at(&self, enough: f32, stick: Vec3, top: f32) -> Option<f32> {
        // The game's 6 units per frame, and the 12.5 of a jump from a full run.
        const FAST: f32 = 3.6;
        const JUMP: f32 = 7.5;
        let flight = self.galaxy_flight?;
        if stick.length() > enough && flight.pulls == 0 {
            return None;
        }
        let third =
            self.airborne_from_jump && self.jump_combo > 0 && self.jump_combo.is_multiple_of(3);
        let stops = flight.turns
            || self.long_jump
            || third
            || matches!(self.air_reaction, Some(AirReaction::Backflip));
        let ahead = flight.speed.dot(flight.front);
        Some(if ahead > FAST && !stops {
            (ahead / JUMP).min(2.0) * top
        } else {
            0.0
        })
    }
    /// The way the game says he faces in the air.
    pub(super) fn galaxy_front(&self) -> Vec3 {
        self.galaxy_flight
            .map_or(self.facing, |flight| flight.front)
    }
    /// The level velocity of one frame. `planar` is the velocity after the last one, `rise` the
    /// vertical speed before this frame's gravity and `lift` the controls a spin's lift lasts.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn galaxy_frame_flight(
        &mut self,
        c: &CompiledLevel,
        air: GalaxyAir,
        law: GalaxyFlight,
        planar: Vec3,
        stick: Vec3,
        rise: f32,
        lift: u32,
    ) -> Vec3 {
        // How far down the game looks for a floor.
        const LOOK_DOWN: f32 = 25.0;
        // Other laws may still change the run a little on the control of the takeoff.
        const SAME_RUN: f32 = 0.5;
        const BACKWARDS: f32 = -0.9;
        // The game's 13 units per frame.
        const FULL_RUN: f32 = 7.8;
        let up = self.up;
        let drifts = planar.length_squared() > 1e-6;
        self.galaxy_walk.hold(stick.length().min(1.0), drifts);
        // In the air a camera that looks down shortens the stick along its view (calcMoveDir).
        let view = self.pictured();
        let stick = seen_pad(up, view, stick, false);
        let leans = self.leans();
        let looks = self.foot_rules.and_then(|foot| foot.view);
        // One more frame of his body, with the stick and the front that the slope leaves him.
        let slants = |turn: &mut super::galaxy_turn::Turn, front: Vec3| {
            if !leans {
                return (stick, front);
            }
            turn.flies(up, stick != Vec3::ZERO, looks);
            (turn.steers(up, stick), turn.leaned(up, front))
        };
        let mut flight = self.galaxy_flight.unwrap_or_else(|| {
            let ride = self.galaxy_ride.take();
            let jump = self.airborne_from_jump || self.long_jump;
            let run = self.galaxy_run.map_or(planar, |(run, _)| run);
            let runs = !self.long_jump && planar.distance_squared(run) < SAME_RUN * SAME_RUN;
            // A backflip carries him backwards while he faces ahead.
            let way = planar.normalize_or_zero();
            let flips = jump && !self.long_jump && way.dot(self.facing) < BACKWARDS;
            if jump {
                self.galaxy_walk.turn.jump();
            }
            let mut speed = planar;
            if jump && runs && !flips {
                speed = run * law.jump_share;
            }
            let ahead = if self.long_jump { planar } else { run };
            let moves = planar.length_squared() > 1e-4;
            let front = ahead.try_normalize().or(planar.try_normalize());
            let rests = jump && self.galaxy_run.is_some_and(|(run, _)| run == Vec3::ZERO);
            let front = if rests {
                self.galaxy_walk.turn.front
            } else {
                front.filter(|_| moves && !flips).unwrap_or(self.facing)
            };
            let level = |v: Vec3| v - up * v.dot(up);
            if let Some(ride) = ride {
                let velocity = level(ride.velocity);
                let share = if jump && velocity.length_squared() > 1e-8 {
                    kept_ride(front, velocity, speed.length(), stick != Vec3::ZERO)
                } else {
                    1.0
                };
                speed += velocity * share;
            }
            let mut flight = Flight {
                speed,
                out: Vec3::ZERO,
                front,
                run: run.length(),
                frames: 0,
                pulls: 0,
                slips: false,
                still: std::mem::take(&mut self.steep_still),
                ride: ride.filter(|_| jump).map(|ride| ride.support),
                turns: false,
                lift: 0.0,
            };
            // The frame of the takeoff itself already steers.
            let frame = Frame {
                long: self.long_jump,
                square: self.galaxy_walk.turn.square,
                ..Frame::default()
            };
            let (slanted, leaned) = slants(&mut self.galaxy_walk.turn, front);
            flight.control(&law, slanted, up, rise, frame, leaned);
            flight.out = planar;
            flight
        });
        flight.speed += planar - flight.out;
        let spin = self.air_spin_index.filter(|&index| index <= lift);
        if let Some(index) = spin {
            if index == 0 && !self.galaxy_spun {
                // The walk speed took one more step in the frame of the takeoff.
                let run = self
                    .galaxy_run
                    .map_or(flight.run, |_| self.galaxy_walk.at_top(FULL_RUN));
                flight.speed = flight.front * (run * law.spin_share);
                if self.galaxy_run.is_some() {
                    flight.speed += stick * law.spin_acceleration;
                }
                flight.frames = 1;
                flight.ride = None;
                flight.turns = false;
                self.galaxy_spun = true;
            }
            if let Some(wall) = self.spin_wall(c, air, flight.speed) {
                self.air_spin_index = None;
                flight.speed = wall * air.spin_bounce;
            }
        }
        if let Some(ride) = flight.ride {
            let below = self.floor_hit(c, self.position, LOOK_DOWN);
            if below.is_some_and(|floor| floor.support != Some(ride)) {
                flight.ride = None;
            }
        }
        let kind = !self.long_jump as usize;
        let drop = |rise: f32, released: bool| {
            let released = !self.long_jump && released && rise > 0.0;
            rise - air.frame_drop[kind] * if released { 2.0 } else { 1.0 }
        };
        // The frame moves him with one drop, and the next one is taken before he steers.
        let rise = drop(drop(rise, self.jump_cuts), self.jump_let_go);
        let falling = spin.is_none() && rise <= 0.0;
        let near_floor =
            falling && behind(up, flight.front, stick, self.galaxy_walk.turn.square) && {
                let reach = law.near_floor + self.body_radius();
                self.ray_distance(c, self.position, -up, reach) < reach
            };
        let moving = flight.speed;
        let lift = flight.lift;
        let (slanted, leaned) = slants(&mut self.galaxy_walk.turn, flight.front);
        let lean = flight.control(
            &law,
            slanted,
            up,
            rise,
            Frame {
                long: self.long_jump,
                spin: spin.is_some(),
                near_floor,
                square: self.galaxy_walk.turn.square,
            },
            leaned,
        );
        flight.out = moving + if falling { lean * law.lean } else { Vec3::ZERO };
        self.galaxy_flight = Some(flight);
        flight.out + up * lift
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNIT: f32 = 0.6;

    fn flight(speed: Vec3, frames: u32) -> Flight {
        Flight {
            speed,
            out: speed,
            front: Vec3::NEG_Z,
            run: speed.length(),
            frames,
            pulls: 0,
            slips: false,
            still: 0,
            ride: None,
            turns: false,
            lift: 0.0,
        }
    }
    /// The jump vector after `n` frames of a held stick, falling, in units per frame.
    fn fly(mut state: Flight, stick: Vec3, long: bool, n: usize) -> f32 {
        let law = GalaxyFlight::default();
        let frame = Frame {
            long,
            ..Frame::default()
        };
        for _ in 0..n {
            state.control(&law, stick, Vec3::Y, -1.0, frame, state.front);
        }
        state.speed.length() / UNIT
    }

    #[test]
    fn matches_the_speeds_of_the_game() {
        // Straight flights with the stick held ahead, by the constants of the decompilation.
        let start = Vec3::NEG_Z * 10.0 * UNIT;
        let gain = |t: u32| 39.0 / (t as f32 + 300.0);
        let rising = fly(flight(start, 1), Vec3::NEG_Z, false, 1);
        assert!((rising - (10.0 + gain(1))).abs() < 1e-4);
        let falling = fly(flight(start, 16), Vec3::NEG_Z, false, 1);
        assert!((falling - (9.8 + gain(16))).abs() < 1e-4);
        // A long jump starts to lose speed after 30 frames, and loses half as much.
        let long = fly(flight(start, 30), Vec3::NEG_Z, true, 1);
        assert!((long - (10.0 + gain(30))).abs() < 1e-4);
        let late = fly(flight(start, 31), Vec3::NEG_Z, true, 1);
        assert!((late - (9.9 + gain(31))).abs() < 1e-4);
    }

    #[test]
    fn a_floor_that_carried_him_delays_the_loss_of_speed() {
        let law = GalaxyFlight::default();
        let mut state = flight(Vec3::NEG_Z * 6.0, 100);
        state.ride = Some(Support::Platform(0));
        state.control(
            &law,
            Vec3::NEG_Z,
            Vec3::Y,
            -1.0,
            Frame::default(),
            state.front,
        );
        assert!(state.speed.length() > 6.0);
        state.ride = None;
        state.control(
            &law,
            Vec3::NEG_Z,
            Vec3::Y,
            -1.0,
            Frame::default(),
            state.front,
        );
        assert!(state.speed.length() < 6.0);
    }

    #[test]
    fn pulling_back_brakes_less_the_longer_it_lasts() {
        let start = Vec3::NEG_Z * 10.0 * UNIT;
        let first = 10.0 - fly(flight(start, 40), Vec3::Z, false, 1);
        let mut tired = flight(start, 40);
        tired.pulls = 59;
        let last = 10.0 - fly(tired, Vec3::Z, false, 1);
        assert!(first > 0.5 && last < 0.1, "{first} {last}");
    }

    #[test]
    fn a_jump_keeps_the_ride_along_its_way() {
        let ride = Vec3::NEG_Z * 4.8;
        assert_eq!(kept_ride(Vec3::NEG_Z, ride, 9.0, true), 1.0);
        assert_eq!(kept_ride(Vec3::Z, ride, 9.0, true), 0.0);
        assert_eq!(kept_ride(Vec3::Z, ride, 9.0, false), 1.0);
        // Dolphin, Sweet Sweet: 2.35 of 8 units per frame against a run of 11.06.
        let share = kept_ride(Vec3::Z, ride, 11.06 * UNIT, true);
        assert!((share - 2.35 / 8.0).abs() < 1e-3, "{share}");
    }
}
