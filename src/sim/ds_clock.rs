//! Super Mario 64 DS Tick Tock Clock mechanisms, one frame at a time at 30 Hz.
//!
//! Each state machine follows the pinned `d_a_obj_ct_*.cpp` of the DS decompilation
//! (`tools/sm64ds_clock_source.py` lists the pin and `tools/ds_clock_oracle.py` is an
//! independent port the tests compare with). The tables come from the ROM through
//! the importer; the random clock (setting 2) draws from the level RNG, which this
//! simulator shares with the DS Thwomps and seeds from the environment seed. The
//! original calls the RNG in actor update order and skips belts that are off screen;
//! neither is reproduced, so a random clock here is not a replay of one game session.
use super::ds_thwomp::Random;
use crate::level::DsClockMotion;

/// `DecIfAbove0_Short`: step down unless already zero; the new value.
fn dec(timer: &mut i32) -> i32 {
    if *timer > 0 {
        *timer -= 1;
    }
    *timer
}

/// `ApproachLinear(short &, short, short)`: signed 16-bit steps toward the target,
/// the shortest way round; true once it arrives.
fn approach(value: &mut i32, target: i32, step: i32) -> bool {
    if step == 0 {
        return *value == target;
    }
    let mut step = step as i16;
    if ((*value - target) as i16) > 0 {
        step = step.wrapping_neg();
    }
    *value = (*value as i16).wrapping_add(step) as i32;
    if i32::from(step) * i32::from((*value - target) as i16) >= 0 {
        *value = target;
        return true;
    }
    false
}

/// `FX_MUL`: the 20.12 product, rounded as the game rounds it with the measured clock and cut
/// short without it.
fn fx_mul(a: i64, b: i64, rounds: bool) -> i64 {
    (a * b + if rounds { 0x800 } else { 0 }) >> 12
}

/// Where the game updates the actor of a motion among those that draw random numbers: its list is
/// ordered by actor number (cubes 108, pendulums 110, belts 111 and 112, plungers 113, gears 114,
/// elevators 118, hands 119, platforms 120, then the Thwomps).
pub(super) fn actor_order(motion: &crate::level::Motion) -> Option<u8> {
    if motion.ds_thwomp.is_some() {
        return Some(8);
    }
    let actor = motion.ds_clock.as_ref()?.actor.as_str();
    [
        "cube", "pendulum", "belt", "plunger", "gear", "elevator", "hand", "platform",
    ]
    .iter()
    .position(|&name| name == actor)
    .map(|at| at as u8)
}

fn roll16(rng: &mut Random) -> i32 {
    i32::from((rng.next() >> 16) as u16)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Mechanism {
    /// Rotation in 16-bit angle units about the actor's axis (gear yaw, platform
    /// pitch, hand yaw, cube roll, pendulum swing).
    pub angle: i32,
    /// 20.12 displacement: plunger travel, elevator rise or cube hop.
    pub offset: i64,
    /// Per-frame change, for the observation: angle units, 20.12 units or belt speed.
    pub rate: i64,
    /// Gear speed, platform step, pendulum swing speed, hand/plunger state timers.
    speed: i32,
    target: i32,
    timer: i32,
    timer_2: i32,
    frames: i32,
    direction: i32,
    state: u8,
    hop_speed: i64,
    travel: i64,
    previous_travel: i64,
    step: i32,
    accel: i32,
    /// The level's `ds_measured_clock`.
    rounds: bool,
}

impl Mechanism {
    pub fn init(&mut self, spec: &DsClockMotion, measured: bool) {
        *self = Self {
            rounds: measured,
            ..Self::default()
        };
        match spec.actor.as_str() {
            "pendulum" => {
                self.angle = 0x1964;
                self.direction = 1;
                self.accel = spec.speed;
            }
            "hand" => {
                self.timer = spec.wait;
                self.step = spec.step;
                // The mesh stands at the yaw of its placement, from which its angle counts.
                self.target = i32::from((-spec.start) as i16);
            }
            "cube" => {
                self.timer = spec.wait;
                self.target = spec.step;
            }
            "plunger" => {
                if spec.clock == "stopped" {
                    self.offset = spec.travel;
                }
                self.timer = spec.wait;
            }
            "elevator" => self.direction = 1,
            "belt" => {
                self.speed = spec.speed;
                self.target = spec.speed;
                self.rate = i64::from(spec.speed);
            }
            _ => {}
        }
    }

    pub fn tick(&mut self, spec: &DsClockMotion, rng: &mut Random) {
        let random = spec.clock == "random";
        let stopped = spec.clock == "stopped";
        self.rate = 0;
        match spec.actor.as_str() {
            "gear" => self.gear(spec, rng, random, stopped),
            "platform" => self.platform(spec, rng, random),
            "hand" if !stopped => self.hand(spec, rng, random),
            "cube" if !stopped => self.cube(spec, rng, random),
            "pendulum" if !stopped => self.pendulum(rng, random),
            "plunger" if !stopped => self.plunger(spec, rng, random),
            "elevator" => self.elevator(spec, rng, random),
            "belt" if !stopped => self.belt(rng, random),
            _ => {}
        }
    }

    /// `daObjCtKaitendai_c::Behavior`: the speed is the table's, or approaches a random target.
    fn gear(&mut self, spec: &DsClockMotion, rng: &mut Random, random: bool, stopped: bool) {
        if stopped {
            self.speed = 0;
        } else if random {
            if approach(&mut self.speed, self.target, 0x32) {
                let roll = roll16(rng);
                self.target = (roll % 7) * 0xc8;
                if roll >= 0x7fff {
                    self.target = -self.target;
                }
            }
        } else {
            self.speed = spec.speed;
        }
        self.angle = (self.angle as i16).wrapping_add(self.speed as i16) as i32;
        self.rate = i64::from(self.speed);
    }

    /// `daObjCtMecha11_c::Behavior`: a table step, or bursts of 30 to 120 frames in a random direction.
    fn platform(&mut self, spec: &DsClockMotion, rng: &mut Random, random: bool) {
        let mut step = spec.speed;
        if random {
            if dec(&mut self.timer) == 0 {
                let roll = roll16(rng);
                self.direction = if roll >= 0x7fff { 1 } else { -1 };
                self.timer = (roll % 4 + 1) * 30;
                self.frames = self.timer;
            } else if self.timer < self.frames - 5 {
                step *= self.direction;
            } else {
                step = 0;
            }
        }
        self.angle = (self.angle as i16).wrapping_add(step as i16) as i32;
        self.rate = i64::from(step);
    }

    /// `daObjCtMecha10_c::Behavior`: turn toward the target at 200 a frame, then step it.
    fn hand(&mut self, spec: &DsClockMotion, rng: &mut Random, random: bool) {
        let before = self.angle;
        if approach(&mut self.angle, self.target, 0xc8) && dec(&mut self.timer) == 0 {
            self.target = (self.target as i16).wrapping_add(self.step as i16) as i32;
            self.timer = spec.wait;
            if random {
                let roll = rng.next();
                if dec(&mut self.timer_2) == 0 {
                    if !roll.is_multiple_of(3) {
                        self.step = spec.step;
                        self.timer_2 = (roll & 3) as i32 * 60 + 90;
                    } else {
                        self.step = -spec.step;
                        self.timer_2 = (roll % 3 + 1) as i32 * 30;
                    }
                }
                self.timer = (roll % 3) as i32 * 20 + 10;
            }
        }
        self.rate = i64::from((self.angle - before) as i16);
    }

    /// `daObjCtRotateBlock_c::Behavior`: wait, hop down, land, wait, turn a step.
    fn cube(&mut self, spec: &DsClockMotion, rng: &mut Random, random: bool) {
        let before = self.angle;
        match self.state {
            0 => {
                if dec(&mut self.timer) == 0 {
                    self.state = 1;
                    self.hop_speed = -0x5000;
                }
            }
            1 => {
                self.hop_speed += 0x800;
                self.offset += self.hop_speed;
                if self.offset >= 0 {
                    self.offset = 0;
                    self.timer = 6;
                    self.state = 2;
                }
            }
            _ => {
                if dec(&mut self.timer) == 0 && approach(&mut self.angle, self.target, 0x4b0) {
                    self.state = 0;
                    self.timer = spec.wait;
                    if random {
                        self.timer = (rng.next() % 7 * 20 + 5) as i32;
                    }
                    self.target = (self.target as i16).wrapping_add(spec.step as i16) as i32;
                }
            }
        }
        self.rate = i64::from((self.angle - before) as i16);
    }

    /// `daObjCtMecha03_c::Behavior`: a constant push toward the middle; random pauses and strengths.
    fn pendulum(&mut self, rng: &mut Random, random: bool) {
        if dec(&mut self.timer) != 0 {
            return;
        }
        if self.angle * self.direction > 0 {
            self.direction = -self.direction;
        }
        self.speed += self.accel * self.direction;
        if random && self.speed == 0 {
            let roll = rng.next();
            self.accel = if !roll.is_multiple_of(3) { 0xd } else { 0x2a };
            if roll & 1 == 0 {
                self.timer = (roll >> 27) as i32 + 3;
            }
        }
        self.angle = (self.angle as i16).wrapping_add(self.speed as i16) as i32;
        self.rate = i64::from(self.speed);
    }

    /// `daObjCtMecha05_c::Behavior`: wind up, strike, hold, retract; random delays and early resets.
    fn plunger(&mut self, spec: &DsClockMotion, rng: &mut Random, random: bool) {
        self.previous_travel = self.travel;
        self.travel += self.hop_speed;
        match self.state {
            0 => {
                if dec(&mut self.timer) == 0 {
                    if random {
                        let roll = roll16(rng);
                        if roll % 2 == 0 {
                            self.timer = roll % 100 + 20;
                        }
                    }
                    self.state = 1;
                    self.hop_speed = -0x8000;
                }
            }
            1 => {
                self.hop_speed += 0xbae;
                if self.hop_speed > 0 {
                    if dec(&mut self.timer) != 0 {
                        self.hop_speed = 0;
                    } else {
                        self.state = 2;
                        self.hop_speed = 0x1d000;
                    }
                }
            }
            2 => {
                let end = spec.travel;
                let rounds = self.rounds;
                let arrived = self.travel == end
                    || fx_mul(end - self.travel, end - self.previous_travel, rounds) < 0;
                if arrived && self.hop_speed > -0x8000 && self.hop_speed < 0x8000 {
                    self.state = 3;
                    self.hop_speed = 0;
                    self.timer = 30;
                    self.finish(spec);
                    return;
                }
                let m = if self.travel < end { 0x6666 } else { -0x6666 };
                let delta = if fx_mul(self.hop_speed, m, rounds) >= 0 {
                    m
                } else {
                    fx_mul(m, 0x2599, rounds)
                };
                self.hop_speed += delta;
                if random
                    && fx_mul(self.travel, self.previous_travel, rounds) < 0
                    && rng.next() & 3 == 0
                {
                    self.reset(spec, rng);
                }
            }
            _ => {
                if dec(&mut self.timer) == 0 {
                    self.hop_speed = -0x5000;
                    if self.travel < 0 {
                        self.reset(spec, rng);
                    }
                }
            }
        }
        self.finish(spec);
    }

    /// The plunger's position is its travel plus this frame's speed (`UpdatePos` follows the state step).
    fn finish(&mut self, _spec: &DsClockMotion) {
        self.offset = self.travel + self.hop_speed;
        self.rate = self.hop_speed;
    }

    fn reset(&mut self, spec: &DsClockMotion, rng: &mut Random) {
        self.state = 0;
        self.travel = 0;
        self.hop_speed = 0;
        self.timer = spec.wait;
        if spec.clock == "random" {
            const DELAYS: [i32; 4] = [1, 12, 55, 100];
            self.timer = DELAYS[(roll16(rng) & 3) as usize];
        }
    }

    /// `daObjCtMecha09_c::Behavior`: a table speed up and down the beam; random legs and pauses.
    fn elevator(&mut self, spec: &DsClockMotion, rng: &mut Random, random: bool) {
        let mut speed = i64::from(self.direction) * i64::from(spec.speed);
        if random {
            if dec(&mut self.timer) == 0 {
                let roll = roll16(rng);
                self.direction = if roll >= 0x7fff { 1 } else { -1 };
                self.timer = (roll % 6 + 1) * 30;
                self.frames = self.timer;
            } else if self.timer >= self.frames - 5 {
                speed = 0;
            }
        }
        self.offset += speed;
        if self.offset < 0 || self.offset > spec.travel {
            self.offset = self.offset.clamp(0, spec.travel);
            self.direction = -self.direction;
        }
        self.rate = speed;
    }

    /// `daObjCtMecha04_c::Behavior`: a table belt speed; the random belt reverses after a timer.
    fn belt(&mut self, rng: &mut Random, random: bool) {
        if random && approach_wide(&mut self.speed, self.target, 0xcc) && dec(&mut self.timer) == 0
        {
            let roll = roll16(rng);
            self.timer = (roll % 7) * 20 + 10;
            self.target = if roll >= 0x7fff { 0x1000 } else { -0x1000 };
        }
        self.rate = i64::from(self.speed);
    }

    pub fn observation_rate(&self, spec: &DsClockMotion) -> f32 {
        let per_second = 30.0;
        match spec.actor.as_str() {
            "plunger" | "elevator" | "belt" => {
                self.rate as f32 / 4096.0 * spec.unit_scale * per_second
            }
            _ => self.rate as f32 * std::f32::consts::TAU / 65536.0 * per_second,
        }
    }

    /// The angle its model and its collision stand at. The game's sine table has 4,096 steps, so the lowest four
    /// bits are lost.
    pub fn turned(&self) -> f32 {
        let angle = if self.rounds {
            self.angle & !15
        } else {
            self.angle
        };
        angle as f32 * std::f32::consts::TAU / 65536.0
    }

    /// The belt's surface speed along its heading, in metres per second.
    pub fn belt_velocity(&self, spec: &DsClockMotion) -> f32 {
        // `MoveActorOnBelt` adds four times the belt speed each frame.
        self.rate as f32 * 4.0 / 4096.0 * spec.unit_scale * 30.0
    }

    /// The displacement of the mesh from its placement, in metres along the axis the actor moves on.
    pub fn displacement(&self, spec: &DsClockMotion) -> f32 {
        self.offset as f32 / 4096.0 * spec.unit_scale
    }
}

/// `ApproachLinear(int &, int, int)`.
fn approach_wide(value: &mut i32, target: i32, step: i32) -> bool {
    if step == 0 {
        return *value == target;
    }
    let step = if *value > target { -step } else { step };
    *value += step;
    if i64::from(step) * i64::from(*value - target) >= 0 {
        *value = target;
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    fn spec(actor: &str, clock: &str) -> DsClockMotion {
        DsClockMotion {
            actor: actor.into(),
            clock: clock.into(),
            unit_scale: 0.01,
            speed: 0,
            step: 0,
            wait: 0,
            travel: 0,
            start: 0,
        }
    }
    #[test]
    fn short_approach_goes_the_short_way_round() {
        let mut angle = 0x7f00;
        assert!(!approach(&mut angle, -0x7000, 0x4b0));
        assert_eq!(angle, 0x7f00 + 0x4b0 - 0x10000);
    }
    #[test]
    fn a_gear_ramps_to_a_random_target_by_fifty() {
        let mut gear = Mechanism::default();
        let mut rng = Random(1);
        let spec = spec("gear", "random");
        gear.init(&spec, false);
        gear.tick(&spec, &mut rng);
        let target = gear.target;
        for _ in 0..40 {
            gear.tick(&spec, &mut rng);
            assert!(gear.speed.abs() <= 1200);
        }
        assert!(target.abs() <= 1200);
    }
    #[test]
    fn a_pendulum_swings_with_a_constant_push() {
        let mut spec = spec("pendulum", "slow");
        spec.speed = 13;
        let mut pendulum = Mechanism::default();
        pendulum.init(&spec, false);
        let mut rng = Random(0);
        let mut highest = 0;
        for _ in 0..200 {
            pendulum.tick(&spec, &mut rng);
            highest = highest.max(pendulum.angle);
        }
        assert!(highest >= 0x1964);
    }
}
