//! Frame-based TTC mechanisms from n64decomp/sm64's ttc_*.inc.c.
//! Rendering/collision and the player controller remain this simulator's own.
//! Only ported mechanisms consume this world's SM64 RNG stream; its call order
//! is not the complete game's actor list, so random clocks are not ROM replays.
use crate::level::TtcMotion;

#[derive(Clone, Copy, Default)]
pub(super) struct Random(pub u16);
impl Random {
    fn next(&mut self) -> u16 {
        if self.0 == 22026 {
            self.0 = 0;
        }
        let mut a = ((self.0 & 255) << 8) ^ self.0;
        self.0 = a.rotate_left(8);
        a = ((a & 255) << 1) ^ self.0;
        let b = (a >> 1) ^ 0xff80;
        self.0 = if a & 1 == 0 {
            if b == 43605 {
                0
            } else {
                b ^ 0x1ff4
            }
        } else {
            b ^ 0x8180
        };
        self.0
    }
    fn sign(&mut self) -> f32 {
        if self.next() >= 0x7fff {
            1.0
        } else {
            -1.0
        }
    }
    fn modulo(&mut self, base: u32, step: u32, count: u16) -> u32 {
        base + step * (self.next() % count) as u32
    }
    pub(super) fn linear(&mut self, base: u32, range: u32) -> u32 {
        base + (range as f32 * self.next() as f32 / 65536.0) as u32
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Mechanism {
    pub angle: f32,
    pub offset: f32,
    pub velocity: f32,
    pub angular_velocity: f32,
    linear_velocity: f32,
    speed: f32,
    target: f32,
    direction: f32,
    timer: u32,
    delay: u32,
    pause: u32,
    mode: u8,
    turns: u32,
    acceleration: f32,
    initialized: bool,
}
fn approach(value: &mut f32, target: f32, step: f32) -> bool {
    *value += (target - *value).clamp(-step, step);
    *value == target
}
fn angle_approach(value: &mut f32, target: f32, step: f32) -> bool {
    let delta = (target as i32 - *value as i32) as i16 as f32;
    *value = (*value + delta.clamp(-step, step)) % 65536.0;
    delta == 0.0 || delta.abs() <= step
}
impl Mechanism {
    pub fn init(&mut self, s: &TtcMotion) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        let fast = s.clock == "fast";
        self.direction = 1.0;
        match s.actor.as_str() {
            "pendulum" => {
                self.angle = if s.clock == "stopped" {
                    6371.5557
                } else {
                    6500.0
                };
                self.acceleration = if fast { 22.0 } else { 13.0 };
            }
            "rotating_solid" => {
                self.delay = if fast {
                    40
                } else if s.clock == "random" {
                    0
                } else {
                    120
                };
                self.turns = 1;
            }
            "moving_bar" => {
                self.delay = if fast { 30 } else { 55 };
                self.pause = 10 * s.parameter;
                if s.clock == "stopped" {
                    self.offset = 250.0;
                }
            }
            "pit_block" if s.clock == "stopped" => self.offset = 330.0,
            "clock_hand" => {
                self.delay = if fast || s.clock == "random" { 10 } else { 40 };
                self.speed = -1092.0;
            }
            _ => {}
        }
    }
    pub fn tick(&mut self, s: &TtcMotion, rng: &mut Random) {
        self.init(s);
        if s.clock == "stopped" {
            return;
        }
        let random = s.clock == "random";
        let fast = s.clock == "fast";
        let previous_mode = self.mode;
        let previous_angle = self.angle;
        let previous_offset = self.offset;
        match s.actor.as_str() {
            "pendulum" => {
                if self.pause > 0 {
                    self.pause -= 1;
                } else {
                    if self.angle * self.direction > 0.0 {
                        self.direction = -self.direction;
                    }
                    self.speed += self.acceleration * self.direction;
                    if self.speed == 0.0 && random {
                        self.acceleration = if !rng.next().is_multiple_of(3) {
                            13.0
                        } else {
                            42.0
                        };
                        if rng.next().is_multiple_of(2) {
                            self.pause = rng.linear(5, 30);
                        }
                    }
                    self.angle += self.speed;
                }
            }
            "cog" => {
                if random {
                    if approach(&mut self.speed, self.target, 50.0) {
                        self.target = 200.0 * (rng.next() % 7) as f32 * rng.sign();
                    }
                } else {
                    self.speed = if fast { 400.0 } else { 200.0 };
                }
                self.angle += self.speed * if s.parameter & 1 == 0 { 1.0 } else { -1.0 };
            }
            "spinner" => {
                self.speed = if fast { 600.0 } else { 200.0 };
                if random {
                    if self.timer > self.delay {
                        self.direction = rng.sign();
                        self.delay = rng.modulo(30, 30, 4);
                        self.timer = 0;
                    } else if self.timer > 5 {
                        self.speed *= self.direction;
                    } else {
                        self.speed = 0.0;
                    }
                }
                self.angle += self.speed;
            }
            "elevator" => {
                self.velocity = if fast { 10.0 } else { 6.0 } * self.direction;
                if random {
                    if self.timer > self.delay {
                        self.direction = rng.sign();
                        self.delay = rng.modulo(30, 30, 6);
                        self.timer = 0;
                    } else if self.timer < 5 {
                        self.velocity = 0.0;
                    }
                }
                self.offset += self.velocity;
                let peak = if s.parameter == 0 {
                    500.0
                } else {
                    100.0 * s.parameter as f32
                };
                if self.offset <= 0.0 || self.offset >= peak {
                    self.offset = self.offset.clamp(0.0, peak);
                    self.direction = -self.direction;
                }
            }
            "pit_block" => {
                if self.timer > self.delay {
                    self.offset += self.velocity;
                    if self.offset <= 0.0 || self.offset >= 330.0 {
                        self.offset = self.offset.clamp(0.0, 330.0);
                        self.mode ^= 1;
                        self.velocity = if self.mode == 0 {
                            if fast {
                                18.0
                            } else {
                                11.0
                            }
                        } else if fast {
                            -11.0
                        } else {
                            -9.0
                        };
                        self.delay = if self.mode == 0 {
                            if fast {
                                15
                            } else {
                                20
                            }
                        } else if fast {
                            15
                        } else if random {
                            rng.modulo(10, 20, 6)
                        } else {
                            30
                        };
                        self.timer = 0;
                    }
                }
            }
            "clock_hand" => {
                self.pause = self.pause.saturating_sub(1);
                if angle_approach(&mut self.angle, self.target, 200.0) && self.timer > self.delay {
                    self.target += self.speed;
                    self.timer = 0;
                    if random {
                        if self.pause == 0 {
                            if rng.next() & 3 != 0 {
                                self.speed = -1092.0;
                                self.pause = rng.modulo(90, 60, 4);
                            } else {
                                self.speed = 1092.0;
                                self.pause = rng.modulo(30, 30, 3);
                            }
                        }
                        self.delay = rng.modulo(10, 20, 3);
                    }
                }
            }
            "rotating_solid" => {
                if self.timer > self.delay {
                    if self.pause > 0 {
                        self.pause -= 1;
                    } else if self.velocity > 0.0 && self.offset >= 0.0 {
                        let before = self.angle;
                        angle_approach(
                            &mut self.angle,
                            self.turns as f32 / s.sides as f32 * 65536.0,
                            1200.0,
                        );
                        if before == self.angle {
                            self.turns = (self.turns + 1) % s.sides;
                            self.timer = 0;
                            if random {
                                self.delay = rng.modulo(5, 20, 7);
                            }
                        }
                    } else {
                        self.velocity += 0.5;
                        self.offset += self.velocity;
                        if self.offset >= 0.0 {
                            self.offset = 0.0;
                            self.pause = 6;
                        }
                    }
                } else {
                    self.velocity = -5.0;
                }
            }
            "treadmill" => {
                if random {
                    if self.timer > self.delay {
                        if approach(&mut self.speed, 0.0, 10.0) {
                            self.delay = rng.modulo(10, 20, 7);
                            self.target = rng.sign() * 50.0;
                            self.timer = 0;
                        }
                    } else if self.timer > 5 {
                        approach(&mut self.speed, self.target, 10.0);
                    }
                } else {
                    self.speed = if fast { 100.0 } else { 50.0 };
                }
                self.velocity = 0.084 * self.speed;
            }
            "moving_bar" => {
                let previous = self.offset;
                self.offset += self.velocity;
                match self.mode {
                    0 if self.timer > self.delay => {
                        if self.pause > 0 {
                            self.pause -= 1;
                        } else {
                            if random {
                                self.delay = [1, 12, 55, 100][(rng.next() & 3) as usize];
                                if rng.next().is_multiple_of(2) {
                                    self.pause = rng.linear(20, 100);
                                }
                            }
                            self.mode = 1;
                            self.velocity = -8.0;
                            self.timer = 0;
                        }
                    }
                    1 => {
                        self.velocity += 0.73;
                        if self.velocity > 0.0 {
                            if self.pause > 0 {
                                self.pause -= 1;
                                self.velocity = 0.0;
                            } else {
                                self.mode = 2;
                                self.velocity = 29.0;
                                self.timer = 0;
                            }
                        }
                    }
                    2 => {
                        if (self.offset == 250.0
                            || (250.0 - self.offset) * (250.0 - previous) < 0.0)
                            && self.velocity > -8.0
                            && self.velocity < 8.0
                        {
                            self.mode = 3;
                            self.velocity = 0.0;
                            self.timer = 0;
                        } else {
                            let mut accel = if self.offset < 250.0 { 6.4 } else { -6.4 };
                            if self.velocity * accel < 0.0 {
                                accel *= 2.35;
                            }
                            self.velocity += accel;
                            if random
                                && self.offset * previous < 0.0
                                && rng.next().is_multiple_of(4)
                            {
                                self.mode = 0;
                                self.offset = 0.0;
                                self.velocity = 0.0;
                                self.timer = 0;
                            }
                        }
                    }
                    3 if self.timer > 30 => {
                        self.velocity = -5.0;
                        if self.offset < 0.0 {
                            self.mode = 0;
                            self.offset = 0.0;
                            self.velocity = 0.0;
                            self.timer = 0;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        self.angle = (self.angle as i32 as i16) as f32;
        self.angular_velocity = (self.angle as i32 - previous_angle as i32) as i16 as f32;
        self.linear_velocity = self.offset - previous_offset;
        self.timer = if s.actor == "moving_bar" && previous_mode != self.mode {
            0
        } else {
            self.timer.saturating_add(1)
        };
    }
    pub fn observation_rate(&self, s: &TtcMotion) -> f32 {
        match s.actor.as_str() {
            "moving_bar" | "pit_block" | "elevator" => self.linear_velocity * s.scale * 30.0,
            "treadmill" => self.velocity * s.scale * 30.0,
            _ => self.angular_velocity * std::f32::consts::TAU / 65536.0 * 30.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn spec(actor: &str, clock: &str) -> TtcMotion {
        TtcMotion {
            actor: actor.into(),
            clock: clock.into(),
            scale: 0.01,
            parameter: 0,
            sides: 4,
        }
    }
    #[test]
    fn rng_matches_the_original_c_function() {
        let mut rng = Random(0);
        // Golden values generated by compiling random_u16 from the local SM64 checkout.
        assert_eq!(
            (0..8).map(|_| rng.next()).collect::<Vec<_>>(),
            vec![57460, 55882, 50550, 17711, 63470, 2530, 3991, 43823]
        );
    }
    #[test]
    fn slow_rotating_cube_waits_dips_and_stops_after_a_quarter_turn() {
        let mut m = Mechanism::default();
        let s = spec("rotating_solid", "slow");
        let mut r = Random(0);
        for _ in 0..121 {
            m.tick(&s, &mut r);
        }
        assert_eq!(m.angle, 0.0);
        assert_eq!(m.offset, 0.0);
        m.tick(&s, &mut r);
        assert_eq!(m.offset, -4.5);
        for _ in 0..78 {
            m.tick(&s, &mut r);
        }
        assert_eq!(m.angle, 16384.0);
        assert_eq!(m.offset, 0.0);
    }
    #[test]
    fn pendulum_uses_acceleration_and_pit_block_stays_within_its_original_range() {
        let s = spec("pendulum", "slow");
        let mut m = Mechanism::default();
        let mut r = Random(0);
        m.tick(&s, &mut r);
        assert_eq!(m.angle, 6487.0);
        m.tick(&s, &mut r);
        assert_eq!(m.angle, 6461.0);
        let s = spec("pit_block", "fast");
        let mut m = Mechanism::default();
        let mut positions = Vec::new();
        for _ in 0..500 {
            m.tick(&s, &mut r);
            positions.push(m.offset);
            assert!((0.0..=330.0).contains(&m.offset));
        }
        assert!(positions.contains(&330.0));
        assert!(positions.windows(2).filter(|p| p[0] == p[1]).count() > 100);
    }
    #[test]
    fn stopped_mechanisms_are_static_and_random_replays_clone_all_hidden_state() {
        for actor in [
            "rotating_solid",
            "pendulum",
            "treadmill",
            "moving_bar",
            "cog",
            "pit_block",
            "elevator",
            "clock_hand",
            "spinner",
        ] {
            let s = spec(actor, "stopped");
            let mut m = Mechanism::default();
            let mut r = Random(0);
            m.init(&s);
            let initial = (m.angle, m.offset);
            for _ in 0..100 {
                m.tick(&s, &mut r);
                assert_eq!((m.angle, m.offset), initial);
            }
            let s = spec(actor, "random");
            let mut a = Mechanism::default();
            let mut r = Random(24);
            for _ in 0..200 {
                a.tick(&s, &mut r);
            }
            let mut b = a;
            let mut other = r;
            for _ in 0..500 {
                a.tick(&s, &mut r);
                b.tick(&s, &mut other);
                assert_eq!(
                    (a.angle, a.offset, a.velocity, r.0),
                    (b.angle, b.offset, b.velocity, other.0)
                );
            }
        }
    }
}
