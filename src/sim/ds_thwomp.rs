//! Nominal untriggered daDsn_c/daDsnBase_c cycle, at DS 30 Hz.
//! Source pin and import bounds are in tools/sm64ds_thwomp.py. The original
//! global RNG call order, Yoshi-egg trigger, clipping and crush response are
//! not reproduced. This stream is shared only by the ported DS Thwomps.
use crate::level::DsThwompMotion;

#[derive(Clone, Copy, Default)]
pub(super) struct Random(pub u32);
impl Random {
    pub(super) fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(0x19660d).wrapping_add(0x3c6ef35f);
        self.0
    }
}

#[derive(Clone, Copy)]
pub(super) struct Thwomp {
    /// Height above the imported floor, in source 20.12 units.
    pub height: i64,
    pub speed: i32,
    pub state: u8,
    pub timer: u8,
    pub hold: u16,
    pub texture: u32,
}
impl Default for Thwomp {
    fn default() -> Self {
        Self {
            height: 0,
            speed: 0,
            state: 0,
            timer: 40,
            hold: 0,
            texture: 0,
        }
    }
}
impl Thwomp {
    pub fn position(&self, spec: &DsThwompMotion) -> f32 {
        spec.ground_y + self.height as f32 / 4096.0 * spec.unit_scale
    }
    pub fn tick(&mut self, spec: &DsThwompMotion, rng: &mut Random) {
        match self.state {
            0 => {
                let frame = self.texture >> 12;
                if frame != 0 {
                    self.texture = (frame - 1) << 12;
                    if self.texture == 0 {
                        self.hold = 10;
                    }
                } else if self.hold != 0 {
                    self.hold -= 1;
                } else {
                    self.height += 0xa000;
                    let top =
                        ((spec.rise_y - spec.ground_y) / spec.unit_scale * 4096.0).round() as i64;
                    if self.height >= top {
                        self.height = top;
                        self.state = 1;
                        self.timer = ((rng.next() >> 16) % 30 + 10) as u8;
                    }
                }
            }
            1 => {
                self.timer = self.timer.saturating_sub(1);
                if self.timer == 0 {
                    self.state = 2;
                }
            }
            2 => {
                let end = (u32::from(spec.texture_frames) << 12) - 1;
                self.texture = (self.texture + 0x1000).min(end);
                if self.texture < end {
                    self.hold = 5;
                } else if self.hold != 0 {
                    self.hold -= 1;
                } else {
                    self.speed -= 0x4000;
                    self.height += i64::from(self.speed);
                    if self.height <= 0 {
                        self.height = 0;
                        self.speed = 0;
                        self.state = 3;
                        self.timer = 10;
                    }
                }
            }
            3 => {
                self.timer = self.timer.saturating_sub(1);
                if self.timer == 0 {
                    self.state = 4;
                    self.timer = ((rng.next() >> 16) % 10 + 20) as u8;
                }
            }
            4 => {
                self.timer = self.timer.saturating_sub(1);
                if self.timer == 0 {
                    self.state = 0;
                    self.timer = 40;
                }
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nominal_cycle_uses_integer_fall_and_source_rng() {
        let spec = DsThwompMotion {
            unit_scale: 0.01,
            ground_y: 2.0,
            rise_y: 6.0,
            texture_frames: 5,
        };
        let mut actor = Thwomp::default();
        let mut rng = Random(1);
        for _ in 0..39 {
            actor.tick(&spec, &mut rng);
        }
        assert_eq!((actor.state, actor.height), (0, 390 * 4096));
        actor.tick(&spec, &mut rng);
        assert_eq!(
            (actor.state, actor.height, actor.timer),
            (1, 400 * 4096, 26)
        );
        assert_eq!(rng.0, 1_015_568_748);
        for _ in 0..26 {
            actor.tick(&spec, &mut rng);
        }
        assert_eq!(actor.state, 2);
        for _ in 0..9 {
            actor.tick(&spec, &mut rng);
        }
        assert_eq!(actor.height, 400 * 4096);
        actor.tick(&spec, &mut rng);
        assert_eq!((actor.height, actor.speed), (396 * 4096, -4 * 4096));
        for _ in 0..13 {
            actor.tick(&spec, &mut rng);
        }
        assert_eq!((actor.state, actor.height, actor.timer), (3, 0, 10));
        for _ in 0..10 {
            actor.tick(&spec, &mut rng);
        }
        assert_eq!((actor.state, actor.timer), (4, 20));
        for _ in 0..20 {
            actor.tick(&spec, &mut rng);
        }
        assert_eq!(actor.state, 0);
        for _ in 0..14 {
            actor.tick(&spec, &mut rng);
        }
        assert_eq!((actor.height, actor.texture, actor.hold), (0, 0, 0));
        actor.tick(&spec, &mut rng);
        assert_eq!(actor.height, 10 * 4096);
    }
}
