//! Measured 60 Hz vertical response for a mounted jump in Twisty Trials.

use glam::Vec3;

#[derive(Clone, Copy)]
pub(super) struct Panic {
    pub elapsed: f32,
    pub heading: Vec3,
}

/// Phase boundaries for a B press with no target in Double Time.
#[derive(Clone, Copy)]
pub(super) struct Tongue(u8, bool);

impl Tongue {
    pub const START: Self = Self(0, false);

    pub fn reach(self) -> f32 {
        match self.0 {
            0..=1 => 0.0,
            2..=6 => self.0 as f32 * 0.6,
            frame => (20 - frame) as f32 * (3.6 / 14.0),
        }
    }

    pub fn can_catch(self) -> bool {
        !self.1 && (2..=6).contains(&self.0)
    }

    pub fn caught(&mut self) {
        self.1 = true;
    }

    pub fn advance(self) -> Option<Self> {
        let frame = self.0 + 2;
        (frame < 20).then_some(Self(frame, self.1))
    }

    pub fn phase(self) -> &'static str {
        match self.0 {
            0..=1 => "windup",
            2..=7 => "extend",
            _ => "retract",
        }
    }
}

const FLUTTER_HELD: [f32; 60] = [
    -1.330, -2.083, -2.740, -3.285, -3.710, -4.015, -4.202, -4.282, -4.266, -4.172, -4.015, -3.813,
    -3.582, -3.335, -3.085, -2.839, -2.605, -2.386, -2.185, -2.003, -1.839, -1.691, -1.226, -0.579,
    0.157, 0.922, 1.678, 2.407, 3.097, 3.745, 4.351, 4.918, 5.448, 5.944, 6.410, 6.848, 7.260,
    7.649, 8.018, 8.367, 8.698, 9.013, 9.312, 9.598, 9.870, 10.130, 10.379, 10.618, 10.846, 11.066,
    11.276, 11.479, 11.673, 11.861, 12.041, 12.215, 12.383, 12.545, 12.702, 12.854,
];
const FLUTTER_REPRESS: [f32; 60] = [
    -5.605, -6.077, -6.407, -6.595, -6.645, -6.571, -6.387, -6.115, -5.776, -5.391, -4.980, -4.562,
    -4.151, -3.759, -3.393, -3.059, -2.758, -2.490, -2.255, -2.048, -1.867, -1.709, -1.236, -0.585,
    0.154, 0.421, 0.924, 1.542, 2.203, 2.864, 3.506, 4.116, 4.694, 5.237, 5.748, 6.229, 6.683,
    7.112, 7.517, 7.901, 8.265, 8.612, 8.941, 9.255, 9.555, 9.842, 10.116, 10.378, 10.630, 10.871,
    11.103, 11.326, 11.540, 11.746, 11.945, 12.136, 12.321, 12.500, 12.672, 12.839,
];

#[derive(Clone, Copy)]
struct Flutter {
    frame: usize,
    entry: f32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Flight {
    frame: u16,
    speed: f32,
    flutter: Option<Flutter>,
    flutter_used: bool,
    held_frames: u8,
    released_ascent: bool,
}

impl Flight {
    pub(super) fn landed(self, grounded: bool) -> bool {
        grounded && self.frame > 2 && self.speed <= 0.0
    }

    pub(super) fn advance(&mut self, held: bool) -> f32 {
        self.frame = self.frame.saturating_add(1);
        self.held_frames = if held {
            self.held_frames.saturating_add(1)
        } else {
            0
        };
        if self.frame == 2 {
            self.speed = 22.0;
        } else if self.frame > 2 {
            self.released_ascent |= self.speed > 0.0 && !held;
            if self.speed < 0.0 && self.held_frames >= 3 && !self.flutter_used {
                self.flutter = Some(Flutter {
                    frame: 0,
                    entry: self.speed,
                });
                self.flutter_used = true;
            }
            if let Some(flutter) = self.flutter.as_mut().filter(|_| held) {
                let blend = ((-flutter.entry - 0.5) / 4.5).clamp(0.0, 1.0);
                let low = FLUTTER_HELD[flutter.frame];
                let high = FLUTTER_REPRESS[flutter.frame];
                self.speed = low + (high - low) * blend;
                flutter.frame += 1;
                if flutter.frame == FLUTTER_HELD.len() {
                    self.flutter = None;
                }
            } else {
                self.flutter = None;
                let gravity = if self.frame > 3 && self.speed > 0.0 && self.released_ascent {
                    1.8
                } else {
                    0.9
                };
                self.speed = (self.speed - gravity).max(-50.0);
            }
        }
        // Source units are centimetres per Wii frame.
        self.speed * 0.6
    }

    pub(super) fn remaining_seconds(self) -> f32 {
        self.flutter.map_or(0.0, |state| {
            (FLUTTER_HELD.len() - state.frame) as f32 / 60.0
        })
    }
}
