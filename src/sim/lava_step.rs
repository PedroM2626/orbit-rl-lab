//! `LavaFloatingStepA/B` of Super Mario Galaxy, the steps that float on lava.
//!
//! Measured live in Dolphin in Bowser's Galaxy Reactor (eight landings, 60 Hz frames): a landing
//! pushes the step 10 units a frame for seven frames and back for three. From there it floats:
//! Mario's weight pulls it down, the lava pushes it up and the speed loses 2.4% a frame. Seven of
//! the recorded curves stay within 1.1 cm of this rule. The eighth had Mario off the step while it
//! was pushed.

const PUSH_FRAMES: u8 = 10;
const DOWN_FRAMES: u8 = 7;
/// Frames of the push before the weight counts.
const DELAY: u8 = 2;
const PUSH: f32 = 0.10;
const WEIGHT: f32 = 0.000388;
const LIFT: f32 = 0.001005;
const KEEP: f32 = 0.9758;
/// Deepest place seen with Mario standing on a step.
const DEEPEST: f32 = 1.4;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct LavaStep {
    /// Meters below the resting place.
    pub depth: f32,
    speed: f32,
    push: u8,
}

impl LavaStep {
    /// One 60 Hz frame.
    pub fn tick(&mut self, standing: bool) {
        if self.push == 0 && self.depth == 0.0 {
            if !standing {
                return;
            }
            self.push = PUSH_FRAMES;
            self.speed = 0.0;
        }
        let done = PUSH_FRAMES - self.push;
        if self.push == 0 || done >= DELAY {
            self.speed = self.speed * KEEP + if standing { WEIGHT } else { -LIFT };
        }
        if self.push > 0 {
            self.depth += if done < DOWN_FRAMES { PUSH } else { -PUSH };
            self.push -= 1;
        } else {
            self.depth = (self.depth + self.speed).clamp(0.0, DEEPEST);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_landing_follows_the_recorded_curve() {
        // One recorded landing, in centimeters. Mario stood on the step for 40 frames.
        let seen = [
            (10, 40.0),
            (18, 43.5),
            (28, 49.9),
            (38, 58.4),
            (48, 63.8),
            (58, 59.4),
            (68, 46.9),
            (78, 27.7),
            (88, 3.0),
        ];
        let mut step = LavaStep::default();
        for frame in 1..=100 {
            step.tick(frame <= 40);
            if let Some((_, depth)) = seen.iter().find(|(at, _)| *at == frame) {
                assert!(
                    (step.depth * 100.0 - depth).abs() < 1.2,
                    "frame {frame}: {} instead of {depth}",
                    step.depth * 100.0
                );
            }
        }
        assert_eq!(step.depth, 0.0);
    }

    #[test]
    fn a_step_at_rest_stays_until_somebody_lands() {
        let mut step = LavaStep::default();
        for _ in 0..100 {
            step.tick(false);
        }
        assert_eq!(step.depth, 0.0);
        step.tick(true);
        assert!(step.depth > 0.0);
    }
}
