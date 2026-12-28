//! How Galaxy turns the spin button into a spin (`player_physics.galaxy_shake`).
//!
//! The game reads no button. It compares the controller's acceleration with that of 20
//! samples before (`WPadHVSwing::updateSwing`) and asks for a spin on the frame the
//! difference first reaches 1 g. `MarioActor::updateControllerSwing` ignores the shake for
//! ten frames after the jump button, and `updateSwingAction` refuses a spin for 79 frames
//! after one on the ground. The acceleration comes from Dolphin's emulated shake
//! (`EmulateShake`): three axes moving 5 cm each way at 6 Hz, sampled at 200 Hz.
use super::CONTROL_DT;

const SAMPLE: f32 = 1.0 / 200.0;
/// Samples per frame of the 59.94 Hz console.
const PER_FRAME: f32 = 200.0 / 59.94;
/// Samples between the button and the frame that reads them.
const LATENCY: usize = 5;
/// Samples between the two accelerations compared.
const LAG: usize = 20;
/// Share of the difference that the controller library's filter takes per sample.
const FILTER: f32 = 0.15;
const GRAVITY: f32 = 9.80665;
const REACH: f32 = 0.05;
/// A quarter of a 6 Hz shake, in seconds.
const QUARTER: f32 = 1.0 / 24.0;
/// Frames without another spin: mSpinIntervalTime (45) and 34 more.
pub(super) const WAIT: u32 = 79;
/// The same after landing from a flight with an air spin.
const LANDED_WAIT: u32 = 16;
const JUMP_DEAF: u32 = 10;
const SPIN_DEAF: u32 = 8;

const HISTORY: usize = LAG + LATENCY + 1;
const FRAMES: usize = (CONTROL_DT * 60.0 + 0.5) as usize;

#[derive(Clone, Copy, Debug)]
pub(super) struct Shake {
    position: f32,
    velocity: f32,
    acceleration: f32,
    filtered: f32,
    history: [f32; HISTORY],
    next: usize,
    /// Fraction of a sample owed to the next frame.
    clock: f32,
    shaking: bool,
    jump_held: bool,
    /// Frames for which the shake is still ignored.
    deaf: u32,
    /// Frames until another spin.
    pub wait: u32,
}

impl Default for Shake {
    fn default() -> Self {
        Self {
            position: 0.0,
            velocity: 0.0,
            acceleration: 0.0,
            filtered: 0.0,
            history: [0.0; HISTORY],
            next: 0,
            clock: 0.67,
            shaking: false,
            jump_held: false,
            deaf: 0,
            wait: 0,
        }
    }
}

/// What the control's frames see of Mario.
#[derive(Clone, Copy, Debug)]
pub(super) struct Body {
    /// In a jump or a fall. Frames of coasting off a ledge count as the ground.
    pub flying: bool,
    /// He landed since the last control, from a flight with an air spin.
    pub landed_spun: bool,
    /// A spin asked for now would start.
    pub able: bool,
    /// Cloud Mario with charges keeps the 79-frame spin cooldown while airborne (`updateSwingAction`).
    pub cloud_charges: bool,
}

impl Shake {
    /// The clock of the emulated controller runs free of the game's, so an episode that starts at
    /// a random moment (`random_initial_phase_s`) starts at any phase of it too.
    pub fn drawn(phase: f32) -> Self {
        let mut shake = Self::default();
        if phase > 0.0 {
            shake.clock = (phase * 200.0).fract();
        }
        shake
    }
    /// One control. Returns the frame of it in which the game starts a spin, if it does.
    pub fn control(&mut self, spin: bool, jump: bool, body: Body) -> Option<usize> {
        if body.landed_spun {
            self.wait = LANDED_WAIT + 1;
        }
        let pressed = jump && !self.jump_held;
        self.jump_held = jump;
        let mut spins = None;
        for frame in 0..FRAMES {
            let shook = self.shaking;
            self.shaking = self.sample(spin);
            self.wait = self.wait.saturating_sub(1);
            // The button is read one frame after it goes down.
            if frame == 1 && pressed {
                self.deaf = JUMP_DEAF;
            }
            let asked = self.deaf == 0 && self.shaking && !shook;
            self.deaf = self.deaf.saturating_sub(1);
            if self.shaking && self.wait > 10 {
                self.deaf = self.deaf.max(SPIN_DEAF);
            }
            if body.flying && !body.cloud_charges {
                self.wait = 0;
            }
            if asked && self.wait == 0 && body.able {
                self.wait = WAIT;
                spins = Some(frame);
            }
        }
        spins
    }

    /// Moves the controller for one frame and reads the shake detector.
    fn sample(&mut self, held: bool) -> bool {
        self.clock += PER_FRAME;
        while self.clock >= 1.0 {
            self.clock -= 1.0;
            self.shake(held);
            self.filtered += (self.acceleration / GRAVITY - self.filtered) * FILTER;
            self.history[self.next] = self.filtered;
            self.next = (self.next + 1) % HISTORY;
        }
        // `next` holds the oldest value, LAG samples before the newest one already read.
        let difference = self.history[(self.next + LAG) % HISTORY] - self.history[self.next];
        3.0 * difference * difference >= 1.0
    }

    /// Dolphin's `EmulateShake` and `ApproachPositionWithJerk` for one axis.
    fn shake(&mut self, held: bool) {
        let mut target = if held { REACH } else { 0.0 };
        if held && (self.velocity < 0.0 || self.position > 0.5 * REACH) {
            target = -target;
        }
        let reach = target.abs().max(self.position.abs());
        if reach == 0.0 {
            (self.velocity, self.acceleration) = (0.0, 0.0);
            return;
        }
        let jerk = reach / QUARTER.powi(3);
        let offset = target - self.position;
        let short = offset - stop_distance(self.velocity, self.acceleration, jerk);
        let push = if short == 0.0 {
            0.0
        } else {
            jerk.copysign(short)
        };
        self.acceleration += push * SAMPLE;
        self.velocity += self.acceleration * SAMPLE + push * SAMPLE * SAMPLE / 2.0;
        let change = self.velocity * SAMPLE
            + self.acceleration * SAMPLE * SAMPLE / 2.0
            + push * SAMPLE.powi(3) / 6.0;
        if change / offset > 1.0 {
            (self.position, self.velocity, self.acceleration) = (target, 0.0, 0.0);
        } else {
            self.position += change;
        }
    }
}

/// Distance covered until rest when braking at the largest jerk.
fn stop_distance(velocity: f32, acceleration: f32, jerk: f32) -> f32 {
    let flip = if velocity < 0.0 { -1.0 } else { 1.0 };
    let (v, a) = (velocity * flip, acceleration * flip);
    let time = a / jerk;
    let easing = a.powi(3) / (3.0 * jerk * jerk) + a * v / jerk;
    let left = v + a * time.abs() - (jerk * time * time / 2.0).copysign(time);
    (easing + left.abs().powf(1.5).copysign(left) / jerk.sqrt()) * flip
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLOOR: Body = Body {
        flying: false,
        landed_spun: false,
        able: true,
        cloud_charges: false,
    };
    const AIR: Body = Body {
        flying: true,
        ..FLOOR
    };

    /// The controls in which a spin starts, for one character per control: S spin, J jump.
    fn spins(keys: &str, body: Body) -> Vec<usize> {
        let mut shake = Shake::default();
        keys.chars()
            .enumerate()
            .filter(|(_, key)| shake.control(*key == 'S', *key == 'J', body).is_some())
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn one_press_shakes_the_detector_as_recorded_in_the_game() {
        // Galaxy 2, one press of two frames, read frame by frame (runs/frames tw-f, frame 101).
        let game = "00111110111111011111100000";
        let mut shake = Shake::default();
        let ours: String = (0..game.len())
            .map(|frame| if shake.sample(frame < 2) { '1' } else { '0' })
            .collect();
        let wrong = ours.chars().zip(game.chars()).filter(|(a, b)| a != b);
        assert!(wrong.count() <= 1, "{ours}");
    }

    #[test]
    fn a_press_spins_one_control_later_and_repeats_are_refused_on_the_floor() {
        assert_eq!(spins("S.........", FLOOR), [1]);
        // 79 frames: the presses in between only keep the detector busy.
        let mashed = spins(&"S.".repeat(60), FLOOR);
        assert_eq!(mashed[0], 1);
        assert!(mashed[1..].iter().all(|i| *i > 40), "{mashed:?}");
    }

    #[test]
    fn a_jump_makes_the_detector_deaf_for_ten_frames() {
        assert_eq!(spins("....S.....", AIR), [5]);
        // The shake began while deaf, so its first edge is lost.
        assert!(!spins("...JS.....", AIR).contains(&5));
        assert_eq!(spins("J.....S...", AIR), [7]);
    }

    #[test]
    fn landing_from_a_flight_with_a_spin_refuses_another_for_sixteen_frames() {
        let mut shake = Shake::default();
        let landed = Body {
            landed_spun: true,
            ..FLOOR
        };
        assert_eq!(shake.control(true, false, landed), None);
        assert_eq!(shake.control(false, false, FLOOR), None);
        assert_eq!(shake.wait, 13);
    }
}
