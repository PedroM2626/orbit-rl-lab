//! The way a run turns in Super Mario Galaxy 1 and 2, frame by frame, as the Petari decompilation
//! gives it (Mario::mainMove). Frame traces of both games match it to a few thousandths of a
//! radian (tools/check_petari_turn.py). Used with `ground_response.galaxy_walk.turn`.
use crate::level::GalaxyTurn;
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct Turn {
    /// Where he faces (Mario + 0x208) and where the stick last sent him (+ 0x238).
    pub(super) front: Vec3,
    wish: Vec3,
    /// The stick of the last frame, and the way it was going round (+ 0x250, + 0x244).
    stick: Vec3,
    sense: f32,
    /// The side of the turn and the frames it has gone on (+ 0x3D8, + 0x3D4).
    side: f32,
    count: u16,
    turning: bool,
    /// The way a turn right round goes on, or zero (+ 0x10 bit 12, + 0x274).
    round: f32,
    /// Frames left in which a stick let go can still come back the other way, and the front
    /// they began with (+ 0x3D2, + 0x3E4).
    ready: u16,
    kept: Vec3,
    slips: bool,
    /// Frames left of the stop of such a turn and of what follows it (+ 0x3D0).
    stop: u16,
    after: u16,
}
/// What the turn does to the walk speed of the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Grip {
    Runs,
    /// Slips on with the inertia of a turn.
    Slips,
    Stops,
}

/// The way from `from` to `to`, a `share` of the angle between them.
fn blend(from: Vec3, to: Vec3, share: f32, up: Vec3) -> Vec3 {
    let gap = from.angle_between(to);
    if gap < 1e-3 {
        return to;
    }
    let sign = if from.cross(to).dot(up) < 0.0 {
        -1.0
    } else {
        1.0
    };
    Quat::from_axis_angle(up, sign * gap * share) * from
}

impl Turn {
    /// Starts again from the direction `front`, keeping what the stick did.
    pub(super) fn face(&mut self, front: Vec3) {
        self.front = front;
        if self.wish == Vec3::ZERO {
            self.wish = front;
        }
    }
    /// One frame. `stick` is level and as long as the stick is pushed, `before` its length in the
    /// last frame; `w` is the walk speed before the frame and `index` its step.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn frame(
        &mut self,
        rule: &GalaxyTurn,
        up: Vec3,
        stick: Vec3,
        before: f32,
        w: f32,
        index: [u8; 2],
        spins: bool,
    ) -> Grip {
        let level = |v: Vec3| (v - up * v.dot(up)).normalize_or_zero();
        let amplitude = stick.length();
        let pushed = amplitude > 0.01;
        self.front = level(self.front);
        self.wish = level(self.wish);
        if pushed {
            self.wish = level(stick);
        }
        let wish = self.wish;
        if pushed && (index[0] == 0 || index[1] == 0) && w < 0.05 && !self.slips && self.after == 0
        {
            // From a stand he faces the stick at once.
            let turned = self.front.dot(wish) < 10f32.to_radians().cos();
            self.front = wish;
            if turned {
                self.stick = wish;
                return Grip::Runs;
            }
        }
        let back = rule.slip_angle.cos();
        let along = self.front.dot(wish);
        let reversed = if self.ready > 0 {
            self.kept.dot(wish)
        } else {
            along
        };
        if along >= back && self.after == 0 && w > rule.slip_speed && before > amplitude {
            self.kept = self.front;
            self.ready = rule.ready_frames;
        } else {
            self.ready = self.ready.saturating_sub(1);
        }
        if spins {
            self.ready = 0;
            self.slips = false;
        }
        let mut stopped = false;
        if self.ready > 0 {
            if amplitude < rule.slip_neutral {
                self.slips = true;
            }
            if w < 0.1 {
                self.ready = 0;
                stopped = true;
            }
        } else {
            if self.slips && !spins && reversed < back && self.after == 0 {
                self.front = -self.kept;
                self.stop = rule.stop_frames;
                self.after = rule.stop_frames + AFTER;
            }
            self.slips = false;
        }
        let frozen = self.slips;
        if self.stop > 0 {
            self.stop -= 1;
            stopped = true;
        }
        let mut rate = if spins {
            rule.spin_step
        } else if w <= rule.slow_below {
            rule.slow_step
        } else if index[0] < 5 {
            rule.gentle_step
        } else {
            rule.step
        };
        if self.after > 0 {
            self.after -= 1;
            if self.stop == 0 {
                self.front = blend(self.front, wish, rate.min(1.0), up);
            }
            self.round = 0.0;
            self.turning = false;
        } else {
            rate *= self.steer(rule, up, if pushed { wish } else { Vec3::ZERO }, index[0]);
            if !frozen {
                self.front = self.step(rule, up, wish, rate);
            }
            self.turning = along <= 0.99;
        }
        if pushed {
            self.stick = wish;
        }
        if stopped {
            Grip::Stops
        } else if self.slips {
            Grip::Slips
        } else {
            Grip::Runs
        }
    }
    /// Counts the frames of the turn; returns the share of the step they allow.
    fn steer(&mut self, rule: &GalaxyTurn, up: Vec3, stick: Vec3, index: u8) -> f32 {
        // The camera also moves a stick that is held still.
        const MOVED: f32 = 0.02;
        let along = self.front.dot(self.wish);
        let side = self.front.cross(self.wish).dot(up);
        let round = self.stick.cross(stick).dot(up);
        if stick == Vec3::ZERO {
            self.round = 0.0;
            self.turning = false;
        } else if self.sense == 0.0 && round.abs().max(self.stick.distance(stick)) > MOVED
            || round * self.sense > 0.0
        {
            self.turning = true;
        } else if self.stop > 0 {
            self.round = 0.0;
            self.turning = false;
        } else if along > 0.707f32.cos() && side * self.round > 0.0 {
            self.round = 0.0;
        }
        if self.turning {
            if side * self.side < 0.0 {
                if round * self.sense <= 0.0 && along >= 0.0 {
                    self.count = 0;
                }
            } else {
                self.count = (self.count + 1).min(rule.full_frames);
            }
            self.side = side;
            self.sense = if round.abs() > MOVED { round } else { 0.0 };
            if self.count < rule.full_frames && index > 4 {
                return (self.count as f32 / rule.full_frames as f32).sqrt();
            }
            1.0
        } else {
            self.count = self.count.saturating_sub(1);
            if self.count > 0 {
                return 1.0;
            }
            self.sense = 0.0;
            self.side = side;
            0.01
        }
    }
    fn step(&mut self, rule: &GalaxyTurn, up: Vec3, wish: Vec3, rate: f32) -> Vec3 {
        if self.round != 0.0 {
            return Quat::from_axis_angle(up, self.round * rule.round_step) * self.front;
        }
        let gap = self.front.angle_between(wish);
        if gap < 0.1 {
            return wish;
        }
        if gap > rule.round_angle && self.count == rule.full_frames {
            self.round = if self.front.cross(wish).dot(up) > 0.0 {
                1.0
            } else {
                -1.0
            };
        }
        blend(self.front, wish, (rate / gap).min(1.0), up)
    }
}
/// Frames in which a turn on the spot still brakes; the game waits for its animation.
const AFTER: u16 = 30;
