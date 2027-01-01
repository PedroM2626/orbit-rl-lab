//! The way a run turns in Super Mario Galaxy 1 and 2, frame by frame, as the Petari decompilation
//! gives it (Mario::mainMove). Frame traces of both games match it to a few thousandths of a
//! radian (tools/check_petari_turn.py). Used with `ground_response.galaxy_walk.turn`.
use super::galaxy_flight::{behind, Square};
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
    /// How a stick square to his front counts in this control.
    pub(super) square: Square,
    /// The side of the turn and the frames it has gone on (+ 0x3D8, + 0x3D4).
    side: f32,
    /// He runs straight ahead: no turn is under way.
    straight: bool,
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
    /// What a steep floor leaves of the turn of this frame, if he stands on one (MarioMove.cpp).
    pub(super) steep: Option<f32>,
    /// The last frame turned on the spot, and the run starts one later.
    pub(super) waits: bool,
    /// The last frame turned on the spot.
    pub(super) spot: bool,
    /// He turned on the spot during a spin that still holds him.
    turned: bool,
    lean: Lean,
}
/// How he leans with the floor; all zero without `stance.ahead`.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
struct Lean {
    /// Which way his head points (Mario + 0x1F0), and the normal of the plane in which the game
    /// reads the stick (+ 0x398).
    head: Vec3,
    pad: Vec3,
    /// The floor under him, and the direction that his head goes to.
    floor: Vec3,
    over: Vec3,
    /// Where the camera looks; zero when the level does not say.
    view: Vec3,
    /// Frames in the air, of the last flight and since its landing.
    air: u32,
    flew: u32,
    landed: u32,
}
/// What the turn does to the walk speed of the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Grip {
    Runs,
    /// Slips on with the inertia of a turn.
    Slips,
    Stops,
}

/// What he turns in a frame when the stick points straight behind him: the way between two
/// opposite directions has no side, and the game then turns him 22.5 degrees to his left.
const STRAIGHT_BACK: f32 = std::f32::consts::FRAC_PI_8;

fn straight_back(from: Vec3, to: Vec3) -> bool {
    from.dot(to) < -1.0 + 1e-6
}

/// The way from `from` to `to`, a `share` of the angle between them.
fn blend(from: Vec3, to: Vec3, share: f32, up: Vec3) -> Vec3 {
    if straight_back(from, to) {
        return Quat::from_axis_angle(up, STRAIGHT_BACK) * from;
    }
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

/// How near the head comes to the floor's own direction in a frame: a tenth of the way, and a
/// hundredth of it within 8 degrees (mRotateHeadVecSpeedByGravity).
fn head_step(head: Vec3, floor: Vec3) -> f32 {
    match head.dot(floor) {
        along if along < 0.0 => 0.5,
        along if along < 0.99 => 0.1,
        _ => 0.01,
    }
}

impl Turn {
    /// Before a frame on `floor`, `flight` frames after the last one: his head goes to the floor's own
    /// direction, or straight up in the air and for a while after a landing
    /// (Mario::fixHeadFrontVecByGravity, getGravityVec). `view` is where the camera looks.
    pub(super) fn leans(
        &mut self,
        up: Vec3,
        floor: Vec3,
        flight: u32,
        pushed: bool,
        view: Option<Vec3>,
    ) {
        const LONG: u32 = 120;
        while self.lean.air < flight.min(LONG) {
            self.flies(up, pushed, view);
        }
        let flight = std::mem::take(&mut self.lean.air);
        self.lean.landed = if flight > 0 {
            self.lean.flew = flight;
            0
        } else {
            self.lean.landed.saturating_add(1)
        };
        if self.lean.head == Vec3::ZERO {
            self.lean.head = up;
            self.lean.pad = up;
        }
        let to = if self.lands(0) { up } else { floor };
        self.heads(up, to, pushed);
        self.lean.floor = floor;
        self.lean.over = to;
        self.lean.view = view.unwrap_or(Vec3::ZERO);
    }
    /// One frame in the air. The first ones, with that of the jump, still go by the floor he left.
    pub(super) fn flies(&mut self, up: Vec3, pushed: bool, view: Option<Vec3>) {
        const RISES: u32 = 7;
        if self.lean.head == Vec3::ZERO {
            self.lean = Lean {
                head: up,
                pad: up,
                floor: up,
                ..self.lean
            };
        }
        self.lean.over = if self.lean.air < RISES {
            self.lean.floor
        } else {
            up
        };
        self.lean.view = view.unwrap_or(Vec3::ZERO);
        self.lean.air += 1;
        self.heads(up, self.lean.over, pushed);
    }
    /// Where the level `stick` pushes him in the air (Mario::doAirWalk).
    pub(super) fn steers(&self, up: Vec3, stick: Vec3) -> Vec3 {
        let way = self.laid(up, stick);
        way - self.lean.over * way.dot(self.lean.over)
    }
    /// Whether the game still stands him straight up `later` frames from now, after a landing.
    pub(super) fn lands(&self, later: u32) -> bool {
        // The first frames after a landing, and the shortest flight that counts.
        const LANDS: u32 = 16;
        const FLIES: u32 = 3;
        self.lean.flew > FLIES && self.lean.landed + later < LANDS
    }
    /// One frame of his head, and of the plane in which the game reads the stick.
    fn heads(&mut self, up: Vec3, to: Vec3, pushed: bool) {
        let nearer = |from: Vec3, share: f32| {
            let axis = from.cross(to);
            if axis.length_squared() < 1e-12 {
                return from;
            }
            blend(from, to, share, axis.normalize()).normalize()
        };
        // It works out the direction twice in a frame in which he runs.
        for _ in 0..1 + pushed as u32 {
            self.lean.pad = nearer(self.lean.pad, 0.1);
        }
        let old = self.lean.head;
        let axis = old.cross(to);
        let head = nearer(old, head_step(old, to));
        if head == old {
            return;
        }
        let front = self.leaned(up, self.front);
        let side = old.cross(front);
        self.lean.head = head;
        let front = if axis.dot(front).abs() >= axis.dot(side).abs() {
            head.cross(front).cross(head)
        } else {
            side.cross(head)
        };
        self.front = (front - up * front.dot(up)).normalize_or_zero();
    }
    pub(super) fn head(&self, up: Vec3) -> Vec3 {
        if self.lean.head == Vec3::ZERO {
            up
        } else {
            self.lean.head
        }
    }
    /// The level direction `way` in the plane that his body stands on.
    pub(super) fn leaned(&self, up: Vec3, way: Vec3) -> Vec3 {
        let head = self.head(up);
        if head == up {
            return way;
        }
        (way - up * (way.dot(head) / up.dot(head))).normalize_or_zero()
    }
    /// His body points along `axis` and faces `front`, square to it (`galaxy_head`).
    pub(super) fn tips(&mut self, axis: Vec3, front: Vec3, up: Vec3) {
        self.lean.head = axis;
        self.lean.over = up;
        self.front = (front - up * front.dot(up)).normalize_or(self.front);
    }
    /// The direction in which he turns for the level `stick`, along the floor.
    fn wanted(&self, up: Vec3, stick: Vec3) -> Vec3 {
        let Lean { pad, floor, .. } = self.lean;
        if pad == Vec3::ZERO || pad == up && floor == up {
            return stick;
        }
        self.shadow(self.laid(up, stick))
    }
    /// The level `stick` as the game reads it (Mario::calcMoveDir).
    fn laid(&self, up: Vec3, stick: Vec3) -> Vec3 {
        let Lean { pad, view, .. } = self.lean;
        if pad == Vec3::ZERO || pad == up {
            return stick;
        }
        let ahead = (view - up * view.dot(up)).normalize_or_zero();
        let way = if ahead == Vec3::ZERO {
            stick - up * (stick.dot(pad) / up.dot(pad))
        } else {
            let right = ahead.cross(up);
            let above = right.cross(view);
            let [down, rises] = [view.dot(pad), above.dot(pad)];
            let across = if down.abs() > rises.abs() {
                (above * -down.signum()).cross(pad)
            } else {
                view.cross(pad) * rises.signum()
            };
            across.normalize_or(right) * stick.dot(right)
                + pad.cross(right).normalize_or(ahead) * stick.dot(ahead)
        };
        way.normalize_or_zero() * stick.length()
    }
    /// `way` along the floor (Mario::calcShadowDir).
    fn shadow(&self, way: Vec3) -> Vec3 {
        let Lean { over, floor, .. } = self.lean;
        let normal = if way.dot(over).abs() > way.dot(floor).abs() {
            floor
        } else {
            over
        };
        (way - normal * way.dot(normal)).normalize_or_zero()
    }
    /// The level front that the direction `way` gives him (Mario::setFrontVecKeepUp).
    fn faces(&self, up: Vec3, way: Vec3) -> Vec3 {
        let head = self.head(up);
        if head == up {
            return (way - up * way.dot(up)).normalize_or_zero();
        }
        let front = head.cross(way).cross(head);
        (front - up * front.dot(up)).normalize_or_zero()
    }
    /// Starts again from the direction `front`, keeping what the stick did.
    pub(super) fn face(&mut self, front: Vec3) {
        self.front = front;
        if self.wish == Vec3::ZERO {
            self.wish = front;
        }
    }
    /// He was put elsewhere: a turn right round that he had begun is over.
    pub(super) fn follow(&mut self) {
        self.round = 0.0;
    }
    /// A landing: a run that goes on with the front `kept` can turn right round for a while, and
    /// `slips` when the stick was pulled back just above the floor. A stop forgets it all.
    pub(super) fn land(&mut self, rule: &GalaxyTurn, kept: Option<Vec3>, slips: bool) {
        self.ready = if kept.is_some() { rule.ready_frames } else { 0 };
        self.slips = slips && kept.is_some();
        self.kept = kept.unwrap_or(self.kept);
        self.stop = 0;
        self.after = 0;
        self.round = 0.0;
    }
    /// A jump: what was left of a slip or of a turn right round ends here (Mario::tryJump).
    pub(super) fn jump(&mut self) {
        self.ready = 0;
        self.slips = false;
        self.stop = 0;
        self.after = 0;
    }
    /// The way a jump throws him when it turns him right round (Mario::tryJump, tryTurnJump): he
    /// pulls the stick back while a run can still turn, or has already stopped for that. `pad` is
    /// the level part of the stick in the picture.
    pub(super) fn jumps_back(&self, pad: Vec3) -> Option<Vec3> {
        const PULL: f32 = 0.5;
        let pulls = self.ready > 0 && pad.dot(self.front) < -PULL;
        (pulls || self.after > 0)
            .then(|| -self.kept.normalize_or_zero())
            .filter(|back| *back != Vec3::ZERO)
    }
    /// One frame. `stick` is level, `amplitude` its length in this frame and `before` in the last; `w` is the walk speed before the frame and `index` its step.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn frame(
        &mut self,
        rule: &GalaxyTurn,
        up: Vec3,
        stick: Vec3,
        amplitude: f32,
        before: f32,
        w: f32,
        index: [u8; 2],
        [spins, shakes]: [bool; 2],
    ) -> Grip {
        let level = |v: Vec3| (v - up * v.dot(up)).normalize_or_zero();
        let pushed = amplitude > 0.01;
        self.spot = false;
        self.front = level(self.front);
        self.wish = level(self.wish);
        if spins {
            // A spin leaves the wide turn, and starts a new one at once.
            self.round = 0.0;
            self.straight = false;
        }
        if pushed {
            self.wish = level(stick);
        }
        let wish = self.wish;
        if pushed && (index[0] == 0 || index[1] == 0) && w < 0.05 && !self.slips && self.after == 0
        {
            // From a stand he faces the stick at once.
            let turned = self.turned || self.front.dot(wish) < 10f32.to_radians().cos();
            // In Galaxy 1 one who turned on the spot waits there for his spin to end.
            self.turned = turned && (spins || shakes) && rule.waits;
            self.front = self.faces(up, self.wanted(up, wish));
            self.spot = turned;
            if turned {
                self.waits = rule.waits;
                self.stick = wish;
                return Grip::Runs;
            }
        }
        let back = rule.slip_angle.cos();
        let along = self
            .shadow(self.leaned(up, self.front))
            .dot(self.wanted(up, wish));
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
        let mut rate = if w <= rule.slow_below {
            rule.slow_step
        } else if index[0] < 5 {
            rule.gentle_step
        } else {
            rule.step
        };
        if self.after > 0 {
            self.after -= 1;
            if self.stop == 0 {
                let from = self.shadow(self.leaned(up, self.front));
                let way = blend(from, self.wanted(up, wish), rate.min(1.0), self.head(up));
                self.front = self.faces(up, way);
            }
            self.round = 0.0;
            self.turning = false;
        } else {
            rate *= self.steer(rule, up, if pushed { wish } else { Vec3::ZERO }, index[0]);
            rate *= self.steep.unwrap_or(1.0);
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
        let front = self.shadow(self.leaned(up, self.front));
        let wish = self.wanted(up, self.wish);
        let along = front.dot(wish);
        let side = front.cross(wish).dot(self.head(up));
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
            // A straight run starts to turn one frame late, unless the stick points behind him.
            let back = behind(up, self.front, self.wish, self.square);
            let turns_over = if std::mem::take(&mut self.straight) {
                !back
            } else {
                side * self.side < 0.0
            };
            if turns_over {
                if round * self.sense <= 0.0 && !back {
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
            self.straight = true;
            0.01
        }
    }
    fn step(&mut self, rule: &GalaxyTurn, up: Vec3, wish: Vec3, rate: f32) -> Vec3 {
        let (front, wish) = (self.leaned(up, self.front), self.wanted(up, wish));
        let head = self.head(up);
        if self.round != 0.0 {
            let turn = Quat::from_axis_angle(head, self.round * rule.round_step);
            return self.faces(up, turn * self.shadow(front));
        }
        let gap = front.angle_between(wish);
        if gap < 0.1 {
            return self.faces(up, wish);
        }
        if straight_back(front, wish) {
            self.count = 0;
        }
        if gap > rule.round_angle && self.count == rule.full_frames {
            self.round = if front.cross(wish).dot(head) > 0.0 {
                1.0
            } else {
                -1.0
            };
        }
        // Between two directions apart by nearly half a turn the way may lead over his head.
        let over = straight_back(front, wish) || head == up && self.lean.over == Vec3::ZERO;
        let axis = if over {
            head
        } else {
            front.cross(wish).normalize_or(head)
        };
        self.faces(up, blend(front, wish, (rate / gap).min(1.0), axis))
    }
}
/// The level part of the game's world stick (Mario::calcWorldPadDir), which lies in the picture of
/// a camera that looks along `view`. Halfway between two directions the game leans it to the depth.
pub(super) fn picture_pad(up: Vec3, view: Option<Vec3>, stick: Vec3) -> Vec3 {
    // Measured in Galaxy 2.
    const DEPTH: f32 = 0.757;
    const ACROSS: f32 = 0.653;
    let stick = stick.normalize_or_zero();
    let Some(view) = view.map(|view| view - up * view.dot(up)) else {
        return stick;
    };
    let ahead = view.normalize_or_zero();
    let depth = stick.dot(ahead);
    let across = stick - ahead * depth;
    if depth.abs().min(across.length()) > 0.5 {
        across.normalize() * ACROSS + view * (DEPTH * depth.signum())
    } else {
        across + view * depth
    }
}
/// The level part of the stick under a camera that looks along `view` (calcMoveDir), which looks
/// shorter along the view the further down it looks. A run leaves a margin around the axes of the
/// controller, which turns a slanted stick to the depth (`margin`, from mStickMarginX).
pub(super) fn seen_pad(up: Vec3, view: Option<Vec3>, stick: Vec3, margin: bool) -> Vec3 {
    const MARGIN: f32 = 0.25;
    const HALF: f32 = 0.5;
    let Some(view) = view.map(|view| view - up * view.dot(up)) else {
        return stick;
    };
    let ahead = view.normalize_or_zero();
    let depth = stick.dot(ahead);
    let mut across = stick - ahead * depth;
    let side = across.length();
    if margin && depth.abs() > HALF && side > MARGIN {
        across *= (side - MARGIN) / (1.0 - MARGIN) / side;
    }
    across + view * depth
}
/// Frames in which a turn on the spot still brakes; the game waits for its animation.
const AFTER: u16 = 30;

#[cfg(test)]
mod tests {
    use super::*;

    const AHEAD: Vec3 = Vec3::NEG_Z;

    fn frame(turn: &mut Turn, stick: Vec3) -> Grip {
        turn.frame(
            &GalaxyTurn::default(),
            Vec3::Y,
            stick,
            stick.length(),
            stick.length(),
            0.9,
            [7, 7],
            [false; 2],
        )
    }

    #[test]
    fn a_stick_straight_behind_turns_him_a_sixteenth_to_his_left() {
        let from = AHEAD;
        let to = blend(from, -from, 0.15, Vec3::Y);
        assert!((from.angle_between(to) - STRAIGHT_BACK).abs() < 1e-5);
        assert!(to.x < 0.0, "{to}");
    }

    #[test]
    fn a_pull_just_above_the_floor_slips_until_he_turns_round() {
        let rule = GalaxyTurn::default();
        let mut turn = Turn {
            front: AHEAD,
            ..Turn::default()
        };
        turn.land(&rule, Some(AHEAD), true);
        for _ in 1..rule.ready_frames {
            assert_eq!(frame(&mut turn, -AHEAD), Grip::Slips);
            assert!(turn.front.distance(AHEAD) < 1e-5);
        }
        assert_eq!(frame(&mut turn, -AHEAD), Grip::Stops);
        assert!(turn.front.distance(-AHEAD) < 1e-5, "{}", turn.front);
    }

    #[test]
    fn a_landing_without_the_pull_and_a_jump_do_not_slip() {
        let rule = GalaxyTurn::default();
        let mut turn = Turn {
            front: AHEAD,
            ..Turn::default()
        };
        turn.land(&rule, Some(AHEAD), false);
        assert_eq!(frame(&mut turn, AHEAD), Grip::Runs);
        turn.land(&rule, Some(AHEAD), true);
        turn.jump();
        assert_eq!(frame(&mut turn, AHEAD), Grip::Runs);
        turn.land(&rule, None, true);
        assert_eq!(frame(&mut turn, AHEAD), Grip::Runs);
    }
}
