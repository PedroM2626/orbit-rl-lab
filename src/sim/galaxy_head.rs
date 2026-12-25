//! What pushes the head of Mario in Galaxy (`player_physics.galaxy_foot.stance.head`), from
//! Mario::checkHeadPoint and Mario::checkForceGrounding in the Petari decompilation. A sphere of
//! 40 cm around his head leaves every wall that it is in by its whole depth, once per frame.
//!
//! Where gravity turns so far that the floor under a run becomes a wall, his head is in that wall.
//! The game lets him run on for five frames without a floor, and the run lays the whole length of
//! the push along the old floor: he shoots ahead at up to 25 m/s.
use super::{galaxy_stance, CompiledLevel, State};
use crate::level::GalaxyShock;
use glam::{Quat, Vec3};

/// The frames in which he runs on without a floor (mDropWaitTime).
const RUNS_ON: u32 = 5;
const FRAMES: f32 = 60.0;

/// A run that goes on along a floor that has become a wall.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeadRun {
    left: u32,
    floor: Vec3,
    /// Where he faces, square to his body.
    front: Vec3,
    speed: f32,
    velocity: Vec3,
}

/// One frame of his body `axis` on its way `up`, and of the `front` square to it
/// (Mario::fixHeadFrontVecByGravity).
fn stands_up(axis: Vec3, front: Vec3, up: Vec3) -> (Vec3, Vec3) {
    let pivot = axis.cross(up).normalize_or_zero();
    if pivot == Vec3::ZERO {
        return (up, front);
    }
    let step = match axis.dot(up) {
        along if along < 0.0 => 0.5,
        along if along < 0.99 => 0.1,
        _ => 0.01,
    };
    let next = Quat::from_axis_angle(pivot, axis.angle_between(up) * step) * axis;
    let side = axis.cross(front);
    let front = if pivot.dot(front).abs() >= pivot.dot(side).abs() {
        next.cross(front).cross(next)
    } else {
        side.cross(next)
    };
    (next, front.normalize_or_zero())
}

impl State {
    fn has_head(&self) -> bool {
        self.foot_rules
            .and_then(|foot| foot.stance)
            .is_some_and(|stance| stance.head)
    }

    /// The middle of the upright cylinder that fire meets (`shock_reaches`), if the level has the
    /// game's body.
    pub(super) fn head_middle(&self) -> Option<Vec3> {
        self.has_head()
            .then(|| self.shock_centre(GalaxyShock::default()))
    }

    /// Whether something `radius` wide at `point` meets that cylinder.
    pub(super) fn head_body_meets(&self, point: Vec3, radius: f32) -> Option<bool> {
        self.has_head()
            .then(|| self.shock_reaches(GalaxyShock::default(), point, radius))
    }

    /// How far the walls around his head push him in this frame, in metres.
    fn head_push(&self, c: &CompiledLevel) -> Vec3 {
        const HEIGHT: f32 = 1.1;
        const RADIUS: f32 = 0.4;
        // His head is right on the old floor when gravity turns.
        const ON_IT: f32 = 0.01;
        // Floors do not push him.
        const FLOOR: f32 = 1e-3;
        let centre = self.position + self.up * (HEIGHT - self.body_radius());
        let mut push = Vec3::ZERO;
        self.near_shapes(c, centre, RADIUS, |shape, o, (rotation, scale, _)| {
            let Some(face) = shape.face_normal(scale) else {
                return;
            };
            let normal = rotation * face;
            if normal.dot(self.up) > FLOOR {
                return;
            }
            let depth = shape
                .scaled_triangle_contact(o * scale + face * ON_IT, RADIUS, scale)
                .and_then(|(n, depth)| galaxy_stance::face_depth(face, n, depth, RADIUS, RADIUS))
                .map_or(0.0, |depth| (depth + ON_IT).min(RADIUS));
            let along = push.dot(normal);
            if along < depth {
                push += normal * (depth - along);
            }
        });
        push
    }

    /// After gravity has turned from `old_up`: his feet stay where they are, and a run on a floor
    /// that is a wall now goes on without it. `runs` says that the stick is held.
    pub(super) fn head_turns(&mut self, old_up: Vec3, runs: bool) {
        // Gravity bends slowly around a planet; only a jump of it comes here.
        const SUDDEN: f32 = 0.94;
        if !self.has_head() || self.up.dot(old_up) > SUDDEN {
            return;
        }
        self.position += (self.up - old_up) * self.body_radius();
        let axis = (self.head_leans).unwrap_or_else(|| self.galaxy_walk.turn.head(old_up));
        self.head_leans = Some(axis);
        if !self.grounded || self.floor_normal.dot(self.up) > galaxy_stance::STEEPEST {
            return;
        }
        self.grounded = false;
        self.support = None;
        self.galaxy_coast = None;
        self.airborne_from_jump = false;
        self.coyote = 0.0;
        let moves = std::mem::take(&mut self.velocity);
        if runs {
            let faces = self
                .galaxy_walk
                .turn
                .leaned(old_up, self.galaxy_walk.turn.front);
            let front = (moves - axis * moves.dot(axis)).normalize_or(faces);
            self.coyote = 0.1;
            self.head_run = Some(HeadRun {
                left: RUNS_ON,
                floor: self.floor_normal,
                front,
                speed: moves.length(),
                velocity: Vec3::ZERO,
            });
        }
    }

    /// Before a 60 Hz frame: such a run ends on a floor, or with a fall that keeps `share` of it.
    pub(super) fn head_run_ends(&mut self, share: f32) {
        let Some(run) = self.head_run else {
            return;
        };
        if self.grounded || run.left == 0 {
            self.head_run = None;
            if !self.grounded {
                let run = run.front * run.speed * share;
                self.velocity = run - self.up * run.dot(self.up);
                self.airborne_from_jump = false;
                self.coyote = 0.0;
            }
        }
    }

    /// Takes the `push` of a frame that ends back, as far as nothing else has.
    pub(super) fn head_rests(&mut self, push: Vec3) {
        let out = push.normalize_or_zero();
        self.velocity -= out * self.velocity.dot(out).clamp(0.0, push.length());
    }

    /// The velocity of a substep in which such a run goes on, with whether a 60 Hz frame begins
    /// with it. Otherwise the push moves him alone in the air, and this returns what of the
    /// velocity has to go after the frame.
    pub(super) fn head_frame(&mut self, c: &CompiledLevel, frame: bool, jumps: bool) -> Vec3 {
        if jumps || self.grounded {
            self.head_run = None;
        }
        // The head is pushed where it was before his body stands up a little more.
        let old_axis = self.head_leans;
        if let Some(axis) = old_axis.filter(|_| frame) {
            let front = self.head_run.map_or(Vec3::ZERO, |run| run.front);
            let (axis, front) = stands_up(axis, front, self.up);
            // From here on he stands as good as straight.
            const STRAIGHT: f32 = 0.9999;
            self.head_leans = Some(axis).filter(|axis| axis.dot(self.up) < STRAIGHT);
            if let Some(run) = &mut self.head_run {
                run.left -= 1;
                run.velocity = run.front * run.speed;
                run.front = front;
                self.galaxy_walk.turn.tips(axis, front, self.up);
                self.galaxy_walk.runs_on(self.time);
            }
        }
        if let Some(mut run) = self.head_run {
            if frame {
                let moves = run.velocity + self.head_push(c) * FRAMES;
                let along = moves - run.floor * moves.dot(run.floor);
                run.velocity = along.normalize_or_zero() * moves.length();
                self.head_run = Some(run);
            }
            self.velocity = run.velocity;
            self.airborne_from_jump = false;
            return Vec3::ZERO;
        }
        if !frame || self.grounded || !self.has_head() {
            return Vec3::ZERO;
        }
        let push = self.head_push(c) * FRAMES;
        self.velocity += push;
        push
    }
}
