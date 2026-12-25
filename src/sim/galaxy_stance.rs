//! How Galaxy decides that Mario stands on a floor (`player_physics.galaxy_foot.stance`), from
//! Mario::checkGround in the Petari decompilation. Three rays go down around his feet, one ahead
//! and two behind. A single one that meets a floor near the height of his feet holds him, so he
//! lands a little above a floor, sinks to it over the next frames, and runs past an edge.
use super::{sensors::FloorHit, CompiledLevel, State, WALL_CONTACT_GRACE};
use crate::collision::Shape;
use crate::level::GalaxyStance;
use glam::{Quat, Vec3};

const HALF_FRAME: f32 = 0.5;

/// How deep a sphere is in the face of a triangle to the game (KCHitSphere): the way along the
/// face that frees it. `contact` and `depth` are those of the nearest point. A border counts only
/// within 45 degrees of the face, so a sphere passes over the top of a wall, and a sphere deeper
/// than `thickness` is not in it.
pub(super) fn face_depth(
    face: Vec3,
    contact: Vec3,
    depth: f32,
    radius: f32,
    thickness: f32,
) -> Option<f32> {
    let gap = radius - depth;
    let out = gap * contact.dot(face);
    let aside = (gap * gap - out * out).max(0.0);
    if out <= 0.0 || aside > out * out {
        return None;
    }
    let push = (radius * radius - aside).sqrt() - out;
    (push > 0.0 && push <= thickness).then_some(push)
}
/// Cosine of the steepest floor that holds him (`Mario::_3C`), 59 degrees.
pub(super) const STEEPEST: f32 = 0.515;
/// How far below his feet a floor still draws him down after a landing on its high side, in metres.
const LEVEL_DROP: f32 = 1.2;
/// Cosine of the steepest floor that draws him down to it, 55 degrees (Mario::checkGround).
pub(super) const DRAWS_DOWN: f32 = 0.5736;
/// Cosine of the floors that count as level (Mario::checkGround).
const FLAT: f32 = 0.99;
/// The thickness of the collision of the courses, in metres.
pub(super) const THICKNESS: f32 = 0.4;

/// The sphere of his body shrinks while he crouches and through a whole long jump
/// (MarioActor::calcCenterPos): 1 is as small as it gets.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LowBody {
    share: f32,
    /// He left the floor in a long jump and has not met one since.
    flight: bool,
}
impl LowBody {
    /// The two frames of a control.
    pub(super) fn control(&mut self, grounded: bool, crouch: bool, long_jump: bool, blown: bool) {
        self.flight = !grounded && !blown && (long_jump || self.flight);
        self.share = if self.flight || grounded && crouch {
            1.0 - (1.0 - self.share) * 0.8 * 0.8
        } else {
            self.share * 0.9 * 0.9
        };
    }
}

impl State {
    /// Meets a triangle of a wall with the sphere of his body, if the level has the game's.
    /// `position` and `rotation` place the mesh that holds it, and returns whether it did.
    pub(super) fn body_meets(
        &mut self,
        shape: &Shape,
        (position, rotation, scale): (Vec3, Quat, Vec3),
        no_wall_jump: bool,
    ) -> bool {
        let Some(rule) = self.foot_rules.and_then(|foot| foot.stance) else {
            return false;
        };
        let Some(face) = shape.face_normal(scale) else {
            return false;
        };
        let up = self.up;
        let mut middle = self.position + up * (rule.body_height - self.body_radius());
        if let Some(axis) = self.head_leans {
            middle += (axis - up) * rule.body_height;
        }
        let local = rotation.conjugate() * (middle - position);
        let radius = rule.body_radius + (rule.low_radius - rule.body_radius) * self.low_body.share;
        let contact = shape.scaled_triangle_contact(local, radius, scale);
        let push =
            contact.and_then(|(normal, depth)| face_depth(face, normal, depth, radius, THICKNESS));
        let normal = rotation * face;
        let slope = normal.dot(up);
        // On the ground, floors belong to the rays around his feet.
        // So does the steep floor that already holds him.
        // In the air the sphere meets a floor too, and he goes down along a steep one until a ray
        // finds it (Mario::updateBinderInfo).
        let holds = self.grounded && normal.dot(self.floor_normal) > 0.999;
        let meets = slope <= STEEPEST || rule.level && !self.grounded;
        let Some(push) = push.filter(|_| meets && !holds) else {
            return true;
        };
        self.resolved = true;
        self.position += normal * push;
        if self.grounded {
            self.wall_push += normal * push;
        }
        // In the air only a ceiling takes speed: the binder moves him and leaves the jump alone.
        const CEILING: f32 = -0.17;
        if self.grounded || slope < CEILING {
            self.velocity -= normal * self.velocity.dot(normal).min(0.0);
        }
        if slope.abs() < 0.25 {
            self.wall_normal = normal;
            self.wall_timer = if no_wall_jump {
                0.0
            } else {
                WALL_CONTACT_GRACE
            };
        }
        true
    }

    /// What the walls right beside him do to a flight (Mario::createAtField and
    /// writeBackPhyisicalVector). He slides along them during this frame, and half of the speed
    /// into them comes back after it: this is what returns.
    pub(super) fn slide_past(&mut self, c: &CompiledLevel) -> Vec3 {
        const RADIUS: f32 = 0.5;
        // Floors flatter than 45 degrees are none.
        const FLOOR: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let up = self.up;
        let feet = self.position - up * self.body_radius();
        let mut walls = Vec::new();
        for middle in [feet + up * RADIUS, feet + up * (2.0 * RADIUS)] {
            self.near_shapes(c, middle, RADIUS, |shape, o, (rotation, scale, _)| {
                let Some(face) = shape.face_normal(scale) else {
                    return;
                };
                let normal = rotation * face;
                let inside = shape
                    .scaled_triangle_contact(o * scale, RADIUS, scale)
                    .and_then(|(n, depth)| face_depth(face, n, depth, RADIUS, RADIUS));
                if inside.is_some() && normal.dot(up) <= FLOOR {
                    walls.push(normal);
                }
            });
        }
        let mut returns = Vec3::ZERO;
        for normal in walls {
            let into = self.velocity.dot(normal);
            if into < 0.0 {
                self.velocity -= normal * into;
                returns += normal * (0.5 * into);
            }
        }
        returns
    }

    /// What each ray meets near the height of his feet, and where from them: ahead, then to the left
    /// and to the right behind him.
    fn stance_rays(&self, c: &CompiledLevel, rule: GalaxyStance) -> [Option<(FloorHit, Vec3)>; 3] {
        let up = self.up;
        // The plane of the rays is that of the floor below him, which a flight has yet to meet: the
        // game looks for it from a metre above his feet (Mario::calcShadowPos).
        const ABOVE: f32 = 1.0;
        const BELOW: f32 = 11.0;
        let high = self.position - up * (self.body_radius() - ABOVE);
        let below = (!self.grounded)
            .then(|| self.floor_hit(c, high, BELOW))
            .flatten()
            .map_or(self.floor_normal, |floor| floor.normal);
        let steepest = if rule.level { 0.0 } else { STEEPEST };
        let normal = if below.dot(up) > steepest { below } else { up };
        let front = self.galaxy_front();
        let ahead = (front - normal * front.dot(normal)).normalize_or_zero() * rule.radius;
        let feet = self.position - up * (self.body_radius() - rule.reach);
        [0.0, 1.0, 2.0].map(|third| {
            let turn = Quat::from_axis_angle(normal, third * std::f32::consts::TAU / 3.0);
            let place = turn * ahead;
            // The floor counts by its height at his feet, even where the ring stands above them.
            let rise = if rule.ahead || rule.level {
                place.dot(up)
            } else {
                0.0
            };
            self.floor_hit(c, feet + place, 2.0 * rule.reach + rise)
                .filter(|floor| floor.normal.dot(up) > STEEPEST && floor.distance >= rise)
                .map(|floor| {
                    let at = place + up * (rule.reach - floor.distance);
                    (floor, at)
                })
        })
    }

    /// Keeps a run on the floor under the middle of his feet, with the tilt of the one that the rays
    /// meet first (Mario::checkGround, `stance.ahead`): before a ramp he already runs along it, half a
    /// metre early, and every frame takes him back down. `ends` says that a 60 Hz frame ends here.
    /// Returns whether this decided.
    pub(super) fn reads_ahead(
        &mut self,
        c: &CompiledLevel,
        foot: crate::level::GalaxyFoot,
        ends: bool,
    ) -> bool {
        let Some(rule) = foot.stance.filter(|rule| rule.ahead) else {
            return false;
        };
        let up = self.up;
        let radius = self.body_radius();
        if ends {
            self.position += std::mem::take(&mut self.drawn);
        }
        let feet = self.position - up * (radius - rule.reach);
        let Some(floor) = self
            .floor_hit(c, feet, rule.reach + LEVEL_DROP)
            .filter(|floor| floor.normal.dot(up) > DRAWS_DOWN)
        else {
            return false;
        };
        if ends {
            let tilt = std::mem::replace(&mut self.floor_normal, floor.normal);
            let rays = self.stance_rays(c, rule);
            let Some((hold, _)) = rays.into_iter().flatten().next() else {
                self.floor_normal = tilt;
                return false;
            };
            self.floor_normal = hold.normal;
            let height = floor.distance - rule.reach;
            self.drawn = self.draws(rule, height, self.galaxy_walk.turn.lands(1));
        }
        self.grounded = true;
        self.sinking = false;
        self.support = floor.support;
        self.ground_velocity = floor.velocity;
        self.ground_props = floor.props;
        self.foot_floor = Some((self.position - up * radius).dot(up));
        true
    }

    /// How the next frame draws him to the floor `height` below his feet: along the game's own
    /// gravity, which stands on the floor that holds him, but straight down for a while after a
    /// landing (`lands`), and then bit by bit on a slope.
    fn draws(&self, rule: GalaxyStance, height: f32, lands: bool) -> Vec3 {
        const NEAR: f32 = 0.01;
        let over = if lands { self.up } else { self.floor_normal };
        let gap = height * over.dot(self.up);
        if over.dot(self.floor_normal) > FLAT && gap.abs() < rule.reach {
            over * if gap.abs() > NEAR { -gap } else { 0.0 }
        } else if height >= rule.sink {
            self.up * -rule.sink
        } else {
            Vec3::ZERO
        }
    }

    /// Lands him, or keeps him on the floor that `center` does not see under the middle of his
    /// feet. `walking` says that he was on one and `idle` that the stick is at rest. `frame` has
    /// his place and, in the air, his rise at the start of the 60 Hz frame that ends here: the game looks for
    /// the floor before it moves him. Returns whether the rays decided.
    pub(super) fn stance_holds(
        &mut self,
        c: &CompiledLevel,
        rule: GalaxyStance,
        walking: bool,
        frame: Option<(Vec3, Option<f32>)>,
        idle: bool,
    ) -> bool {
        let end = self.position;
        if !walking {
            let Some((start, _)) = frame
                .filter(|&(_, rise)| rise.is_some_and(|rise| rise <= 0.0) && !self.ground_pound)
            else {
                return false;
            };
            self.position = start;
        }
        if !walking && self.slope.one_ray {
            return self.lands_on_one_ray(c, end);
        }
        let up = self.up;
        let radius = self.body_radius();
        let rays = self.stance_rays(c, rule);
        let [ahead, left, right] = [0, 1, 2].map(|i| rays[i].is_some());
        let Some((hold, at)) = rays.into_iter().flatten().next() else {
            self.position = end;
            return false;
        };
        // The floor right under him, as far as he goes down to it or climbs.
        let feet = self.position - up * (radius - rule.reach);
        // The high side of a slope lands him early, and he goes down to it from there.
        let high = rule.level || rule.ahead;
        let deep = rule.reach + if high { LEVEL_DROP } else { rule.reach };
        let below = self
            .floor_hit(c, feet, deep)
            .filter(|floor| floor.normal.dot(up) > DRAWS_DOWN);
        self.grounded = true;
        self.support = hold.support;
        self.ground_velocity = hold.velocity;
        self.ground_props = hold.props;
        self.floor_normal = below.as_ref().map_or(hold.normal, |floor| floor.normal);
        if let Some(floor) = &below {
            let height = floor.distance - rule.reach;
            // On a level floor he goes all the way down in the frame after the landing.
            let flat = floor.normal.dot(up) > FLAT && height.abs() < rule.reach;
            let step = if walking && flat {
                rule.reach
            } else {
                rule.sink * if walking { HALF_FRAME } else { 1.0 }
            };
            self.position -= up * height.clamp(-step, step);
            self.sinking = height.abs() > step;
            if rule.ahead && !walking {
                let left = height - height.clamp(-step, step);
                self.floor_normal = hold.normal;
                self.drawn = self.draws(rule, left, true);
            }
        } else {
            self.sinking = false;
            let deep = 1.0 - rule.reach;
            if walking
                && frame.is_some()
                && idle
                && self.floor_hit(c, feet, rule.reach + deep).is_none()
            {
                self.stance_slips(rule, ahead, left, right);
            }
            if walking && frame.is_some() && rule.peril && !hold.props.perilous {
                self.lured_out(c, at);
            }
        }
        self.foot_floor = Some((self.position - up * radius).dot(up));
        if !walking {
            self.velocity -= up * self.velocity.dot(up);
            self.slope.landed(self.position);
        }
        true
    }

    /// Over a dangerous floor the run off an edge goes faster and ends without the frames in which he
    /// could still jump (Mario::update): `at` is where the ray that holds him meets the floor, seen
    /// from his feet.
    fn lured_out(&mut self, c: &CompiledLevel, at: Vec3) {
        const PUSH: f32 = 0.05;
        const ABOVE: f32 = 1.0;
        // Six looks of four metres each, from a metre above his feet (Mario::calcShadowPos).
        const BELOW: f32 = 24.0;
        const LEVEL: f32 = 1e-4;
        let up = self.up;
        let away = -(at - up * at.dot(up));
        if at.dot(up) < -LEVEL || away.dot(self.galaxy_front()) <= 0.0 {
            return;
        }
        let high = self.position - up * (self.body_radius() - ABOVE);
        let danger = self
            .floor_hit(c, high, BELOW)
            .is_some_and(|floor| floor.props.perilous && floor.distance > ABOVE + PUSH);
        if danger {
            self.position += away.normalize_or_zero() * PUSH;
            self.lured = true;
        }
    }

    /// Lands him by the floor under the middle of his feet alone, or takes him on to `end`.
    fn lands_on_one_ray(&mut self, c: &CompiledLevel, end: Vec3) -> bool {
        const REACH: f32 = 0.3;
        let up = self.up;
        let radius = self.body_radius();
        let floor = self
            .floor_hit(c, self.position - up * (radius - REACH), 2.0 * REACH)
            .filter(|floor| floor.normal.dot(up) >= super::galaxy_slope::STEEPEST_BELOW);
        let Some(floor) = floor else {
            self.position = end;
            return false;
        };
        self.position += up * (REACH - floor.distance).max(0.0);
        self.grounded = true;
        self.sinking = false;
        self.floor_normal = floor.normal;
        self.support = floor.support;
        self.ground_velocity = floor.velocity;
        self.ground_props = floor.props;
        self.foot_floor = Some((self.position - up * radius).dot(up));
        self.velocity -= up * self.velocity.dot(up);
        self.slope.landed(self.position);
        true
    }

    /// At rest with no floor under the middle of his feet he slips off the edge.
    fn stance_slips(&mut self, rule: GalaxyStance, ahead: bool, left: bool, right: bool) {
        let front = self.galaxy_front();
        let side = self.up.cross(front).normalize_or_zero() * (0.5 * rule.slip);
        if !ahead {
            self.position += front * rule.slip;
            if !left {
                self.position += side;
            } else if !right {
                self.position -= side;
            }
        } else if !left && !right {
            self.velocity = Vec3::ZERO;
            self.position -= front * rule.slip;
        }
    }
}
