//! Read-only geometry distance sensors; not a renderer or future-state oracle.
use super::{Batch, CompiledLevel, State, Support};
use crate::collision::{Aabb, Shape, SurfaceProps};
use glam::{Quat, Vec3};
use rayon::prelude::*;

fn hit(shape: &Shape, origin: Vec3, delta: Vec3) -> Option<f32> {
    match shape {
        Shape::Triangle { vertices, .. } => {
            let a = vertices[1] - vertices[0];
            let b = vertices[2] - vertices[0];
            let h = delta.cross(b);
            let det = a.dot(h);
            if det.abs() < 1e-9 {
                return None;
            }
            let inv = det.recip();
            let start = origin - vertices[0];
            let u = inv * start.dot(h);
            // A negative first barycentric coordinate rules out the hit
            // without the remaining cross product and two dot products.
            if !(0.0..=1.0).contains(&u) {
                return None;
            }
            let q = start.cross(a);
            let v = inv * delta.dot(q);
            let t = inv * b.dot(q);
            (v >= 0. && u + v <= 1. && (0.0..=1.0).contains(&t)).then_some(t)
        }
        Shape::Box {
            center,
            half,
            rotation,
        } => {
            let o = rotation.conjugate() * (origin - *center);
            let d = rotation.conjugate() * delta;
            let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
            for i in 0..3 {
                if d[i].abs() < 1e-9 {
                    if o[i].abs() > half[i] {
                        return None;
                    }
                } else {
                    let a = (-half[i] - o[i]) / d[i];
                    let b = (half[i] - o[i]) / d[i];
                    lo = lo.max(a.min(b));
                    hi = hi.min(a.max(b));
                }
            }
            (lo <= hi).then_some(lo)
        }
        Shape::Sphere { center, radius } => {
            let o = origin - *center;
            let a = delta.length_squared();
            let c = o.length_squared() - radius * radius;
            if c <= 0. {
                return Some(0.);
            }
            let b = o.dot(delta);
            let disc = b * b - a * c;
            if disc < 0. || a < 1e-12 {
                return None;
            }
            let t = (-b - disc.sqrt()) / a;
            (0.0..=1.0).contains(&t).then_some(t)
        }
    }
}
/// A floor found under a point.
pub(super) struct FloorHit {
    pub distance: f32,
    pub normal: Vec3,
    pub support: Option<Support>,
    pub velocity: Vec3,
    pub props: SurfaceProps,
}
/// How far to the side the floor query looks again, to catch a seam.
const NUDGE: f32 = 2e-5;
/// Candidates this far around a ray's bounds include every one a nudged ray could meet.
const NEAR: f32 = 3e-5;
/// The outward normal of a box or a sphere at a point of its surface.
fn outward(shape: &Shape, point: Vec3) -> Vec3 {
    match shape {
        Shape::Box {
            center,
            half,
            rotation,
        } => {
            let local = rotation.conjugate() * (point - *center) / *half;
            let axis = local.abs().max_position();
            let mut face = Vec3::ZERO;
            face[axis] = local[axis].signum();
            *rotation * face
        }
        Shape::Sphere { center, .. } => (point - *center).normalize_or_zero(),
        Shape::Triangle { .. } => shape.face_normal(Vec3::ONE).unwrap_or_default(),
    }
}

/// Where a line enters a box or a sphere from outside, from 0 to 1, and the surface's normal there.
pub(super) fn front_hit(shape: &Shape, origin: Vec3, delta: Vec3) -> Option<(f32, Vec3)> {
    let share = hit(shape, origin, delta).filter(|&share| share > 0.0)?;
    Some((share, outward(shape, origin + delta * share)))
}

impl State {
    /// The distance from `point` down to the floor, looking where the source's
    /// `find_floor` does: whole centimetres, rounded toward zero. Returns `reach`
    /// when there is none.
    pub(super) fn source_floor_distance(
        &self,
        c: &CompiledLevel,
        mut point: Vec3,
        reach: f32,
    ) -> f32 {
        if self.up.y > 0.99 {
            point.x = (point.x * 100.0).trunc() / 100.0;
            point.z = (point.z * 100.0).trunc() / 100.0;
        }
        let (mut floor, near, _, _) = self.cast(c, point, -self.up, reach, NEAR);
        if !near {
            // Nothing lies close enough for a nudged ray to meet either.
            return floor;
        }
        // A whole centimetre often lies on a seam between triangles or on an edge,
        // where rounding can miss both sides.
        for (x, z) in [(1.0, 0.7), (-0.7, 1.0), (-1.0, -0.7), (0.7, -1.0)] {
            if floor < reach {
                break;
            }
            let nudged = point + Vec3::new(x, 0.0, z) * NUDGE;
            floor = self.ray_distance(c, nudged, -self.up, reach);
        }
        floor
    }
    /// Whether the floor under `point`, within `reach`, burns.
    pub(super) fn floor_burns(&self, c: &CompiledLevel, mut point: Vec3, reach: f32) -> bool {
        if self.up.y > 0.99 {
            point.x = (point.x * 100.0).trunc() / 100.0;
            point.z = (point.z * 100.0).trunc() / 100.0;
        }
        for (x, z) in [
            (0.0, 0.0),
            (1.0, 0.7),
            (-0.7, 1.0),
            (-1.0, -0.7),
            (0.7, -1.0),
        ] {
            let nudged = point + Vec3::new(x, 0.0, z) * NUDGE;
            let (floor, _, burns, _) = self.cast(c, nudged, -self.up, reach, 0.0);
            if floor < reach {
                return burns;
            }
        }
        false
    }
    /// Horizontal wind of the floor directly below `point`, within `reach`.
    pub(super) fn floor_wind(&self, c: &CompiledLevel, mut point: Vec3, reach: f32) -> Vec3 {
        if self.up.y > 0.99 {
            point.x = (point.x * 100.0).trunc() / 100.0;
            point.z = (point.z * 100.0).trunc() / 100.0;
        }
        for (x, z) in [
            (0.0, 0.0),
            (1.0, 0.7),
            (-0.7, 1.0),
            (-1.0, -0.7),
            (0.7, -1.0),
        ] {
            let nudged = point + Vec3::new(x, 0.0, z) * NUDGE;
            let (floor, _, _, wind) = self.cast(c, nudged, -self.up, reach, 0.0);
            if floor < reach {
                return wind;
            }
        }
        Vec3::ZERO
    }
    /// Presentation-only camera probes. All three rays use the current moving
    /// collision poses. Never feed presentation state back into the integrator.
    pub(super) fn chase_frame(&self, c: &CompiledLevel) -> (Vec3, Vec3, Vec3, bool) {
        let up = self.up.normalize_or(Vec3::Y);
        let tangent = |v: Vec3| v - up * v.dot(up);
        let facing = tangent(self.facing).normalize_or(super::tangent(up).1);
        let side = up.cross(facing);
        let speed = tangent(self.velocity).length().min(24.0);
        let height = if self.riding_yoshi {
            1.15
        } else {
            self.body_radius() + 0.35
        };
        let anchor = self.position
            + up * (self.ray_distance(c, self.position, up, height + 0.12) - 0.12).max(0.0);
        let arm = if let Some(lens) = c.level.game_visuals.as_ref().and_then(|v| v.camera) {
            (up * lens.pitch.sin() - facing * lens.pitch.cos()) * lens.distance
        } else {
            up * (3.0 + speed * 0.04) - facing * (7.0 + speed * 0.13)
        };
        let length = arm.length();
        let mut clearance = length;
        for offset in [-0.22, 0.0, 0.22] {
            clearance = clearance.min(self.ray_distance(c, anchor + side * offset, arm, length));
        }
        let blocked = clearance < length;
        let dist = if blocked {
            (clearance - 0.25).max(0.05)
        } else {
            length
        };
        let eye = anchor + arm.normalize() * dist;
        (
            anchor,
            eye,
            anchor + facing * (0.45 + speed * 0.055),
            blocked,
        )
    }
    pub(super) fn chase_camera(&self, c: &CompiledLevel) -> serde_json::Value {
        let (anchor, eye, target, blocked) = self.chase_frame(c);
        let up = self.up.normalize_or(Vec3::Y);
        let ground = self.ray_distance(c, self.position, -up, 6.0);
        serde_json::json!({
            "anchor": anchor, "eye":eye, "target":target, "blocked":blocked,
            "fov":c.level.game_visuals.as_ref().and_then(|v|v.camera).map(|l|l.fov),
            "ground_distance": ground,
            "ground_normal": if self.grounded {self.floor_normal} else {up},
        })
    }
    /// Geometric distance, ignoring player-specific pass-through material rules.
    pub(super) fn ray_distance(
        &self,
        c: &CompiledLevel,
        origin: Vec3,
        direction: Vec3,
        range: f32,
    ) -> f32 {
        self.cast(c, origin, direction, range, 0.0).0
    }
    /// The geometric distance, whether any shape was tested within `margin` of the
    /// ray's bounds, whether the nearest one burns, and its horizontal wind vector.
    fn cast(
        &self,
        c: &CompiledLevel,
        origin: Vec3,
        direction: Vec3,
        range: f32,
        margin: f32,
    ) -> (f32, bool, bool, Vec3) {
        let delta = direction.normalize_or_zero() * range;
        let mut nearest = 1.0_f32;
        let mut near = false;
        let mut burns = false;
        let mut wind = Vec3::ZERO;
        self.cast_shapes(c, origin, delta, margin, |shape, o, d, _| {
            near = true;
            if let Some(t) = hit(shape, o, d) {
                if t <= nearest {
                    nearest = t;
                    if let Shape::Triangle { props, .. } = shape {
                        burns = props.burning;
                        wind = props.wind;
                    } else {
                        burns = false;
                        wind = Vec3::ZERO;
                    }
                }
            }
        });
        (nearest * range, near, burns, wind)
    }
    /// What the first surface below a place does to him: 1 if it hurts, -1 if it kills or there is none, 0 if it is safe.
    pub(super) fn floor_danger(&self, c: &CompiledLevel, origin: Vec3, range: f32) -> f32 {
        let mut nearest = 1.0_f32;
        let mut danger = -1.0;
        self.cast_shapes(c, origin, -self.up * range, 0.0, |shape, o, d, _| {
            if let Some(t) = hit(shape, o, d).filter(|&t| t <= nearest) {
                nearest = t;
                danger = match shape {
                    Shape::Triangle { lethal: true, .. } => -1.0,
                    Shape::Triangle { damage: true, .. } => 1.0,
                    _ => 0.0,
                };
            }
        });
        danger
    }
    /// The floor on the line from `origin` down to `origin - up * range`.
    pub(super) fn floor_hit(
        &self,
        c: &CompiledLevel,
        origin: Vec3,
        range: f32,
    ) -> Option<FloorHit> {
        self.surface_hit(c, origin, -self.up * range)
    }
    /// The first surface on the line from `origin` to `origin + delta`, with the normal of the side
    /// it is met from. With the game's stance the back of a triangle is no surface.
    pub(super) fn surface_hit(
        &self,
        c: &CompiledLevel,
        origin: Vec3,
        delta: Vec3,
    ) -> Option<FloorHit> {
        let range = delta.length();
        let mut nearest = 1.0_f32;
        let mut found = None;
        let one_sided = self.foot_rules.is_some_and(|foot| foot.stance.is_some());
        self.cast_shapes(c, origin, delta, 0.0, |shape, o, d, place| {
            let Some(t) = hit(shape, o, d).filter(|&t| t <= nearest) else {
                return;
            };
            let (rotation, scale, support) = place;
            let point = o + d * t;
            let (normal, props, surface) = match shape {
                Shape::Triangle {
                    props,
                    surface_velocity,
                    ..
                } => (
                    shape.face_normal(scale).unwrap_or(self.up),
                    *props,
                    *surface_velocity,
                ),
                _ => (outward(shape, point), Default::default(), Vec3::ZERO),
            };
            let mut normal = rotation * normal;
            if normal.dot(delta) > 0.0 {
                // The game's rays pass through a face from behind (KCHitArrow).
                if one_sided && matches!(shape, Shape::Triangle { .. }) {
                    return;
                }
                normal = -normal;
            }
            let surface = match support {
                Some(Support::Mesh(j)) => self.mesh_surface_velocity(c, j),
                _ => surface,
            };
            nearest = t;
            found = Some(FloorHit {
                distance: t * range,
                normal,
                support,
                velocity: surface,
                props,
            });
        });
        found
    }
    /// Every shape within `reach` of a point, with the point in the shape's own frame.
    pub(super) fn near_shapes(
        &self,
        c: &CompiledLevel,
        point: Vec3,
        reach: f32,
        mut test: impl FnMut(&Shape, Vec3, (Quat, Vec3, Option<Support>)),
    ) {
        self.cast_shapes(c, point, Vec3::ZERO, reach, |shape, o, _, place| {
            test(shape, o, place)
        });
    }
    /// Every solid near a ray, with the ray in the shape's frame and that frame's
    /// rotation, scale and support.
    #[inline(always)]
    pub(super) fn cast_shapes(
        &self,
        c: &CompiledLevel,
        origin: Vec3,
        delta: Vec3,
        margin: f32,
        mut test: impl FnMut(&Shape, Vec3, Vec3, (Quat, Vec3, Option<Support>)),
    ) {
        let still = (Quat::IDENTITY, Vec3::ONE, None);
        let around = |from: Vec3, ray: Vec3, margin: f32| Aabb {
            min: from.min(from + ray) - Vec3::splat(margin),
            max: from.max(from + ray) + Vec3::splat(margin),
        };
        let bounds = around(origin, delta, margin);
        c.bvh.query_near(self.near.as_deref(), bounds, |shape| {
            test(shape, origin, delta, still)
        });
        for (j, &i) in c.moving.iter().enumerate() {
            if bounds.overlaps(c.moving_bounds[j]) {
                test(
                    &Shape::platform(&c.level.platforms[i], self.time * c.time_scale),
                    origin,
                    delta,
                    (Quat::IDENTITY, Vec3::ONE, Some(Support::Platform(i))),
                );
            }
        }
        c.near_collapsing.near(bounds, |j| {
            let m = &c.collapse_meshes[j];
            if !self.collapsed[j]
                && m.require.is_none_or(|s| self.signals[s])
                && m.block.is_none_or(|s| !self.signals[s])
                && bounds.overlaps(m.bounds)
            {
                if let Some(local_bvh) = &m.local_bvh {
                    let (p, q, scale) = self.collapse_pose(c, j);
                    let local = q.conjugate() * (origin - p) / scale;
                    let ray = q.conjugate() * delta / scale;
                    let reach = margin / scale.abs().min_element().max(1e-6);
                    let place = (q, scale, Some(Support::Collapse(j)));
                    local_bvh.query(around(local, ray, reach), |shape| {
                        test(shape, local, ray, place)
                    });
                } else {
                    let place = (Quat::IDENTITY, Vec3::ONE, Some(Support::Collapse(j)));
                    m.bvh
                        .query(bounds, |shape| test(shape, origin, delta, place));
                }
            }
        });
        c.near_moving.near(bounds, |j| {
            let m = &c.moving_meshes[j];
            if !bounds.overlaps(m.bounds) || !self.mesh_solid(c, j) {
                return;
            }
            let (p, q) = self.mesh_pose(c, j);
            let scale = self.mesh_scale(c, j);
            let local = (q.conjugate() * (origin - p)) / scale;
            let ray = (q.conjugate() * delta) / scale;
            let reach = margin / scale.abs().min_element().max(1e-6);
            let place = (q, scale, Some(Support::Mesh(j)));
            m.local_bvh.query(around(local, ray, reach), |shape| {
                test(shape, local, ray, place)
            });
        });
        if delta.dot(self.up) <= 0.0 {
            for cloud in &self.cloud_platforms {
                if !cloud.cloud_solid() || (!self.cloud_form && cloud.source.is_none()) {
                    continue;
                }
                test(
                    &Shape::Box {
                        center: cloud.position,
                        half: cloud.size * 0.5,
                        rotation: cloud.rotation,
                    },
                    origin,
                    delta,
                    still,
                );
            }
        }
    }
}
/// Origin and axes of the rays fixed in a character's own frame.
pub(crate) struct BodyFrame {
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
}
impl State {
    /// The arithmetic follows `body_rays` in Python step by step, so both give the same
    /// rays from the same state.
    pub(crate) fn body_frame(&self) -> BodyFrame {
        // The observation holds position / 50, and Python multiplies it back.
        let origin = self.position / 50.0 * 50.0;
        let up = self.up / self.up.length();
        let mut forward = self.facing - up * self.facing.dot(up);
        if forward.length() < 1e-6 {
            let a = up.abs();
            let axis = if a.x <= a.y && a.x <= a.z {
                Vec3::X
            } else if a.y <= a.z {
                Vec3::Y
            } else {
                Vec3::Z
            };
            forward = axis - up * axis.dot(up);
        }
        let forward = forward / forward.length();
        BodyFrame {
            origin,
            right: up.cross(forward),
            up,
            forward,
        }
    }
    /// The distance along a unit `local` right/up/facing direction.
    pub(crate) fn body_ray(
        &self,
        c: &CompiledLevel,
        frame: &BodyFrame,
        local: Vec3,
        range: f32,
    ) -> f32 {
        let world = frame.right * local.x + frame.up * local.y + frame.forward * local.z;
        self.ray_distance(c, frame.origin, world, range)
    }
}
impl Batch {
    /// Inputs are world-space (origin xyz, direction xyz), six floats per ray.
    pub fn ray_distances(
        &self,
        rays: &[f32],
        count: usize,
        range: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        if count == 0 || count > 1024 || !range.is_finite() || range <= 0. || range > 10000. {
            return Err("Use 1..1024 rays per environment and a finite range in (0,10000]".into());
        }
        let total = self
            .states
            .len()
            .checked_mul(count)
            .ok_or("Ray count overflow")?;
        if out.len() != total || rays.len() != total * 6 || total > 4_194_304 {
            return Err("Ray buffers do not match the bounded batch shape".into());
        }
        if rays.as_chunks::<6>().0.iter().any(|r| {
            r.iter().any(|x| !x.is_finite())
                || !Vec3::from_slice(&r[3..]).length_squared().is_finite()
                || Vec3::from_slice(&r[3..]).length_squared() < 1e-12
        }) {
            return Err("Ray origins/directions must be finite and directions nonzero".into());
        }
        self.states
            .par_iter()
            .zip(rays.par_chunks(count * 6))
            .zip(out.par_chunks_mut(count))
            .for_each(|((state, input), output)| {
                for (ray, result) in input.as_chunks::<6>().0.iter().zip(output) {
                    *result = state.ray_distance(
                        &self.compiled,
                        Vec3::from_slice(ray),
                        Vec3::from_slice(&ray[3..]),
                        range,
                    );
                }
            });
        Ok(())
    }
    /// [`Batch::ray_distances`] for directions fixed in each environment's own
    /// right/up/facing frame, cast from its position. `directions` holds xyz triples.
    /// The arithmetic follows `body_rays` in Python step by step, so both give the same
    /// rays from the same state.
    pub fn body_ray_distances(
        &self,
        directions: &[f32],
        range: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let count = directions.len() / 3;
        if count == 0 || count > 1024 || !range.is_finite() || range <= 0. || range > 10000. {
            return Err("Use 1..1024 rays per environment and a finite range in (0,10000]".into());
        }
        let total = self
            .states
            .len()
            .checked_mul(count)
            .ok_or("Ray count overflow")?;
        if directions.len() != count * 3 || out.len() != total || total > 4_194_304 {
            return Err("Ray buffers do not match the bounded batch shape".into());
        }
        let mut local = Vec::with_capacity(count);
        for d in directions.as_chunks::<3>().0 {
            let d = Vec3::from_array(*d);
            let length = d.length();
            if !d.is_finite() || !length.is_finite() || length < 1e-6 {
                return Err("Directions must be finite with nonzero lengths".into());
            }
            local.push(d / length);
        }
        let framed = |s: &State| {
            s.position.is_finite()
                && s.facing.is_finite()
                && s.up.length().is_finite()
                && s.up.length() >= 1e-6
        };
        if !self.states.iter().all(framed) {
            return Err("Position, facing and local up must be finite".into());
        }
        self.states
            .par_iter()
            .zip(out.par_chunks_mut(count))
            .for_each(|(state, output)| {
                let frame = state.body_frame();
                for (d, result) in local.iter().zip(output) {
                    *result = state.body_ray(&self.compiled, &frame, *d, range);
                }
            });
        Ok(())
    }
}
