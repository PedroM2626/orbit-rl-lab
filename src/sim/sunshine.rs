//! Sunshine controls and water interactions. Player physics remains a reference
//! adapter; emission rates and trigger times can be supplied from disc parameters.
use super::{
    sunshine_dive::SunDive, tangent, CompiledLevel, State, BODY_RADIUS, COLLISION_SKIN, CONTROL_DT,
    WALL_CONTACT_GRACE,
};
use crate::collision::{Aabb, Shape};
use glam::Vec3;

/// How far a walking Mario's sphere is brought down onto a floor that drops away at a crease.
const CREASE_DROP: f32 = 0.15;
/// `checkGroundAtWalking` keeps him on a floor up to a hundred units below (`step_down` levels).
const STEP_DOWN: f32 = 1.0;
/// A walker at an edge is put down only on a floor lower than this under its sphere's rest.
const EDGE_GAP: f32 = 0.01;

/// How far up the slope the second plane ray looks.
const PLANE_STEP: f32 = 0.1;
/// The cosine of the most a seam's edge may tilt a contact: five degrees.
const SEAM_TILT_COS: f32 = 0.996_194_7;

pub(super) fn cylinder_hit(
    origin: Vec3,
    delta: Vec3,
    base: Vec3,
    radius: f32,
    height: f32,
) -> Option<f32> {
    let offset = origin - base;
    let a = delta.x * delta.x + delta.z * delta.z;
    let b = offset.x * delta.x + offset.z * delta.z;
    let c = offset.x * offset.x + offset.z * offset.z - radius * radius;
    let (mut low, mut high) = (0.0_f32, 1.0_f32);
    if a < 1e-10 {
        if c > 0.0 {
            return None;
        }
    } else {
        let discriminant = b * b - a * c;
        if discriminant < 0.0 {
            return None;
        }
        low = low.max((-b - discriminant.sqrt()) / a);
        high = high.min((-b + discriminant.sqrt()) / a);
    }
    if delta.y.abs() < 1e-10 {
        if offset.y < 0.0 || offset.y > height {
            return None;
        }
    } else {
        let first = -offset.y / delta.y;
        let last = (height - offset.y) / delta.y;
        low = low.max(first.min(last));
        high = high.min(first.max(last));
    }
    (low <= high).then_some(low)
}

pub(super) fn ray_hit(shape: &Shape, origin: Vec3, delta: Vec3) -> Option<f32> {
    match shape {
        Shape::Triangle { vertices, .. } => {
            let edge = vertices[1] - vertices[0];
            let other = vertices[2] - vertices[0];
            let cross = delta.cross(other);
            let determinant = edge.dot(cross);
            if determinant.abs() < 1e-8 {
                return None;
            }
            let start = origin - vertices[0];
            let u = start.dot(cross) / determinant;
            if !(0.0..=1.0).contains(&u) {
                return None;
            }
            let q = start.cross(edge);
            let v = delta.dot(q) / determinant;
            if v < 0.0 || u + v > 1.0 {
                return None;
            }
            let t = other.dot(q) / determinant;
            (t > 1e-5 && t <= 1.0).then_some(t)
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
                if d[i].abs() < 1e-8 {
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
            (lo <= hi && lo > 1e-5).then_some(lo)
        }
        Shape::Sphere { center, radius } => {
            let o = origin - *center;
            let a = delta.length_squared();
            let b = o.dot(delta);
            let disc = b * b - a * (o.length_squared() - radius * radius);
            if disc < 0.0 || a < 1e-8 {
                return None;
            }
            let t = (-b - disc.sqrt()) / a;
            (t > 1e-5 && t <= 1.0).then_some(t)
        }
    }
}
impl State {
    pub(super) fn sunshine_controls(&mut self, c: &CompiledLevel, a: &[f32]) {
        self.spraying = false;
        if !c.sunshine {
            return;
        }
        for wet in &mut self.enemy_wet {
            *wet = (*wet - CONTROL_DT).max(0.0);
        }
        if c.level.player_physics.is_some_and(|p| p.sun_body) {
            // The game's own Mario reads the buttons himself.
            return;
        }
        let switching = a.get(6).is_some_and(|x| *x > 0.5);
        if switching
            && !self.nozzle_switch_held
            && c.level.fludd.as_ref().is_some_and(|f| f.switchable)
        {
            self.nozzle = if self.nozzle == "spray" {
                self.secondary_nozzle.clone()
            } else {
                "spray".into()
            };
            self.rocket_charge = 0.0;
            self.fludd_active_time = 0.0;
            self.end_hover();
        }
        self.nozzle_switch_held = switching;
        self.aim_pitch =
            a.get(7).copied().unwrap_or(0.0).clamp(-1.0, 1.0) * std::f32::consts::FRAC_PI_2;
        let dive = a.get(5).is_some_and(|x| *x > 0.5);
        if c.sunshine_dive {
            // `rocketing` does not read the button: a hover that goes on cannot be left for a dive.
            let hovering = !self.grounded && !self.hover_target.is_nan() && a[4] > 0.5;
            if self.in_water {
                self.set_sun_dive(SunDive::None);
            } else if dive && !self.dive_held && !hovering {
                self.sunshine_dive_press(a[0] != 0.0 || a[1] != 0.0);
            }
        } else if dive && !self.dive_held && !self.in_water {
            let planar = self.velocity - self.up * self.velocity.dot(self.up);
            self.velocity = self.facing * planar.length().max(15.0)
                + self.up
                    * if self.grounded {
                        3.0
                    } else {
                        self.velocity.dot(self.up).max(1.0)
                    };
            self.grounded = false;
            self.support = None;
            self.ground_pound = false;
            self.diving = true;
        } else if self.grounded || self.in_water {
            self.diving = false;
        }
        self.dive_held = dive;
        if self.diving && !c.sunshine_dive {
            self.velocity *= 0.99;
        }
    }
    pub(super) fn interact_motion_breakables(&mut self, c: &CompiledLevel, attack: &str) {
        for (j, &i) in c.breakables.iter().enumerate() {
            if !self.broken_breakables[i]
                && (c.level.breakables[i].attack == attack || c.level.breakables[i].attack == "any")
                && c.breakable_shapes[j]
                    .contact(self.position, BODY_RADIUS + 0.05)
                    .is_some()
            {
                self.break_object(c, i);
            }
        }
    }
    /// The plane of the floor under a Mario on a slope, if that is what he stands on, so a
    /// ledge's edge still lets go. Level floors need nothing.
    pub(super) fn sunshine_plane(&self, c: &CompiledLevel, radius: f32) -> Option<Vec3> {
        // Where the level keeps Mario from sliding, slip floors move him as they did before.
        if !c.sunshine_slip && self.floor_slips() {
            return None;
        }
        self.slope_plane(c, radius)
    }
    /// The plane of a sloped floor Mario's sphere rests on.
    pub(super) fn slope_plane(&self, c: &CompiledLevel, radius: f32) -> Option<Vec3> {
        let rise = self.floor_normal.dot(self.up);
        if rise > 0.999_99 {
            return None;
        }
        // A sphere resting on a plane has it this far below its centre, and a little higher
        // a little way up the slope.
        let rest = (radius + COLLISION_SKIN) / rise;
        let uphill = -(self.floor_normal - self.up * rise).normalize_or_zero() * PLANE_STEP;
        let climb = PLANE_STEP * (1.0 - rise * rise).max(0.0).sqrt() / rise;
        let below = |from: Vec3| self.ray_distance(c, from, -self.up, rest + 0.1);
        let centre = below(self.position);
        // The second ray rejects the slight tilt of a contact on the edge between two triangles.
        // Rays onto triangles hundreds of metres wide are good to about a tenth of a millimetre.
        if (centre - rest).abs() < 0.005
            && (below(self.position + uphill) - (centre - climb)).abs() < 5e-4
        {
            return Some(self.floor_normal);
        }
        // On a seam the contact comes tilted by the neighbouring triangle's edge: take the
        // floor under the centre when it all but agrees.
        self.floor_under(c, radius, CREASE_DROP)
            .filter(|&(normal, gap)| {
                gap.abs() < 0.01
                    && normal.dot(self.floor_normal) > SEAM_TILT_COS
                    && normal.dot(self.up) <= 0.999_99
            })
            .map(|(normal, _)| normal)
    }
    /// After a substep's contacts: puts the velocity of a Mario who is on a sloped floor
    /// along it, at the level speed `speed` shortened by the slope, as `walkProcess` moves
    /// him, and keeps a walker on a floor that has just turned downwards.
    pub(super) fn sunshine_walk(
        &mut self,
        c: &CompiledLevel,
        radius: f32,
        mut speed: Vec3,
        walked: bool,
        along_slope: bool,
    ) {
        if self.diving && self.sun_dive != SunDive::Slide
            || self.ground_pound
            || self.pole.is_some()
        {
            return;
        }
        // A sphere rising off a step it is climbing is left alone.
        let reach = if c.sunshine_step_down && (along_slope || self.velocity.dot(self.up) <= 1e-3) {
            STEP_DOWN
        } else {
            CREASE_DROP
        };
        let known = if walked && self.grounded && reach > CREASE_DROP {
            self.sunshine_leave_edge(c, radius, speed)
        } else {
            None
        };
        if !self.grounded {
            if !walked {
                return;
            }
            let Some((normal, gap)) = self.floor_under(c, radius, reach) else {
                return;
            };
            // Just past a crease the sphere is already below its rest on the new floor.
            self.position -= self.up * gap.max(0.0);
            self.floor_normal = normal;
            self.grounded = true;
            self.coyote = 0.10;
        }
        let mut bounced = false;
        if self.wall_timer == WALL_CONTACT_GRACE {
            if self.sun_slide.is_some() {
                (speed, bounced) = self.sunshine_slide_wall(c, speed);
            }
            let into = speed.dot(self.wall_normal).min(0.0);
            speed -= self.wall_normal * into;
        }
        let floor = self.floor_normal;
        let rise = floor.dot(self.up);
        if rise > 0.999_99 {
            // Back on the level: the speed is whole again.
            if along_slope || bounced {
                self.velocity = speed - self.up * speed.dot(self.up);
            }
        } else if let Some(floor) = known.unwrap_or_else(|| self.sunshine_plane(c, radius)) {
            self.floor_normal = floor;
            self.velocity = speed * floor.dot(self.up) - self.up * speed.dot(floor);
            self.slope_walk = Some(floor);
        }
    }
    /// A walker whose sphere still rests on the edge it is walking off, with the floor already
    /// lower under its centre, is put down on that floor as the source puts its feet. Gives
    /// back `sunshine_plane` where it was read and still holds, so it is not read twice.
    fn sunshine_leave_edge(
        &mut self,
        c: &CompiledLevel,
        radius: f32,
        speed: Vec3,
    ) -> Option<Option<Vec3>> {
        let tilt = self.floor_normal - self.up * self.floor_normal.dot(self.up);
        // An edge behind leans the contact the way he goes; a step ahead leans it back.
        if tilt.dot(speed) <= 0.0 {
            return None;
        }
        let plane = self.sunshine_plane(c, radius);
        // A floor within a centimetre of the sphere's rest under its centre cannot lie lower, as
        // a slope only raises the rest: one ray settles most contacts on all but level ground.
        let near = radius + COLLISION_SKIN + EDGE_GAP;
        if plane.is_none() && self.ray_distance(c, self.position, -self.up, near) >= near {
            if let Some((normal, gap)) = self.floor_under(c, radius, STEP_DOWN) {
                if gap > EDGE_GAP {
                    self.position -= self.up * gap;
                    self.floor_normal = normal;
                    return None;
                }
            }
        }
        Some(plane)
    }
    /// A floor a short way below a sphere that has just lost contact: its normal, and how far
    /// down the sphere comes to rest on it.
    pub(super) fn floor_under(
        &self,
        c: &CompiledLevel,
        radius: f32,
        drop: f32,
    ) -> Option<(Vec3, f32)> {
        let reach = radius * 2.0 + drop;
        let (x, z) = tangent(self.up);
        let below = |offset: Vec3| {
            let distance = self.ray_distance(c, self.position + offset, -self.up, reach);
            (distance < reach).then_some(distance)
        };
        let centre = below(Vec3::ZERO)?;
        let slope_x = (centre - below(x * PLANE_STEP)?) / PLANE_STEP;
        let slope_z = (centre - below(z * PLANE_STEP)?) / PLANE_STEP;
        let normal = (self.up - x * slope_x - z * slope_z).normalize();
        let rise = normal.dot(self.up);
        if rise <= 0.55 {
            return None;
        }
        let gap = centre - (radius + COLLISION_SKIN) / rise;
        (-CREASE_DROP..=drop)
            .contains(&gap)
            .then_some((normal, gap))
    }
    /// Leaving a hover in the air spends it until the next landing.
    pub(super) fn end_hover(&mut self) {
        if !self.hover_target.is_nan() {
            self.hover_spent |= !self.grounded;
            self.hover_target = f32::NAN;
        }
    }

    pub(super) fn interact_stomp_breakables(&mut self, c: &CompiledLevel) {
        for (j, &i) in c.breakables.iter().enumerate() {
            let b = &c.level.breakables[i];
            // A downward trample from the upper half of the receive sensor.
            // Nozzle boxes exclude the head-slide attack in the original code.
            if b.attack == "stomp"
                && !self.broken_breakables[i]
                && (self.position - b.position).dot(self.up) >= 0.0
                && c.breakable_shapes[j]
                    .contact(self.position, BODY_RADIUS)
                    .is_some()
            {
                self.break_object(c, i);
            }
        }
    }
    /// Compute the FLUDD spray segment (`spray_origin`, `spray_end`) clipped against static,
    /// collapsing, and moving geometry, returning `(origin, delta, hit_fraction)`.
    pub(super) fn update_spray_ray(&mut self, c: &CompiledLevel) -> (Vec3, Vec3, f32) {
        let length = c.level.fludd.as_ref().map_or(0.0, |f| f.spray_range);
        let origin = self.position + self.up * 0.2;
        let delta = (self.facing * self.aim_pitch.cos() + self.up * self.aim_pitch.sin()) * length;
        let bounds = Aabb {
            min: origin.min(origin + delta),
            max: origin.max(origin + delta),
        };
        let mut fraction = 1.0_f32;
        c.bvh.query(bounds, |shape| {
            if let Some(t) = ray_hit(shape, origin, delta) {
                fraction = fraction.min(t);
            }
        });
        for (j, m) in c.collapse_meshes.iter().enumerate() {
            if !self.collapsed[j]
                && m.require.is_none_or(|s| self.signals[s])
                && m.block.is_none_or(|s| !self.signals[s])
            {
                m.bvh.query(bounds, |shape| {
                    if let Some(t) = ray_hit(shape, origin, delta) {
                        fraction = fraction.min(t);
                    }
                });
            }
        }
        for (j, m) in c.moving_meshes.iter().enumerate() {
            if !self.mesh_solid(c, j) || !bounds.overlaps(m.bounds) {
                continue;
            }
            let (p, q) = self.mesh_pose(c, j);
            let scale = self.mesh_scale(c, j);
            let local = (q.conjugate() * (origin - p)) / scale;
            let ray = (q.conjugate() * delta) / scale;
            let box_ = Aabb {
                min: local.min(local + ray),
                max: local.max(local + ray),
            };
            m.local_bvh.query(box_, |shape| {
                if let Some(t) = ray_hit(shape, local, ray) {
                    fraction = fraction.min(t);
                }
            });
        }
        for &i in &c.moving {
            if let Some(t) = ray_hit(
                &Shape::platform(&c.level.platforms[i], self.time * c.time_scale),
                origin,
                delta,
            ) {
                fraction = fraction.min(t);
            }
        }
        self.spray_origin = origin;
        self.spray_end = origin + delta * fraction;
        (origin, delta, fraction)
    }

    pub(super) fn spray_water(&mut self, c: &CompiledLevel) {
        if !self.spraying {
            return;
        }
        let (origin, delta, fraction) = self.update_spray_ray(c);
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let Some(spec) = c.level.meshes[moving.mesh]
                .motion
                .as_ref()
                .and_then(|m| m.ride_cloud.as_ref())
            else {
                continue;
            };
            let cloud = &mut self.mesh_dyn[j].ride_cloud;
            if cylinder_hit(
                origin,
                delta,
                cloud.position,
                spec.water_radius * cloud.scale,
                50.0 * spec.unit_scale,
            )
            .is_some_and(|t| t <= fraction + 1e-4)
            {
                cloud.touch_water();
            }
        }
        for &i in &c.enemies {
            if self.enemy_health[i] == 0 {
                continue;
            }
            let enemy = &c.level.enemies[i];
            if matches!(enemy.kind.as_str(), "thwomp" | "boss")
                && !enemy
                    .galaxy_ai
                    .as_ref()
                    .is_some_and(|ai| ai.behavior == "manta")
            {
                continue;
            }
            let p = self.enemy_position(c, i, self.time * c.time_scale);
            let t =
                ((p - origin).dot(delta) / delta.length_squared().max(1e-8)).clamp(0.0, fraction);
            if p.distance_squared(origin + delta * t) < (enemy.radius + 0.25).powi(2) {
                self.enemy_wet[i] = 2.0;
            }
        }
        for (j, &i) in c.breakables.iter().enumerate() {
            if !self.broken_breakables[i]
                && c.level.breakables[i].attack == "water"
                && ray_hit(&c.breakable_shapes[j], origin, delta)
                    .is_some_and(|t| t <= fraction + 1e-4)
            {
                self.break_object(c, i);
            }
        }
    }
}
