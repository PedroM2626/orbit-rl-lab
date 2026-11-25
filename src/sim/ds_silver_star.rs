//! Nominal dry kind-1 daStar_c bounce at 30 Hz. The vertical integrator and
//! pickup timer follow the pinned DS methods (tools/sm64ds_silver_star.py).
//! Sphere contacts, horizontal float directions and below-level recovery use
//! this simulator's geometry; this is not a port of the original hit sensors,
//! CLPS branches, water, markers, Yoshi, collection animation or save state.
use super::{CompiledLevel, State};
use crate::{
    collision::{Aabb, Shape},
    level::{Collectible, Level},
};
use glam::{Quat, Vec3};

fn recognized(level: &Level, item: &Collectible) -> bool {
    level.physics_profile == "mario64_ds"
        && item.kind == "star"
        && item.source.as_ref().is_some_and(|source| {
            source.get("silver_star").and_then(|x| x.as_bool()) == Some(true)
                && source
                    .get("param")
                    .and_then(|x| x.as_u64())
                    .is_some_and(|param| (param >> 4) & 15 == 1)
        })
}

fn unit_scale(level: &Level) -> f32 {
    match level
        .metadata
        .get("metadata")
        .and_then(|value| value.get("scale"))
    {
        None => 0.01,
        Some(value) => value.as_f64().unwrap_or(f64::NAN) as f32 / 1000.0,
    }
}

pub(super) fn validate_scale(level: &Level) -> Result<(), String> {
    if level
        .collectibles
        .iter()
        .any(|item| recognized(level, item))
    {
        let unit = unit_scale(level);
        if !unit.is_finite() || !(1e-6..=1.0).contains(&unit) {
            return Err("DS Silver Star import scale must be between 0.001 and 1000".into());
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct SilverStar {
    home: Vec3,
    fixed: [i64; 3],
    unit: f32,
    pub speed_y: i32,
    horizontal: i32,
    direction: Vec3,
    timer: u8,
    pub pickup_ready: bool,
    grounded: bool,
    reference_resets: u32,
}

impl SilverStar {
    pub fn from_item(level: &Level, item: &Collectible) -> Option<Self> {
        if !recognized(level, item) {
            return None;
        }
        let mut star = Self {
            home: item.position,
            fixed: [0; 3],
            unit: unit_scale(level),
            speed_y: 0x20000,
            horizontal: 0,
            direction: Vec3::Z,
            timer: 15,
            pickup_ready: false,
            grounded: false,
            reference_resets: 0,
        };
        star.set_position(item.position);
        Some(star)
    }

    pub fn position(&self) -> Vec3 {
        Vec3::from_array(
            self.fixed
                .map(|n| (n as f64 * f64::from(self.unit) / 4096.0) as f32),
        )
    }

    fn set_position(&mut self, position: Vec3) {
        self.fixed = position
            .to_array()
            .map(|n| (f64::from(n) / f64::from(self.unit) * 4096.0).round() as i64);
    }

    fn recover(&mut self) {
        // Explicit reference fallback, not the original marker-dependent
        // ReturnToHome (which can destroy an actor without a marker).
        self.set_position(self.home);
        self.speed_y = 0x20000;
        self.timer = 15;
        self.pickup_ready = false;
        self.grounded = false;
        self.reference_resets += 1;
    }

    fn advance(&mut self, position: Vec3, ground: bool, player: Vec3) {
        // Geometry corrections cross the float boundary. Free flight must keep
        // its integer accumulator, including high in the imported tower.
        if position != self.position() {
            self.set_position(position);
        }
        if ground {
            self.speed_y = 0x17000;
            if !self.grounded {
                self.horizontal = 0xc000;
                let delta = player - position;
                let away = delta.length() < 1200.0 * self.unit;
                let toward = Vec3::new(delta.x, 0.0, delta.z).normalize_or_zero();
                if toward != Vec3::ZERO {
                    // Nominal ordinary flat-floor, single-player branch.
                    self.direction = if away { -toward } else { toward };
                }
            }
        }
        self.grounded = ground;
        // StateBounce tests the old timer before decrementing: frame 16 is
        // the first eligible update, including after a reference recovery.
        self.pickup_ready = self.timer == 0;
        self.timer = self.timer.saturating_sub(1);
        self.speed_y = (self.speed_y - 0x1600).max(-0x20000);
        self.fixed[1] += i64::from(self.speed_y);
        self.fixed[0] += (self.direction.x * self.horizontal as f32).round() as i64;
        self.fixed[2] += (self.direction.z * self.horizontal as f32).round() as i64;
    }

    pub fn diagnostics(&self, collected: bool) -> serde_json::Value {
        serde_json::json!({"position_fixed": self.fixed, "speed_y_fixed": self.speed_y,
            "horizontal_speed_fixed": self.horizontal, "pickup_timer": self.timer,
            "pickup_ready": self.pickup_ready, "grounded": self.grounded,
            "reference_resets": self.reference_resets, "collected": collected})
    }
}

impl State {
    pub(super) fn advance_ds_silver_stars(&mut self, c: &CompiledLevel) {
        for &i in &c.ds_silver_stars {
            let Some(mut star) = self.ds_silver_stars[i] else {
                continue;
            };
            if self.collected[i] || !self.collectible_spawned[i] {
                continue;
            }
            let mut position = star.position();
            if position.y < c.level.bounds.min.y
                || position.abs().max_element() > 80000.0 * star.unit
            {
                star.recover();
                position = star.position();
            }
            let radius = 80.0 * star.unit;
            let initial_position = position;
            let broad = Aabb::sphere(position, radius + 0.6);
            let mut ground = false;
            let mut dangerous = false;
            let mut contact = |shape: &Shape, p: Vec3, q: Quat, scale: Vec3| {
                let local = q.conjugate() * (position - p);
                let hit = if scale == Vec3::ONE {
                    shape.contact(local, radius)
                } else {
                    shape.scaled_triangle_contact(local, radius, scale)
                };
                let Some((normal, depth)) = hit else {
                    return;
                };
                let normal = q * normal;
                if normal.y > 0.5 {
                    if star.speed_y > 0 {
                        return;
                    }
                    ground = true;
                    dangerous |= matches!(shape, Shape::Triangle { lethal: true, .. });
                } else if normal.y < -0.5 {
                    star.speed_y = star.speed_y.min(0);
                } else {
                    let wall = Vec3::new(normal.x, 0.0, normal.z).normalize_or_zero();
                    let dot = star.direction.dot(wall);
                    if dot < 0.0 {
                        star.direction -= wall * (2.0 * dot);
                    }
                }
                position += normal * depth;
            };
            c.bvh.query(broad, |shape| {
                contact(shape, Vec3::ZERO, Quat::IDENTITY, Vec3::ONE)
            });
            for (j, &index) in c.moving.iter().enumerate() {
                if broad.overlaps(c.moving_bounds[j]) {
                    contact(
                        &Shape::platform(&c.level.platforms[index], self.time * c.time_scale),
                        Vec3::ZERO,
                        Quat::IDENTITY,
                        Vec3::ONE,
                    );
                }
            }
            for (j, mesh) in c.collapse_meshes.iter().enumerate() {
                if self.collapsed[j]
                    || mesh.require.is_some_and(|s| !self.signals[s])
                    || mesh.block.is_some_and(|s| self.signals[s])
                    || !broad.overlaps(mesh.bounds)
                {
                    continue;
                }
                if let Some(bvh) = &mesh.local_bvh {
                    let (p, q, scale) = self.collapse_pose(c, j);
                    let local = q.conjugate() * (initial_position - p) / scale;
                    bvh.query(
                        Aabb::sphere(local, (radius + 0.6) / scale.min_element()),
                        |shape| contact(shape, p, q, scale),
                    );
                } else {
                    mesh.bvh.query(broad, |shape| {
                        contact(shape, Vec3::ZERO, Quat::IDENTITY, Vec3::ONE)
                    });
                }
            }
            for (j, mesh) in c.moving_meshes.iter().enumerate() {
                if !self.mesh_solid(c, j) || !broad.overlaps(mesh.bounds) {
                    continue;
                }
                let (p, q) = self.mesh_pose(c, j);
                let scale = self.mesh_scale(c, j);
                let local = q.conjugate() * (initial_position - p) / scale;
                mesh.local_bvh.query(
                    Aabb::sphere(local, (radius + 0.6) / scale.min_element()),
                    |shape| contact(shape, p, q, scale),
                );
            }
            if dangerous {
                star.recover();
                position = star.position();
                ground = false;
            }
            star.advance(position, ground, self.position);
            self.collectible_positions[i] = star.position();
            self.ds_silver_stars[i] = Some(star);
        }
    }
}
