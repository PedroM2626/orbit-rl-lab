//! The source's wall test. `find_wall_collisions` pushes the point some height above the
//! feet horizontally out of every upright surface within a radius of it, which the walk
//! and its flights use in place of the sphere's own contacts with walls.
use super::{CompiledLevel, State};
use crate::collision::{Aabb, Shape};
use glam::{Quat, Vec3};

/// Surfaces this close to vertical are walls: the source's limit on `normal.y`.
pub(super) const WALL_NORMAL: f32 = 0.01;
/// The source gives each triangle 5 units of height beyond its vertices.
const HEIGHT_MARGIN: f32 = 0.05;

#[derive(Clone, Copy)]
pub(super) struct WallContact {
    pub normal: Vec3,
    pub lethal: bool,
    pub damage: bool,
    pub burning: bool,
}

/// The push out of one wall triangle for a point within `radius` of it, on either side.
fn triangle_push(vertices: [Vec3; 3], point: Vec3, radius: f32) -> Option<(Vec3, f32)> {
    let [a, b, c] = vertices;
    let normal = (b - a).cross(c - a).try_normalize()?;
    if normal.y.abs() > WALL_NORMAL {
        return None;
    }
    let low = a.y.min(b.y).min(c.y) - HEIGHT_MARGIN;
    let high = a.y.max(b.y).max(c.y) + HEIGHT_MARGIN;
    if point.y < low || point.y > high {
        return None;
    }
    let offset = normal.dot(point - a);
    if offset.abs() >= radius {
        return None;
    }
    // The source tests the triangle in the vertical plane it faces most.
    let flat = |v: Vec3| {
        if normal.x.abs() > std::f32::consts::FRAC_1_SQRT_2 {
            (v.z, v.y)
        } else {
            (v.x, v.y)
        }
    };
    let p = flat(point);
    let side = |from: Vec3, to: Vec3| {
        let (from, to) = (flat(from), flat(to));
        (to.0 - from.0) * (p.1 - from.1) - (to.1 - from.1) * (p.0 - from.0)
    };
    let sides = [side(a, b), side(b, c), side(c, a)];
    (sides.iter().all(|&s| s >= 0.0) || sides.iter().all(|&s| s <= 0.0))
        .then_some((normal, radius - offset))
}

/// The pushes out of an upright box's four sides.
fn box_pushes(
    center: Vec3,
    half: Vec3,
    rotation: Quat,
    point: Vec3,
    radius: f32,
    mut found: impl FnMut(Vec3, f32),
) {
    if (rotation * Vec3::Y).y < 1.0 - WALL_NORMAL * WALL_NORMAL {
        return;
    }
    // A side's triangles end at its top, whatever margin the source gives their heights.
    if (point.y - center.y).abs() > half.y {
        return;
    }
    for (axis, other, extent, width) in [
        (Vec3::X, Vec3::Z, half.x, half.z),
        (Vec3::Z, Vec3::X, half.z, half.x),
    ] {
        for sign in [-1.0, 1.0] {
            let normal = rotation * (axis * sign);
            let from = point - center - normal * extent;
            let offset = normal.dot(from);
            if offset.abs() < radius && (rotation * other).dot(from).abs() <= width {
                found(normal, radius - offset);
            }
        }
    }
}

impl State {
    /// Pushes the character out of the walls around the point `height` above his feet.
    /// As in the source, every push is measured from where the point started. Returns
    /// the last wall met.
    pub(super) fn source_walls(
        &mut self,
        c: &CompiledLevel,
        height: f32,
        radius: f32,
        time: f32,
    ) -> Option<WallContact> {
        let point = self.position + Vec3::Y * (height - self.body_radius());
        let bounds = Aabb::sphere(point, radius + HEIGHT_MARGIN);
        let mut total = Vec3::ZERO;
        let mut last = None;
        let mut hit = |normal: Vec3, amount: f32, lethal: bool, damage: bool, burning: bool| {
            let flat = Vec3::new(normal.x, 0.0, normal.z);
            total += flat * amount;
            last = Some(WallContact {
                normal: flat.normalize_or_zero(),
                lethal,
                damage,
                burning,
            });
        };
        let this = &*self;
        let mut test = |shape: &Shape, transform: Option<(Vec3, Quat, Vec3)>| match shape {
            Shape::Triangle {
                vertices,
                lethal,
                damage,
                props,
                ..
            } => {
                if this.ability_passes_surface(*props) {
                    return;
                }
                let vertices = transform.map_or(*vertices, |(p, q, scale)| {
                    vertices.map(|v| p + q * (v * scale))
                });
                if let Some((normal, amount)) = triangle_push(vertices, point, radius) {
                    hit(normal, amount, *lethal, *damage, props.burning);
                }
            }
            Shape::Box {
                center,
                half,
                rotation,
            } => box_pushes(
                *center,
                *half,
                *rotation,
                point,
                radius,
                |normal, amount| hit(normal, amount, false, false, false),
            ),
            Shape::Sphere { .. } => {}
        };
        c.bvh
            .query_near(self.near.as_deref(), bounds, |shape| test(shape, None));
        for (j, &i) in c.moving.iter().enumerate() {
            if bounds.overlaps(c.moving_bounds[j]) {
                test(&Shape::platform(&c.level.platforms[i], time), None);
            }
        }
        // The point and reach in a posed mesh's own coordinates.
        let local = |position: Vec3, rotation: Quat, scale: Vec3| {
            let centre = rotation.conjugate() * (point - position) / scale;
            let reach = (radius + HEIGHT_MARGIN) / scale.abs().min_element().max(1e-6);
            Aabb::sphere(centre, reach)
        };
        c.near_collapsing.near(bounds, |j| {
            let mesh = &c.collapse_meshes[j];
            if this.collapsed[j]
                || !mesh.require.is_none_or(|s| this.signals[s])
                || !mesh.block.is_none_or(|s| !this.signals[s])
                || !bounds.overlaps(mesh.bounds)
            {
                return;
            }
            if let Some(bvh) = &mesh.local_bvh {
                let (position, rotation, scale) = this.collapse_pose(c, j);
                bvh.query(local(position, rotation, scale), |shape| {
                    test(shape, Some((position, rotation, scale)))
                });
            } else {
                mesh.bvh.query(bounds, |shape| test(shape, None));
            }
        });
        c.near_moving.near(bounds, |j| {
            let mesh = &c.moving_meshes[j];
            if !this.mesh_solid(c, j) || !bounds.overlaps(mesh.bounds) {
                return;
            }
            let (position, rotation) = this.mesh_pose(c, j);
            let scale = this.mesh_scale(c, j);
            mesh.local_bvh
                .query(local(position, rotation, scale), |shape| {
                    test(shape, Some((position, rotation, scale)))
                });
        });
        self.position += total;
        last
    }
}
