use crate::level::Platform;
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}
impl Aabb {
    pub fn sphere(center: Vec3, r: f32) -> Self {
        Self {
            min: center - Vec3::splat(r),
            max: center + Vec3::splat(r),
        }
    }
    pub fn union(self, b: Self) -> Self {
        Self {
            min: self.min.min(b.min),
            max: self.max.max(b.max),
        }
    }
    pub fn overlaps(self, b: Self) -> bool {
        self.min.cmple(b.max).all() && self.max.cmpge(b.min).all()
    }
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
}
#[derive(Clone)]
pub enum Shape {
    Box {
        center: Vec3,
        half: Vec3,
        rotation: Quat,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Triangle {
        vertices: [Vec3; 3],
        lethal: bool,
        damage: bool,
        surface_velocity: Vec3,
        props: SurfaceProps,
    },
}
/// What a surface does to a character standing on it (read from the triangle's label).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceProps {
    /// 1: vanish/boo wall, 2: drillable, 4: visible/solid only with Bulb Yoshi.
    pub ability_mask: u8,
    /// Sunshine BG types 0x0005 / 0x8005 cannot enter a wall slide or wall kick.
    pub no_wall_jump: bool,
    /// Multiplies the ground acceleration and the braking (1 = normal, less = slippery).
    pub grip: f32,
    /// Multiplies the top ground speed (shallow quicksand).
    pub slow: f32,
    /// Constant push in m/s^2 while standing on it (horizontal wind).
    pub wind: Vec3,
}
impl Default for SurfaceProps {
    fn default() -> Self {
        Self {
            ability_mask: 0,
            no_wall_jump: false,
            grip: 1.0,
            slow: 1.0,
            wind: Vec3::ZERO,
        }
    }
}
impl SurfaceProps {
    /// Parses an SM64-style surface label such as `SURFACE_ICE` or `SURFACE_HORIZONTAL_WIND@43`
    /// (`@` carries the triangle's force parameter: low byte = push angle in 1/256 turns, high
    /// byte = speed table index). Returns the properties, the constant ground flow in m/s and
    /// whether the surface kills (deep and instant quicksand).
    pub fn from_label(label: &str) -> (Self, Vec3, bool) {
        let (name, parameter) = match label.split_once('@') {
            Some((name, value)) => (name, value.parse::<u32>().unwrap_or(0)),
            None => (label, 0),
        };
        let tokens: Vec<&str> = name.split('_').collect();
        let has = |t: &str| tokens.contains(&t);
        // TBGCheckData::isNoWallJump tests these two full types explicitly.
        // Other high-bit combinations are not inferred from their low bits.
        let mut props = Self {
            no_wall_jump: name
                .strip_prefix("SMS_BG_0x")
                .and_then(|value| u16::from_str_radix(value, 16).ok())
                .is_some_and(|kind| matches!(kind, 0x0005 | 0x8005)),
            ..Self::default()
        };
        if has("VANISH") || has("PHASE") {
            props.ability_mask |= 1;
        }
        if has("DRILLABLE") {
            props.ability_mask |= 2;
        }
        if has("BULB") {
            props.ability_mask |= 4;
        }
        if has("SLIPPERY") && !has("NOT") {
            props.grip = if has("VERY") { 0.12 } else { 0.4 };
        } else if has("ICE") {
            props.grip = 0.12;
        }
        let angle = (parameter & 0xFF) as f32 * std::f32::consts::TAU / 256.0;
        let direction = Vec3::new(angle.sin(), 0.0, angle.cos());
        let index = ((parameter >> 8) & 0xFF) as usize;
        let mut flow = Vec3::ZERO;
        let mut lethal = false;
        if has("QUICKSAND") {
            if has("DEEP") || has("INSTANT") {
                lethal = true;
            } else {
                props.slow = 0.5;
            }
            if has("MOVING") {
                // `sMovingSandSpeeds` in units per frame at 30 frames/s and 100 units per meter.
                let speed = [12.0, 8.0, 4.0, 0.0][index.min(3)] * 0.3;
                flow = direction * speed;
            }
        }
        if has("HORIZONTAL") && has("WIND") {
            // `check_horizontal_wind` adds 1.2 units/frame of slide speed per frame.
            props.wind = direction * 10.8;
        }
        (props, flow, lethal)
    }
}
impl Shape {
    /// Exact sphere contact with a nonuniformly scaled mesh triangle.
    pub(crate) fn scaled_triangle_contact(
        &self,
        pos: Vec3,
        radius: f32,
        scale: Vec3,
    ) -> Option<(Vec3, f32)> {
        if let Self::Triangle {
            vertices,
            lethal,
            damage,
            surface_velocity,
            props,
        } = self
        {
            Self::Triangle {
                vertices: vertices.map(|v| v * scale),
                lethal: *lethal,
                damage: *damage,
                surface_velocity: *surface_velocity,
                props: *props,
            }
            .contact(pos, radius)
        } else {
            self.contact(pos, radius)
        }
    }
    /// A triangle's face normal once scaled.
    pub(crate) fn face_normal(&self, scale: Vec3) -> Option<Vec3> {
        let Self::Triangle { vertices, .. } = self else {
            return None;
        };
        let [a, b, c] = vertices.map(|v| v * scale);
        Some((b - a).cross(c - a).normalize_or_zero())
    }
    pub fn platform(p: &Platform, time: f32) -> Self {
        let (center, rotation) = p.pose(time);
        if p.shape == "sphere" {
            Self::Sphere {
                center,
                radius: p.radius,
            }
        } else {
            Self::Box {
                center,
                half: p.size * 0.5,
                rotation,
            }
        }
    }
    pub fn bounds(&self) -> Aabb {
        match self {
            Self::Sphere { center, radius } => Aabb::sphere(*center, *radius),
            Self::Box {
                center,
                half,
                rotation,
            } => {
                let ext = (*rotation * Vec3::X).abs() * half.x
                    + (*rotation * Vec3::Y).abs() * half.y
                    + (*rotation * Vec3::Z).abs() * half.z;
                Aabb {
                    min: *center - ext,
                    max: *center + ext,
                }
            }
            Self::Triangle { vertices: v, .. } => Aabb {
                min: v[0].min(v[1]).min(v[2]) - Vec3::splat(0.001),
                max: v[0].max(v[1]).max(v[2]) + Vec3::splat(0.001),
            },
        }
    }
    pub fn contact(&self, pos: Vec3, radius: f32) -> Option<(Vec3, f32)> {
        match self {
            Self::Sphere { center, radius: r } => {
                let d = pos - *center;
                let length = d.length();
                (length < radius + r).then(|| {
                    (
                        if length > 1e-7 { d / length } else { Vec3::Y },
                        radius + r - length,
                    )
                })
            }
            Self::Box {
                center,
                half,
                rotation,
            } => {
                let local = rotation.conjugate() * (pos - *center);
                let near = local.clamp(-*half, *half);
                let delta = local - near;
                let d2 = delta.length_squared();
                if d2 >= radius * radius {
                    return None;
                }
                if d2 > 1e-10 {
                    let d = d2.sqrt();
                    Some((*rotation * (delta / d), radius - d))
                } else {
                    let edge = *half - local.abs();
                    let axis = if edge.x < edge.y && edge.x < edge.z {
                        0
                    } else if edge.y < edge.z {
                        1
                    } else {
                        2
                    };
                    let mut normal = Vec3::ZERO;
                    normal[axis] = if local[axis] >= 0.0 { 1.0 } else { -1.0 };
                    Some((*rotation * normal, radius + edge[axis]))
                }
            }
            Self::Triangle { vertices: v, .. } => {
                let closest = closest_triangle(pos, v[0], v[1], v[2]);
                let delta = pos - closest;
                let d2 = delta.length_squared();
                if d2 >= radius * radius {
                    return None;
                }
                let normal = (v[1] - v[0]).cross(v[2] - v[0]).normalize_or_zero();
                if normal.length_squared() < 0.5 {
                    return None;
                }
                let d = d2.sqrt();
                Some((if d > 1e-6 { delta / d } else { normal }, radius - d))
            }
        }
    }
}
fn closest_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// Built once per level/variant, shared read-only across all environments.
pub struct Bvh {
    nodes: Vec<Node>,
    pub shapes: Vec<Shape>,
}
struct Node {
    bounds: Aabb,
    left: usize,
    right: usize,
    shape: Option<usize>,
}
impl Bvh {
    pub fn new(shapes: Vec<Shape>) -> Self {
        let mut out = Self {
            nodes: Vec::with_capacity(shapes.len() * 2),
            shapes,
        };
        let mut ids: Vec<_> = (0..out.shapes.len()).collect();
        if !ids.is_empty() {
            out.build(&mut ids);
        }
        out
    }
    fn build(&mut self, ids: &mut [usize]) -> usize {
        let mut bounds = self.shapes[ids[0]].bounds();
        for &id in &ids[1..] {
            bounds = bounds.union(self.shapes[id].bounds());
        }
        let index = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            left: 0,
            right: 0,
            shape: None,
        });
        if ids.len() == 1 {
            self.nodes[index].shape = Some(ids[0]);
        } else {
            let extent = bounds.max - bounds.min;
            let axis = if extent.x > extent.y && extent.x > extent.z {
                0
            } else if extent.y > extent.z {
                1
            } else {
                2
            };
            ids.sort_unstable_by(|&a, &b| {
                self.shapes[a].bounds().center()[axis]
                    .total_cmp(&self.shapes[b].bounds().center()[axis])
            });
            let middle = ids.len() / 2;
            let (left, right) = ids.split_at_mut(middle);
            self.nodes[index].left = self.build(left);
            self.nodes[index].right = self.build(right);
        }
        index
    }
    pub fn query(&self, bounds: Aabb, mut visit: impl FnMut(&Shape)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0usize; 64];
        let mut count = 1;
        while count > 0 {
            count -= 1;
            let node = &self.nodes[stack[count]];
            if !bounds.overlaps(node.bounds) {
                continue;
            }
            if let Some(i) = node.shape {
                visit(&self.shapes[i]);
            } else {
                stack[count] = node.left;
                stack[count + 1] = node.right;
                count += 2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotated_box_contact() {
        let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let s = Shape::Box {
            center: Vec3::ZERO,
            half: Vec3::new(2.0, 0.25, 2.0),
            rotation: q,
        };
        let up = q * Vec3::Y;
        let (n, d) = s.contact(up * 0.6, 0.45).unwrap();
        assert!(n.dot(up) > 0.999 && (d - 0.1).abs() < 1e-5);
    }
    #[test]
    fn triangle_contact_and_bvh() {
        let tri = Shape::Triangle {
            vertices: [
                Vec3::new(-2.0, 0.0, -2.0),
                Vec3::new(2.0, 0.0, -2.0),
                Vec3::new(0.0, 0.0, 2.0),
            ],
            lethal: false,
            damage: false,
            surface_velocity: Vec3::ZERO,
            props: SurfaceProps::default(),
        };
        assert!(tri.contact(Vec3::Y * 0.4, 0.45).is_some());
        let b = Bvh::new(vec![tri]);
        let mut hits = 0;
        b.query(Aabb::sphere(Vec3::ZERO, 1.0), |_| hits += 1);
        assert_eq!(hits, 1);
    }
}
