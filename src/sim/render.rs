//! Batched native camera images, built directly from the compiled level and each state.
//!
//! The Python `PixelRenderer` reads a JSON snapshot and prepares triangles in Python for every frame; this module
//! does the same work in Rust for a whole batch at once (in parallel), with the static geometry prepared once.
//! The camera, colors, culling and fog follow `python/mario_rl/pixels.py` so that both backends draw the same
//! scene; the image of a frame is written straight into the caller's buffer.
use super::{active, CompiledLevel, State};
#[path = "render_detail.rs"]
mod detail;
use crate::collision::Shape;
use crate::raster;
use glam::Vec3;
use rayon::prelude::*;

const LIGHT: Vec3 = Vec3::new(0.35, 0.8, 0.45);
const MESH: Vec3 = Vec3::new(0.55, 0.76, 0.5);
const MOVING: Vec3 = Vec3::new(0.4, 0.58, 0.92);
const DANGER: Vec3 = Vec3::new(0.9, 0.3, 0.2);
const PLATFORM: Vec3 = Vec3::new(0.62, 0.64, 0.7);
const HAZARD: Vec3 = Vec3::new(0.95, 0.35, 0.15);
const POLE: Vec3 = Vec3::new(0.85, 0.82, 0.7);
const HEART: Vec3 = Vec3::new(1.0, 0.45, 0.65);
const ENEMY: Vec3 = Vec3::new(0.75, 0.25, 0.25);
const PLAYER: Vec3 = Vec3::new(0.9, 0.25, 0.2);
const CLOUD: Vec3 = Vec3::new(0.95, 0.95, 0.98);
const CLONE: Vec3 = Vec3::new(0.35, 0.2, 0.45);

/// Camera and image settings shared by every environment of a batch.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub width: usize,
    pub height: usize,
    /// Vertical field of view in degrees.
    pub fov: f32,
    /// Chase distance behind the character and height above it (meters).
    pub distance: f32,
    pub lift: f32,
    /// Fog end and culling distance (meters).
    pub far: f32,
    /// 1 = grayscale, 3 = RGB.
    pub channels: usize,
    /// Eye, target and up of a camera placed by the caller, for videos; `None` = the chase camera.
    pub pose: Option<[Vec3; 3]>,
}
impl Camera {
    pub fn validate(&self) -> Result<(), String> {
        let finite = [self.fov, self.distance, self.lift, self.far]
            .iter()
            .all(|v| v.is_finite());
        let placed = self.pose.is_none_or(|[eye, target, up]| {
            let forward = target - eye;
            forward.is_finite() && up.is_finite() && forward.cross(up).length_squared() > 1e-8
        });
        if !placed {
            return Err("invalid camera pose: eye, target and up must span a view".into());
        }
        if !finite
            || self.width == 0
            || self.height == 0
            || self.width > 1024
            || self.height > 1024
            || !(1.0..179.0).contains(&self.fov)
            || self.far <= 1.0
            || !matches!(self.channels, 1 | 3)
        {
            return Err(
                "invalid camera: sizes 1-1024, fov 1-179 degrees, far > 1 m, 1 or 3 channels"
                    .into(),
            );
        }
        Ok(())
    }
    pub(crate) fn focal(&self) -> f32 {
        1.0 / (self.fov.to_radians() * 0.5).tan()
    }
}

/// Triangles prepared once per compiled level.
#[derive(Clone)]
pub struct RenderScene {
    tris: Vec<[Vec3; 3]>,
    colors: Vec<Vec3>,
    centres: Vec<Vec3>,
    reach: Vec<f32>,
    /// 0: always drawn; j + 1: belongs to collapsible/gated mesh `j` of `CompiledLevel::collapse_meshes`.
    group: Vec<u32>,
    /// Static triangles grouped by an 8 m grid: (bounding centre, radius, triangle indices); culled as a whole first.
    clusters: Vec<(Vec3, f32, Vec<u32>)>,
    /// Moving meshes: local triangles and their base colors, posed per frame, and their bounding radius.
    moving: Vec<(Vec<[Vec3; 3]>, Vec<Vec3>)>,
    moving_radius: Vec<f32>,
    shrinking: Vec<ShrinkingMesh>,
    /// Moving platforms (index into `level.platforms`) with local triangles.
    platforms: Vec<(usize, Vec<[Vec3; 3]>)>,
}

#[derive(Clone)]
struct ShrinkingMesh {
    index: usize,
    triangles: Vec<[Vec3; 3]>,
    colors: Vec<Vec3>,
    bulb: Vec<bool>,
    radius: f32,
}

fn shade(tri: &[Vec3; 3], color: Vec3) -> Vec3 {
    let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
    color * (0.45 + 0.55 * normal.dot(LIGHT.normalize()).abs())
}

fn box_tris(half: Vec3) -> Vec<[Vec3; 3]> {
    let v = |x: f32, y: f32, z: f32| Vec3::new(x * half.x, y * half.y, z * half.z);
    let c: Vec<Vec3> = [-1.0f32, 1.0]
        .iter()
        .flat_map(|&x| {
            [-1.0f32, 1.0]
                .iter()
                .flat_map(move |&y| [-1.0f32, 1.0].map(move |z| (x, y, z)))
        })
        .map(|(x, y, z)| v(x, y, z))
        .collect();
    [
        [0, 1, 3],
        [0, 3, 2],
        [4, 6, 7],
        [4, 7, 5],
        [0, 4, 5],
        [0, 5, 1],
        [2, 3, 7],
        [2, 7, 6],
        [0, 2, 6],
        [0, 6, 4],
        [1, 5, 7],
        [1, 7, 3],
    ]
    .iter()
    .map(|t| [c[t[0]], c[t[1]], c[t[2]]])
    .collect()
}

fn octahedron(centre: Vec3, r: f32) -> [[Vec3; 3]; 8] {
    let top = centre + Vec3::Y * r;
    let bottom = centre - Vec3::Y * r;
    let ring = [
        centre + Vec3::X * r,
        centre + Vec3::Z * r,
        centre - Vec3::X * r,
        centre - Vec3::Z * r,
    ];
    let mut out = [[Vec3::ZERO; 3]; 8];
    for i in 0..4 {
        out[2 * i] = [top, ring[i], ring[(i + 1) % 4]];
        out[2 * i + 1] = [bottom, ring[(i + 1) % 4], ring[i]];
    }
    out
}

/// A thin square tube around a segment (hazard sticks, rails, poles).
fn tube(start: Vec3, end: Vec3, radius: f32) -> Vec<[Vec3; 3]> {
    let axis = end - start;
    let dir = if axis.length() > 1e-5 {
        axis.normalize()
    } else {
        Vec3::Y
    };
    let side = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = dir.cross(side).normalize() * radius;
    let w = dir.cross(u).normalize() * radius;
    let ring = [u + w, u - w, -u - w, -u + w];
    let end = if axis.length() > 1e-5 {
        end
    } else {
        start + Vec3::Y * radius
    };
    let mut out = Vec::with_capacity(8);
    for i in 0..4 {
        let (a, b) = (ring[i], ring[(i + 1) % 4]);
        out.push([start + a, start + b, end + b]);
        out.push([start + a, end + b, end + a]);
    }
    out
}

// Sample the local albedo tile in the dominant plane. Subdivision is bounded
// and performed at scene build time, never in the training step.
fn surface(
    c: &CompiledLevel,
    face: [Vec3; 3],
    base: Vec3,
    depth: u8,
    put: &mut impl FnMut([Vec3; 3], Vec3),
) {
    let Some(style) = c.level.game_visuals.as_ref() else {
        put(face, base);
        return;
    };
    let [a, b, d] = face;
    let ab = a.distance_squared(b);
    let ad = a.distance_squared(d);
    let bd = b.distance_squared(d);
    let largest = ab.max(ad).max(bd);
    if depth > 0 && largest > 1. {
        let (p, q, r) = if largest == ab {
            (a, b, d)
        } else if largest == ad {
            (d, a, b)
        } else {
            (b, d, a)
        };
        let mid = (p + q) * 0.5;
        surface(c, [p, mid, r], base, depth - 1, put);
        surface(c, [mid, q, r], base, depth - 1, put);
        return;
    }
    let n = (b - a).cross(d - a).normalize_or_zero().abs();
    let pos = (a + b + d) / 3.;
    let (u, v) = if n.y >= n.x && n.y >= n.z {
        (pos.x, pos.z)
    } else if n.x >= n.z {
        (pos.z, pos.y)
    } else {
        (pos.x, pos.y)
    };
    let kind = if base == DANGER {
        3
    } else if base == MOVING {
        2
    } else if base == MESH && n.y > 0.7 {
        1
    } else {
        0
    };
    let addr = |f: f32| ((f * 4.).floor() as i32).rem_euclid(16) as usize;
    let color = style.tiles.get(kind).map_or_else(
        || {
            base * if (addr(u) + addr(v)) % 2 == 0 {
                0.87
            } else {
                1.0
            }
        },
        |tile| tile[16 * addr(v) + addr(u)].lerp(base, 0.32),
    );
    put(face, color);
}

impl RenderScene {
    pub fn new(c: &CompiledLevel) -> Self {
        let level = &c.level;
        let mut scene = RenderScene {
            tris: Vec::new(),
            colors: Vec::new(),
            centres: Vec::new(),
            reach: Vec::new(),
            group: Vec::new(),
            clusters: Vec::new(),
            moving: Vec::new(),
            moving_radius: Vec::new(),
            shrinking: Vec::new(),
            platforms: Vec::new(),
        };
        let push = |scene: &mut RenderScene, tri: [Vec3; 3], color: Vec3, group: u32| {
            let centre = (tri[0] + tri[1] + tri[2]) / 3.0;
            let reach = tri.iter().map(|v| v.distance(centre)).fold(0.0, f32::max);
            scene.colors.push(shade(&tri, color));
            scene.tris.push(tri);
            scene.centres.push(centre);
            scene.reach.push(reach);
            scene.group.push(group);
        };
        let danger = |label: &str| {
            [
                "DEATH",
                "BURNING",
                "DAMAGE",
                "NEEDLE",
                "DEEP_QUICKSAND",
                "INSTANT_QUICKSAND",
            ]
            .iter()
            .any(|k| label.contains(k))
        };
        for (index, mesh) in level.meshes.iter().enumerate() {
            if !active(&mesh.variants, &c.variant)
                || mesh.motion.is_some()
                || mesh.assembly.is_some()
                || mesh.collapse.as_ref().is_some_and(|s| s.shrink_to < 1.0)
            {
                continue;
            }
            let group = c
                .collapse_meshes
                .iter()
                .position(|m| m.mesh == index)
                .map_or(0, |j| j as u32 + 1);
            let (position, rotation) = mesh.pose(0.0);
            for (i, t) in mesh.triangles.iter().enumerate() {
                let label = mesh.surfaces.get(i).map_or("", |s| s.as_str());
                let tri =
                    [t[0], t[1], t[2]].map(|k| position + rotation * mesh.vertices[k as usize]);
                let flags = group
                    | if label.split('_').any(|s| s == "BULB") {
                        1 << 31
                    } else {
                        0
                    };
                let depth = if mesh.triangles.len() <= 512 { 3 } else { 0 };
                surface(
                    c,
                    tri,
                    if danger(label) { DANGER } else { MESH },
                    depth,
                    &mut |t, color| push(&mut scene, t, color, flags),
                );
            }
        }
        for (j, body) in c.collapse_meshes.iter().enumerate() {
            if body.local_bvh.is_none() {
                continue;
            }
            let mesh = &level.meshes[body.mesh];
            let mut triangles = Vec::new();
            let mut colors = Vec::new();
            let mut bulb = Vec::new();
            for (i, t) in mesh.triangles.iter().enumerate() {
                let label = mesh.surfaces.get(i).map_or("", |s| s.as_str());
                triangles.push([t[0], t[1], t[2]].map(|k| mesh.vertices[k as usize]));
                colors.push(if danger(label) { DANGER } else { MESH });
                bulb.push(label.split('_').any(|s| s == "BULB"));
            }
            scene.shrinking.push(ShrinkingMesh {
                index: j,
                triangles,
                colors,
                bulb,
                radius: mesh.vertices.iter().map(|v| v.length()).fold(0.0, f32::max),
            });
        }
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let mesh = &level.meshes[moving.mesh];
            let mut tris = Vec::new();
            let mut colors = Vec::new();
            for (i, t) in mesh.triangles.iter().enumerate() {
                let label = mesh.surfaces.get(i).map_or("", |s| s.as_str());
                let tri = [t[0], t[1], t[2]].map(|k| mesh.vertices[k as usize]);
                surface(
                    c,
                    tri,
                    if danger(label) { DANGER } else { MOVING },
                    if mesh.triangles.len() < 100 { 2 } else { 0 },
                    &mut |t, color| {
                        tris.push(t);
                        colors.push(color);
                    },
                );
            }
            debug_assert_eq!(scene.moving.len(), j);
            scene
                .moving_radius
                .push(mesh.vertices.iter().map(|v| v.length()).fold(0.0, f32::max));
            scene.moving.push((tris, colors));
        }
        for (i, p) in level.platforms.iter().enumerate() {
            if !active(&p.variants, &c.variant) {
                continue;
            }
            let local: Vec<[Vec3; 3]> = if p.shape == "sphere" {
                octahedron(Vec3::ZERO, p.radius).to_vec()
            } else {
                box_tris(p.size * 0.5)
            };
            if p.motion.is_some() {
                scene.platforms.push((i, local));
            } else {
                let (position, rotation) = p.pose(0.0);
                for t in local {
                    surface(c, t, PLATFORM, 5, &mut |face, color| {
                        push(&mut scene, face.map(|v| position + rotation * v), color, 0)
                    });
                }
            }
        }
        for shape in &c.hazards {
            if let Shape::Box {
                center,
                half,
                rotation,
            } = shape
            {
                for t in box_tris(*half) {
                    push(&mut scene, t.map(|v| *center + *rotation * v), HAZARD, 0);
                }
            }
        }
        for &k in &c.poles {
            let pole = &level.poles[k];
            for t in tube(
                pole.position,
                pole.position + Vec3::Y * pole.height,
                pole.radius.min(0.16),
            ) {
                push(&mut scene, t, POLE, 0);
            }
        }
        for &k in &c.wires {
            let [from, to] = level.wires[k].ends();
            for t in tube(from, to, 0.04) {
                push(&mut scene, t, POLE, 0);
            }
        }
        scene.build_clusters();
        scene
    }
    fn build_clusters(&mut self) {
        const CELL: f32 = 8.0;
        let mut cells: std::collections::BTreeMap<(i32, i32, i32), Vec<u32>> = Default::default();
        for (k, c) in self.centres.iter().enumerate() {
            let key = (
                (c.x / CELL).floor() as i32,
                (c.y / CELL).floor() as i32,
                (c.z / CELL).floor() as i32,
            );
            cells.entry(key).or_default().push(k as u32);
        }
        let mut clusters: Vec<(Vec3, f32, Vec<u32>)> = cells
            .into_values()
            .map(|members| {
                let centre = members
                    .iter()
                    .map(|&k| self.centres[k as usize])
                    .sum::<Vec3>()
                    / members.len() as f32;
                let radius = members
                    .iter()
                    .map(|&k| centre.distance(self.centres[k as usize]) + self.reach[k as usize])
                    .fold(0.0, f32::max);
                (centre, radius, members)
            })
            .collect();
        // Deterministic order (and therefore identical images) regardless of hashing.
        clusters.sort_by_key(|(_, _, members)| members[0]);
        self.clusters = clusters;
    }
}

/// Where the lit, camera-space triangles of one frame go.
pub(crate) trait Sink {
    fn triangle(&mut self, corners: [Vec3; 3], color: Vec3);
}

#[derive(Default)]
struct Lists {
    flat: Vec<f32>,
    colors: Vec<f32>,
}
impl Sink for Lists {
    fn triangle(&mut self, corners: [Vec3; 3], color: Vec3) {
        for p in corners {
            self.flat.extend_from_slice(&p.to_array());
        }
        self.colors.extend_from_slice(&color.to_array());
    }
}

/// The chase camera of one frame: culls spheres and triangles before they reach the rasterizer.
struct View<'a, S: Sink> {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    limit: f32,
    tan_x: f32,
    tan_y: f32,
    zoom: f32,
    sink: &'a mut S,
}
impl<S: Sink> View<'_, S> {
    fn camera(&self, v: Vec3) -> Vec3 {
        let d = v - self.eye;
        Vec3::new(d.dot(self.right), d.dot(self.up), d.dot(self.forward))
    }
    /// Whether a sphere can appear in the image (inside the fog distance and the view frustum).
    fn sees(&self, centre: Vec3, radius: f32) -> bool {
        let c = self.camera(centre);
        if c.z < -radius || c.length() - radius > self.limit {
            return false;
        }
        let slack_x = radius * (1.0 + self.tan_x * self.tan_x).sqrt();
        let slack_y = radius * (1.0 + self.tan_y * self.tan_y).sqrt();
        c.x.abs() - c.z * self.tan_x <= slack_x && c.y.abs() - c.z * self.tan_y <= slack_y
    }
    /// Adds a triangle (already lit) unless it is entirely outside one side of the frustum.
    fn push(&mut self, tri: &[Vec3; 3], color: Vec3) {
        let v = tri.map(|p| self.camera(p));
        let all = |f: &dyn Fn(Vec3) -> bool| v.iter().all(|p| f(*p));
        if all(&|p| p.z <= 0.0)
            || all(&|p| p.x > p.z * self.tan_x)
            || all(&|p| -p.x > p.z * self.tan_x)
            || all(&|p| p.y > p.z * self.tan_y)
            || all(&|p| -p.y > p.z * self.tan_y)
        {
            return;
        }
        let projected = if self.zoom == 1.0 {
            v
        } else {
            v.map(|p| Vec3::new(p.x * self.zoom, p.y * self.zoom, p.z))
        };
        self.sink.triangle(projected, color);
    }
    fn push_shaded(&mut self, tri: &[Vec3; 3], color: Vec3) {
        self.push(tri, shade(tri, color));
    }
}

/// Adds the dynamic triangles of one state (moving meshes, items, enemies, hazards, the character).
///
/// `wide_beams` draws light beams at their real width and see-through (host images only: the policies'
/// images keep the thin line they were trained with).
fn dynamic<S: Sink>(
    c: &CompiledLevel,
    scene: &RenderScene,
    s: &State,
    view: &mut View<'_, S>,
    wide_beams: bool,
) {
    for body in &scene.shrinking {
        let gate = &c.collapse_meshes[body.index];
        if s.collapsed[body.index]
            || !gate.require.is_none_or(|g| s.signals[g])
            || !gate.block.is_none_or(|g| !s.signals[g])
        {
            continue;
        }
        let (p, q, scale) = s.collapse_pose(c, body.index);
        if !view.sees(p, body.radius) {
            continue;
        }
        for ((t, &color), &bulb) in body.triangles.iter().zip(&body.colors).zip(&body.bulb) {
            if !bulb || s.avatar.power == crate::avatar::PowerUp::Bulb {
                view.push_shaded(&t.map(|v| p + q * (v * scale)), color);
            }
        }
    }
    for (j, (tris, colors)) in scene.moving.iter().enumerate() {
        if !s.mesh_visible(c, j) {
            continue;
        }
        let (p, q) = s.mesh_pose(c, j);
        let scale = s.mesh_scale(c, j);
        if !view.sees(p, scene.moving_radius[j] * scale.max_element()) {
            continue;
        }
        for (t, &color) in tris.iter().zip(colors) {
            view.push_shaded(&t.map(|v| p + q * (v * scale)), color);
        }
    }
    for (index, tris) in &scene.platforms {
        let (p, q) = c.level.platforms[*index].pose(s.time * c.time_scale);
        for t in tris {
            view.push_shaded(&t.map(|v| p + q * v), PLATFORM);
        }
    }
    for &i in &c.coins {
        if !s.collectible_spawned[i] || s.collected[i] || s.expired_collectibles[i] {
            continue;
        }
        let item = &c.level.collectibles[i];
        let (color, scale) = match item.kind.as_str() {
            "red_coin" => (Vec3::new(0.95, 0.2, 0.2), 1.0),
            "blue_coin" => (Vec3::new(0.25, 0.5, 1.0), 1.0),
            "purple_coin" => (Vec3::new(0.7, 0.35, 0.95), 1.0),
            "star" | "grand_star" => (Vec3::new(1.0, 0.95, 0.5), 1.5),
            "one_up" => (Vec3::new(0.3, 0.85, 0.35), 1.0),
            "cloud_flower" => (CLOUD, 1.0),
            "yoshi_egg" => (Vec3::new(0.25, 0.85, 0.3), 1.5),
            "finish" => (Vec3::new(0.3, 1.0, 0.6), 1.5),
            "nozzle_hover" | "nozzle_rocket" | "nozzle_turbo" => (Vec3::new(0.4, 0.7, 1.0), 1.3),
            "fire_flower" => (Vec3::new(1.0, 0.35, 0.15), 1.2),
            "ice_flower" => (Vec3::new(0.4, 0.9, 1.0), 1.2),
            "power_flower" | "feather_flower" => (Vec3::new(1.0, 0.6, 0.8), 1.2),
            "cap_luigi" => (Vec3::new(0.2, 0.8, 0.3), 1.1),
            "cap_wario" => (Vec3::new(0.9, 0.75, 0.2), 1.1),
            "cap_mario" | "wing_cap" => (PLAYER, 1.1),
            "metal_cap" => (Vec3::new(0.7, 0.78, 0.85), 1.1),
            "vanish_cap" | "boo_mushroom" => (Vec3::new(0.6, 0.7, 1.0), 1.1),
            _ if crate::avatar::PowerUp::from_item(&item.kind).is_some() => {
                (Vec3::new(0.7, 1.0, 0.5), 1.2)
            }
            _ => (Vec3::new(1.0, 0.85, 0.2), 1.0),
        };
        let radius = item.radius.max(0.25) * scale;
        let centre = s.collectible_positions[i];
        if view.sees(centre, radius) {
            for t in octahedron(centre, radius) {
                view.push_shaded(&t, color);
            }
        }
    }
    if c.level.game_visuals.is_some() {
        for water in &c.water {
            // Keep submerged actors visible in the opaque rasterizer.
            let shift = Vec3::Y * water.displacement(&s.signals);
            if s.position.y > water.a.y + shift.y && view.eye.y > water.a.y + shift.y {
                view.push_shaded(
                    &[water.a + shift, water.b + shift, water.c + shift],
                    Vec3::new(0.14, 0.61, 0.85),
                );
            }
        }
    }
    for a in &s.galaxy_enemies {
        if let Some(p) = a.proj_pos.filter(|_| s.enemy_health[a.enemy] > 0) {
            for t in octahedron(p, 0.24) {
                view.push_shaded(&t, HAZARD);
            }
        }
    }
    for &i in &c.enemies {
        if !s.enemy_visible(i) {
            continue;
        }
        let enemy = &c.level.enemies[i];
        let centre = s.enemy_position(c, i, s.time * c.time_scale);
        if view.sees(centre, enemy.radius) {
            if c.level.game_visuals.is_some() {
                let kind = enemy
                    .galaxy_ai
                    .as_ref()
                    .map_or(enemy.kind.as_str(), |a| a.behavior.as_str());
                detail::enemy(view, centre, enemy.radius, s, kind);
            } else {
                for t in octahedron(centre, enemy.radius) {
                    view.push_shaded(&t, ENEMY);
                }
            }
        }
    }
    for fire in &s.ds_fires {
        let centre = fire.position + Vec3::Y * (75.0 * fire.unit);
        let radius = 55.0 * fire.unit;
        if view.sees(centre, radius) {
            for triangle in octahedron(centre, radius) {
                view.push_shaded(&triangle, HAZARD);
            }
        }
    }
    for gate in &s.ds_enemy_spawners {
        let radius = 60.0 * c.level.ds_enemy_spawners[gate.index].unit_scale;
        for bomb in &gate.bombs {
            let centre = bomb.position + Vec3::Y * radius;
            if view.sees(centre, radius) {
                for triangle in octahedron(centre, radius) {
                    view.push_shaded(&triangle, HAZARD);
                }
            }
        }
    }
    for &i in &c.hearts {
        let heart = &c.level.hearts[i];
        let radius = (heart.radius * 0.6).max(0.2);
        if view.sees(heart.position, radius) {
            for t in octahedron(heart.position, radius) {
                view.push_shaded(&t, HEART);
            }
        }
    }
    for cloud in &s.cloud_platforms {
        if cloud.cloud_visible() && view.sees(cloud.position, cloud.size.length() * 0.5) {
            for t in box_tris(cloud.size * 0.5) {
                view.push_shaded(&t.map(|v| cloud.position + cloud.rotation * v), CLOUD);
            }
        }
    }
    for (_, position) in s.clone_positions(c) {
        if view.sees(position, 0.45) {
            for t in octahedron(position, 0.45) {
                view.push_shaded(&t, CLONE);
            }
        }
    }
    for state in &s.lava_prominences {
        if state.visible && view.sees(state.position, state.radius) {
            for t in octahedron(state.position, state.radius) {
                view.push_shaded(&t, HAZARD);
            }
        }
    }
    for coin in &s.sm64_coins {
        let centre = coin.position + Vec3::Y * 0.32;
        if view.sees(centre, 0.35) {
            for t in octahedron(centre, 0.35) {
                view.push_shaded(&t, Vec3::new(1.0, 0.85, 0.2));
            }
        }
    }
    for hamu in &s.sms_hamukuris {
        if hamu.enemy.is_none() && hamu.alive() && view.sees(hamu.position, 0.55) {
            for t in octahedron(hamu.position + Vec3::Y * 0.45, 0.55) {
                view.push_shaded(&t, ENEMY);
            }
        }
    }
    for (_, segments) in s.hazard_segment_list(c) {
        for (start, end, radius) in segments {
            let radius = radius.clamp(0.05, 1.0);
            if view.sees((start + end) * 0.5, start.distance(end) * 0.5 + radius) {
                for t in tube(start, end, radius) {
                    view.push_shaded(&t, HAZARD);
                }
            }
        }
    }
    let avatar_color = if s.avatar.metal() {
        Vec3::new(0.7, 0.78, 0.85)
    } else {
        match s.avatar.character {
            crate::avatar::Character::Mario => PLAYER,
            crate::avatar::Character::Luigi => Vec3::new(0.2, 0.8, 0.3),
            crate::avatar::Character::Wario => Vec3::new(0.95, 0.8, 0.15),
            crate::avatar::Character::Yoshi => Vec3::new(0.35, 0.9, 0.5),
        }
    };
    if c.level.game_visuals.is_some() {
        detail::actor(c, s, view, avatar_color);
    } else {
        for t in octahedron(s.position, s.body_radius()) {
            view.push_shaded(&t, avatar_color);
        }
    }
    // Opt-in visual detail: the legacy Mario pixel observation remains stable.
    // All pose work happens here, only when an image is explicitly requested.
    if c.level.game_visuals.is_none()
        && c.level
            .metadata
            .get("avatar_visuals")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    {
        let right = s.up.cross(s.facing).normalize_or_zero();
        // Raised above the body octahedron so the chase camera sees the heading chevron unoccluded.
        let centre = s.position + s.up * (s.body_radius() + 0.14);
        view.push_shaded(
            &[
                centre + s.facing * 1.15,
                centre - s.facing * 0.15 + right * 0.28,
                centre - s.facing * 0.15 - right * 0.28,
            ],
            Vec3::new(0.5, 1.0, 0.85),
        );
        if c.level
            .metadata
            .get("avatar_animation")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            let speed = (s.velocity - s.up * s.velocity.dot(s.up)).length();
            let swing = if s.grounded {
                (s.time * (5.0 + speed * 1.7)).sin() * speed.min(8.0) * 0.035
            } else {
                0.1
            };
            for sign in [-1.0, 1.0] {
                let hip = s.position + right * (sign * 0.17);
                view.push_shaded(
                    &[
                        hip,
                        hip - s.up * 0.4 + s.facing * (sign * swing),
                        hip + right * 0.12,
                    ],
                    avatar_color,
                );
            }
        }
    }
    for projectile in &s.avatar.projectiles {
        if view.sees(projectile.position, 0.2) {
            for t in octahedron(projectile.position, 0.16) {
                view.push_shaded(&t, Vec3::new(1.0, 0.6, 0.15));
            }
        }
    }
    for (j, compiled) in c.gravity_roads.iter().enumerate() {
        if s.road_disabled[j] {
            continue;
        }
        let road = &c.level.gravity_roads[compiled.index];
        let end = road.position - compiled.axis * road.length;
        if view.sees((road.position + end) * 0.5, road.length * 0.5 + road.radius) {
            if wide_beams {
                for t in tube(road.position, end, road.radius) {
                    view.push(&t, raster::see_through(Vec3::new(0.35, 0.8, 1.0)));
                }
            } else {
                for t in tube(road.position, end, 0.12) {
                    view.push_shaded(&t, Vec3::new(0.3, 0.85, 1.0));
                }
            }
        }
    }
    for launcher in &c.launchers {
        let p = c.level.launchers[launcher.index].position;
        if view.sees(p, 1.5) {
            for t in octahedron(p, 1.5) {
                view.push_shaded(&t, Vec3::new(0.4, 0.9, 1.0));
            }
        }
    }
    if s.spraying {
        for t in tube(s.spray_origin, s.spray_end, 0.08) {
            view.push_shaded(&t, Vec3::new(0.3, 0.75, 1.0));
        }
    }
    if !s.nozzle.is_empty() {
        let color = match s.nozzle.as_str() {
            "spray" => Vec3::new(0.4, 0.8, 1.0),
            "rocket" => Vec3::new(1.0, 0.3, 0.3),
            "turbo" => Vec3::new(0.7, 0.7, 0.7),
            _ => Vec3::new(0.3, 0.4, 1.0),
        };
        for t in octahedron(s.position + s.facing * 0.35 + s.up * 0.1, 0.2) {
            view.push_shaded(&t, color);
        }
    }
    if let Some((feet, ahead)) = s.sun_yoshi_waits() {
        let green = Vec3::new(0.25, 0.83, 0.35);
        for (at, size) in [(Vec3::Y * 0.5, 0.5), (Vec3::Y * 1.1 + ahead * 0.35, 0.3)] {
            for t in octahedron(feet + at, size) {
                view.push_shaded(&t, green);
            }
        }
    }
    if s.riding_yoshi {
        for t in octahedron(s.position - s.up * 0.35, 0.5) {
            view.push_shaded(&t, Vec3::new(0.25, 0.85, 0.3));
        }
    }
}

/// The camera-space lit triangle list of one state (frustum- and distance-culled).
fn build_view(c: &CompiledLevel, scene: &RenderScene, s: &State, camera: &Camera) -> Lists {
    let mut lists = Lists {
        flat: Vec::with_capacity(4096 * 9),
        colors: Vec::with_capacity(4096 * 3),
    };
    emit(c, scene, s, camera, camera.focal(), &mut lists);
    lists
}

/// Sends one state's visible triangles to `sink`, in drawing order.
pub(crate) fn emit<S: Sink>(
    c: &CompiledLevel,
    scene: &RenderScene,
    s: &State,
    camera: &Camera,
    focal: f32,
    sink: &mut S,
) {
    let up = if s.up.length_squared() > 1e-6 {
        s.up.normalize()
    } else {
        Vec3::Y
    };
    let mut facing = s.facing - up * s.facing.dot(up);
    facing = if facing.length_squared() > 1e-8 {
        facing.normalize()
    } else {
        super::tangent(up).1
    };
    let (eye, target, zoom) = if let Some([eye, target, _]) = camera.pose {
        (eye, target, 1.)
    } else if let Some(style) = &c.level.game_visuals {
        let (_, eye, target, _) = s.chase_frame(c);
        let zoom = style.camera.map_or(1., |lens| {
            1. / ((lens.fov.to_radians() * 0.5).tan() * focal)
        });
        (eye, target, zoom)
    } else {
        (
            s.position - facing * camera.distance + up * camera.lift,
            s.position + up * 0.4,
            1.,
        )
    };
    let focal = focal * zoom;
    let forward = (target - eye).normalize_or_zero();
    let right = forward
        .cross(camera.pose.map_or(up, |pose| pose[2]))
        .normalize_or_zero();
    let mut view = View {
        zoom,
        eye,
        right,
        up: right.cross(forward),
        forward,
        limit: camera.far + 2.0,
        // a pixel column x maps to camera x / z = (x - w/2) / (focal * h/2)
        tan_x: camera.width as f32 / (focal * camera.height as f32),
        tan_y: 1.0 / focal,
        sink,
    };
    for (centre, radius, members) in &scene.clusters {
        if !view.sees(*centre, *radius) {
            continue;
        }
        for &k in members {
            let k = k as usize;
            let encoded_group = scene.group[k];
            if encoded_group & (1 << 31) != 0 && s.avatar.power != crate::avatar::PowerUp::Bulb {
                continue;
            }
            let group = encoded_group & !(1 << 31);
            if group > 0 {
                let j = (group - 1) as usize;
                let gate = &c.collapse_meshes[j];
                if s.collapsed[j]
                    || !gate.require.is_none_or(|g| s.signals[g])
                    || !gate.block.is_none_or(|g| !s.signals[g])
                {
                    continue;
                }
            }
            if !view.sees(scene.centres[k], scene.reach[k]) {
                continue;
            }
            view.push(&scene.tris[k], scene.colors[k]);
        }
    }
    dynamic(c, scene, s, &mut view, camera.pose.is_some());
}

/// The grayscale value of one RGB pixel.
#[inline(always)]
pub(crate) fn luma(px: [u8; 3]) -> u8 {
    (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// Renders the chase-camera image of one state into `out` (`height * width * channels` bytes).
pub fn render_state(
    c: &CompiledLevel,
    scene: &RenderScene,
    s: &State,
    camera: &Camera,
    out: &mut [u8],
    rgb: &mut Vec<u8>,
) -> Result<(), String> {
    let view = build_view(c, scene, s, camera);
    let (flat, colors) = (view.flat, view.colors);
    let pixels = camera.width * camera.height;
    if camera.channels == 3 {
        raster::render(
            &flat,
            &colors,
            camera.width,
            camera.height,
            camera.focal(),
            camera.far,
            out,
        )
    } else {
        rgb.resize(pixels * 3, 0);
        raster::render(
            &flat,
            &colors,
            camera.width,
            camera.height,
            camera.focal(),
            camera.far,
            rgb,
        )?;
        for (gray, px) in out.iter_mut().zip(rgb.as_chunks::<3>().0) {
            *gray = luma(*px);
        }
        Ok(())
    }
}

/// Exports near-clipped camera-space lit triangles for every state in parallel into caller buffers.
///
/// Writes each environment's actual clipped triangle count into `counts[i]`. Returns `Ok(true)` if
/// every environment fit inside `capacity`, or `Ok(false)` if any environment exceeded `capacity`
/// (in which case callers can resize to `max(counts)` and call again).
#[allow(clippy::too_many_arguments)]
pub fn scene_batch(
    c: &CompiledLevel,
    scene: &RenderScene,
    states: &[State],
    camera: &Camera,
    capacity: usize,
    counts: &mut [u32],
    triangles: &mut [f32],
    colors: &mut [f32],
) -> Result<bool, String> {
    camera.validate()?;
    let n = states.len();
    let tri_stride = capacity
        .checked_mul(9)
        .ok_or("scene triangle stride overflow")?;
    let col_stride = capacity
        .checked_mul(3)
        .ok_or("scene color stride overflow")?;
    if counts.len() != n
        || triangles.len() != n.checked_mul(tri_stride).ok_or("scene buffer overflow")?
        || colors.len() != n.checked_mul(col_stride).ok_or("scene buffer overflow")?
    {
        return Err("scene export buffers do not match n * capacity".into());
    }
    let fill_one = |s: &State, count_slot: &mut u32, tri_slot: &mut [f32], col_slot: &mut [f32]| {
        let view = build_view(c, scene, s, camera);
        let (clipped_tris, clipped_cols) = raster::clip_near_triangles(&view.flat, &view.colors);
        let tri_count = clipped_cols.len() / 3;
        *count_slot = tri_count as u32;
        if tri_count > capacity {
            return false;
        }
        tri_slot[..clipped_tris.len()].copy_from_slice(&clipped_tris);
        col_slot[..clipped_cols.len()].copy_from_slice(&clipped_cols);
        true
    };
    let ok = if capacity == 0 {
        let mut all_ok = true;
        for (s, count_slot) in states.iter().zip(counts.iter_mut()) {
            let view = build_view(c, scene, s, camera);
            let (_, clipped_cols) = raster::clip_near_triangles(&view.flat, &view.colors);
            let tri_count = clipped_cols.len() / 3;
            *count_slot = tri_count as u32;
            if tri_count > 0 {
                all_ok = false;
            }
        }
        all_ok
    } else if n < 4 {
        let mut all_ok = true;
        for (((s, count_slot), tri_slot), col_slot) in states
            .iter()
            .zip(counts.iter_mut())
            .zip(triangles.chunks_exact_mut(tri_stride))
            .zip(colors.chunks_exact_mut(col_stride))
        {
            all_ok &= fill_one(s, count_slot, tri_slot, col_slot);
        }
        all_ok
    } else {
        states
            .par_iter()
            .zip(counts.par_iter_mut())
            .zip(triangles.par_chunks_exact_mut(tri_stride))
            .zip(colors.par_chunks_exact_mut(col_stride))
            .map(|(((s, count_slot), tri_slot), col_slot)| {
                fill_one(s, count_slot, tri_slot, col_slot)
            })
            .filter(|ok| !ok)
            .count()
            == 0
    };
    Ok(ok)
}

/// Renders every state of a batch in parallel into `out` (`n * height * width * channels`, row-major, HWC).
pub fn render_batch(
    c: &CompiledLevel,
    scene: &RenderScene,
    states: &[State],
    camera: &Camera,
    out: &mut [u8],
) -> Result<(), String> {
    camera.validate()?;
    let frame = camera.width * camera.height * camera.channels;
    if out.len() != frame * states.len() {
        return Err("render buffer must hold n * height * width * channels bytes".into());
    }
    let run = |(s, image): (&State, &mut [u8])| {
        let mut rgb = Vec::new();
        render_state(c, scene, s, camera, image, &mut rgb)
    };
    if states.len() < 4 {
        states.iter().zip(out.chunks_mut(frame)).try_for_each(run)
    } else {
        states
            .par_iter()
            .zip(out.par_chunks_mut(frame))
            .try_for_each(run)
    }
}
