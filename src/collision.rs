use crate::level::Platform;
use glam::{Quat, Vec3, Vec4};
use std::sync::atomic::{AtomicU64, Ordering};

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
    /// Sunshine: how the floor lets Mario slip.
    pub slip: Slip,
    /// `SURFACE_BURNING`: lava, and frostbite water.
    pub burning: bool,
    /// Galaxy 1 PA floor codes that restart an active FireDance.
    pub galaxy_fire_floor: bool,
    /// Galaxy 1 floors that count as dangerous below an edge (Mario::isCurrentShadowFloorDangerAction).
    pub perilous: bool,
    /// Super Mario 64 DS: `CLPS::GetFloorClass`, from the level's `ds_floor_classes`.
    pub ds_class: u8,
    /// Super Mario 64 DS: the prism depth of the triangle's `.kcl` file in millimetres, 0 where it is not known.
    pub ds_depth: u16,
    /// Super Mario 64 DS: the place of the triangle in its file, where the depth is known. The first floor counts,
    /// and the last wall.
    pub ds_order: u16,
    /// Super Mario 64: the surface's type and force, as the game's own Mario reads them.
    pub n64_kind: u16,
    pub n64_force: i16,
}
/// The DS floor class of a surface no level gives one: nothing slides below 90 degrees.
pub const DS_FLOOR: u8 = 2;
/// The floor classes of `TBGCheckData` that decide slipping in Sunshine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Slip {
    /// Slips only where steeper than `mSlipStart`.
    #[default]
    Ordinary,
    /// Wet ground: ordinary to slip on, with its own sliding figures.
    Wet,
    /// Type 2: slips beyond thirty degrees.
    Steep,
    /// The sliders: always slipping, jumps allowed.
    Slider,
    /// Type 1: always slipping, no jump.
    Forced,
}
impl Default for SurfaceProps {
    fn default() -> Self {
        Self {
            ability_mask: 0,
            no_wall_jump: false,
            grip: 1.0,
            slow: 1.0,
            wind: Vec3::ZERO,
            slip: Slip::Ordinary,
            burning: false,
            galaxy_fire_floor: false,
            perilous: false,
            ds_class: DS_FLOOR,
            ds_depth: 0,
            ds_order: 0,
            n64_kind: 0,
            n64_force: 0,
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
        let kind = name
            .strip_prefix("SMS_BG_0x")
            .and_then(|value| u16::from_str_radix(value, 16).ok());
        let mut props = Self {
            no_wall_jump: kind.is_some_and(|kind| matches!(kind, 0x0005 | 0x8005))
                || name.starts_with("KCL_NO_WALL_JUMP"),
            ..Self::default()
        };
        // `TBGCheckData::isUnk1`, `isSlider`, `isUnk2` and `isWetGround`.
        props.slip = match kind {
            Some(0x0001 | 0x4001 | 0x8001 | 0xC001) => Slip::Forced,
            Some(0x000C | 0x800C | 0xA00C) => Slip::Slider,
            Some(0x0002 | 0x8002) => Slip::Steep,
            Some(0x0004 | 0x4004 | 0x8004 | 0xC004) => Slip::Wet,
            _ => Slip::Ordinary,
        };
        props.n64_kind = kind.unwrap_or_else(|| n64_surface(name));
        props.n64_force = parameter as u16 as i16;
        props.burning = has("BURNING");
        props.galaxy_fire_floor = matches!(
            name,
            "SURFACE_BURNING" | "SURFACE_DAMAGE_FIRE_DANCE" | "SURFACE_NEEDLE"
        );
        props.perilous = matches!(
            name,
            "SURFACE_BURNING"
                | "SURFACE_NEEDLE"
                | "SURFACE_DAMAGE_NORMAL"
                | "SURFACE_DAMAGE_ELECTRIC"
                | "SURFACE_SINK_DEATH"
                | "SURFACE_SINK_DEATH_MUD"
                | "SURFACE_SINK_DEATH_POISON"
        );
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
            } else if !has("SHALLOW") || has("MOVING") {
                // Still shallow quicksand sinks Mario 10 units at most, and
                // `update_walking_speed` only slows him past that depth.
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
/// The number `surface_terrains.h` gives a surface; ordinary ground is 0.
fn n64_surface(name: &str) -> u16 {
    match name {
        "SURFACE_BURNING" => 0x0001,
        "SURFACE_0004" => 0x0004,
        "SURFACE_HANGABLE" => 0x0005,
        "SURFACE_SLOW" => 0x0009,
        "SURFACE_DEATH_PLANE" => 0x000A,
        "SURFACE_CLOSE_CAMERA" => 0x000B,
        "SURFACE_WATER" => 0x000D,
        "SURFACE_FLOWING_WATER" => 0x000E,
        "SURFACE_INTANGIBLE" => 0x0012,
        "SURFACE_VERY_SLIPPERY" => 0x0013,
        "SURFACE_SLIPPERY" => 0x0014,
        "SURFACE_NOT_SLIPPERY" => 0x0015,
        "SURFACE_TTM_VINES" => 0x0016,
        "SURFACE_MGR_MUSIC" => 0x001A,
        "SURFACE_INSTANT_WARP_1B" => 0x001B,
        "SURFACE_INSTANT_WARP_1C" => 0x001C,
        "SURFACE_INSTANT_WARP_1D" => 0x001D,
        "SURFACE_INSTANT_WARP_1E" => 0x001E,
        "SURFACE_SHALLOW_QUICKSAND" => 0x0021,
        "SURFACE_DEEP_QUICKSAND" => 0x0022,
        "SURFACE_INSTANT_QUICKSAND" => 0x0023,
        "SURFACE_DEEP_MOVING_QUICKSAND" => 0x0024,
        "SURFACE_SHALLOW_MOVING_QUICKSAND" => 0x0025,
        "SURFACE_QUICKSAND" => 0x0026,
        "SURFACE_MOVING_QUICKSAND" => 0x0027,
        "SURFACE_WALL_MISC" => 0x0028,
        "SURFACE_NOISE_DEFAULT" => 0x0029,
        "SURFACE_NOISE_SLIPPERY" => 0x002A,
        "SURFACE_HORIZONTAL_WIND" => 0x002C,
        "SURFACE_INSTANT_MOVING_QUICKSAND" => 0x002D,
        "SURFACE_ICE" => 0x002E,
        "SURFACE_LOOK_UP_WARP" => 0x002F,
        "SURFACE_HARD" => 0x0030,
        "SURFACE_WARP" => 0x0032,
        "SURFACE_TIMER_START" => 0x0033,
        "SURFACE_TIMER_END" => 0x0034,
        "SURFACE_HARD_SLIPPERY" => 0x0035,
        "SURFACE_HARD_VERY_SLIPPERY" => 0x0036,
        "SURFACE_HARD_NOT_SLIPPERY" => 0x0037,
        "SURFACE_VERTICAL_WIND" => 0x0038,
        "SURFACE_BOSS_FIGHT_CAMERA" => 0x0065,
        "SURFACE_CAMERA_FREE_ROAM" => 0x0066,
        "SURFACE_THI3_WALLKICK" => 0x0068,
        "SURFACE_CAMERA_8_DIR" => 0x0069,
        "SURFACE_CAMERA_MIDDLE" => 0x006E,
        "SURFACE_CAMERA_ROTATE_RIGHT" => 0x006F,
        "SURFACE_CAMERA_ROTATE_LEFT" => 0x0070,
        "SURFACE_CAMERA_BOUNDARY" => 0x0072,
        "SURFACE_NOISE_VERY_SLIPPERY_73" => 0x0073,
        "SURFACE_NOISE_VERY_SLIPPERY_74" => 0x0074,
        "SURFACE_NOISE_VERY_SLIPPERY" => 0x0075,
        "SURFACE_NO_CAM_COLLISION" => 0x0076,
        "SURFACE_NO_CAM_COLLISION_77" => 0x0077,
        "SURFACE_NO_CAM_COL_VERY_SLIPPERY" => 0x0078,
        "SURFACE_NO_CAM_COL_SLIPPERY" => 0x0079,
        "SURFACE_SWITCH" => 0x007A,
        "SURFACE_VANISH_CAP_WALLS" => 0x007B,
        "SURFACE_PAINTING_WOBBLE_A6" => 0x00A6,
        "SURFACE_PAINTING_WOBBLE_A7" => 0x00A7,
        "SURFACE_PAINTING_WOBBLE_A8" => 0x00A8,
        "SURFACE_PAINTING_WOBBLE_A9" => 0x00A9,
        "SURFACE_PAINTING_WOBBLE_AA" => 0x00AA,
        "SURFACE_PAINTING_WOBBLE_AB" => 0x00AB,
        "SURFACE_PAINTING_WOBBLE_AC" => 0x00AC,
        "SURFACE_PAINTING_WOBBLE_AD" => 0x00AD,
        "SURFACE_PAINTING_WOBBLE_AE" => 0x00AE,
        "SURFACE_PAINTING_WOBBLE_AF" => 0x00AF,
        "SURFACE_PAINTING_WOBBLE_B0" => 0x00B0,
        "SURFACE_PAINTING_WOBBLE_B1" => 0x00B1,
        "SURFACE_PAINTING_WOBBLE_B2" => 0x00B2,
        "SURFACE_PAINTING_WOBBLE_B3" => 0x00B3,
        "SURFACE_PAINTING_WOBBLE_B4" => 0x00B4,
        "SURFACE_PAINTING_WOBBLE_B5" => 0x00B5,
        "SURFACE_PAINTING_WOBBLE_B6" => 0x00B6,
        "SURFACE_PAINTING_WOBBLE_B7" => 0x00B7,
        "SURFACE_PAINTING_WOBBLE_B8" => 0x00B8,
        "SURFACE_PAINTING_WOBBLE_B9" => 0x00B9,
        "SURFACE_PAINTING_WOBBLE_BA" => 0x00BA,
        "SURFACE_PAINTING_WOBBLE_BB" => 0x00BB,
        "SURFACE_PAINTING_WOBBLE_BC" => 0x00BC,
        "SURFACE_PAINTING_WOBBLE_BD" => 0x00BD,
        "SURFACE_PAINTING_WOBBLE_BE" => 0x00BE,
        "SURFACE_PAINTING_WOBBLE_BF" => 0x00BF,
        "SURFACE_PAINTING_WOBBLE_C0" => 0x00C0,
        "SURFACE_PAINTING_WOBBLE_C1" => 0x00C1,
        "SURFACE_PAINTING_WOBBLE_C2" => 0x00C2,
        "SURFACE_PAINTING_WOBBLE_C3" => 0x00C3,
        "SURFACE_PAINTING_WOBBLE_C4" => 0x00C4,
        "SURFACE_PAINTING_WOBBLE_C5" => 0x00C5,
        "SURFACE_PAINTING_WOBBLE_C6" => 0x00C6,
        "SURFACE_PAINTING_WOBBLE_C7" => 0x00C7,
        "SURFACE_PAINTING_WOBBLE_C8" => 0x00C8,
        "SURFACE_PAINTING_WOBBLE_C9" => 0x00C9,
        "SURFACE_PAINTING_WOBBLE_CA" => 0x00CA,
        "SURFACE_PAINTING_WOBBLE_CB" => 0x00CB,
        "SURFACE_PAINTING_WOBBLE_CC" => 0x00CC,
        "SURFACE_PAINTING_WOBBLE_CD" => 0x00CD,
        "SURFACE_PAINTING_WOBBLE_CE" => 0x00CE,
        "SURFACE_PAINTING_WOBBLE_CF" => 0x00CF,
        "SURFACE_PAINTING_WOBBLE_D0" => 0x00D0,
        "SURFACE_PAINTING_WOBBLE_D1" => 0x00D1,
        "SURFACE_PAINTING_WOBBLE_D2" => 0x00D2,
        "SURFACE_PAINTING_WARP_D3" => 0x00D3,
        "SURFACE_PAINTING_WARP_D4" => 0x00D4,
        "SURFACE_PAINTING_WARP_D5" => 0x00D5,
        "SURFACE_PAINTING_WARP_D6" => 0x00D6,
        "SURFACE_PAINTING_WARP_D7" => 0x00D7,
        "SURFACE_PAINTING_WARP_D8" => 0x00D8,
        "SURFACE_PAINTING_WARP_D9" => 0x00D9,
        "SURFACE_PAINTING_WARP_DA" => 0x00DA,
        "SURFACE_PAINTING_WARP_DB" => 0x00DB,
        "SURFACE_PAINTING_WARP_DC" => 0x00DC,
        "SURFACE_PAINTING_WARP_DD" => 0x00DD,
        "SURFACE_PAINTING_WARP_DE" => 0x00DE,
        "SURFACE_PAINTING_WARP_DF" => 0x00DF,
        "SURFACE_PAINTING_WARP_E0" => 0x00E0,
        "SURFACE_PAINTING_WARP_E1" => 0x00E1,
        "SURFACE_PAINTING_WARP_E2" => 0x00E2,
        "SURFACE_PAINTING_WARP_E3" => 0x00E3,
        "SURFACE_PAINTING_WARP_E4" => 0x00E4,
        "SURFACE_PAINTING_WARP_E5" => 0x00E5,
        "SURFACE_PAINTING_WARP_E6" => 0x00E6,
        "SURFACE_PAINTING_WARP_E7" => 0x00E7,
        "SURFACE_PAINTING_WARP_E8" => 0x00E8,
        "SURFACE_PAINTING_WARP_E9" => 0x00E9,
        "SURFACE_PAINTING_WARP_EA" => 0x00EA,
        "SURFACE_PAINTING_WARP_EB" => 0x00EB,
        "SURFACE_PAINTING_WARP_EC" => 0x00EC,
        "SURFACE_PAINTING_WARP_ED" => 0x00ED,
        "SURFACE_PAINTING_WARP_EE" => 0x00EE,
        "SURFACE_PAINTING_WARP_EF" => 0x00EF,
        "SURFACE_PAINTING_WARP_F0" => 0x00F0,
        "SURFACE_PAINTING_WARP_F1" => 0x00F1,
        "SURFACE_PAINTING_WARP_F2" => 0x00F2,
        "SURFACE_PAINTING_WARP_F3" => 0x00F3,
        "SURFACE_TTC_PAINTING_1" => 0x00F4,
        "SURFACE_TTC_PAINTING_2" => 0x00F5,
        "SURFACE_TTC_PAINTING_3" => 0x00F6,
        "SURFACE_PAINTING_WARP_F7" => 0x00F7,
        "SURFACE_PAINTING_WARP_F8" => 0x00F8,
        "SURFACE_PAINTING_WARP_F9" => 0x00F9,
        "SURFACE_PAINTING_WARP_FA" => 0x00FA,
        "SURFACE_PAINTING_WARP_FB" => 0x00FB,
        "SURFACE_PAINTING_WARP_FC" => 0x00FC,
        "SURFACE_WOBBLING_WARP" => 0x00FD,
        "SURFACE_TRAPDOOR" => 0x00FF,
        _ => 0,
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
pub(crate) fn closest_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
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
///
/// A tree of boxes with up to four branches, whose boxes a query tests together.
/// Each node halves its shapes along their longest axis and halves each half again.
#[derive(Clone)]
pub struct Bvh {
    /// The root first.
    nodes: Vec<Node>,
    pub shapes: Vec<Shape>,
    /// Tells this tree's `Near` lists from any other's.
    id: u64,
}
static TREES: AtomicU64 = AtomicU64::new(1);
/// Marks a branch that is a shape; the other bits are its index.
const LEAF: u32 = 1 << 31;
/// Branches a query may have waiting. A node adds at most three, and the tree halves
/// its shapes twice per node, so it is at most 16 nodes deep for every index that fits.
const WAITING: usize = 64;
#[derive(Clone, Copy)]
struct Node {
    /// Each axis of the four boxes' corners. NaN, which overlaps nothing, fills the
    /// unused branches.
    min: [Vec4; 3],
    max: [Vec4; 3],
    branch: [u32; 4],
}
impl Node {
    const EMPTY: Self = Self {
        min: [Vec4::NAN; 3],
        max: [Vec4::NAN; 3],
        branch: [0; 4],
    };
    fn set(&mut self, lane: usize, around: Aabb, branch: u32) {
        for axis in 0..3 {
            self.min[axis][lane] = around.min[axis];
            self.max[axis][lane] = around.max[axis];
        }
        self.branch[lane] = branch;
    }
    /// One bit for each branch whose box overlaps a box, given by its corners
    /// repeated across each axis.
    #[inline(always)]
    fn overlapping(&self, low: &[Vec4; 3], high: &[Vec4; 3]) -> u32 {
        (self.min[0].cmple(high[0])
            & self.min[1].cmple(high[1])
            & self.min[2].cmple(high[2])
            & self.max[0].cmpge(low[0])
            & self.max[1].cmpge(low[1])
            & self.max[2].cmpge(low[2]))
        .bitmask()
    }
}
#[inline(always)]
fn spread(point: Vec3) -> [Vec4; 3] {
    [point.x, point.y, point.z].map(Vec4::splat)
}

/// Groups of four shapes that a `Near` can list.
const NEAR_GROUPS: usize = 8;
/// A tree of no more shapes than this is as quick to walk as a list is to keep.
const SMALL_TREE: usize = 64;
/// The shapes of one tree whose boxes overlap a box around the character, in the
/// order a query visits them. A search inside that box reads this short list instead
/// of walking the tree, with the same result. The list stays right for as long as the
/// tree exists, wherever the character goes.
#[derive(Clone)]
pub struct Near {
    /// The tree listed; no tree has zero.
    tree: u64,
    cover: Aabb,
    /// The shapes listed, or none where more lie in the box than fit.
    count: Option<usize>,
    groups: [Node; NEAR_GROUPS],
}
impl Default for Near {
    fn default() -> Self {
        Self {
            tree: 0,
            cover: Aabb::sphere(Vec3::ZERO, 0.0),
            count: None,
            groups: [Node::EMPTY; NEAR_GROUPS],
        }
    }
}
impl Near {
    #[inline(always)]
    fn holds(&self, tree: u64, bounds: Aabb) -> bool {
        self.tree == tree
            && self.cover.min.cmple(bounds.min).all()
            && self.cover.max.cmpge(bounds.max).all()
    }
}
impl Bvh {
    pub fn new(shapes: Vec<Shape>) -> Self {
        let mut out = Self {
            nodes: Vec::with_capacity(shapes.len() / 2),
            shapes,
            id: TREES.fetch_add(1, Ordering::Relaxed),
        };
        let bounds: Vec<_> = out.shapes.iter().map(Shape::bounds).collect();
        let mut ids: Vec<_> = (0..out.shapes.len()).collect();
        if !ids.is_empty() {
            out.build(&bounds, &mut ids);
        }
        out
    }
    /// Adds the node over `ids` and returns its index.
    fn build(&mut self, bounds: &[Aabb], ids: &mut [usize]) -> u32 {
        let index = self.nodes.len();
        self.nodes.push(Node::EMPTY);
        let mut parts: Vec<&mut [usize]> = Vec::with_capacity(4);
        if ids.len() == 1 {
            parts.push(ids);
        } else {
            for half in halves(bounds, ids) {
                if half.len() == 1 {
                    parts.push(half);
                } else {
                    parts.extend(halves(bounds, half));
                }
            }
        }
        for (lane, part) in parts.into_iter().enumerate() {
            let around = enclosing(bounds, part);
            let branch = if part.len() == 1 {
                LEAF | part[0] as u32
            } else {
                self.build(bounds, part)
            };
            self.nodes[index].set(lane, around, branch);
        }
        index as u32
    }
    /// Visits every shape whose bounds overlap `bounds`, always in the same order:
    /// contacts push the character one after another, so the order matters.
    pub fn query(&self, bounds: Aabb, mut visit: impl FnMut(&Shape)) {
        self.walk(bounds, |index| {
            visit(&self.shapes[index]);
            true
        });
    }
    /// Makes `near` list this tree around `need`, with `margin` to spare, unless it
    /// already covers it.
    pub fn follow(&self, near: &mut Near, need: Aabb, margin: f32) {
        if self.shapes.len() <= SMALL_TREE || near.holds(self.id, need) {
            return;
        }
        near.tree = self.id;
        near.cover = Aabb {
            min: need.min - Vec3::splat(margin),
            max: need.max + Vec3::splat(margin),
        };
        let mut count = 0;
        // A partial list is never used. On overflow stop immediately and
        // fall back to the tree until the next change of neighbourhood.
        let complete = self.walk(near.cover, |index| {
            if count == 4 * NEAR_GROUPS {
                return false;
            }
            let group = &mut near.groups[count / 4];
            if count & 3 == 0 {
                *group = Node::EMPTY;
            }
            group.set(count % 4, self.shapes[index].bounds(), index as u32);
            count += 1;
            true
        });
        near.count = complete.then_some(count);
    }
    /// `query`, read from `near` where it covers `bounds`.
    #[inline]
    pub fn query_near(&self, near: Option<&Near>, bounds: Aabb, mut visit: impl FnMut(&Shape)) {
        match near {
            Some(
                near @ Near {
                    count: Some(count), ..
                },
            ) if near.holds(self.id, bounds) => {
                let (low, high) = (spread(bounds.min), spread(bounds.max));
                for group in &near.groups[..count.div_ceil(4)] {
                    let mut hits = group.overlapping(&low, &high);
                    while hits != 0 {
                        let lane = hits.trailing_zeros() as usize;
                        visit(&self.shapes[group.branch[lane] as usize]);
                        hits &= hits - 1;
                    }
                }
            }
            _ => self.query(bounds, visit),
        }
    }
    /// Returns false when the visitor requests early termination.
    fn walk(&self, bounds: Aabb, mut visit: impl FnMut(usize) -> bool) -> bool {
        if self.nodes.is_empty() {
            return true;
        }
        let (low, high) = (spread(bounds.min), spread(bounds.max));
        let mut waiting = [0u32; WAITING];
        let mut count = 0;
        let mut branch = 0;
        loop {
            if branch & LEAF != 0 {
                if !visit((branch & !LEAF) as usize) {
                    return false;
                }
            } else {
                let node = &self.nodes[branch as usize];
                let mut hits = node.overlapping(&low, &high);
                if hits != 0 {
                    // The first branch hit comes next; the others wait, last one deepest.
                    let first = hits.trailing_zeros();
                    hits &= hits - 1;
                    while hits != 0 {
                        let lane = 31 - hits.leading_zeros();
                        waiting[count] = node.branch[lane as usize];
                        count += 1;
                        hits ^= 1 << lane;
                    }
                    branch = node.branch[first as usize];
                    continue;
                }
            }
            if count == 0 {
                return true;
            }
            count -= 1;
            branch = waiting[count];
        }
    }
}
fn enclosing(bounds: &[Aabb], ids: &[usize]) -> Aabb {
    ids[1..]
        .iter()
        .fold(bounds[ids[0]], |all, &id| all.union(bounds[id]))
}
/// Sorts `ids` along the longest axis of their boxes and returns the two halves in the
/// order a query visits them: the second one first.
fn halves<'a>(bounds: &[Aabb], ids: &'a mut [usize]) -> [&'a mut [usize]; 2] {
    let all = enclosing(bounds, ids);
    let extent = all.max - all.min;
    let axis = if extent.x > extent.y && extent.x > extent.z {
        0
    } else if extent.y > extent.z {
        1
    } else {
        2
    };
    ids.sort_unstable_by(|&a, &b| bounds[a].center()[axis].total_cmp(&bounds[b].center()[axis]));
    let middle = ids.len() / 2;
    let (left, right) = ids.split_at_mut(middle);
    [right, left]
}

/// Slices of each axis that `Nearby` sorts its boxes into.
const SLICES: usize = 64;
/// Up to this many boxes, `Nearby` offers them all.
const FEW: usize = 8;

/// Narrows a search over boxes that never move to those near a query, without
/// testing each one. Per axis it keeps which boxes start no later than each
/// slice and which end no earlier, so any query costs the same few words.
#[derive(Clone)]
pub struct Nearby {
    count: usize,
    low: Vec3,
    /// Slices per metre.
    scale: Vec3,
    /// Words of one set of boxes, 64 boxes to a word.
    words: usize,
    /// For each axis and slice: the boxes starting at or before it, then the boxes
    /// ending at or after it.
    sets: Vec<u64>,
}
impl Nearby {
    pub fn new(boxes: &[Aabb]) -> Self {
        let all = boxes
            .iter()
            .copied()
            .reduce(Aabb::union)
            .unwrap_or(Aabb::sphere(Vec3::ZERO, 0.0));
        let mut out = Self {
            count: boxes.len(),
            low: all.min,
            scale: Vec3::splat(SLICES as f32) / (all.max - all.min).max(Vec3::splat(1e-3)),
            words: boxes.len().div_ceil(64),
            sets: Vec::new(),
        };
        out.sets = vec![0; 6 * SLICES * out.words];
        for (index, b) in boxes.iter().enumerate() {
            let (first, last) = (out.slices(b.min), out.slices(b.max));
            for axis in 0..3 {
                for slice in 0..SLICES {
                    for (set, member) in [slice >= first[axis], slice <= last[axis]]
                        .into_iter()
                        .enumerate()
                    {
                        if member {
                            let at = out.set(axis, set, slice) + index / 64;
                            out.sets[at] |= 1 << (index % 64);
                        }
                    }
                }
            }
        }
        out
    }
    /// The slice of each axis a point falls in. It never decreases along an axis,
    /// so boxes that overlap always share slices.
    fn slices(&self, point: Vec3) -> [usize; 3] {
        let at = (point - self.low) * self.scale;
        // The casts send anything below zero, and NaN, to the first slice.
        [at.x, at.y, at.z].map(|v| (v as usize).min(SLICES - 1))
    }
    fn set(&self, axis: usize, set: usize, slice: usize) -> usize {
        ((axis * 2 + set) * SLICES + slice) * self.words
    }
    /// Visits, in increasing order, the index of every box that may overlap
    /// `bounds`: all that do, and perhaps a few close ones, so callers still test
    /// each.
    /// Always inlined: most courses have no such boxes, and then each of the
    /// several searches per quarter control must cost only a test.
    #[inline(always)]
    pub fn near(&self, bounds: Aabb, mut visit: impl FnMut(usize)) {
        if self.count == 0 {
            return;
        }
        // Testing a few boxes costs less than finding their slices.
        let sliced = self.count > FEW;
        let mut at = [0; 6];
        if sliced {
            let (first, last) = (self.slices(bounds.min), self.slices(bounds.max));
            // Overlapping boxes start by the query's end and end from its start.
            for axis in 0..3 {
                at[axis] = self.set(axis, 0, last[axis]);
                at[axis + 3] = self.set(axis, 1, first[axis]);
            }
        }
        for word in 0..self.words {
            let mut bits = if sliced {
                at.iter()
                    .fold(u64::MAX, |bits, at| bits & self.sets[at + word])
            } else {
                (1 << self.count) - 1
            };
            while bits != 0 {
                visit(word * 64 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nearby_boxes_keep_every_overlap_in_order() {
        // A fixed pseudo-random stream: boxes and queries of many sizes.
        let mut state = 0x2026_1130_u64;
        let mut next = move |low: f32, high: f32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            low + (state >> 40) as f32 / (1u64 << 24) as f32 * (high - low)
        };
        for count in [0, 1, 8, 9, 63, 64, 65, 200] {
            let boxes: Vec<Aabb> = (0..count)
                .map(|_| {
                    let at = Vec3::new(next(-50.0, 50.0), next(-5.0, 90.0), next(-50.0, 50.0));
                    Aabb::sphere(at, next(0.0, 12.0))
                })
                .collect();
            let nearby = Nearby::new(&boxes);
            for _ in 0..2000 {
                let at = Vec3::new(next(-80.0, 80.0), next(-30.0, 120.0), next(-80.0, 80.0));
                let query = Aabb::sphere(at, next(0.0, 20.0));
                let mut found = Vec::new();
                nearby.near(query, |index| found.push(index));
                assert!(found.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(found.iter().all(|&i| i < count));
                let overlapping = |i: &usize| query.overlaps(boxes[*i]);
                assert_eq!(
                    found.into_iter().filter(overlapping).collect::<Vec<_>>(),
                    (0..count).filter(overlapping).collect::<Vec<_>>()
                );
            }
        }
    }
    /// The order of the two-branch tree this one replaced: a node, then the second
    /// half of its shapes, then the first.
    fn visit_order(bounds: &[Aabb], ids: &mut [usize], query: Aabb, out: &mut Vec<usize>) {
        if !query.overlaps(enclosing(bounds, ids)) {
            return;
        }
        if ids.len() == 1 {
            out.push(ids[0]);
        } else {
            for half in halves(bounds, ids) {
                visit_order(bounds, half, query, out);
            }
        }
    }
    #[test]
    fn four_branch_tree_keeps_the_two_branch_visit_order() {
        let mut state = 0x2026_1201_u64;
        let mut next = move |low: f32, high: f32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            low + (state >> 40) as f32 / (1u64 << 24) as f32 * (high - low)
        };
        for count in [0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 200, 1025] {
            // Spheres on a coarse grid, so that many centres tie along an axis.
            let shapes: Vec<Shape> = (0..count)
                .map(|_| Shape::Sphere {
                    center: Vec3::new(next(-9.0, 9.0), next(-2.0, 3.0), next(-9.0, 9.0)).round(),
                    radius: next(0.1, 2.0),
                })
                .collect();
            let bounds: Vec<_> = shapes.iter().map(Shape::bounds).collect();
            let tree = Bvh::new(shapes);
            for _ in 0..500 {
                let at = Vec3::new(next(-12.0, 12.0), next(-5.0, 6.0), next(-12.0, 12.0));
                let query = Aabb::sphere(at, next(0.0, 6.0));
                let mut found = Vec::new();
                tree.query(query, |shape| {
                    let at = tree.shapes.iter().position(|s| std::ptr::eq(s, shape));
                    found.push(at.unwrap());
                });
                let mut expected = Vec::new();
                if count > 0 {
                    let mut ids: Vec<_> = (0..count).collect();
                    visit_order(&bounds, &mut ids, query, &mut expected);
                }
                assert_eq!(found, expected, "{count} shapes");
            }
        }
    }
    /// The shapes a search visits, in order.
    fn found(search: impl FnOnce(&mut dyn FnMut(&Shape))) -> Vec<*const Shape> {
        let mut out = Vec::new();
        search(&mut |shape| out.push(shape as *const Shape));
        out
    }
    #[test]
    fn near_lists_answer_every_search_as_the_tree_does() {
        let mut state = 0x2026_1202_u64;
        let mut next = move |low: f32, high: f32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            low + (state >> 40) as f32 / (1u64 << 24) as f32 * (high - low)
        };
        let mut sphere = |spread: f32| Shape::Sphere {
            center: Vec3::new(
                next(-spread, spread),
                next(-2.0, 2.0),
                next(-spread, spread),
            ),
            radius: next(0.1, 1.0),
        };
        // Sparse enough for most lists to fit, dense enough for some not to.
        let tree = Bvh::new((0..300).map(|_| sphere(14.0)).collect());
        let other = Bvh::new((0..20).map(|_| sphere(3.0)).collect());
        let mut near = Near::default();
        let mut state = 0x2026_1203_u64;
        let mut next = move |low: f32, high: f32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            low + (state >> 40) as f32 / (1u64 << 24) as f32 * (high - low)
        };
        let (mut listed, mut full) = (0, 0);
        for _ in 0..3000 {
            let at = Vec3::new(next(-16.0, 16.0), next(-4.0, 4.0), next(-16.0, 16.0));
            tree.follow(&mut near, Aabb::sphere(at, next(0.5, 6.0)), 0.4);
            listed += usize::from(near.count.is_some_and(|count| count > 0));
            full += usize::from(near.count.is_none());
            for _ in 0..8 {
                let shift = Vec3::new(next(-2.0, 2.0), next(-2.0, 2.0), next(-2.0, 2.0));
                let query = Aabb::sphere(at + shift, next(0.0, 2.5));
                for searched in [&tree, &other] {
                    assert_eq!(
                        found(|see| searched.query_near(Some(&near), query, see)),
                        found(|see| searched.query(query, see))
                    );
                }
            }
        }
        assert!(listed > 300 && full > 30, "{listed} listed, {full} full");
    }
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
