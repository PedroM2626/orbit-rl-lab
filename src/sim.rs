use crate::{
    collision::{Aabb, Bvh, Shape},
    level::{active, Collectible, Level, NoveltyReward, RewardConfig, RouteReward, Spawn},
};
use glam::{EulerRot, Quat, Vec3};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::Arc;

pub const OBS_DIM: usize = 64;
pub const ACTION_DIM: usize = 5;
pub const CONTROL_DT: f32 = 1.0 / 30.0;
const SUBSTEPS: usize = 4;
const DT: f32 = CONTROL_DT / SUBSTEPS as f32;
pub const BODY_RADIUS: f32 = 0.45;
/// Lateral steering acceleration (m/s²) on slide terrain.
const SLIDE_STEER: f32 = 14.0;
/// Swimming: stroke speed of a jump press, horizontal speed limit, vertical drag, dive speed and gravity scale.
const SWIM_STROKE: f32 = 6.5;
const SWIM_SPEED: f32 = 6.0;
const WATER_DRAG: f32 = 2.5;
const WATER_DIVE: f32 = 12.0;
const WATER_GRAVITY: f32 = 0.15;
/// FLUDD water economy (gameplay-based approximations, not decoded): hover seconds on a full tank, rocket charge
/// time and launch speed, rocket cost (fraction of the tank), turbo seconds on a full tank, refill rate in water.
const HOVER_SECONDS: f32 = 5.0;
const ROCKET_CHARGE: f32 = 0.5;
const ROCKET_SPEED: f32 = 22.0;
const ROCKET_COST: f32 = 0.4;
const TURBO_SECONDS: f32 = 8.0;
const WATER_REFILL_PER_SECOND: f32 = 40.0;
/// Sunshine calibration. The game's parameter tables (data/params.szs) are in game units per Mario update, and
/// Mario's integrator moves 1/4 of a unit-velocity per call; if the update runs 120 times a second (this is an
/// inference: 4 calls per 30 Hz frame), one unit of velocity is 0.3 m/s. Each constant names its parameter.
const SUN_UNIT: f32 = 0.3;
const SUN_RUN_MAX: f32 = 32.0 * SUN_UNIT; // run.prm mMaxSpeed
const SUN_RUN_ADD: f32 = 1.1 * SUN_UNIT; // run.prm mAddBase
const SUN_RUN_DIV: f32 = 0.023256; // run.prm mAddVelDiv
const SUN_RUN_BRAKE: f32 = 5.0 * SUN_UNIT; // run.prm mDecBrake
const SUN_RUN_CAP: f32 = 80.0 * SUN_UNIT; // newmario.prm mRunningMax
const SUN_TURBO: f32 = 80.0 * SUN_UNIT; // mario.prm mDashMax: forward speed is pinned while the turbo sprays
const SUN_FALL_MAX: f32 = 75.0 * SUN_UNIT; // fallProcess: -75
const SUN_JUMP1: f32 = 42.0 * SUN_UNIT; // setStatusToJumping: first jump force (hard-coded 42)
const SUN_JUMP2: f32 = 52.0 * SUN_UNIT; // jump.prm mSecJumpForce
const SUN_JUMP3: f32 = 75.0 * SUN_UNIT; // jump.prm mUltraJumpForce
const SUN_TRI_ENABLE: f32 = 25.0 * SUN_UNIT; // jump.prm mTriJumpEnableSp
const SUN_HOVER_RISE: f32 = 2.3; // watergun.prm mHHoverHeight (230 units)
const SUN_HOVER_RATE: f32 = 0.02 * SUN_UNIT * 100.0; // hhover.prm mAccelRate: vy = rate * (target - y)
const SUN_HOVER_BRAKE: f32 = 0.985; // hhover.prm mBrake
const SUN_HOVER_ACCEL: f32 = 32.0 * 0.01 * SUN_UNIT; // diving.prm mAccelControl times the full stick magnitude
const SUN_HOVER_KICK: f32 = 10.0 * SUN_UNIT; // setStatusToJumping: rocket/hover entry vy = 10
const SUN_SWIM_FORWARD: f32 = 0.3 * 32.0 * 0.03125 * SUN_UNIT; // swim.prm mMoveSp (full stick, per call)
const SUN_SWIM_BRAKE: f32 = 0.97; // swim.prm mMoveBrake
const SUN_SWIM_GRAVITY: f32 = 0.05 * SUN_UNIT; // swim.prm mGravity
const SUN_JUMP_GRAVITY: f32 = 1.0 * SUN_UNIT; // jump.prm mGravity, also applied while swimming
const SUN_SWIM_WAIT_BUOYANCY: f32 = 2.0; // swim.prm mWaitBouyancy
const SUN_SWIM_MOVE_BUOYANCY: f32 = 1.8; // swim.prm mMoveBouyancy
const SUN_SWIM_VERTICAL_BRAKE: f32 = 0.6; // swim.prm mUpDownBrake
const SUN_SWIM_FLOAT: f32 = 0.8; // swim.prm mFloatHeight (80 units): buoyancy depth and how deep the feet stay
const SUN_SWIM_UP: f32 = 8.0 * SUN_UNIT; // swim.prm mFloatUp, per call while the jump button is held
const SUN_SWIM_SINK: f32 = 8.0 * SUN_UNIT; // swim.prm mWaitSinkSpeed, per call while crouching

/// A static mesh that vanishes once the character has stood on it for `seconds`.
pub struct CollapseMesh {
    mesh: usize,
    bvh: Bvh,
    bounds: Aabb,
    seconds: f32,
    /// Stage-signal gates: the mesh exists only while `require` is on and `block` is off.
    require: Option<usize>,
    block: Option<usize>,
}
pub struct MovingMesh {
    pub mesh: usize,
    pub local_bvh: Bvh,
    pub bounds: Aabb,
}
#[derive(Clone, Copy)]
enum Support {
    Platform(usize),
    Mesh(usize),
    /// A static mesh that collapses after being stood on.
    Collapse(usize),
}
#[derive(Clone, Copy)]
enum SpawnTrigger {
    Requirements,
    Switch(usize),
    Breakable(usize),
}
#[derive(Clone, Copy, PartialEq)]
enum SpawnAt {
    Authored,
    Player,
    Source,
}
#[derive(Clone, Copy)]
struct CompiledSpawnRule {
    trigger: SpawnTrigger,
    at: SpawnAt,
    lifetime_steps: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum AreaShape {
    Box,
    Cylinder,
    Sphere,
}
#[derive(Clone, Copy)]
struct CompiledArea {
    index: usize,
    signal: usize,
    enable: Option<usize>,
    shape: AreaShape,
    latch: bool,
    inverse: Quat,
    /// Bounding sphere used to skip the exact test for a distant player.
    centre: Vec3,
    reach_squared: f32,
}
#[derive(Clone, Copy, PartialEq)]
enum LogicKind {
    Reverse,
    Follow,
    Timer,
}
#[derive(Clone, Copy)]
struct CompiledLogic {
    index: usize,
    kind: LogicKind,
    output: usize,
    input: usize,
    sleep: Option<usize>,
}
#[derive(Clone, Copy)]
struct CompiledFieldGate {
    require: Option<usize>,
    block: Option<usize>,
    sleep: Option<usize>,
    run: Option<usize>,
    /// Position of the follow motion at time zero (the field's authored place).
    base: Vec3,
}
#[derive(Clone, Copy)]
struct CompiledFireBar {
    hazard: usize,
    sleep: Option<usize>,
    up: Vec3,
    front: Vec3,
    reach: f32,
}

/// A route polyline with cumulative arc lengths, for the continuous route reward.
pub struct CompiledRoute {
    points: Vec<Vec3>,
    cumulative: Vec<f32>,
    total: f32,
    cfg: RouteReward,
}
impl CompiledRoute {
    fn new(cfg: &RouteReward) -> Self {
        let mut cumulative = vec![0.0];
        for w in cfg.points.windows(2) {
            cumulative.push(cumulative.last().unwrap() + w[0].distance(w[1]));
        }
        let total = *cumulative.last().unwrap();
        Self {
            points: cfg.points.clone(),
            cumulative,
            total,
            cfg: cfg.clone(),
        }
    }
    /// Closest approach `(arc length, distance)` to the route among points whose arc length lies in `[lo, hi]`.
    fn project(&self, p: Vec3, lo: f32, hi: f32) -> Option<(f32, f32)> {
        let first = self
            .cumulative
            .partition_point(|&s| s < lo)
            .saturating_sub(1)
            .min(self.points.len() - 2);
        let mut best: Option<(f32, f32)> = None;
        for i in first..self.points.len() - 1 {
            if self.cumulative[i] > hi {
                break;
            }
            let (a, b) = (self.points[i], self.points[i + 1]);
            let ab = b - a;
            let len2 = ab.length_squared();
            if len2 <= 1e-12 {
                continue;
            }
            let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
            let s = (self.cumulative[i] + t * len2.sqrt()).clamp(lo, hi);
            let d = p.distance(a + ab * t);
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((s, d));
            }
        }
        best
    }
    fn point_at(&self, s: f32) -> Vec3 {
        let s = s.clamp(0.0, self.total);
        let i = self
            .cumulative
            .partition_point(|&c| c <= s)
            .saturating_sub(1)
            .min(self.points.len() - 2);
        let len = self.cumulative[i + 1] - self.cumulative[i];
        let t = if len > 1e-9 {
            (s - self.cumulative[i]) / len
        } else {
            0.0
        };
        self.points[i].lerp(self.points[i + 1], t)
    }
}
/// One surface triangle of a body of water, with its horizontal bounds.
struct WaterTriangle {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    depth: f32,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
}
impl WaterTriangle {
    fn new(a: Vec3, b: Vec3, c: Vec3, depth: f32) -> Self {
        Self {
            a,
            b,
            c,
            depth,
            min_x: a.x.min(b.x).min(c.x),
            max_x: a.x.max(b.x).max(c.x),
            min_z: a.z.min(b.z).min(c.z),
            max_z: a.z.max(b.z).max(c.z),
        }
    }
    /// The surface height above `p` when `p` is below this surface and within `depth` of it.
    fn surface_at(&self, p: Vec3) -> Option<f32> {
        if p.x < self.min_x || p.x > self.max_x || p.z < self.min_z || p.z > self.max_z {
            return None;
        }
        let d = (self.b.z - self.c.z) * (self.a.x - self.c.x)
            + (self.c.x - self.b.x) * (self.a.z - self.c.z);
        if d.abs() < 1e-12 {
            return None;
        }
        let l1 = ((self.b.z - self.c.z) * (p.x - self.c.x)
            + (self.c.x - self.b.x) * (p.z - self.c.z))
            / d;
        let l2 = ((self.c.z - self.a.z) * (p.x - self.c.x)
            + (self.a.x - self.c.x) * (p.z - self.c.z))
            / d;
        let l3 = 1.0 - l1 - l2;
        if l1.min(l2).min(l3) < -1e-6 {
            return None;
        }
        let surface = l1 * self.a.y + l2 * self.b.y + l3 * self.c.y;
        (p.y < surface && p.y > surface - self.depth).then_some(surface)
    }
}
/// The variant's resolved reward settings (level `reward` overridden by `variant.reward`).
pub struct CompiledReward {
    goal_weight: f32,
    goal_clamp: f32,
    goal_best: bool,
    goal_target: Option<Vec3>,
    waypoint_scale: f32,
    route: Option<CompiledRoute>,
    novelty: Option<NoveltyReward>,
    idle_steps: u32,
}
impl CompiledReward {
    fn new(cfg: &RewardConfig) -> Self {
        let goal = cfg.goal_progress.as_ref();
        Self {
            goal_weight: goal.map_or(0.02, |g| g.weight),
            goal_clamp: goal.map_or(2.0, |g| g.clamp),
            goal_best: goal.is_some_and(|g| g.mode == "best"),
            goal_target: goal.and_then(|g| g.target),
            waypoint_scale: cfg.waypoint_scale.unwrap_or(1.0),
            route: cfg.route.as_ref().map(CompiledRoute::new),
            novelty: cfg.novelty.clone(),
            idle_steps: cfg.idle_steps.unwrap_or(0),
        }
    }
}

pub struct CompiledLevel {
    pub level: Level,
    pub reward: CompiledReward,
    /// `terrain: "slide"`: every floor is slippery.
    pub slide: bool,
    /// The level uses the `sunshine` physics profile (FLUDD works when `level.fludd` is set).
    sunshine: bool,
    /// Indices of the active FLUDD refills in `level.refills`.
    refills: Vec<usize>,
    water: Vec<WaterTriangle>,
    pub variant: String,
    pub spawn: Spawn,
    pub spawn_waypoint: Option<usize>,
    pub time_scale: f32,
    pub max_steps: u32,
    pub goal: Option<usize>,
    pub bvh: Bvh,
    pub moving: Vec<usize>,
    pub waypoints: Vec<usize>,
    pub ordered_waypoints: Vec<usize>,
    pub coins: Vec<usize>,
    collectible_rules: Vec<CompiledSpawnRule>,
    requirement_spawns: Vec<usize>,
    timed_collectibles: Vec<usize>,
    switch_collectibles: Vec<Vec<usize>>,
    breakable_collectibles: Vec<Vec<usize>>,
    pub switches: Vec<usize>,
    pub breakables: Vec<usize>,
    breakable_shapes: Vec<Shape>,
    pub enemies: Vec<usize>,
    pub hazards: Vec<Shape>,
    /// Stage-signal names (Galaxy switch bits), interned per variant.
    pub signal_names: Vec<String>,
    areas: Vec<CompiledArea>,
    logic: Vec<CompiledLogic>,
    /// Per `level.gravity_fields` entry: signal gates/follower (None for plain static fields).
    field_gates: Vec<Option<CompiledFieldGate>>,
    /// Initial per-field activity (all signals off) and zero offsets, for `gravity_at`.
    field_active0: Vec<bool>,
    field_offset0: Vec<Vec3>,
    fire_bars: Vec<CompiledFireBar>,
    pub moving_bounds: Vec<Aabb>,
    pub moving_meshes: Vec<MovingMesh>,
    collapse_meshes: Vec<CollapseMesh>,
    /// Indices of the active replay clones in `level.clones`.
    clones: Vec<usize>,
}
impl CompiledLevel {
    /// Whether a point is under the surface of any active body of water.
    pub fn in_water(&self, p: Vec3) -> bool {
        self.water_surface(p).is_some()
    }
    /// The highest water surface above a point that is under water.
    pub fn water_surface(&self, p: Vec3) -> Option<f32> {
        self.water
            .iter()
            .filter_map(|w| w.surface_at(p))
            .fold(None, |best, s| Some(best.map_or(s, |b: f32| b.max(s))))
    }
    pub fn new(mut level: Level, variant: &str) -> Result<Self, String> {
        level.validate()?;
        level.prepare_paths();
        let variant = if variant.is_empty() {
            level.default_variant.clone()
        } else {
            variant.to_string()
        };
        let v = level.variants.iter().find(|v| v.id == variant);
        if v.is_none() && !(variant.is_empty() && level.variants.is_empty()) {
            return Err(format!("unknown variant: {variant}"));
        }
        let spawn_waypoint = v
            .and_then(|v| v.spawn_waypoint.as_ref())
            .and_then(|id| level.waypoints.iter().position(|w| &w.id == id));
        let spawn = if let Some(spawn) = v.and_then(|v| v.spawn.clone()) {
            spawn
        } else if let Some(index) = spawn_waypoint {
            let waypoint = &level.waypoints[index];
            Spawn {
                position: waypoint.position,
                yaw: waypoint.yaw,
            }
        } else {
            level.spawn.clone()
        };
        let time_scale = v.map_or(1.0, |v| v.time_scale);
        let max_steps = v.and_then(|v| v.max_steps).unwrap_or(level.max_steps);
        let goal = v
            .and_then(|v| v.goal_star.as_ref())
            .and_then(|id| level.collectibles.iter().position(|c| &c.id == id));
        let reward = CompiledReward::new(&level.reward.merged(v.and_then(|v| v.reward.as_ref())));
        let mut shapes = Vec::new();
        let mut moving = Vec::new();
        let mut moving_bounds = Vec::new();
        for (i, p) in level
            .platforms
            .iter()
            .enumerate()
            .filter(|(_, p)| active(&p.variants, &variant))
        {
            if let Some(motion) = &p.motion {
                moving.push(i);
                let r = if p.shape == "sphere" {
                    p.radius
                } else {
                    p.size.length() * 0.5
                } + motion.amplitude.abs();
                moving_bounds.push(motion_bounds(p.position, r, motion));
            } else {
                shapes.push(Shape::platform(p, 0.0));
            }
        }
        let mut moving_meshes = Vec::new();
        let mut collapse_meshes = Vec::new();
        for (mesh_index, m) in level
            .meshes
            .iter()
            .enumerate()
            .filter(|(_, m)| active(&m.variants, &variant))
        {
            let (position, rotation) = m.pose(0.0);
            let gated = m.require_signal.is_some() || m.block_signal.is_some();
            let collapses = (m.collapse.is_some() || gated) && m.motion.is_none();
            let mut collapse_shapes = Vec::new();
            let mut local_shapes = Vec::new();
            for (i, t) in m.triangles.iter().enumerate() {
                let surface = m.surfaces.get(i).map_or("", |s| s.as_str());
                let local_vertices = [
                    m.vertices[t[0] as usize],
                    m.vertices[t[1] as usize],
                    m.vertices[t[2] as usize],
                ];
                let shape = Shape::Triangle {
                    vertices: if m.motion.is_some() {
                        local_vertices
                    } else {
                        local_vertices.map(|v| position + rotation * v)
                    },
                    lethal: surface.contains("DEATH"),
                    damage: surface.contains("BURNING")
                        || surface.contains("DAMAGE")
                        || surface.contains("NEEDLE"),
                    surface_velocity: m.surface_velocity,
                };
                if m.motion.is_some() {
                    local_shapes.push(shape);
                } else if collapses {
                    collapse_shapes.push(shape);
                } else {
                    shapes.push(shape);
                }
            }
            if collapses {
                let mut points = m.vertices.iter().map(|&v| position + rotation * v);
                let first = points.next().unwrap_or(position);
                let bounds = points.fold(Aabb::sphere(first, 0.0), |b, v| {
                    b.union(Aabb::sphere(v, 0.0))
                });
                collapse_meshes.push(CollapseMesh {
                    mesh: mesh_index,
                    bvh: Bvh::new(collapse_shapes),
                    bounds,
                    seconds: m.collapse.as_ref().map_or(f32::INFINITY, |c| c.seconds),
                    require: None,
                    block: None,
                });
            }
            if let Some(motion) = &m.motion {
                let radius = m.vertices.iter().map(|v| v.length()).fold(0.0, f32::max)
                    + motion.amplitude.abs();
                moving_meshes.push(MovingMesh {
                    mesh: mesh_index,
                    local_bvh: Bvh::new(local_shapes),
                    bounds: motion_bounds(m.position, radius, motion),
                });
            }
        }
        let waypoints: Vec<usize> = level
            .waypoints
            .iter()
            .enumerate()
            .filter(|(_, w)| active(&w.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let ordered_waypoints = waypoints
            .iter()
            .copied()
            .filter(|&i| level.waypoints[i].ordered)
            .collect();
        let coins = level
            .collectibles
            .iter()
            .enumerate()
            .filter(|(_, c)| active(&c.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let collectible_rules: Vec<CompiledSpawnRule> = level
            .collectibles
            .iter()
            .map(|item| {
                let Some(spawn) = &item.spawn else {
                    return CompiledSpawnRule {
                        trigger: SpawnTrigger::Requirements,
                        at: SpawnAt::Authored,
                        lifetime_steps: 0,
                    };
                };
                let at = match spawn.at.as_str() {
                    "player" => SpawnAt::Player,
                    "source" => SpawnAt::Source,
                    _ => SpawnAt::Authored,
                };
                let trigger = match spawn.trigger.as_str() {
                    "requirements" => SpawnTrigger::Requirements,
                    "switch" => SpawnTrigger::Switch(
                        level
                            .switches
                            .iter()
                            .position(|s| Some(&s.id) == spawn.source.as_ref())
                            .unwrap(),
                    ),
                    "breakable" => SpawnTrigger::Breakable(
                        level
                            .breakables
                            .iter()
                            .position(|b| Some(&b.id) == spawn.source.as_ref())
                            .unwrap(),
                    ),
                    _ => unreachable!("validated spawn trigger"),
                };
                CompiledSpawnRule {
                    trigger,
                    at,
                    lifetime_steps: spawn.lifetime_steps,
                }
            })
            .collect();
        let mut requirement_spawns = Vec::new();
        let mut timed_collectibles = Vec::new();
        let mut switch_collectibles = vec![Vec::new(); level.switches.len()];
        let mut breakable_collectibles = vec![Vec::new(); level.breakables.len()];
        for (i, item) in level.collectibles.iter().enumerate() {
            if !active(&item.variants, &variant) {
                continue;
            }
            let rule = collectible_rules[i];
            match rule.trigger {
                SpawnTrigger::Requirements if item.spawn.is_some() => requirement_spawns.push(i),
                SpawnTrigger::Switch(source) => switch_collectibles[source].push(i),
                SpawnTrigger::Breakable(source) => breakable_collectibles[source].push(i),
                _ => {}
            }
            if rule.lifetime_steps > 0 {
                timed_collectibles.push(i);
            }
        }
        let switches = level
            .switches
            .iter()
            .enumerate()
            .filter(|(_, s)| active(&s.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let breakables: Vec<usize> = level
            .breakables
            .iter()
            .enumerate()
            .filter(|(_, b)| active(&b.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let breakable_shapes = breakables
            .iter()
            .map(|&i| {
                let b = &level.breakables[i];
                Shape::Box {
                    center: b.position,
                    half: b.size * 0.5,
                    rotation: Quat::IDENTITY,
                }
            })
            .collect();
        let enemies = level
            .enemies
            .iter()
            .enumerate()
            .filter(|(_, e)| active(&e.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let hazards = level
            .hazards
            .iter()
            .filter(|h| active(&h.variants, &variant) && h.fire_bar.is_none())
            .map(|h| Shape::Box {
                center: h.position,
                half: h.size * 0.5,
                rotation: Quat::from_euler(EulerRot::XYZ, h.rotation.x, h.rotation.y, h.rotation.z),
            })
            .collect();
        let mut signal_names: Vec<String> = Vec::new();
        let mut intern = |name: &str| {
            signal_names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| {
                    signal_names.push(name.to_owned());
                    signal_names.len() - 1
                })
        };
        let mut areas = Vec::new();
        for (index, a) in level
            .switch_areas
            .iter()
            .enumerate()
            .filter(|(_, a)| active(&a.variants, &variant))
        {
            let q = Quat::from_euler(EulerRot::XYZ, a.rotation.x, a.rotation.y, a.rotation.z);
            let shape = match a.shape.as_str() {
                "cylinder" => AreaShape::Cylinder,
                "sphere" => AreaShape::Sphere,
                _ => AreaShape::Box,
            };
            let (centre, reach) = match shape {
                AreaShape::Sphere => (a.position, a.radius),
                AreaShape::Cylinder => (
                    a.position + q * Vec3::Y * (a.size.y * 0.5),
                    (a.radius * a.radius + a.size.y * a.size.y * 0.25).sqrt(),
                ),
                AreaShape::Box => (
                    a.position + q * Vec3::Y * (a.size.y * 0.5),
                    a.size.length() * 0.5,
                ),
            };
            areas.push(CompiledArea {
                index,
                signal: intern(&a.signal),
                enable: a.enable_signal.as_deref().map(&mut intern),
                shape,
                latch: a.mode == "latch",
                inverse: q.conjugate(),
                centre,
                reach_squared: (reach + 1e-3) * (reach + 1e-3),
            });
        }
        let mut logic = Vec::new();
        for (index, l) in level
            .signal_logic
            .iter()
            .enumerate()
            .filter(|(_, l)| active(&l.variants, &variant))
        {
            logic.push(CompiledLogic {
                index,
                kind: match l.kind.as_str() {
                    "reverse" => LogicKind::Reverse,
                    "timer" => LogicKind::Timer,
                    _ => LogicKind::Follow,
                },
                output: intern(&l.output),
                input: intern(&l.input),
                sleep: l.sleep_signal.as_deref().map(&mut intern),
            });
        }
        let mut fire_bars = Vec::new();
        for (index, h) in level
            .hazards
            .iter()
            .enumerate()
            .filter(|(_, h)| active(&h.variants, &variant))
        {
            let Some(bar) = &h.fire_bar else { continue };
            let q = Quat::from_euler(EulerRot::XYZ, h.rotation.x, h.rotation.y, h.rotation.z);
            let tip = bar.stick_distance + bar.ball_spacing * (bar.balls - 1) as f32;
            fire_bars.push(CompiledFireBar {
                hazard: index,
                sleep: h.sleep_signal.as_deref().map(&mut intern),
                up: q * Vec3::Y,
                front: q * Vec3::Z,
                reach: (tip * tip + bar.lift * bar.lift).sqrt() + bar.sensor_radius,
            });
        }
        for collapsing in collapse_meshes.iter_mut() {
            let mesh = &level.meshes[collapsing.mesh];
            collapsing.require = mesh.require_signal.as_deref().map(&mut intern);
            collapsing.block = mesh.block_signal.as_deref().map(&mut intern);
        }
        let field_gates: Vec<Option<CompiledFieldGate>> = level
            .gravity_fields
            .iter()
            .map(|f| {
                let follow = f.follow.as_ref();
                if f.require_signal.is_none()
                    && f.block_signal.is_none()
                    && f.sleep_signal.is_none()
                    && follow.is_none()
                {
                    return None;
                }
                Some(CompiledFieldGate {
                    require: f.require_signal.as_deref().map(&mut intern),
                    block: f.block_signal.as_deref().map(&mut intern),
                    sleep: f.sleep_signal.as_deref().map(&mut intern),
                    run: follow
                        .and_then(|x| x.run_signal.as_deref())
                        .map(&mut intern),
                    base: follow.map_or(Vec3::ZERO, |x| x.motion.path_position(Vec3::ZERO, 0.0)),
                })
            })
            .collect();
        let field_active0 = field_gates
            .iter()
            .map(|g| g.is_none_or(|g| g.require.is_none() && g.sleep.is_none()))
            .collect();
        let field_offset0 = vec![Vec3::ZERO; field_gates.len()];
        let slide = level.terrain == "slide";
        let level_sunshine = level.physics_profile == "sunshine";
        let level_refills: Vec<usize> = level
            .refills
            .iter()
            .enumerate()
            .filter(|(_, r)| active(&r.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let level_clones: Vec<usize> = level
            .clones
            .iter()
            .enumerate()
            .filter(|(_, c)| active(&c.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let water = level
            .water
            .iter()
            .filter(|w| active(&w.variants, &variant))
            .flat_map(|w| {
                w.triangles.iter().map(move |t| {
                    WaterTriangle::new(
                        w.vertices[t[0] as usize],
                        w.vertices[t[1] as usize],
                        w.vertices[t[2] as usize],
                        w.depth,
                    )
                })
            })
            .collect();
        Ok(Self {
            level,
            reward,
            slide,
            sunshine: level_sunshine,
            refills: level_refills,
            water,
            variant,
            spawn,
            spawn_waypoint,
            time_scale,
            max_steps,
            goal,
            bvh: Bvh::new(shapes),
            moving,
            moving_bounds,
            moving_meshes,
            collapse_meshes,
            clones: level_clones,
            waypoints,
            ordered_waypoints,
            coins,
            collectible_rules,
            requirement_spawns,
            timed_collectibles,
            switch_collectibles,
            breakable_collectibles,
            switches,
            breakables,
            breakable_shapes,
            enemies,
            hazards,
            signal_names,
            areas,
            logic,
            field_gates,
            field_active0,
            field_offset0,
            fire_bars,
        })
    }
    /// Gravity before any signal is on or any follower has moved (episode start).
    pub fn gravity_at(&self, p: Vec3) -> Vec3 {
        self.gravity_with(p, &self.field_active0, &self.field_offset0)
    }
    /// Gravity with per-field activity and follower offsets (see `State::update_gravity_fields`).
    /// A translated field is evaluated at `p - offset`, which moves all its geometry.
    pub fn gravity_with(&self, p: Vec3, field_active: &[bool], field_offset: &[Vec3]) -> Vec3 {
        let mut priority = i32::MIN;
        let mut sum = Vec3::ZERO;
        let mut magnitude = 0.0f32;
        let mut found = false;
        for (i, f) in self
            .level
            .gravity_fields
            .iter()
            .enumerate()
            .filter(|(_, f)| active(&f.variants, &self.variant))
        {
            let q = p - field_offset[i];
            if !field_active[i] || !f.contains(q) || f.priority < priority {
                continue;
            }
            if f.priority > priority {
                priority = f.priority;
                sum = Vec3::ZERO;
                magnitude = 0.0;
            }
            sum += f.acceleration(q);
            magnitude = magnitude.max(if f.kind == "uniform" {
                f.vector.length()
            } else {
                f.strength
            });
            found = true;
        }
        if found {
            sum.normalize_or_zero() * magnitude
        } else {
            self.level.gravity.vector
        }
    }
}

fn motion_bounds(position: Vec3, radius: f32, motion: &crate::level::Motion) -> Aabb {
    let mut bounds = Aabb::sphere(position, radius);
    for &point in &motion.path {
        bounds = bounds.union(Aabb::sphere(point + motion.path_offset, radius));
    }
    bounds
}

#[derive(Clone, Serialize)]
pub struct State {
    pub position: Vec3,
    pub velocity: Vec3,
    pub up: Vec3,
    pub facing: Vec3,
    pub grounded: bool,
    pub health: u32,
    pub coins: u32,
    pub red_coins: u32,
    pub purple_coins: u32,
    pub blue_coins: u32,
    pub stars: u32,
    pub time: f32,
    pub steps: u32,
    pub terminated: bool,
    pub truncated: bool,
    pub success: bool,
    pub enemy_kills: u32,
    pub deaths: u32,
    /// Fraction of the reward route covered so far (high-water mark; 0 without a route).
    pub route_progress: f32,
    /// Distinct novelty cells visited this episode (0 without a novelty reward).
    pub novelty_cells: u32,
    /// Whether the character was in water at the last substep.
    pub in_water: bool,
    /// FLUDD tank (0 when the level has no FLUDD).
    pub water: f32,
    #[serde(skip)]
    rocket_charge: f32,
    /// Height the hover nozzle is rising to (NaN when not hovering).
    #[serde(skip)]
    hover_target: f32,
    /// Per collapsible mesh: seconds left once triggered (negative: not stood on yet) and whether it is gone.
    #[serde(skip)]
    collapse_timer: Vec<f32>,
    #[serde(skip)]
    collapsed: Vec<bool>,
    /// Per moving mesh with a `trigger_delay`: simulation time the motion started (negative: not yet)
    /// and how long the character has stood on it so far.
    #[serde(skip)]
    trigger_start: Vec<f32>,
    #[serde(skip)]
    trigger_stand: Vec<f32>,
    /// The character's position after every action, for the replay clones.
    #[serde(skip)]
    history: Vec<Vec3>,
    #[serde(skip)]
    route_best: f32,
    #[serde(skip)]
    goal_best: f32,
    #[serde(skip)]
    novelty: HashMap<(i32, i32, i32), u32>,
    #[serde(skip)]
    novelty_paid: f32,
    #[serde(skip)]
    idle: u32,
    #[serde(skip)]
    pub collected: Vec<bool>,
    #[serde(skip)]
    pub collectible_spawned: Vec<bool>,
    #[serde(skip)]
    pub collectible_positions: Vec<Vec3>,
    #[serde(skip)]
    pub collectible_ttl: Vec<u32>,
    #[serde(skip)]
    pub expired_collectibles: Vec<bool>,
    #[serde(skip)]
    pub activated_switches: Vec<bool>,
    #[serde(skip)]
    pub broken_breakables: Vec<bool>,
    /// Per compiled switch area: whether it currently writes its signal.
    #[serde(skip)]
    area_on: Vec<bool>,
    /// Stage signals (Galaxy zone/global switch bits), indexed like `signal_names`.
    #[serde(skip)]
    pub signals: Vec<bool>,
    /// Per `level.gravity_fields` entry: gated activity and follower translation.
    #[serde(skip)]
    field_active: Vec<bool>,
    #[serde(skip)]
    field_offset: Vec<Vec3>,
    #[serde(skip)]
    follow_clock: Vec<f32>,
    #[serde(skip)]
    follow_on: Vec<bool>,
    /// Per compiled logic node: whether it currently writes its output.
    #[serde(skip)]
    logic_on: Vec<bool>,
    /// Per compiled logic node: seconds left on a started timer (negative: idle).
    #[serde(skip)]
    timer_left: Vec<f32>,
    /// Per compiled fire bar: accumulated rotation, advanced only while awake.
    #[serde(skip)]
    fire_angle: Vec<f32>,
    #[serde(skip)]
    pub enemy_health: Vec<u32>,
    #[serde(skip)]
    pub visited_waypoints: Vec<bool>,
    #[serde(skip)]
    pub next_waypoint: usize,
    #[serde(skip)]
    respawn: Option<Spawn>,
    #[serde(skip)]
    respawn_waypoint: Option<usize>,
    #[serde(skip)]
    support: Option<Support>,
    #[serde(skip)]
    ground_velocity: Vec3,
    #[serde(skip)]
    wall_normal: Vec3,
    #[serde(skip)]
    coyote: f32,
    #[serde(skip)]
    wall_timer: f32,
    #[serde(skip)]
    jump_held: bool,
    #[serde(skip)]
    spin_held: bool,
    #[serde(skip)]
    crouch_held: bool,
    #[serde(skip)]
    ground_pound: bool,
    #[serde(skip)]
    jump_combo: u32,
    #[serde(skip)]
    last_jump: f32,
    #[serde(skip)]
    invulnerable: f32,
    #[serde(skip)]
    spin_cooldown: f32,
    #[serde(skip)]
    pub seed: u64,
}
impl State {
    pub fn new(c: &CompiledLevel, seed: u64) -> Self {
        let up = (-c.gravity_at(c.spawn.position)).normalize_or_zero();
        let (_, z) = tangent(up);
        let facing = Quat::from_axis_angle(up, c.spawn.yaw) * z;
        let mut visited_waypoints = vec![false; c.level.waypoints.len()];
        let mut next_waypoint = 0;
        let mut respawn = None;
        let mut respawn_waypoint = None;
        if let Some(index) = c.spawn_waypoint {
            visited_waypoints[index] = true;
            if c.level.waypoints[index].respawn {
                respawn = Some(c.spawn.clone());
                respawn_waypoint = Some(index);
            }
            if let Some(position) = c.ordered_waypoints.iter().position(|&i| i == index) {
                for &i in &c.ordered_waypoints[..=position] {
                    visited_waypoints[i] = true;
                }
                next_waypoint = position + 1;
            }
        }
        // An episode that starts partway along the route (an anchor spawn) is not paid for the part behind it.
        let route_best = c.reward.route.as_ref().map_or(0.0, |r| {
            r.project(c.spawn.position, 0.0, r.total)
                .filter(|&(_, d)| d <= r.cfg.corridor)
                .map_or(0.0, |(s, _)| s)
        });
        let route_progress = c
            .reward
            .route
            .as_ref()
            .map_or(0.0, |r| route_best / r.total);
        Self {
            route_progress,
            novelty_cells: 0,
            in_water: false,
            water: c.level.fludd.as_ref().map_or(0.0, |f| f.water_max),
            rocket_charge: 0.0,
            hover_target: f32::NAN,
            collapse_timer: vec![-1.0; c.collapse_meshes.len()],
            collapsed: vec![false; c.collapse_meshes.len()],
            trigger_start: vec![-1.0; c.moving_meshes.len()],
            trigger_stand: vec![0.0; c.moving_meshes.len()],
            history: if c.clones.is_empty() {
                Vec::new()
            } else {
                Vec::with_capacity(c.max_steps as usize + 1)
            },
            route_best,
            goal_best: f32::INFINITY,
            novelty: HashMap::new(),
            novelty_paid: 0.0,
            idle: 0,
            position: c.spawn.position,
            velocity: Vec3::ZERO,
            up,
            facing,
            grounded: false,
            health: 8,
            coins: 0,
            red_coins: 0,
            purple_coins: 0,
            blue_coins: 0,
            stars: 0,
            time: 0.0,
            steps: 0,
            terminated: false,
            truncated: false,
            success: false,
            enemy_kills: 0,
            deaths: 0,
            collected: vec![false; c.level.collectibles.len()],
            collectible_spawned: c
                .level
                .collectibles
                .iter()
                .map(|item| item.spawn.is_none())
                .collect(),
            collectible_positions: c
                .level
                .collectibles
                .iter()
                .map(|item| item.position)
                .collect(),
            collectible_ttl: vec![0; c.level.collectibles.len()],
            expired_collectibles: vec![false; c.level.collectibles.len()],
            activated_switches: vec![false; c.level.switches.len()],
            broken_breakables: vec![false; c.level.breakables.len()],
            area_on: vec![false; c.areas.len()],
            signals: vec![false; c.signal_names.len()],
            field_active: c.field_active0.clone(),
            field_offset: c.field_offset0.clone(),
            follow_clock: vec![0.0; c.field_active0.len()],
            follow_on: vec![false; c.field_active0.len()],
            logic_on: vec![false; c.logic.len()],
            timer_left: vec![-1.0; c.logic.len()],
            fire_angle: c
                .fire_bars
                .iter()
                .map(|f| {
                    c.level.hazards[f.hazard]
                        .fire_bar
                        .as_ref()
                        .map_or(0.0, |b| b.phase)
                })
                .collect(),
            enemy_health: c.level.enemies.iter().map(|e| e.health).collect(),
            visited_waypoints,
            next_waypoint,
            respawn,
            respawn_waypoint,
            support: None,
            ground_velocity: Vec3::ZERO,
            wall_normal: Vec3::ZERO,
            coyote: 0.0,
            wall_timer: 0.0,
            jump_held: false,
            spin_held: false,
            crouch_held: false,
            ground_pound: false,
            jump_combo: 0,
            last_jump: -10.0,
            invulnerable: 0.0,
            spin_cooldown: 0.0,
            seed,
        }
    }
    /// Gravity at `p` under this episode's gated and moving fields.
    pub fn gravity_here(&self, c: &CompiledLevel, p: Vec3) -> Vec3 {
        c.gravity_with(p, &self.field_active, &self.field_offset)
    }
    pub fn done(&self) -> bool {
        self.terminated || self.truncated
    }
    /// Accumulated rotation (radians) of the `k`-th compiled fire bar.
    pub fn fire_bar_angle(&self, k: usize) -> f32 {
        self.fire_angle[k]
    }
    pub fn waypoint_count(&self) -> u32 {
        self.visited_waypoints
            .iter()
            .filter(|&&visited| visited)
            .count() as u32
    }
    fn try_respawn(&mut self, c: &CompiledLevel) -> bool {
        if !self.terminated || self.success {
            return false;
        }
        let Some(spawn) = self.respawn.clone() else {
            return false;
        };
        self.deaths += 1;
        self.position = spawn.position;
        self.velocity = Vec3::ZERO;
        let gravity = c.gravity_with(spawn.position, &self.field_active, &self.field_offset);
        self.up = (-gravity).normalize_or_zero();
        let (_, forward) = tangent(self.up);
        self.facing = Quat::from_axis_angle(self.up, spawn.yaw) * forward;
        self.health = 8;
        self.terminated = false;
        self.grounded = false;
        self.support = None;
        self.ground_velocity = Vec3::ZERO;
        self.wall_normal = Vec3::ZERO;
        self.coyote = 0.0;
        self.wall_timer = 0.0;
        self.jump_held = false;
        self.spin_held = false;
        self.crouch_held = false;
        self.ground_pound = false;
        self.invulnerable = 1.0;
        self.spin_cooldown = 0.0;
        true
    }
    /// The goal point: the reward's explicit `target`, else the goal star once it has appeared.
    fn goal_point(&self, c: &CompiledLevel) -> Option<Vec3> {
        c.reward.goal_target.or_else(|| {
            c.goal
                .filter(|&i| self.collectible_spawned[i])
                .map(|i| self.collectible_positions[i])
        })
    }
    fn goal_distance(&self, c: &CompiledLevel) -> f32 {
        self.goal_point(c)
            .map_or(0.0, |p| self.position.distance(p))
    }
    /// Where each active replay clone is now: the character's own path, `delay_seconds` ago.
    pub fn clone_positions(&self, c: &CompiledLevel) -> Vec<(usize, Vec3)> {
        c.clones
            .iter()
            .filter_map(|&i| {
                let delay = (c.level.clones[i].delay_seconds / CONTROL_DT).ceil() as usize;
                let at = (self.steps as usize).checked_sub(delay + 1)?;
                self.history.get(at).map(|&p| (i, p))
            })
            .collect()
    }
    fn touch_clones(&mut self, c: &CompiledLevel) {
        for (i, position) in self.clone_positions(c) {
            let clone = &c.level.clones[i];
            if self.position.distance(position) > BODY_RADIUS + clone.radius {
                continue;
            }
            if clone.kind == "kill" {
                self.terminated = true;
            } else {
                self.damage(self.position - position);
            }
        }
    }
    /// Pays `weight` per meter of new route progress; returns whether progress was made.
    fn route_step(&mut self, c: &CompiledLevel, reward: &mut f32) -> bool {
        let Some(route) = &c.reward.route else {
            return false;
        };
        if route.cfg.require_grounded && !self.grounded {
            return false;
        }
        let lo = (self.route_best - route.cfg.lookbehind).max(0.0);
        let hi = (self.route_best + route.cfg.lookahead).min(route.total);
        let Some((s, distance)) = route.project(self.position, lo, hi) else {
            return false;
        };
        if distance > route.cfg.corridor || s <= self.route_best {
            return false;
        }
        *reward += route.cfg.weight * (s - self.route_best);
        self.route_best = s;
        self.route_progress = s / route.total;
        true
    }
    /// Count-based exploration bonus for the current grid cell.
    fn novelty_step(&mut self, c: &CompiledLevel) -> f32 {
        let Some(cfg) = &c.reward.novelty else {
            return 0.0;
        };
        if cfg.grounded_only && !self.grounded {
            return 0.0;
        }
        let vertical = cfg.vertical_cell.unwrap_or(cfg.cell);
        let key = (
            (self.position.x / cfg.cell).floor() as i32,
            (self.position.y / vertical).floor() as i32,
            (self.position.z / cfg.cell).floor() as i32,
        );
        let visits = self.novelty.entry(key).or_insert(0);
        let mut pay = cfg.bonus * cfg.revisit_decay.powi(*visits as i32);
        *visits += 1;
        if *visits == 1 {
            pay = cfg.bonus;
            self.novelty_cells = self.novelty.len() as u32;
        }
        if cfg.budget > 0.0 {
            pay = pay.min((cfg.budget - self.novelty_paid).max(0.0));
        }
        self.novelty_paid += pay;
        pay
    }
    fn damage(&mut self, direction: Vec3) {
        if self.invulnerable > 0.0 {
            return;
        }
        self.health = self.health.saturating_sub(2);
        self.invulnerable = 1.0;
        self.velocity += direction.normalize_or_zero() * 5.0 + self.up * 5.0;
        if self.health == 0 {
            self.terminated = true;
        }
    }
    fn requirements_met(&self, item: &Collectible) -> bool {
        let r = &item.requires;
        self.coins >= r.coins
            && self.red_coins >= r.red_coins
            && self.purple_coins >= r.purple_coins
            && self.blue_coins >= r.blue_coins
            && self.stars >= r.stars
            && self.enemy_kills >= r.enemy_kills
            && self.waypoint_count() >= r.waypoints
    }
    fn spawn_collectible(&mut self, c: &CompiledLevel, i: usize, source_position: Vec3) {
        if self.collectible_spawned[i] || self.collected[i] || self.expired_collectibles[i] {
            return;
        }
        let rule = c.collectible_rules[i];
        self.collectible_positions[i] = match rule.at {
            SpawnAt::Authored => c.level.collectibles[i].position,
            SpawnAt::Player => self.position,
            SpawnAt::Source => source_position,
        };
        self.collectible_spawned[i] = true;
        self.collectible_ttl[i] = rule.lifetime_steps;
    }
    fn spawn_requirement_collectibles(&mut self, c: &CompiledLevel) {
        for &i in &c.requirement_spawns {
            if !self.collectible_spawned[i] && self.requirements_met(&c.level.collectibles[i]) {
                self.spawn_collectible(c, i, Vec3::ZERO);
            }
        }
    }
    fn spawn_source_collectibles(
        &mut self,
        c: &CompiledLevel,
        trigger: SpawnTrigger,
        source_position: Vec3,
    ) {
        let items = match trigger {
            SpawnTrigger::Switch(source) => &c.switch_collectibles[source],
            SpawnTrigger::Breakable(source) => &c.breakable_collectibles[source],
            SpawnTrigger::Requirements => return,
        };
        for &i in items {
            self.spawn_collectible(c, i, source_position);
        }
    }
    /// `landed` is true on the substep where the pound hits the ground; switches
    /// need that impact, while breakables are smashed on contact during the dive.
    fn interact_ground_pound(&mut self, c: &CompiledLevel, landed: bool) {
        for &i in &c.switches {
            if !landed || self.activated_switches[i] {
                continue;
            }
            let switch = &c.level.switches[i];
            if self.position.distance_squared(switch.position)
                > (BODY_RADIUS + switch.radius).powi(2)
            {
                continue;
            }
            self.activated_switches[i] = true;
            self.spawn_source_collectibles(c, SpawnTrigger::Switch(i), switch.position);
        }
        for (j, &i) in c.breakables.iter().enumerate() {
            if self.broken_breakables[i]
                || c.breakable_shapes[j]
                    .contact(self.position, BODY_RADIUS)
                    .is_none()
            {
                continue;
            }
            self.broken_breakables[i] = true;
            self.spawn_source_collectibles(
                c,
                SpawnTrigger::Breakable(i),
                c.level.breakables[i].position,
            );
        }
    }
    fn collect_collectible(&mut self, c: &CompiledLevel, i: usize, reward: &mut f32) {
        if self.collected[i]
            || !self.collectible_spawned[i]
            || !self.requirements_met(&c.level.collectibles[i])
        {
            return;
        }
        let item = &c.level.collectibles[i];
        if self
            .position
            .distance_squared(self.collectible_positions[i])
            > (BODY_RADIUS + item.radius).powi(2)
        {
            return;
        }
        self.collected[i] = true;
        self.collectible_ttl[i] = 0;
        match item.kind.as_str() {
            "red_coin" => {
                self.red_coins += 1;
                self.coins += item.value;
                self.health = (self.health + 1).min(8);
                *reward += 0.2;
            }
            "blue_coin" => {
                // Sunshine blue coins are traded in separately; they are not coins.
                self.blue_coins += item.value;
                *reward += 0.1;
            }
            "purple_coin" => {
                // Galaxy purple coins feed their own counter, not the coin total.
                self.purple_coins += item.value;
                *reward += 0.1;
            }
            "coin" => {
                self.coins += item.value;
                self.health = (self.health + 1).min(8);
                *reward += 0.1;
            }
            _ => {
                self.stars += 1;
                *reward += 10.0;
                if c.goal.is_none() || c.goal == Some(i) {
                    self.success = true;
                    self.terminated = true;
                    *reward += 25.0;
                }
            }
        }
    }
    fn advance_collectible_timers(&mut self, c: &CompiledLevel) {
        for &i in &c.timed_collectibles {
            if !self.collectible_spawned[i] || self.collected[i] || self.collectible_ttl[i] == 0 {
                continue;
            }
            self.collectible_ttl[i] -= 1;
            if self.collectible_ttl[i] == 0 {
                self.collectible_spawned[i] = false;
                self.expired_collectibles[i] = true;
            }
        }
    }
    /// Galaxy `SwitchArea` update, run every substep with the player's feet position.
    /// A `latch` area is evaluated only while off and then stays on; a `hold` area
    /// follows the player. Several areas may write one signal: it is their OR.
    fn update_switch_areas(&mut self, c: &CompiledLevel) {
        let feet = self.position - self.up * BODY_RADIUS;
        for (k, area) in c.areas.iter().enumerate() {
            let spec = &c.level.switch_areas[area.index];
            if spec.ground_only && !self.grounded {
                continue;
            }
            if area.latch && self.area_on[k] {
                continue;
            }
            let inside = feet.distance_squared(area.centre) <= area.reach_squared
                && area.enable.is_none_or(|s| self.signals[s])
                && {
                    let local = area.inverse * (feet - spec.position);
                    match area.shape {
                        AreaShape::Sphere => local.length_squared() < spec.radius * spec.radius,
                        AreaShape::Cylinder => {
                            local.y >= 0.0
                                && local.y < spec.size.y
                                && local.x * local.x + local.z * local.z < spec.radius * spec.radius
                        }
                        AreaShape::Box => {
                            let half = spec.size * 0.5;
                            local.x >= -half.x
                                && local.x < half.x
                                && local.y >= 0.0
                                && local.y < spec.size.y
                                && local.z >= -half.z
                                && local.z < half.z
                        }
                    }
                };
            self.area_on[k] = inside;
        }
        self.signals.fill(false);
        for (k, area) in c.areas.iter().enumerate() {
            if self.area_on[k] {
                self.signals[area.signal] = true;
            }
        }
    }
    /// Refreshes gated gravity fields and moves followers from the signals of the previous
    /// substep. A follower restarts from its authored place on each rising edge of its run
    /// signal and freezes where it is when the signal drops.
    fn update_gravity_fields(&mut self, c: &CompiledLevel) {
        for (i, gate) in c.field_gates.iter().enumerate() {
            let Some(gate) = gate else { continue };
            self.field_active[i] = gate.require.is_none_or(|s| self.signals[s])
                && gate.block.is_none_or(|s| !self.signals[s])
                && gate.sleep.is_none_or(|s| self.signals[s]);
            let Some(follow) = &c.level.gravity_fields[i].follow else {
                continue;
            };
            let run = gate.run.is_none_or(|s| self.signals[s]);
            if run {
                if !self.follow_on[i] {
                    self.follow_clock[i] = 0.0;
                }
                self.follow_clock[i] += DT * c.time_scale;
                self.field_offset[i] = follow
                    .motion
                    .path_position(Vec3::ZERO, self.follow_clock[i])
                    - gate.base;
            }
            self.follow_on[i] = run;
        }
    }
    /// Signal logic nodes run after the areas, in file order, on the signals written so
    /// far. A node's output is OR-ed into its signal like an area's.
    fn update_signal_logic(&mut self, c: &CompiledLevel) {
        for (k, node) in c.logic.iter().enumerate() {
            let input = self.signals[node.input];
            match node.kind {
                LogicKind::Reverse => self.logic_on[k] = !input,
                LogicKind::Follow => self.logic_on[k] = input,
                LogicKind::Timer => {
                    if self.logic_on[k] || node.sleep.is_some_and(|s| !self.signals[s]) {
                        // Fired timers stay on; a sleeping timer is frozen.
                    } else {
                        if self.timer_left[k] < 0.0 && input {
                            self.timer_left[k] = c.level.signal_logic[node.index].duration;
                        }
                        if self.timer_left[k] > 0.0 {
                            self.timer_left[k] -= DT * c.time_scale;
                            if self.timer_left[k] <= 0.0 {
                                self.logic_on[k] = true;
                            }
                        }
                    }
                }
            }
            if self.logic_on[k] {
                self.signals[node.output] = true;
            }
        }
    }
    /// Rotates every awake fire bar and damages the player when the closest point of
    /// any stick is within the sensor reach. A sleeping bar neither rotates nor hurts.
    fn update_fire_bars(&mut self, c: &CompiledLevel) {
        for (k, bar) in c.fire_bars.iter().enumerate() {
            if bar.sleep.is_some_and(|s| !self.signals[s]) {
                continue;
            }
            let hazard = &c.level.hazards[bar.hazard];
            let Some(spec) = &hazard.fire_bar else {
                continue;
            };
            self.fire_angle[k] = (self.fire_angle[k] + spec.angular_speed * DT * c.time_scale)
                .rem_euclid(std::f32::consts::TAU);
            let reach = bar.reach + BODY_RADIUS;
            if self.position.distance_squared(hazard.position) > reach * reach {
                continue;
            }
            let front = Quat::from_axis_angle(bar.up, self.fire_angle[k]) * bar.front;
            let lift = bar.up * spec.lift;
            let tip = spec.stick_distance + spec.ball_spacing * (spec.balls - 1) as f32;
            for stick in 0..spec.sticks {
                let direction = Quat::from_axis_angle(
                    bar.up,
                    std::f32::consts::TAU * stick as f32 / spec.sticks as f32,
                ) * front;
                let start = hazard.position + direction * spec.stick_distance + lift;
                let end = hazard.position + direction * tip + lift;
                let segment = end - start;
                let t = ((self.position - start).dot(segment)
                    / segment.length_squared().max(1e-12))
                .clamp(0.0, 1.0);
                let nearest = start + segment * t;
                let offset = self.position - nearest;
                if offset.length_squared() < (BODY_RADIUS + spec.sensor_radius).powi(2) {
                    self.damage(offset);
                    break;
                }
            }
        }
    }
    pub fn step(&mut self, c: &CompiledLevel, action: &[f32]) -> f32 {
        if self.done() {
            return 0.0;
        }
        let before = self.goal_distance(c);
        let items_before =
            self.coins + self.red_coins + self.purple_coins + self.blue_coins + self.stars;
        let mut progressed = false;
        let action = [
            action[0].clamp(-1.0, 1.0),
            action[1].clamp(-1.0, 1.0),
            action[2],
            action[3],
            action[4],
        ];
        let jump = action[2] > 0.5 && !self.jump_held;
        let spin = action[4] > 0.5
            && !self.spin_held
            && self.spin_cooldown <= 0.0
            && c.level.physics_profile == "galaxy";
        self.jump_held = action[2] > 0.5;
        self.spin_held = action[4] > 0.5;
        if spin {
            self.spin_cooldown = 0.6;
            if !self.grounded {
                self.velocity += self.up * 2.0;
            }
        }
        let crouch = action[3] > 0.5;
        if crouch && !self.crouch_held && !self.grounded && !jump {
            self.ground_pound = true;
        }
        self.crouch_held = crouch;
        let mut reward = -0.002;
        for sub in 0..SUBSTEPS {
            self.update_gravity_fields(c);
            let gravity = c.gravity_with(self.position, &self.field_active, &self.field_offset);
            if gravity.length_squared() > 1e-6 {
                self.up = -gravity.normalize();
            }
            let water_surface = if c.water.is_empty() {
                None
            } else {
                c.water_surface(self.position)
            };
            let in_water = water_surface.is_some();
            self.in_water = in_water;
            if in_water {
                self.ground_pound = false;
            }
            let (right, forward) = tangent(self.up);
            let desired = (right * action[0] + forward * action[1]).clamp_length_max(1.0);
            let mut vertical = self.up * self.velocity.dot(self.up);
            let mut planar = self.velocity - vertical;
            let speed = planar.length();
            if self.grounded {
                self.position += self.ground_velocity * DT;
            }
            if let Some(support) = self.support {
                let pose = |time| match support {
                    Support::Platform(i) => c.level.platforms[i].pose(time),
                    Support::Mesh(i) => c.level.meshes[c.moving_meshes[i].mesh].pose(time),
                    Support::Collapse(_) => (Vec3::ZERO, Quat::IDENTITY),
                };
                let (old_time, new_time) = match support {
                    Support::Mesh(i) => (
                        self.mesh_clock(c, i, self.time),
                        self.mesh_clock(c, i, self.time + DT),
                    ),
                    _ => (self.time * c.time_scale, (self.time + DT) * c.time_scale),
                };
                let (oldp, oldq) = pose(old_time);
                let (newp, newq) = pose(new_time);
                let local = oldq.conjugate() * (self.position - oldp);
                self.position = newp + newq * local;
            }
            if jump && sub == 0 {
                if in_water && !self.grounded && !c.sunshine {
                    // A swim stroke.
                    vertical = self.up * SWIM_STROKE;
                    self.coyote = 0.0;
                } else if self.grounded || self.coyote > 0.0 {
                    let jump_speed;
                    if crouch && speed > 3.0 {
                        jump_speed = 8.0;
                        planar = planar.normalize_or_zero() * 17.0;
                    } else if crouch {
                        jump_speed = 16.0;
                        planar = -self.facing * 3.5;
                    } else if desired.length_squared() > 0.5
                        && self.facing.dot(desired.normalize()) < -0.6
                        && speed > 5.0
                    {
                        jump_speed = 15.0;
                        planar = desired.normalize() * 5.0;
                    } else {
                        self.jump_combo =
                            if self.time - self.last_jump < 1.15 && (c.sunshine || speed > 4.0) {
                                (self.jump_combo % 3) + 1
                            } else {
                                1
                            };
                        if c.sunshine {
                            // jump = force + speed multiplier * run speed; the triple jump needs mTriJumpEnableSp.
                            if self.jump_combo == 3 && speed < SUN_TRI_ENABLE {
                                self.jump_combo = 1;
                            }
                            let (force, mult, xz) = match self.jump_combo {
                                2 => (SUN_JUMP2, 0.25, 0.8),
                                3 => (SUN_JUMP3, 0.15, 1.0),
                                _ => (SUN_JUMP1, 0.25, 0.8),
                            };
                            jump_speed = force + mult * speed;
                            planar *= xz;
                        } else {
                            jump_speed = match self.jump_combo {
                                2 => 13.0,
                                3 => 16.0,
                                _ => 11.5,
                            };
                        }
                    }
                    vertical = self.up * jump_speed;
                    self.last_jump = self.time;
                    self.grounded = false;
                    self.coyote = 0.0;
                    self.support = None;
                } else if self.wall_timer > 0.0 {
                    planar = self.wall_normal * 10.0;
                    vertical = self.up * 12.0;
                    self.wall_timer = 0.0;
                }
            }
            let mut max_speed = if self.grounded && crouch { 4.0 } else { 10.0 };
            let mut acceleration = if self.grounded { 50.0 } else { 17.0 };
            if in_water {
                max_speed = SWIM_SPEED;
                acceleration = 20.0;
            }
            // FLUDD (Sunshine): the spin button works the equipped nozzle.
            let mut fludd_gravity = None;
            let mut hovering = false;
            let mut dashing = false;
            if let Some(fludd) = c.level.fludd.as_ref().filter(|_| c.sunshine) {
                let pressing = action[4] > 0.5 && self.water > 0.0;
                if in_water {
                    self.water = (self.water + WATER_REFILL_PER_SECOND * DT).min(fludd.water_max);
                }
                if !pressing {
                    self.rocket_charge = 0.0;
                }
                match fludd.nozzle.as_str() {
                    "hover" if pressing && !self.grounded && !in_water => {
                        // Hover (rocketing() for the hover nozzle): vy = mAccelRate * (target - y), the target being
                        // mHHoverHeight above where it started; forward speed decays by mBrake and is steered by
                        // the stick. The water rate is a gameplay approximation.
                        self.water -= fludd.water_max / HOVER_SECONDS * DT;
                        let height = self.position.dot(self.up);
                        if self.hover_target.is_nan() {
                            self.hover_target = height + SUN_HOVER_RISE;
                            if vertical.dot(self.up) < SUN_HOVER_KICK {
                                vertical = self.up * SUN_HOVER_KICK;
                            }
                        } else {
                            vertical = self.up * (SUN_HOVER_RATE * (self.hover_target - height));
                        }
                        planar *= SUN_HOVER_BRAKE;
                        planar += desired * (desired.length() * SUN_HOVER_ACCEL);
                        fludd_gravity = Some(0.0);
                        hovering = true;
                    }
                    "rocket" if pressing && self.grounded => {
                        self.rocket_charge += DT;
                        if self.rocket_charge >= ROCKET_CHARGE {
                            self.rocket_charge = 0.0;
                            self.water -= fludd.water_max * ROCKET_COST;
                            vertical = self.up * ROCKET_SPEED;
                            self.grounded = false;
                            self.support = None;
                        }
                    }
                    "turbo" if pressing && self.grounded => {
                        self.water -= fludd.water_max / TURBO_SECONDS * DT;
                        dashing = true;
                    }
                    _ => {}
                }
                self.water = self.water.max(0.0);
            }
            if !hovering {
                self.hover_target = f32::NAN;
            }
            // Slide terrain: no ground friction and only gentle steering while moving.
            let sliding = c.slide && self.grounded && planar.length() > 1.0;
            let sunshine_ground = c.sunshine && self.grounded && !in_water && !sliding;
            let sunshine_swim = c.sunshine && in_water;
            if sunshine_ground || sunshine_swim {
                let mag = desired.length();
                if mag > 0.001 {
                    let turning = self.facing.lerp(desired.normalize(), (DT * 14.0).min(1.0));
                    self.facing = (turning - self.up * turning.dot(self.up)).normalize_or_zero();
                }
                let direction = if mag > 0.001 {
                    self.facing
                } else {
                    planar.normalize_or_zero()
                };
                let mut forward = planar.length();
                if sunshine_swim {
                    // doSwimming: forward += stick * mMoveSp / 32; forward *= mMoveBrake.
                    forward = (forward + SUN_SWIM_FORWARD * mag * mag) * SUN_SWIM_BRAKE;
                } else if dashing {
                    forward = SUN_TURBO;
                } else {
                    // doRunning: the stick magnitude is quadratic; accelerate toward it, brake above it.
                    let target = SUN_RUN_MAX * mag * mag;
                    if forward < target {
                        forward += SUN_RUN_ADD - SUN_RUN_DIV * forward;
                    } else if forward > target {
                        // The game subtracts mDecBrake above the target and so oscillates around it; settling at the
                        // target instead keeps the cruising speed steady.
                        forward = (forward - SUN_RUN_BRAKE).max(target);
                    }
                    forward = forward.clamp(0.0, SUN_RUN_CAP);
                }
                planar = direction * forward;
            } else if hovering {
                if desired.length_squared() > 0.001 {
                    let turning = self.facing.lerp(desired.normalize(), (DT * 14.0).min(1.0));
                    self.facing = (turning - self.up * turning.dot(self.up)).normalize_or_zero();
                }
            } else if desired.length_squared() > 0.001 {
                if sliding {
                    let direction = planar.normalize_or_zero();
                    let side = desired - direction * desired.dot(direction);
                    let kept = planar.length();
                    planar = (planar + side * (SLIDE_STEER * DT)).normalize_or_zero() * kept;
                } else {
                    // Preserve momentum above running speed (long jump), with gradual drag.
                    let target = desired * max_speed;
                    let delta = (target - planar).clamp_length_max(acceleration * DT);
                    planar += delta;
                }
                let turning = self.facing.lerp(desired.normalize(), (DT * 14.0).min(1.0));
                self.facing = (turning - self.up * turning.dot(self.up)).normalize_or_zero();
            } else if self.grounded && !sliding {
                planar *= (1.0 - 12.0 * DT).max(0.0);
            }
            if in_water && !c.sunshine {
                planar *= (1.0 - 1.5 * DT).max(0.0);
            }
            if self.ground_pound && !self.grounded {
                vertical = -self.up * 24.0;
            }
            // Releasing jump shortens ascent.
            let mut gscale = if !self.jump_held && vertical.dot(self.up) > 0.0 {
                1.65
            } else {
                1.0
            };
            if let Some(scale) = fludd_gravity {
                gscale = scale;
            }
            if in_water && !c.sunshine {
                gscale = WATER_GRAVITY;
                vertical *= (1.0 - WATER_DRAG * DT).max(0.0);
                if crouch {
                    vertical -= self.up * (WATER_DIVE * DT);
                }
            }
            if let (true, Some(surface)) = (c.sunshine, water_surface) {
                // doSwimming: swim gravity, then buoyancy that grows with depth up to mFloatHeight, then the
                // vertical brake, then the jump gravity that fallProcess adds. Holding jump swims up, crouching sinks.
                let feet = self.position.dot(self.up) - BODY_RADIUS;
                let still = desired.length_squared() < 1e-6;
                let buoyancy = if still {
                    SUN_SWIM_WAIT_BUOYANCY
                } else {
                    SUN_SWIM_MOVE_BUOYANCY
                };
                let mut vy = vertical.dot(self.up) - SUN_SWIM_GRAVITY;
                vy += ((surface - feet) / SUN_SWIM_FLOAT).clamp(0.0, 1.0) * buoyancy * SUN_UNIT;
                if self.jump_held {
                    vy += SUN_SWIM_UP;
                }
                if crouch {
                    vy -= SUN_SWIM_SINK;
                }
                vy = vy * SUN_SWIM_VERTICAL_BRAKE - SUN_JUMP_GRAVITY;
                vertical = self.up * vy;
                gscale = 0.0;
            }
            self.velocity = planar + vertical + gravity * DT * gscale;
            self.velocity = self.velocity.clamp_length_max(65.0);
            if c.sunshine {
                let down = self.velocity.dot(self.up);
                if down < -SUN_FALL_MAX {
                    self.velocity -= self.up * (down + SUN_FALL_MAX);
                }
            }
            self.position += self.velocity * DT;
            if let (true, Some(surface)) = (c.sunshine, water_surface) {
                // swimMain: the feet are held at least mFloatHeight below the surface.
                let limit = surface - SUN_SWIM_FLOAT + BODY_RADIUS;
                let height = self.position.dot(self.up);
                if height > limit {
                    self.position -= self.up * (height - limit);
                    if self.velocity.dot(self.up) > 0.0 {
                        self.velocity -= self.up * self.velocity.dot(self.up);
                    }
                }
            }
            self.grounded = false;
            self.support = None;
            self.ground_velocity = Vec3::ZERO;
            let broad = Aabb::sphere(self.position, BODY_RADIUS + 0.6);
            for _ in 0..2 {
                c.bvh.query(broad, |shape| {
                    if let Some((normal, depth)) = shape.contact(self.position, BODY_RADIUS) {
                        if matches!(shape, Shape::Triangle { lethal: true, .. }) {
                            self.terminated = true;
                        }
                        if matches!(shape, Shape::Triangle { damage: true, .. }) {
                            self.damage(normal);
                        }
                        let velocity = if let Shape::Triangle {
                            surface_velocity, ..
                        } = shape
                        {
                            *surface_velocity
                        } else {
                            Vec3::ZERO
                        };
                        self.resolve(normal, depth, None, velocity);
                    }
                });
                for (j, &i) in c.moving.iter().enumerate() {
                    if !broad.overlaps(c.moving_bounds[j]) {
                        continue;
                    }
                    let shape =
                        Shape::platform(&c.level.platforms[i], (self.time + DT) * c.time_scale);
                    if let Some((normal, depth)) = shape.contact(self.position, BODY_RADIUS) {
                        self.resolve(normal, depth, Some(Support::Platform(i)), Vec3::ZERO);
                    }
                }
                for (j, collapsing) in c.collapse_meshes.iter().enumerate() {
                    if self.collapsed[j]
                        || !collapsing.require.is_none_or(|s| self.signals[s])
                        || !collapsing.block.is_none_or(|s| !self.signals[s])
                        || !broad.overlaps(collapsing.bounds)
                    {
                        continue;
                    }
                    collapsing.bvh.query(broad, |shape| {
                        if let Some((normal, depth)) = shape.contact(self.position, BODY_RADIUS) {
                            if matches!(shape, Shape::Triangle { lethal: true, .. }) {
                                self.terminated = true;
                            }
                            if matches!(shape, Shape::Triangle { damage: true, .. }) {
                                self.damage(normal);
                            }
                            self.resolve(normal, depth, Some(Support::Collapse(j)), Vec3::ZERO);
                        }
                    });
                }
                for (j, moving) in c.moving_meshes.iter().enumerate() {
                    if !broad.overlaps(moving.bounds) {
                        continue;
                    }
                    let mesh = &c.level.meshes[moving.mesh];
                    let (position, rotation) = mesh.pose(self.mesh_clock(c, j, self.time + DT));
                    let local_position = rotation.conjugate() * (self.position - position);
                    moving.local_bvh.query(
                        Aabb::sphere(local_position, BODY_RADIUS + 0.6),
                        |shape| {
                            let local = rotation.conjugate() * (self.position - position);
                            if let Some((normal, depth)) = shape.contact(local, BODY_RADIUS) {
                                if matches!(shape, Shape::Triangle { lethal: true, .. }) {
                                    self.terminated = true;
                                }
                                if matches!(shape, Shape::Triangle { damage: true, .. }) {
                                    self.damage(rotation * normal);
                                }
                                self.resolve(
                                    rotation * normal,
                                    depth,
                                    Some(Support::Mesh(j)),
                                    mesh.surface_velocity,
                                );
                            }
                        },
                    );
                }
            }
            // Collapsing meshes: standing on one starts its countdown; at zero it is gone for good.
            if let (true, Some(Support::Collapse(j))) = (self.grounded, self.support) {
                if self.collapse_timer[j] < 0.0 && !self.collapsed[j] {
                    self.collapse_timer[j] = c.collapse_meshes[j].seconds;
                }
            }
            // Triggered meshes start moving after the character has stood on them for `trigger_delay`.
            for j in 0..self.trigger_start.len() {
                let Some(delay) = c.level.meshes[c.moving_meshes[j].mesh]
                    .motion
                    .as_ref()
                    .and_then(|m| m.trigger_delay)
                else {
                    continue;
                };
                if self.trigger_start[j] >= 0.0 {
                    continue;
                }
                if self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j) {
                    self.trigger_stand[j] += DT;
                    if self.trigger_stand[j] >= delay {
                        self.trigger_start[j] = self.time + DT;
                    }
                } else {
                    self.trigger_stand[j] = 0.0;
                }
            }
            for j in 0..self.collapse_timer.len() {
                if self.collapse_timer[j] >= 0.0 && !self.collapsed[j] {
                    self.collapse_timer[j] -= DT;
                    if self.collapse_timer[j] <= 0.0 {
                        self.collapsed[j] = true;
                    }
                }
            }
            let ground_pound_attack = self.ground_pound;
            if self.grounded {
                self.coyote = 0.10;
                self.ground_pound = false;
            } else {
                self.coyote = (self.coyote - DT).max(0.0);
            }
            self.wall_timer = (self.wall_timer - DT).max(0.0);
            self.invulnerable = (self.invulnerable - DT).max(0.0);
            self.spin_cooldown = (self.spin_cooldown - DT).max(0.0);
            self.time += DT;
            self.update_switch_areas(c);
            self.update_signal_logic(c);
            self.update_fire_bars(c);
            for shape in &c.hazards {
                if shape.contact(self.position, BODY_RADIUS).is_some() {
                    self.terminated = true;
                }
            }
            if self.position.cmplt(c.level.bounds.min).any()
                || self.position.cmpgt(c.level.bounds.max).any()
                || !self.position.is_finite()
            {
                self.terminated = true;
            }
            if self.terminated {
                if self.try_respawn(c) {
                    reward -= 5.0;
                }
                break;
            }
            for &i in &c.enemies {
                if self.enemy_health[i] == 0 {
                    continue;
                }
                let enemy = &c.level.enemies[i];
                let position = enemy.at(self.time * c.time_scale);
                let offset = self.position - position;
                let d = offset.length();
                if d < BODY_RADIUS + enemy.radius || (spin && sub == 0 && d < enemy.radius + 1.8) {
                    let stomp = offset.dot(self.up) > enemy.radius * 0.45
                        && self.velocity.dot(self.up) < -1.0;
                    if enemy.kind != "thwomp"
                        && (stomp
                            || (spin && sub == 0)
                            || (crouch && self.velocity.dot(self.up) < -10.0))
                        && self.invulnerable <= 0.0
                    {
                        self.enemy_health[i] -= 1;
                        self.velocity += self.up * (10.0 - self.velocity.dot(self.up));
                        self.invulnerable = 0.25;
                        if self.enemy_health[i] == 0 {
                            self.enemy_kills += 1;
                            reward += 0.5;
                        }
                    } else {
                        self.damage(offset);
                    }
                }
            }
            if self.terminated {
                if self.try_respawn(c) {
                    reward -= 5.0;
                }
                break;
            }
            for &i in &c.waypoints {
                if self.visited_waypoints[i] {
                    continue;
                }
                let waypoint = &c.level.waypoints[i];
                if waypoint.ordered
                    && (self.next_waypoint >= c.ordered_waypoints.len()
                        || c.ordered_waypoints[self.next_waypoint] != i)
                {
                    continue;
                }
                if self.position.distance_squared(waypoint.position)
                    > (BODY_RADIUS + waypoint.radius).powi(2)
                {
                    continue;
                }
                self.visited_waypoints[i] = true;
                reward += waypoint.reward * c.reward.waypoint_scale;
                progressed = true;
                if waypoint.ordered {
                    self.next_waypoint += 1;
                }
                if waypoint.respawn {
                    self.respawn = Some(Spawn {
                        position: waypoint.position,
                        yaw: waypoint.yaw,
                    });
                    self.respawn_waypoint = Some(i);
                }
            }
            if ground_pound_attack {
                self.interact_ground_pound(c, self.grounded);
            }
            // Legacy collectibles without `spawn` remain visible while locked.
            // Explicit spawn rules are evaluated before and after coin collection,
            // so crossing a requirement can spawn and collect in the same action.
            self.spawn_requirement_collectibles(c);
            for &i in &c.coins {
                self.collect_collectible(c, i, &mut reward);
            }
            if !self.terminated {
                self.spawn_requirement_collectibles(c);
                for &i in &c.requirement_spawns {
                    self.collect_collectible(c, i, &mut reward);
                }
            }
            if self.terminated {
                if self.try_respawn(c) {
                    reward -= 5.0;
                }
                break;
            }
        }
        self.steps += 1;
        if let Some(fludd) = &c.level.fludd {
            for &i in &c.refills {
                let refill = &c.level.refills[i];
                if self.position.distance(refill.position) <= BODY_RADIUS + refill.radius {
                    self.water = fludd.water_max;
                }
            }
        }
        if !c.clones.is_empty() {
            self.history.push(self.position);
            self.touch_clones(c);
            if self.terminated && self.try_respawn(c) {
                reward -= 5.0;
            }
        }
        self.advance_collectible_timers(c);
        if self.steps >= c.max_steps && !self.terminated {
            self.truncated = true;
        }
        let best_mode = c.reward.goal_best;
        if let Some(point) = self.goal_point(c) {
            let distance = self.position.distance(point);
            if distance < self.goal_best - 1e-3 {
                if self.goal_best.is_finite() {
                    progressed = true;
                    if best_mode {
                        reward += c.reward.goal_weight
                            * (self.goal_best - distance).min(c.reward.goal_clamp);
                    }
                }
                self.goal_best = distance;
            }
        }
        if !best_mode {
            let after = self.goal_distance(c);
            reward += c.reward.goal_weight
                * (before - after).clamp(-c.reward.goal_clamp, c.reward.goal_clamp);
        }
        if !self.terminated {
            if self.route_step(c, &mut reward) {
                progressed = true;
            }
            reward += self.novelty_step(c);
        }
        if self.coins + self.red_coins + self.purple_coins + self.blue_coins + self.stars
            > items_before
        {
            progressed = true;
        }
        if c.reward.idle_steps > 0 {
            if progressed {
                self.idle = 0;
            } else {
                self.idle += 1;
                if self.idle >= c.reward.idle_steps && !self.terminated {
                    self.truncated = true;
                }
            }
        }
        if self.terminated && !self.success {
            reward -= 5.0;
        }
        reward
    }
    fn resolve(
        &mut self,
        normal: Vec3,
        depth: f32,
        support: Option<Support>,
        surface_velocity: Vec3,
    ) {
        self.position += normal * (depth + 0.0001);
        let into = self.velocity.dot(normal);
        if into < 0.0 {
            self.velocity -= normal * into;
        }
        let slope = normal.dot(self.up);
        if slope > 0.55 {
            self.grounded = true;
            self.support = support;
            self.ground_velocity = surface_velocity;
        } else if slope.abs() < 0.25 {
            self.wall_normal = normal;
            self.wall_timer = 0.15;
        }
    }
    pub fn observe(&self, c: &CompiledLevel, out: &mut [f32]) {
        out.fill(0.0);
        put3(out, 0, self.position / 50.0);
        put3(out, 3, self.velocity / 20.0);
        put3(out, 6, self.up);
        put3(out, 9, self.facing);
        out[12] = self.grounded as u8 as f32;
        out[13] = self.health as f32 / 8.0;
        out[14] = self.coins as f32 / 100.0;
        out[15] = self.red_coins as f32 / 8.0;
        out[16] = self.stars as f32 / 8.0;
        out[17] = 1.0 - self.steps as f32 / c.max_steps as f32;
        let (x, z) = tangent(self.up);
        let local = |d: Vec3| Vec3::new(d.dot(x), d.dot(self.up), d.dot(z));
        let target = if self.next_waypoint < c.ordered_waypoints.len() {
            Some(c.level.waypoints[c.ordered_waypoints[self.next_waypoint]].position)
        } else if let Some(route) = c.reward.route.as_ref().filter(|r| r.cfg.observe) {
            Some(route.point_at(self.route_best + route.cfg.observe_distance))
        } else {
            self.goal_point(c)
        };
        if let Some(target) = target {
            let d = target - self.position;
            put3(out, 18, local(d) / 50.0);
            out[21] = d.length() / 100.0;
        }
        let phase = self.time * c.time_scale;
        out[22] = phase.sin();
        out[23] = phase.cos();
        let mut near = [(f32::INFINITY, usize::MAX); 4];
        for &i in &c.coins {
            if !self.collected[i] && self.collectible_spawned[i] {
                insert_near(
                    &mut near,
                    (
                        self.position
                            .distance_squared(self.collectible_positions[i]),
                        i,
                    ),
                );
            }
        }
        for (j, &(_, i)) in near.iter().enumerate() {
            if i == usize::MAX {
                continue;
            }
            let item = &c.level.collectibles[i];
            put3(
                out,
                24 + j * 5,
                local(self.collectible_positions[i] - self.position) / 50.0,
            );
            out[27 + j * 5] = match item.kind.as_str() {
                "coin" => 0.25,
                "red_coin" => 0.5,
                "purple_coin" => 0.35,
                "blue_coin" => 0.4,
                _ => 1.0,
            };
            out[28 + j * 5] = self.requirements_met(item) as u8 as f32;
        }
        let mut near = [(f32::INFINITY, usize::MAX); 2];
        for &i in &c.enemies {
            if self.enemy_health[i] > 0 {
                insert_near(
                    &mut near,
                    (
                        self.position.distance_squared(c.level.enemies[i].at(phase)),
                        i,
                    ),
                );
            }
        }
        for (j, &(_, i)) in near.iter().enumerate() {
            if i == usize::MAX {
                continue;
            }
            let e = &c.level.enemies[i];
            put3(out, 44 + j * 5, local(e.at(phase) - self.position) / 50.0);
            out[47 + j * 5] = match e.kind.as_str() {
                "goomba" => 0.25,
                "bobomb" => 0.5,
                "thwomp" => 0.75,
                _ => 1.0,
            };
            out[48 + j * 5] = self.enemy_health[i] as f32 / e.health as f32;
        }
        // Nearby moving mechanisms: local displacement, angular/linear rate.
        let mut near = [(f32::INFINITY, usize::MAX); 2];
        for &i in &c.moving {
            insert_near(
                &mut near,
                (
                    self.position
                        .distance_squared(c.level.platforms[i].pose(phase).0),
                    i,
                ),
            );
        }
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let mesh = &c.level.meshes[moving.mesh];
            insert_near(
                &mut near,
                (
                    self.position
                        .distance_squared(mesh.pose(self.mesh_clock(c, j, self.time)).0),
                    c.level.platforms.len() + j,
                ),
            );
        }
        for (j, &(_, i)) in near.iter().enumerate() {
            if i == usize::MAX {
                continue;
            }
            let (position, speed) = if i < c.level.platforms.len() {
                let p = &c.level.platforms[i];
                (p.pose(phase).0, p.motion.as_ref().unwrap().speed)
            } else {
                let j = i - c.level.platforms.len();
                let p = &c.level.meshes[c.moving_meshes[j].mesh];
                (
                    p.pose(self.mesh_clock(c, j, self.time)).0,
                    p.motion.as_ref().unwrap().speed,
                )
            };
            put3(out, 54 + j * 4, local(position - self.position) / 50.0);
            out[57 + j * 4] = speed * c.time_scale / 10.0;
        }
        out[62] = self.spin_cooldown / 0.6;
        out[63] = self.invulnerable;
    }
    /// Motion clock of moving mesh `j` at simulation time `time`: the level clock, or for a
    /// triggered mesh the time since it was triggered (zero until then).
    fn mesh_clock(&self, c: &CompiledLevel, j: usize, time: f32) -> f32 {
        let triggered = c.level.meshes[c.moving_meshes[j].mesh]
            .motion
            .as_ref()
            .is_some_and(|m| m.trigger_delay.is_some());
        if !triggered {
            return time * c.time_scale;
        }
        match self.trigger_start.get(j) {
            Some(&start) if start >= 0.0 => (time - start).max(0.0) * c.time_scale,
            _ => 0.0,
        }
    }
    pub fn json(&self, c: &CompiledLevel) -> serde_json::Value {
        let mut json = serde_json::to_value(self).unwrap();
        json["clone_positions"] = serde_json::json!(self
            .clone_positions(c)
            .iter()
            .map(|(i, p)| (c.level.clones[*i].id.clone(), serde_json::json!(p)))
            .collect::<std::collections::BTreeMap<_, _>>());
        json["collapsed_meshes"] = serde_json::json!(self
            .collapsed
            .iter()
            .enumerate()
            .filter(|(_, &gone)| gone)
            .map(|(j, _)| &c.level.meshes[c.collapse_meshes[j].mesh].id)
            .collect::<Vec<_>>());
        json["collected"] = serde_json::json!(self
            .collected
            .iter()
            .enumerate()
            .filter(|(_, v)| **v)
            .map(|(i, _)| &c.level.collectibles[i].id)
            .collect::<Vec<_>>());
        json["spawned_collectibles"] = serde_json::json!(c
            .coins
            .iter()
            .filter(|&&i| self.collectible_spawned[i])
            .map(|&i| &c.level.collectibles[i].id)
            .collect::<Vec<_>>());
        json["expired_collectibles"] = serde_json::json!(c
            .coins
            .iter()
            .filter(|&&i| self.expired_collectibles[i])
            .map(|&i| &c.level.collectibles[i].id)
            .collect::<Vec<_>>());
        json["collectible_positions"] = serde_json::json!(c
            .coins
            .iter()
            .filter(|&&i| self.collectible_spawned[i])
            .map(|&i| {
                (
                    c.level.collectibles[i].id.clone(),
                    serde_json::json!(self.collectible_positions[i]),
                )
            })
            .collect::<serde_json::Map<String, serde_json::Value>>());
        json["activated_switches"] = serde_json::json!(c
            .switches
            .iter()
            .filter(|&&i| self.activated_switches[i])
            .map(|&i| &c.level.switches[i].id)
            .collect::<Vec<_>>());
        json["active_signals"] = serde_json::json!(c
            .signal_names
            .iter()
            .zip(&self.signals)
            .filter(|(_, on)| **on)
            .map(|(name, _)| name)
            .collect::<Vec<_>>());
        json["active_switch_areas"] = serde_json::json!(c
            .areas
            .iter()
            .zip(&self.area_on)
            .filter(|(_, on)| **on)
            .map(|(area, _)| &c.level.switch_areas[area.index].id)
            .collect::<Vec<_>>());
        json["awake_fire_bars"] = serde_json::json!(c
            .fire_bars
            .iter()
            .filter(|bar| bar.sleep.is_none_or(|s| self.signals[s]))
            .map(|bar| &c.level.hazards[bar.hazard].id)
            .collect::<Vec<_>>());
        json["broken_breakables"] = serde_json::json!(c
            .breakables
            .iter()
            .filter(|&&i| self.broken_breakables[i])
            .map(|&i| &c.level.breakables[i].id)
            .collect::<Vec<_>>());
        json["defeated"] = serde_json::json!(c
            .enemies
            .iter()
            .filter(|&&i| self.enemy_health[i] == 0)
            .map(|&i| &c.level.enemies[i].id)
            .collect::<Vec<_>>());
        json["waypoints"] = serde_json::json!(c
            .waypoints
            .iter()
            .filter(|&&i| self.visited_waypoints[i])
            .map(|&i| &c.level.waypoints[i].id)
            .collect::<Vec<_>>());
        json["next_waypoint"] = serde_json::json!(c
            .ordered_waypoints
            .get(self.next_waypoint)
            .map(|&i| &c.level.waypoints[i].id));
        json["respawn_waypoint"] =
            serde_json::json!(self.respawn_waypoint.map(|i| &c.level.waypoints[i].id));
        json["variant"] = serde_json::json!(c.variant);
        json
    }
}
fn put3(out: &mut [f32], i: usize, v: Vec3) {
    out[i..i + 3].copy_from_slice(&v.to_array());
}
fn insert_near<const N: usize>(items: &mut [(f32, usize); N], value: (f32, usize)) {
    for j in 0..N {
        if value.0 < items[j].0 {
            for k in (j + 1..N).rev() {
                items[k] = items[k - 1];
            }
            items[j] = value;
            break;
        }
    }
}
/// The action frame is world +X projected onto the local gravity plane, then +Z.
pub fn tangent(up: Vec3) -> (Vec3, Vec3) {
    let reference = if up.x.abs() < 0.95 { Vec3::X } else { Vec3::Z };
    let x = (reference - up * reference.dot(up)).normalize_or_zero();
    (x, x.cross(up).normalize_or_zero())
}
pub struct Batch {
    pub compiled: Arc<CompiledLevel>,
    pub states: Vec<State>,
}
impl Batch {
    pub fn new(level: Level, variant: &str, count: usize, seed: u64) -> Result<Self, String> {
        if count == 0 {
            return Err("num_envs must be positive".into());
        }
        let compiled = Arc::new(CompiledLevel::new(level, variant)?);
        let states = (0..count)
            .map(|i| State::new(&compiled, seed.wrapping_add(i as u64)))
            .collect();
        Ok(Self { compiled, states })
    }
    pub fn reset(&mut self, mask: Option<&[u8]>, seed: u64, obs: &mut [f32]) {
        for (i, s) in self.states.iter_mut().enumerate() {
            if mask.is_none_or(|m| m[i] != 0) {
                *s = State::new(&self.compiled, seed.wrapping_add(i as u64));
            }
            s.observe(&self.compiled, &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
        }
    }
    pub fn step(
        &mut self,
        actions: &[f32],
        obs: &mut [f32],
        rewards: &mut [f32],
        term: &mut [u8],
        trunc: &mut [u8],
    ) {
        let c = &self.compiled;
        let run =
            |(i, s): (usize, &mut State), out: &mut [f32], r: &mut f32, t: &mut u8, tr: &mut u8| {
                *r = s.step(c, &actions[i * ACTION_DIM..(i + 1) * ACTION_DIM]);
                s.observe(c, out);
                *t = s.terminated as u8;
                *tr = s.truncated as u8;
            };
        if self.states.len() < 64 {
            for (i, s) in self.states.iter_mut().enumerate() {
                run(
                    (i, s),
                    &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM],
                    &mut rewards[i],
                    &mut term[i],
                    &mut trunc[i],
                );
            }
        } else {
            self.states
                .par_iter_mut()
                .enumerate()
                .zip(obs.par_chunks_mut(OBS_DIM))
                .zip(rewards.par_iter_mut())
                .zip(term.par_iter_mut())
                .zip(trunc.par_iter_mut())
                .for_each(|((((pair, out), r), t), tr)| run(pair, out, r, t, tr));
        }
    }
}
