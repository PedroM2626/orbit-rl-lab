use crate::{
    collision::{Aabb, Bvh, Near, Nearby, Shape, SurfaceProps},
    level::{
        active, AirResponse, Collectible, GroundResponse, Level, NoveltyReward, RewardConfig,
        RouteReward, RunningJumpResponse, Spawn, StationaryJumpResponse,
    },
};
use glam::{EulerRot, Quat, Vec3};
use rayon::prelude::*;

mod abilities;
pub(crate) mod actor_ai;
mod ds_amp;
mod ds_body;
mod ds_clock;
mod ds_drive;
mod ds_flame;
mod ds_motion;
mod ds_silver_star;
mod ds_spawn;
mod ds_switch;
mod ds_thrower;
mod ds_thwomp;
mod flip_panel;
mod float_on_sea;
mod fruit_boat;
mod galaxy_actors;
mod galaxy_air;
mod galaxy_blow;
mod galaxy_cloud;
mod galaxy_crawl;
mod galaxy_enemies;
mod galaxy_fire;
mod galaxy_flight;
mod galaxy_gravity;
mod galaxy_hang;
mod galaxy_head;
mod galaxy_jump;
mod galaxy_powers;
mod galaxy_roof;
mod galaxy_shake;
mod galaxy_shock;
mod galaxy_slope;
mod galaxy_spin;
mod galaxy_stance;
mod galaxy_stray;
mod galaxy_turn;
mod galaxy_walk;
mod galaxy_wall;
mod galaxy_yoshi;
mod gravity_road;
mod launch;
mod lava_boost;
mod lava_prominence;
mod lava_step;
mod n64_body;
mod n64_motion;
mod n64_slope;
mod n64_turnaround;
mod normal_lift;
mod npc_throw;
pub mod pose;
mod render;
mod ride_cloud;
mod sand_block;
mod sensors;
mod sm64_actors;
mod sm64_enemies;
mod sms_enemies;
mod sun_body;
mod sun_goop;
mod sun_motion;
mod sun_part;
mod sunshine;
mod sunshine_air;
mod sunshine_dive;
mod sunshine_slide;
mod ttc;
mod turning_floor;
mod walls;
#[cfg(target_arch = "nvptx64")]
pub(crate) use render::{emit, luma, Sink};
pub use render::{Camera, RenderScene};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const OBS_DIM: usize = 64;
pub const ACTION_DIM: usize = 5;
pub const EXTENDED_ACTION_DIM: usize = 8;
pub const FEATURE_DIM: usize = 12;
pub const CONTROL_DT: f32 = 1.0 / 30.0;
const SUBSTEPS: usize = 4;
/// `mario_floor_is_slope` on default ground: floors steeper than 15 degrees are slopes.
const FLAT_FLOOR_COS: f32 = 0.965_925_8;
/// `perform_ground_quarter_step` keeps Mario on a floor up to 100 units below him.
const STEP_DOWN: f32 = 1.0;
/// A step down: the floor is lower than on the substep before by more than this, plus
/// this share of the distance moved, which is more than any floor the walk covers falls.
const STEP_DROP: f32 = 0.002;
const STEP_SLOPE: f32 = 0.5;
/// `find_floor` accepts a floor up to 78 units above the point it looks from, so a fall
/// lands on one that far above the feet.
const FLOOR_REACH_UP: f32 = 0.78;
/// `perform_ground_quarter_step` and `perform_air_quarter_step`: the heights above the
/// feet at which walls are tested, with each test's radius.
const GROUND_WALL_TESTS: [(f32, f32); 2] = [(0.3, 0.24), (0.6, 0.5)];
const AIR_WALL_TESTS: [(f32, f32); 2] = [(1.5, 0.5), (0.3, 0.5)];
/// A wall within 45 degrees of head on stops a flight; one within 60 stops the walk.
const AIR_HEAD_ON: f32 = std::f32::consts::FRAC_1_SQRT_2;
const GROUND_HEAD_ON: f32 = 0.5;
/// Above 16 units/frame a flight that hits a wall bounces off it. Without a wall kick it
/// then flies back at no more than 8 units/frame, or from 38 at 16, knocked down.
const BONK_SPEED: f32 = 4.8;
const BONK_BACK: f32 = 2.4;
const KNOCKBACK_SPEED: f32 = 11.4;
const KNOCKBACK_BACK: f32 = 4.8;
/// A still kicks off the wall on these controls after the one that bounces.
const LATE_KICK_CONTROLS: u8 = 4;
/// `act_ground_pound` hangs for 15 controls, rising 20 units on the first and 2 fewer on
/// each of the next nine, then falls from 50 units/frame.
const POUND_HOVER_CONTROLS: u8 = 15;
const POUND_RISE_CONTROLS: u8 = 10;
const POUND_RISE: f32 = 0.2;
const POUND_RISE_STEP: f32 = 0.02;
const POUND_FALL_SPEED: f32 = 15.0;
/// `check_ledge_grab`: the ledge is looked for 60 units past the wall, from 160 units
/// above the feet, and its floor must be more than 100 units above them.
const LEDGE_REACH: f32 = 0.6;
const LEDGE_SEARCH_HEIGHT: f32 = 1.6;
const LEDGE_LEAST_HEIGHT: f32 = 1.0;
/// `check_ledge_climb_down`: walking slower than 10 units/frame off a drop of more than
/// 160 units, found by testing for its side 10 units below the feet.
const CLIMB_DOWN_SPEED: f32 = 3.0;
const CLIMB_DOWN_DROP: f32 = 1.6;
const CLIMB_DOWN_TEST: (f32, f32) = (-0.1, 0.1);
const CLIMB_DOWN_INSET: f32 = 0.2;
/// `find_wall_collision_from_list` pads a wall's top by 5 units; the walk tests walls
/// from 30 units up, so nothing that ends this close to the floor stops it.
const WALL_TOP_PADDING: f32 = 0.05;
/// An edge this close to the height of a level floor lies in that floor.
const SAME_FLOOR: f32 = 0.002;
/// `check_fall_damage`: landing faster than 55 units/frame after falling more than
/// 1150 units costs 2 of Mario's 8 health and squishes him for 30 controls, which
/// quarters what the stick asks for and forbids a double jump; past 3000 units it
/// costs 4 and knocks him down hard.
const DAMAGE_FALL: f32 = 11.5;
const HARD_FALL: f32 = 30.0;
const DAMAGE_FALL_SPEED: f32 = 16.5;
const SQUISH_CONTROLS: u32 = 30;
/// `set_mario_y_vel_based_on_fspeed` halves every jump of a squished Mario.
const SQUISH_JUMP: f32 = 0.5;
/// `let_go_of_ledge` steps 60 units back, down to 100 units, and bonks softly.
const LET_GO_BACK: f32 = 0.6;
const LET_GO_DROP: f32 = 1.0;
const DT: f32 = CONTROL_DT / SUBSTEPS as f32;
pub const BODY_RADIUS: f32 = 0.45;
const COLLISION_SKIN: f32 = 0.0001;
/// Each quarter control lists the static shapes this far around the character, and
/// again only once its searches could leave the box listed.
const NEAR_REACH: f32 = 1.6;
const NEAR_MARGIN: f32 = 0.4;
const WALL_CONTACT_GRACE: f32 = 0.15;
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
const SUN_BRAKE_FLOOR: f32 = 0.95; // run.prm mDecStartNrmY
const SUN_SLIP_COS: f32 = 0.4; // mario.prm mSlipStart and mForceSlipAngle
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
#[derive(Clone)]
pub struct CollapseMesh {
    mesh: usize,
    position: Vec3,
    rotation: Quat,
    bvh: Bvh,
    local_bvh: Option<Bvh>,
    bounds: Aabb,
    seconds: f32,
    shrink_to: f32,
    /// Distance range (m) from `centre` in which a collapsed mesh comes back.
    respawn: Option<(f32, f32)>,
    centre: Vec3,
    /// Stage-signal gates: the mesh exists only while `require` is on and `block` is off.
    require: Option<usize>,
    block: Option<usize>,
}
#[derive(Clone)]
pub struct MovingMesh {
    pub mesh: usize,
    pub local_bvh: Bvh,
    pub bounds: Aabb,
    /// Assembly parts: the stage signal that keeps them awake (resolved into `CompiledLevel::moving_sleep`).
    pub sleep_name: Option<String>,
}
/// Dynamic state of one moving mesh (see `State::update_mesh_dynamics`).
#[derive(Clone, Copy, Default)]
struct MeshDyn {
    ds_thwomp: ds_thwomp::Thwomp,
    ds_clock: ds_clock::Mechanism,
    sm64: sm64_actors::Actor,
    ttc: ttc::Mechanism,
    normal_lift: normal_lift::Lift,
    ride_cloud: ride_cloud::Cloud,
    sand: sand_block::Sand,
    part: sun_part::Part,
    fruit_boat: fruit_boat::Boat,
    float_on_sea: float_on_sea::FloatOnSea,
    lava_step: lava_step::LavaStep,
    /// Seconds of motion played (the level clock for free-running meshes).
    clock: f32,
    sample_frame: u64,
    /// Triggered meshes: 0 waiting, 1 travelling, 2 parked, 3 returning, 4 falling, 5 re-arming, 6 finished.
    mode: u8,
    stand: f32,
    idle: f32,
    fall: f32,
    fall_vel: f32,
    /// Seesaw pitch in the original's angle units (65536 per turn), pitch speed per frame, frame accumulator.
    ticks: f32,
    vel: f32,
    acc: f32,
    /// Assembly parts: 0 waiting at home, 1 assembling, 2 assembled, 3 returning, 4 vanished; seconds in the mode.
    phase: u8,
    phase_time: f32,
    float_frame: u32,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Support {
    Platform(usize),
    Mesh(usize),
    /// A static mesh that collapses after being stood on.
    Collapse(usize),
}
#[derive(Clone, Copy)]
enum SpawnTrigger {
    Requirements,
    EnemyDefeated(usize),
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
    offset: Vec3,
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
    Toggle,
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
    /// A `hold` area writes the same switch: it turns it off again while he is outside.
    held: bool,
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
struct CompiledJet {
    hazard: usize,
    front: Vec3,
}
#[derive(Clone)]
struct CompiledElectricRail {
    hazard: usize,
    sleep: Option<usize>,
    disable: Option<usize>,
    fixed_up: Option<Vec3>,
    posts: Vec<Vec3>,
    min: Vec3,
    max: Vec3,
}
#[derive(Clone)]
struct CompiledFireBar {
    hazard: usize,
    sleep: Option<usize>,
    up: Vec3,
    front: Vec3,
    reach: f32,
}

/// A route polyline with cumulative arc lengths, for the continuous route reward.
#[derive(Clone)]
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
#[derive(Clone)]
struct WaterTriangle {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    depth: f32,
    level_signal: Option<usize>,
    level_offset: f32,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
}
impl WaterTriangle {
    fn new(
        a: Vec3,
        b: Vec3,
        c: Vec3,
        depth: f32,
        level_signal: Option<usize>,
        level_offset: f32,
    ) -> Self {
        Self {
            a,
            b,
            c,
            depth,
            level_signal,
            level_offset,
            min_x: a.x.min(b.x).min(c.x),
            max_x: a.x.max(b.x).max(c.x),
            min_z: a.z.min(b.z).min(c.z),
            max_z: a.z.max(b.z).max(c.z),
        }
    }
    fn displacement(&self, signals: &[bool]) -> f32 {
        self.level_signal
            .filter(|&i| signals.get(i).copied().unwrap_or(false))
            .map_or(0., |_| self.level_offset)
    }
    /// The surface height above `p` when `p` is below this surface and within `depth` of it.
    fn surface_at(&self, p: Vec3, signals: &[bool]) -> Option<f32> {
        self.height_at(p, signals)
            .filter(|surface| p.y < *surface && p.y > surface - self.depth)
    }
    /// This surface's height over or under `p`.
    fn height_at(&self, p: Vec3, signals: &[bool]) -> Option<f32> {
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
        let shift = self.displacement(signals);
        let surface = l1 * self.a.y + l2 * self.b.y + l3 * self.c.y + shift;
        Some(surface)
    }
}
/// The variant's resolved reward settings (level `reward` overridden by `variant.reward`).
/// A collision segment of a hazard: start, end and radius.
pub type Segment = (Vec3, Vec3, f32);

#[derive(Clone)]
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

#[derive(Clone)]
pub struct CompiledLevel {
    pub character: crate::avatar::Character,
    character_physics: [crate::level::PlayerPhysics; 4],
    /// What moves Mario while he rides Yoshi under `yoshi.source_laws` and the game's own walk.
    yoshi_physics: Option<crate::level::PlayerPhysics>,
    pub player_physics: crate::level::PlayerPhysics,
    launchers: Vec<launch::CompiledLauncher>,
    gravity_roads: Vec<gravity_road::CompiledRoad>,
    /// Identifies the complete level and selected variant, for exact-state transfers.
    pub snapshot_key: [u8; 32],
    pub level: Level,
    pub reward: CompiledReward,
    /// `terrain: "slide"`: every floor is slippery.
    pub slide: bool,
    /// Whether any active mesh triangle carries `SURFACE_HORIZONTAL_WIND`.
    has_wind: bool,
    /// The level uses the `sunshine` physics profile (FLUDD works when `level.fludd` is set).
    sunshine: bool,
    /// Sunshine slip floors make Mario slide (`level.sunshine_slip`).
    sunshine_slip: bool,
    /// The source's dive, belly slide and knockdowns (`level.sunshine_dive`).
    sunshine_dive: bool,
    /// A walking Sunshine Mario stays on floors up to a metre below (`level.sunshine_step_down`).
    sunshine_step_down: bool,
    /// Optional `TMario::barWait` / `barClimb` pole state machine (`level.sunshine_pole`).
    sunshine_pole: bool,
    /// A Sunshine level with a surface that hurts to touch.
    sunshine_harm: bool,
    /// Optional `TMario::checkSwimJump` / `swimPaddleStart` swim strokes (`level.sunshine_swim`).
    sunshine_swim: bool,
    /// Indices of the active FLUDD refills in `level.refills`.
    refills: Vec<usize>,
    water: Vec<WaterTriangle>,
    pub variant: String,
    pub spawn: Spawn,
    pub spawn_waypoint: Option<usize>,
    pub time_scale: f32,
    /// Seconds per update of the Sunshine objects: every movement tick of the game with its own Mario
    /// (`player_physics.sun_body`), once per control in the levels verified before that.
    sun_actor_dt: f32,
    /// The palms of Sunshine.
    trees: Vec<sun_part::Tree>,
    pub max_steps: u32,
    pub goal: Option<usize>,
    pub bvh: Bvh,
    pub moving: Vec<usize>,
    pub waypoints: Vec<usize>,
    pub ordered_waypoints: Vec<usize>,
    pub coins: Vec<usize>,
    ds_silver_stars: Vec<usize>,
    collectible_rules: Vec<CompiledSpawnRule>,
    requirement_spawns: Vec<usize>,
    timed_collectibles: Vec<usize>,
    switch_collectibles: Vec<Vec<usize>>,
    breakable_collectibles: Vec<Vec<usize>>,
    pub switches: Vec<usize>,
    pub breakables: Vec<usize>,
    breakable_shapes: Vec<Shape>,
    breakable_signals: Vec<Option<usize>>,
    /// The signal that wakes each enemy.
    actor_signals: Vec<Option<usize>>,
    pub enemies: Vec<usize>,
    pub hazards: Vec<Shape>,
    hazard_void: Vec<bool>,
    /// Stage-signal names (Galaxy switch bits), interned per variant.
    pub signal_names: Vec<String>,
    areas: Vec<CompiledArea>,
    logic: Vec<CompiledLogic>,
    /// Per `level.gravity_fields` entry: signal gates/follower (None for plain static fields).
    field_gates: Vec<Option<CompiledFieldGate>>,
    /// Initial per-field activity (all signals off) and zero offsets, for `gravity_at`.
    field_active0: Vec<bool>,
    field_offset0: Vec<Vec3>,
    /// The variant's fields, from the highest priority down, each with a sphere that holds all of its region.
    field_order: Vec<(usize, Vec3, f32)>,
    /// For each part of a floor that assembles itself, where it waits and how far from there it may float (infinite for
    /// the other moving meshes).
    mesh_waits: Vec<(Vec3, f32)>,
    turning_floors: Vec<turning_floor::TurningFloor>,
    fire_bars: Vec<CompiledFireBar>,
    jets: Vec<CompiledJet>,
    electric_rails: Vec<CompiledElectricRail>,
    lava_prominences: Vec<lava_prominence::CompiledProminence>,
    lava_prominence_triples: Vec<lava_prominence::CompiledProminenceTriple>,
    /// Indices of the active poles and hearts in the level.
    warps: Vec<usize>,
    cannons: Vec<usize>,
    poles: Vec<usize>,
    wires: Vec<usize>,
    goops: sun_goop::Goops,
    hearts: Vec<usize>,
    pub moving_bounds: Vec<Aabb>,
    pub moving_meshes: Vec<MovingMesh>,
    /// With `ds_measured_clock`, the moving meshes that draw from the level's random stream, in
    /// the order the game updates their actors; otherwise empty.
    ds_random_order: Vec<usize>,
    /// Sand blocks change collision scale and solidity while their poses stay fixed.
    sand_block_poses: Vec<Option<(Vec3, Quat)>>,
    /// Per moving mesh of the TTC: its authored rotation and unit axis, which never change.
    ttc_frames: Vec<(Quat, Vec3)>,
    /// How Super Mario 64 turns every moving mesh, for `player_physics.n64_body`.
    n64_movers: Vec<n64_body::Mover>,
    /// Per moving mesh: the signal index an assembly part needs to be awake.
    moving_sleep: Vec<Option<usize>>,
    collapse_meshes: Vec<CollapseMesh>,
    /// Which collapsing and moving meshes can reach a query's bounds.
    near_collapsing: Nearby,
    near_moving: Nearby,
    /// Indices of the active replay clones in `level.clones`.
    clones: Vec<usize>,
}

#[cfg(target_arch = "nvptx64")]
impl CompiledLevel {
    /// `clone` into `to` one field at a time: the whole value, as `clone` builds it, does
    /// not fit a GPU thread's stack. The destructuring keeps the list complete.
    pub(crate) unsafe fn clone_to(&self, to: *mut Self) {
        macro_rules! fields {
            ($($field:ident),*) => {
                let Self { $($field),* } = self;
                $(core::ptr::addr_of_mut!((*to).$field).write(Clone::clone($field));)*
            };
        }
        fields!(
            character,
            character_physics,
            yoshi_physics,
            player_physics,
            launchers,
            gravity_roads,
            snapshot_key,
            level,
            reward,
            slide,
            has_wind,
            sunshine,
            sunshine_slip,
            sunshine_dive,
            sunshine_step_down,
            sunshine_pole,
            sunshine_harm,
            sunshine_swim,
            refills,
            water,
            variant,
            spawn,
            spawn_waypoint,
            time_scale,
            sun_actor_dt,
            trees,
            max_steps,
            goal,
            bvh,
            moving,
            waypoints,
            ordered_waypoints,
            coins,
            ds_silver_stars,
            collectible_rules,
            requirement_spawns,
            timed_collectibles,
            switch_collectibles,
            breakable_collectibles,
            switches,
            breakables,
            breakable_shapes,
            breakable_signals,
            actor_signals,
            enemies,
            hazards,
            hazard_void,
            signal_names,
            areas,
            logic,
            field_gates,
            field_active0,
            field_offset0,
            field_order,
            mesh_waits,
            turning_floors,
            fire_bars,
            jets,
            electric_rails,
            lava_prominences,
            lava_prominence_triples,
            poles,
            wires,
            hearts,
            warps,
            cannons,
            moving_bounds,
            moving_meshes,
            ds_random_order,
            sand_block_poses,
            ttc_frames,
            n64_movers,
            moving_sleep,
            collapse_meshes,
            near_collapsing,
            near_moving,
            clones
        );
    }
}
impl CompiledLevel {
    /// Whether moving mesh `j` is a leaf of a Sunshine palm.
    fn is_leaf(&self, j: usize) -> bool {
        let motion = self.level.meshes[self.moving_meshes[j].mesh]
            .motion
            .as_ref();
        let part = motion.and_then(|motion| motion.sun_part.as_ref());
        matches!(part, Some(crate::level::SunPart::Leaf { .. }))
    }
    /// Whether moving mesh `j` is a block of Sunshine on a rail or one that rolls.
    fn is_sun_block(&self, j: usize) -> bool {
        let motion = self.level.meshes[self.moving_meshes[j].mesh]
            .motion
            .as_ref();
        motion.is_some_and(|motion| {
            motion.sunshine_rail().is_some() || motion.kind == "rotate" && motion.sun_part.is_none()
        })
    }
    /// Whether a point is under the surface of any active body of water.
    pub fn in_water(&self, p: Vec3) -> bool {
        self.water_surface(p).is_some()
    }
    /// The highest water surface above a point that is under water.
    pub fn water_surface(&self, p: Vec3) -> Option<f32> {
        self.water_surface_with(p, &[])
    }
    /// The highest water surface no more than Sunshine's 78 units over a point.
    fn water_under(&self, p: Vec3, signals: &[bool]) -> Option<f32> {
        self.water
            .iter()
            .filter_map(|w| w.height_at(p, signals))
            .filter(|height| *height <= p.y + 0.78)
            .reduce(f32::max)
    }
    /// The highest water surface above a point, accounting for dynamic level signals.
    pub fn water_surface_with(&self, p: Vec3, signals: &[bool]) -> Option<f32> {
        self.water
            .iter()
            .filter_map(|w| w.surface_at(p, signals))
            .fold(None, |best, s| Some(best.map_or(s, |b: f32| b.max(s))))
    }
    pub fn new(mut level: Level, variant: &str) -> Result<Self, String> {
        level.validate()?;
        ds_silver_star::validate_scale(&level)?;
        let player_physics = level.player_physics.unwrap_or_default();
        level.prepare_paths();
        let variant = if variant.is_empty() {
            level.default_variant.clone()
        } else {
            variant.to_string()
        };
        let snapshot_key =
            Sha256::digest(serde_json::to_vec(&(&level, &variant)).map_err(|e| e.to_string())?)
                .into();
        if level
            .fludd
            .as_ref()
            .is_some_and(|f| !active(&f.variants, &variant))
        {
            level.fludd = None;
        }
        let v = level.variants.iter().find(|v| v.id == variant);
        let character = v.and_then(|v| v.character).unwrap_or(level.character);
        let character_physics = [
            crate::avatar::Character::Mario,
            crate::avatar::Character::Luigi,
            crate::avatar::Character::Wario,
            crate::avatar::Character::Yoshi,
        ]
        .map(|ch| ch.physics(&level.physics_profile, player_physics));
        let yoshi_physics = level
            .yoshi
            .filter(|yoshi| yoshi.source_laws && level.physics_profile == "galaxy")
            .and_then(|_| crate::avatar::GalaxyLuigi::yoshi(&player_physics));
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
        let n64_body = level.player_physics.is_some_and(|p| p.n64_body);
        let sun_body = level.player_physics.is_some_and(|p| p.sun_body);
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
            let dynamic = m.motion.is_some() || m.assembly.is_some();
            let shrinking = !dynamic && m.collapse.as_ref().is_some_and(|c| c.shrink_to < 1.0);
            let collapses = (m.collapse.is_some() || gated) && !dynamic;
            let mut collapse_shapes = Vec::new();
            let mut local_shapes = Vec::new();
            for (i, t) in m.triangles.iter().enumerate() {
                let surface = m.surfaces.get(i).map_or("", |s| s.as_str());
                let (mut surface_props, surface_flow, surface_lethal) =
                    SurfaceProps::from_label(surface);
                if let Some(&class) = level.ds_floor_classes.get(surface) {
                    surface_props.ds_class = class;
                }
                if sun_body && surface == "SURFACE_DEATH_PLANE" {
                    // `isDeathPlane`.
                    surface_props.n64_kind = 0x0800;
                }
                if n64_body || sun_body {
                    // The game keeps the triangles of one height in the order it loads them.
                    surface_props.ds_order = (shapes.len() + local_shapes.len()).min(65535) as u16;
                }
                if let Some(depth) = m.ds_depth {
                    surface_props.ds_depth = (depth * 1000.0).round().clamp(1.0, 65535.0) as u16;
                    surface_props.ds_order = i.min(65535) as u16;
                }
                let local_vertices = [
                    m.vertices[t[0] as usize],
                    m.vertices[t[1] as usize],
                    m.vertices[t[2] as usize],
                ];
                let shape = Shape::Triangle {
                    vertices: if dynamic || shrinking {
                        local_vertices
                    } else {
                        local_vertices.map(|v| position + rotation * v)
                    },
                    lethal: surface.contains("DEATH") || surface_lethal,
                    damage: surface.contains("BURNING")
                        || surface.contains("DAMAGE")
                        || surface.contains("NEEDLE"),
                    surface_velocity: m.surface_velocity + surface_flow,
                    props: surface_props,
                };
                if dynamic {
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
                let mut bounds = points.fold(Aabb::sphere(first, 0.0), |b, v| {
                    b.union(Aabb::sphere(v, 0.0))
                });
                let shrink_to = m.collapse.as_ref().map_or(1.0, |c| c.shrink_to);
                if shrinking {
                    let scale = Vec3::new(shrink_to, 1.0, shrink_to);
                    for &v in &m.vertices {
                        bounds = bounds.union(Aabb::sphere(position + rotation * (v * scale), 0.0));
                    }
                }
                let (bvh, local_bvh) = if shrinking {
                    (Bvh::new(Vec::new()), Some(Bvh::new(collapse_shapes)))
                } else {
                    (Bvh::new(collapse_shapes), None)
                };
                collapse_meshes.push(CollapseMesh {
                    mesh: mesh_index,
                    position,
                    rotation,
                    bvh,
                    local_bvh,
                    bounds,
                    seconds: m.collapse.as_ref().map_or(f32::INFINITY, |c| c.seconds),
                    shrink_to,
                    respawn: m
                        .collapse
                        .as_ref()
                        .and_then(|c| c.respawn)
                        .map(|r| (r[0], r[1])),
                    centre: position
                        + rotation
                            * (m.vertices.iter().copied().sum::<Vec3>()
                                / m.vertices.len().max(1) as f32),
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
                    sleep_name: None,
                });
            } else if let Some(assembly) = &m.assembly {
                let radius = m.vertices.iter().map(|v| v.length()).fold(0.0, f32::max)
                    + 2.0 * assembly.float_unit / (0.5_f32.to_radians()).sin();
                moving_meshes.push(MovingMesh {
                    mesh: mesh_index,
                    local_bvh: Bvh::new(local_shapes),
                    bounds: Aabb::sphere(m.position, radius)
                        .union(Aabb::sphere(m.position + assembly.home_offset, radius)),
                    sleep_name: assembly.sleep_signal.clone(),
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
        let coins: Vec<usize> = level
            .collectibles
            .iter()
            .enumerate()
            .filter(|(_, c)| active(&c.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let ds_silver_stars = coins
            .iter()
            .copied()
            .filter(|&i| {
                goal != Some(i)
                    && ds_silver_star::SilverStar::from_item(&level, &level.collectibles[i])
                        .is_some()
            })
            .collect();
        let collectible_rules: Vec<CompiledSpawnRule> = level
            .collectibles
            .iter()
            .map(|item| {
                let Some(spawn) = &item.spawn else {
                    return CompiledSpawnRule {
                        trigger: SpawnTrigger::Requirements,
                        at: SpawnAt::Authored,
                        offset: Vec3::ZERO,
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
                    "enemy_defeated" => SpawnTrigger::EnemyDefeated(
                        level
                            .enemies
                            .iter()
                            .position(|e| Some(&e.id) == spawn.source.as_ref())
                            .unwrap(),
                    ),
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
                    offset: spawn.offset,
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
                SpawnTrigger::Requirements | SpawnTrigger::EnemyDefeated(_)
                    if item.spawn.is_some() =>
                {
                    requirement_spawns.push(i)
                }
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
        let hazard_void = level
            .hazards
            .iter()
            .filter(|h| {
                active(&h.variants, &variant)
                    && h.fire_bar.is_none()
                    && h.flame_jet.is_none()
                    && h.electric_rail.is_none()
                    && h.lava_prominence.is_none()
                    && h.lava_prominence_triple.is_none()
            })
            .map(|h| h.kind == "kill")
            .collect();
        let hazards = level
            .hazards
            .iter()
            .filter(|h| {
                active(&h.variants, &variant)
                    && h.fire_bar.is_none()
                    && h.flame_jet.is_none()
                    && h.electric_rail.is_none()
                    && h.lava_prominence.is_none()
                    && h.lava_prominence_triple.is_none()
            })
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
        for g in level
            .flip_panel_groups
            .iter()
            .filter(|g| active(&g.variants, &variant))
        {
            intern(&g.signal);
        }
        let gravity_roads = level
            .gravity_roads
            .iter()
            .enumerate()
            .filter(|(_, road)| active(&road.variants, &variant))
            .map(|(index, road)| gravity_road::CompiledRoad {
                index,
                axis: road.axis.normalize(),
                disappear: road.disappear_signal.as_deref().map(&mut intern),
            })
            .collect::<Vec<_>>();
        let mut areas = Vec::new();
        let breakable_signals = level
            .breakables
            .iter()
            .map(|b| b.break_signal.as_deref().map(&mut intern))
            .collect();
        let actor_signals = level
            .enemies
            .iter()
            .map(|e| e.galaxy_actor.as_ref()?.signal().map(&mut intern))
            .collect();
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
                    "toggle" => LogicKind::Toggle,
                    _ => LogicKind::Follow,
                },
                output: intern(&l.output),
                input: intern(&l.input),
                sleep: l.sleep_signal.as_deref().map(&mut intern),
                held: l.kind == "timer"
                    && level.switch_areas.iter().any(|a| {
                        a.signal == l.output && a.mode == "hold" && active(&a.variants, &variant)
                    }),
            });
        }
        let mut jets = Vec::new();
        for (index, h) in level
            .hazards
            .iter()
            .enumerate()
            .filter(|(_, h)| active(&h.variants, &variant))
        {
            if h.flame_jet.is_none() {
                continue;
            }
            let q = Quat::from_euler(EulerRot::XYZ, h.rotation.x, h.rotation.y, h.rotation.z);
            jets.push(CompiledJet {
                hazard: index,
                front: q * h
                    .flame_jet
                    .as_ref()
                    .map_or(Vec3::Z, |j| j.direction.normalize()),
            });
        }
        let level_poles: Vec<usize> = level
            .poles
            .iter()
            .enumerate()
            .filter(|(_, p)| active(&p.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let goops = sun_goop::Goops::new(level.goop.as_ref());
        let level_wires: Vec<usize> = (0..level.wires.len())
            .filter(|&i| active(&level.wires[i].variants, &variant))
            .collect();
        let level_hearts: Vec<usize> = level
            .hearts
            .iter()
            .enumerate()
            .filter(|(_, h)| active(&h.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let mut fire_bars = Vec::new();
        let mut electric_rails = Vec::new();
        let mut lava_prominences = Vec::new();
        let mut lava_prominence_triples = Vec::new();
        for (index, h) in level
            .hazards
            .iter()
            .enumerate()
            .filter(|(_, h)| active(&h.variants, &variant))
        {
            if let Some(lava) = &h.lava_prominence {
                lava_prominences.push(lava_prominence::CompiledProminence::new(
                    index,
                    lava,
                    lava.signal.as_deref().map(&mut intern),
                ));
            }
            if let Some(triple) = &h.lava_prominence_triple {
                lava_prominence_triples.push(lava_prominence::CompiledProminenceTriple::new(
                    index,
                    h,
                    triple.signal.as_deref().map(&mut intern),
                ));
            }
            if let Some(rail) = &h.electric_rail {
                // A metre more than the sphere for the taller body of `galaxy_shock`.
                let margin = Vec3::splat(rail.layers as f32 + BODY_RADIUS + rail.radius.max(0.35));
                electric_rails.push(CompiledElectricRail {
                    hazard: index,
                    sleep: h.sleep_signal.as_deref().map(&mut intern),
                    disable: rail.disable_signal.as_deref().map(&mut intern),
                    fixed_up: None,
                    posts: Vec::new(),
                    min: rail
                        .path
                        .iter()
                        .chain(&rail.posts)
                        .fold(Vec3::splat(f32::INFINITY), |a, &b| a.min(b))
                        - margin,
                    max: rail
                        .path
                        .iter()
                        .chain(&rail.posts)
                        .fold(Vec3::splat(f32::NEG_INFINITY), |a, &b| a.max(b))
                        + margin,
                });
            }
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
        let moving_sleep: Vec<Option<usize>> = moving_meshes
            .iter()
            .map(|m| m.sleep_name.as_deref().map(&mut intern))
            .collect();
        let mut ds_random_order: Vec<usize> = (0..moving_meshes.len())
            .filter(|&j| {
                let motion = level.meshes[moving_meshes[j].mesh].motion.as_ref();
                level.ds_measured_clock && motion.and_then(ds_clock::actor_order).is_some()
            })
            .collect();
        // A stable sort: within one actor the level already lists them as the game does.
        ds_random_order.sort_by_key(|&j| {
            let motion = level.meshes[moving_meshes[j].mesh].motion.as_ref();
            motion.and_then(ds_clock::actor_order)
        });
        let sand_block_poses = moving_meshes
            .iter()
            .map(|moving| {
                let mesh = &level.meshes[moving.mesh];
                mesh.motion
                    .as_ref()
                    .filter(|motion| {
                        motion.sun_part.is_some()
                            || motion.sand_block.is_some() && motion.ds_thwomp.is_none()
                    })
                    .map(|_| mesh.pose(0.0 * time_scale))
            })
            .collect();
        let n64_movers = moving_meshes
            .iter()
            .map(|moving| n64_body::Mover::new(&level.meshes[moving.mesh]))
            .collect();
        let ttc_frames = moving_meshes
            .iter()
            .map(|moving| {
                let mesh = &level.meshes[moving.mesh];
                match &mesh.motion {
                    Some(motion) if motion.ttc.is_some() || motion.ds_clock.is_some() => (
                        Quat::from_euler(
                            EulerRot::XYZ,
                            mesh.rotation.x,
                            mesh.rotation.y,
                            mesh.rotation.z,
                        ),
                        motion.axis.normalize(),
                    ),
                    _ => (Quat::IDENTITY, Vec3::ZERO),
                }
            })
            .collect();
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
        let mut field_order: Vec<_> = level
            .gravity_fields
            .iter()
            .enumerate()
            .filter(|(_, f)| active(&f.variants, &variant))
            .map(|(i, f)| {
                let (center, radius) = f.reach();
                (i, center, radius)
            })
            .collect();
        // Fields of one priority keep their order, in which their pulls are added.
        field_order.sort_by_key(|&(i, ..)| std::cmp::Reverse(level.gravity_fields[i].priority));
        let mesh_waits = moving_meshes
            .iter()
            .map(|moving| match &level.meshes[moving.mesh] {
                mesh if mesh.motion.is_some() => (mesh.position, f32::INFINITY),
                mesh => mesh
                    .assembly
                    .as_ref()
                    .map_or((mesh.position, f32::INFINITY), |a| {
                        // The float is a sum of sines: 115 times its unit at most.
                        (
                            mesh.position + a.home_offset,
                            115.0 * a.float_unit.abs() + 0.01,
                        )
                    }),
            })
            .collect();
        let turning_floors = if level.observe_turning {
            turning_floor::TurningFloor::compile(&level, &moving_meshes, time_scale)
        } else {
            Vec::new()
        };
        let slide = level.terrain == "slide";
        let level_sunshine = level.physics_profile == "sunshine";
        let sunshine_slip = level.sunshine_slip.unwrap_or(true);
        let sunshine_dive = level_sunshine && level.sunshine_dive.unwrap_or(true);
        let sunshine_step_down = level.sunshine_step_down.unwrap_or(true);
        let sunshine_pole = level_sunshine && level.sunshine_pole.unwrap_or(false);
        let sunshine_harm = level_sunshine
            && level
                .meshes
                .iter()
                .flat_map(|mesh| &mesh.surfaces)
                .any(|name| name.starts_with("SMS_BG_0x000B") || name.starts_with("SMS_BG_0x800B"));
        let sunshine_swim = level_sunshine && level.sunshine_swim.unwrap_or(false);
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
        let water: Vec<WaterTriangle> = level
            .water
            .iter()
            .filter(|w| active(&w.variants, &variant))
            .flat_map(|w| {
                let sig = w.level_signal.as_deref().map(&mut intern);
                let offset = w.level_offset;
                w.triangles.iter().map(move |t| {
                    WaterTriangle::new(
                        w.vertices[t[0] as usize],
                        w.vertices[t[1] as usize],
                        w.vertices[t[2] as usize],
                        w.depth,
                        sig,
                        offset,
                    )
                })
            })
            .collect();
        let warps: Vec<usize> = level
            .warps
            .iter()
            .enumerate()
            .filter(|(_, w)| active(&w.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let cannons: Vec<usize> = level
            .cannons
            .iter()
            .enumerate()
            .filter(|(_, cn)| active(&cn.variants, &variant))
            .map(|(i, _)| i)
            .collect();
        let launchers = launch::compile(&level, &variant);
        let near_collapsing =
            Nearby::new(&collapse_meshes.iter().map(|m| m.bounds).collect::<Vec<_>>());
        let near_moving = Nearby::new(&moving_meshes.iter().map(|m| m.bounds).collect::<Vec<_>>());
        let has_wind = level.meshes.iter().any(|m| {
            active(&m.variants, &variant)
                && m.surfaces
                    .iter()
                    .any(|s| SurfaceProps::from_label(s).0.wind != Vec3::ZERO)
        });
        let trees = sun_part::Tree::all(moving_meshes.iter().map(|moving| {
            let motion = level.meshes[moving.mesh].motion.as_ref();
            motion.and_then(|motion| motion.sun_part.as_ref())
        }));
        let mut compiled = Self {
            character,
            character_physics,
            yoshi_physics,
            launchers,
            gravity_roads,
            snapshot_key,
            level,
            reward,
            slide,
            has_wind,
            sunshine: level_sunshine,
            sunshine_slip,
            sunshine_dive,
            sunshine_step_down,
            sunshine_pole,
            sunshine_harm,
            sunshine_swim,
            refills: level_refills,
            warps,
            cannons,
            water,
            variant,
            spawn,
            spawn_waypoint,
            time_scale,
            sun_actor_dt: if sun_body { DT } else { CONTROL_DT },
            trees,
            max_steps,
            goal,
            player_physics,
            bvh: Bvh::new(shapes),
            moving,
            moving_bounds,
            moving_meshes,
            ds_random_order,
            sand_block_poses,
            ttc_frames,
            n64_movers,
            moving_sleep,
            collapse_meshes,
            near_collapsing,
            near_moving,
            clones: level_clones,
            waypoints,
            ordered_waypoints,
            coins,
            ds_silver_stars,
            collectible_rules,
            requirement_spawns,
            timed_collectibles,
            switch_collectibles,
            breakable_collectibles,
            switches,
            breakables,
            breakable_shapes,
            breakable_signals,
            actor_signals,
            enemies,
            hazards,
            hazard_void,
            signal_names,
            areas,
            logic,
            field_gates,
            field_active0,
            field_offset0,
            field_order,
            mesh_waits,
            turning_floors,
            fire_bars,
            jets,
            electric_rails,
            lava_prominences,
            lava_prominence_triples,
            poles: level_poles,
            wires: level_wires,
            goops,
            hearts: level_hearts,
        };
        // A block can crush him.
        compiled.sunshine_harm |= level_sunshine
            && sun_body
            && (0..compiled.moving_meshes.len()).any(|j| compiled.is_sun_block(j));
        // ElectricRail::init captures Obj_arg4 gravity at its clipping centre.
        // ElectricRailPoint layer placements are also fixed by initPoints,
        // including when the wire itself follows changing gravity.
        for k in 0..compiled.electric_rails.len() {
            let rail = compiled.level.hazards[compiled.electric_rails[k].hazard]
                .electric_rail
                .as_ref()
                .unwrap();
            let fixed_up = rail
                .up
                .or_else(|| rail.gravity_origin.map(|p| -compiled.gravity_at(p)))
                .map(|up| up.normalize_or(Vec3::Y));
            let mut posts = Vec::with_capacity(rail.posts.len() * rail.layers as usize);
            for layer in 0..rail.layers {
                for &p in &rail.posts {
                    let up =
                        fixed_up.unwrap_or_else(|| (-compiled.gravity_at(p)).normalize_or(Vec3::Y));
                    posts.push(p + up * layer as f32);
                }
            }
            compiled.electric_rails[k].fixed_up = fixed_up;
            compiled.electric_rails[k].posts = posts;
        }
        Ok(compiled)
    }
    /// Source-array indices of active moving/gated collision meshes.
    pub fn moving_mesh_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.moving_meshes.iter().map(|m| m.mesh)
    }
    pub fn moving_mesh_count(&self) -> usize {
        self.moving_meshes.len()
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
        for &(i, center, radius) in &self.field_order {
            let f = &self.level.gravity_fields[i];
            if found && f.priority < priority {
                break;
            }
            if !field_active[i] {
                continue;
            }
            let q = p - field_offset[i];
            if q.distance_squared(center) > radius * radius || !f.contains(q) {
                continue;
            }
            priority = f.priority;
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
        } else if self.level.gravity.retain_direction {
            Vec3::ZERO
        } else {
            self.level.gravity.vector
        }
    }
}

/// One frame (1/30 s) of `bhv_seesaw_platform_update`; the pitch is in 1/65536 of a turn.
fn seesaw_frame(
    d: &mut MeshDyn,
    standing: bool,
    mesh: &crate::level::Mesh,
    motion: &crate::level::Motion,
    player: Vec3,
) {
    d.ticks += d.vel.trunc();
    if standing {
        let delta = player - mesh.position;
        let horizontal = (delta.x * delta.x + delta.z * delta.z).sqrt();
        let yaw = mesh.rotation.y;
        let along = if horizontal > 1e-6 {
            (delta.x * yaw.sin() + delta.z * yaw.cos()) / horizontal
        } else {
            0.0
        };
        let mut rotation = delta.length() * motion.unit_scale * along;
        rotation *= if d.vel * rotation < 0.0 { 0.04 } else { 0.02 };
        d.vel = (d.vel + rotation).clamp(-50.0, 50.0);
    } else {
        // `oscillate_toward(&pitch, &vel, 0, 6, 3, 3)`; it adds the velocity once more.
        let start = d.ticks;
        d.ticks += d.vel.trunc();
        if d.ticks == 0.0 || (d.ticks * start < 0.0 && d.vel > -6.0 && d.vel < 6.0) {
            d.ticks = 0.0;
            d.vel = 0.0;
        } else {
            let mut accel = if d.ticks >= 0.0 { -3.0 } else { 3.0 };
            if d.vel * accel < 0.0 {
                accel *= 3.0;
            }
            d.vel += accel;
        }
    }
}
fn motion_bounds(position: Vec3, radius: f32, motion: &crate::level::Motion) -> Aabb {
    let radius = if let Some(cloud) = &motion.ride_cloud {
        radius * 3.0 + 80.0 * cloud.unit_scale
    } else {
        radius + motion.sun_part.as_ref().map_or(0.0, |part| part.strays())
    };
    let mut bounds = Aabb::sphere(position, radius);
    for &point in &motion.path {
        bounds = bounds.union(Aabb::sphere(point + motion.path_offset, radius));
    }
    if let Some(cycle) = &motion.drop_cycle {
        let top = position + motion.axis.normalize_or_zero() * cycle.travel;
        bounds = bounds.union(Aabb::sphere(top, radius));
    }
    if let Some(rail) = motion.sunshine_rail() {
        for node in &rail.nodes {
            bounds = bounds.union(Aabb::sphere(node.position, radius));
        }
        if let Some(curve) = &rail.curve {
            let (low, high) = curve.bounds();
            bounds = bounds.union(Aabb {
                min: low - Vec3::splat(radius),
                max: high + Vec3::splat(radius),
            });
        }
    }
    if let Some(spec) = &motion.ds_clock {
        let (direction, reach) = match spec.actor.as_str() {
            "elevator" => (Vec3::Y, spec.travel as f32 / 4096.0 * spec.unit_scale),
            "plunger" => (
                motion.axis.normalize(),
                spec.travel as f32 / 4096.0 * spec.unit_scale,
            ),
            // The cube drops 0x5000 * 8 / 0x800 hundredths of a unit at most.
            "cube" => (-Vec3::Y, 8.0 * spec.unit_scale),
            _ => (Vec3::ZERO, 0.0),
        };
        bounds = bounds.union(Aabb::sphere(position + direction * reach, radius));
    }
    if let Some(spec) = &motion.ds_thwomp {
        for y in [spec.ground_y, spec.rise_y] {
            bounds = bounds.union(Aabb::sphere(Vec3::new(position.x, y, position.z), radius));
        }
    }
    if motion.fall_gravity.is_some() {
        // A falling carpet stops at -12,000 game units (about 120 m).
        let low = bounds.min - Vec3::new(0.0, 125.0, 0.0);
        bounds = bounds.union(Aabb::sphere(low, radius));
    }
    if let Some(cloud) = &motion.ride_cloud {
        if let Some(rail) = &cloud.rail {
            for node in &rail.nodes {
                bounds = bounds.union(Aabb::sphere(node.position, radius));
            }
        }
        if let Some(curve) = &cloud.curve {
            let (low, high) = curve.bounds();
            bounds = bounds.union(Aabb {
                min: low - Vec3::splat(radius),
                max: high + Vec3::splat(radius),
            });
        }
    }
    bounds
}

#[derive(Clone, Serialize)]
pub struct CloudPlatform {
    pub position: Vec3,
    pub rotation: Quat,
    pub size: Vec3,
    pub seconds_left: f32,
    #[serde(skip)]
    spawn_age: Option<f32>,
    #[serde(skip)]
    source: Option<galaxy_cloud::SourceCloud>,
}

impl CloudPlatform {
    const SPAWN_DELAY: f32 = 6.0 / 60.0;
    const TRANSFORM: f32 = 30.0 / 60.0;
    const SUPPORT_DELAY: f32 = 28.0 / 60.0;

    fn follow_launch(&mut self, feet: Vec3) {
        if self.source.is_some() {
            return;
        }
        let Some(age) = self.spawn_age else {
            return;
        };
        let up = self.rotation * Vec3::Y;
        let next = age + DT;
        if age < Self::SPAWN_DELAY {
            self.position = feet - up * (self.size.y * 0.5);
        } else if age < Self::SPAWN_DELAY + Self::TRANSFORM {
            let offset = feet - self.position;
            let rise = |a: f32| ((a - Self::SPAWN_DELAY) * 6.0).clamp(0.0, 1.6);
            self.position += offset - up * offset.dot(up) + up * (rise(next) - rise(age));
        }
        self.spawn_age = (next < Self::SPAWN_DELAY + Self::TRANSFORM).then_some(next);
    }

    fn cloud_visible(&self) -> bool {
        if let Some(src) = &self.source {
            src.visible()
        } else {
            self.spawn_age.is_none_or(|age| age >= Self::SPAWN_DELAY)
        }
    }

    fn cloud_solid(&self) -> bool {
        if let Some(src) = &self.source {
            src.solid()
        } else {
            self.spawn_age
                .is_none_or(|age| age >= Self::SPAWN_DELAY + Self::SUPPORT_DELAY)
        }
    }

    fn advance(&mut self, settings: Option<crate::level::CloudConfig>) {
        if self.source.is_some() {
            return;
        }
        self.seconds_left -= CONTROL_DT;
        let Some((size, fade)) =
            settings.and_then(|cloud| cloud.fade_seconds.map(|fade| (cloud.size, fade)))
        else {
            return;
        };
        let phase = ((fade - self.seconds_left - 1.0 / 60.0) / (fade - 2.0 / 60.0)).clamp(0.0, 1.0);
        let scale = 0.1 + 0.9 * (phase * std::f32::consts::FRAC_PI_2).cos();
        let updated_size = size * scale;
        // Keep the collision top fixed as its box shrinks around the actor origin.
        self.position += self.rotation * Vec3::Y * ((self.size.y - updated_size.y) * 0.5);
        self.size = updated_size;
    }
}

/// The floor under the centre on a substep where the ported walk stands on it: whether
/// the walk moves, whose wall tests then handle walls, and whether it has just left.
#[derive(Clone, Copy)]
struct WalkFloor {
    height: f32,
    walking: bool,
    left: bool,
}

#[derive(Clone, Copy, Serialize)]
struct StepEdge {
    /// The height of the floor left behind.
    height: f32,
    /// Whether the sphere touched the ledge on this substep.
    touching: bool,
    /// The substep that stepped down, which keeps the edge even before the sphere meets it.
    fresh: bool,
}

/// The landing of a Galaxy pound (Mario::procHipDrop).
#[derive(Clone, Copy, Debug)]
struct PoundRest {
    /// 60 Hz frames since the landing began.
    frames: u32,
    /// The pound began in a spin, whose landing lasts longer.
    spin: bool,
    /// He was shaken meanwhile, and starts to run from nothing.
    shaken: bool,
    /// Frame of the fall that goes on if the floor leaves him.
    fall: u32,
    /// The stick, if he held it, has ended the landing: how far it was pushed, and whether that was
    /// in the second frame of the control. He walks from the next control on.
    ended: Option<(f32, bool)>,
    /// The stick of the last control, and what the jump left of the start ramp of the walk.
    pad: [f32; 2],
    ramp: u16,
}

/// The fastest a Galaxy pound falls: `mLimitSpeedHipDrop` and one more frame of its gravity.
const POUND_FALL_LIMIT: f32 = 99.0;

fn galaxy_pound_fall_speed(frame: u32) -> f32 {
    // Downward displacement in cm/Wii frame. After the first two frames,
    // displacement approaches 165 cm, retaining 92% of the gap per frame.
    let cm = if frame == 0 {
        12.0
    } else {
        165.0 - 141.0 * 0.92_f32.powi((frame - 1).min(200) as i32)
    };
    cm * 0.6
}

/// Whether the wall that `shape` belongs to refuses wall jumps.
fn no_wall_jump(shape: &Shape) -> bool {
    matches!(shape, Shape::Triangle { props, .. } if props.no_wall_jump)
}

#[derive(Clone, Copy)]
enum AirReaction {
    Backflip,
    /// The ported walk left a ledge; the source's free fall steers as a jump does.
    Fall,
    /// A wall stopped a flight on the last control, at this forward speed; the facing is
    /// already reflected off it.
    HitWall {
        speed: f32,
    },
    /// The source's ground pound, with the controls it has hung for.
    Pound {
        hung: u8,
    },
    /// Bouncing back off a wall at a constant speed along the facing.
    Bonk {
        speed: f32,
        kicks: u8,
        knocked: bool,
    },
    Jump,
    /// `ACT_LAVA_BOOST`: thrown up by lava, with the flight's own speeds in m/s.
    LavaBoost {
        heading: Vec3,
        forward: f32,
        rise: f32,
        bounces: u8,
    },
    /// `ACT_BURNING_JUMP` / `ACT_BURNING_FALL` / `ACT_BURNING_GROUND`.
    N64Burn {
        timer: u16,
        airborne: bool,
        heading: Vec3,
        forward: f32,
        rise: f32,
    },
    Rebound(Vec3),
    SampledJump {
        vertical: StationaryJumpResponse,
        drive: Option<RunningJumpDrive>,
    },
}

#[derive(Clone, Copy)]
struct RunningJumpDrive {
    heading: Vec3,
    takeoff_speed: f32,
    released_frames: u32,
    /// Half controls since the jump turned downward, once it has.
    since_apex: Option<u32>,
    flight_frame: u32,
}

#[derive(Clone, Copy, Default)]
struct GroundDrive {
    seconds: f32,
    stick: Vec3,
    release_left: u32,
    walk_band: usize,
    slow_start: f32,
}

#[derive(Clone, Serialize)]
pub struct State {
    /// The static shapes around the character: only a shortcut for its searches.
    #[serde(skip)]
    near: Option<Box<Near>>,
    #[serde(skip)]
    gravity_road: Option<usize>,
    #[serde(skip)]
    road_speed: f32,
    #[serde(skip)]
    road_ticks: u32,
    #[serde(skip)]
    road_acc: f32,
    #[serde(skip)]
    road_disabled: Vec<bool>,
    pub avatar: crate::avatar::AvatarState,
    pub cloud_form: bool,
    pub cloud_charges: u32,
    pub riding_yoshi: bool,
    pub launch_elapsed: f32,
    #[serde(skip)]
    launcher: Option<usize>,
    pub yoshi_flutter_left: f32,
    pub nozzle: String,
    pub secondary_nozzle: String,
    pub fludd_active_time: f32,
    pub diving: bool,
    /// The state of the source's dive, in levels that use it.
    #[serde(skip_serializing_if = "sunshine_dive::SunDive::is_none")]
    pub sun_dive: sunshine_dive::SunDive,
    pub wall_sliding: bool,
    pub spraying: bool,
    pub spray_origin: Vec3,
    pub spray_end: Vec3,
    #[serde(skip)]
    nozzle_switch_held: bool,
    #[serde(skip)]
    dive_held: bool,
    #[serde(skip)]
    wall_slide_time: f32,
    #[serde(skip)]
    aim_pitch: f32,
    #[serde(skip)]
    enemy_wet: Vec<f32>,
    #[serde(skip)]
    yoshi_egg: Option<usize>,
    #[serde(skip)]
    yoshi_flutter_used: bool,
    #[serde(skip)]
    yoshi_flight: Option<galaxy_yoshi::Flight>,
    #[serde(skip)]
    yoshi_tongue: Option<galaxy_yoshi::Tongue>,
    #[serde(skip)]
    yoshi_panic: Option<galaxy_yoshi::Panic>,
    #[serde(skip)]
    yoshi_remount_delay: f32,
    pub cloud_platforms: Vec<CloudPlatform>,
    #[serde(skip)]
    cloud_group_cooldown: u32,
    #[serde(skip)]
    on_cloud: Option<usize>,
    #[serde(skip)]
    landed_air_spin: bool,
    pub position: Vec3,
    pub velocity: Vec3,
    pub up: Vec3,
    pub facing: Vec3,
    pub grounded: bool,
    pub health: u32,
    pub max_health: u32,
    #[serde(skip)]
    base_max_health: u32,
    pub coins: u32,
    pub red_coins: u32,
    pub purple_coins: u32,
    /// 1-up mushrooms collected (SM64 lives; they do not change health).
    pub one_ups: u32,
    pub blue_coins: u32,
    pub stars: u32,
    pub time: f32,
    #[serde(skip)]
    pub(crate) air_time: f32,
    #[serde(skip)]
    pub(crate) walk_phase: f32,
    #[serde(skip)]
    warp_cooldown: f32,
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
    sunshine_air: Option<sunshine_air::SunshineAir>,
    #[serde(skip)]
    rocket_charge: f32,
    /// Height the hover nozzle is rising to (NaN when not hovering).
    #[serde(skip)]
    hover_target: f32,
    /// A hover ended in the air: the game's ROCKET_LANDING status refuses another
    /// one, and the wall slide, until Mario lands.
    hover_spent: bool,
    /// Sunshine: the sloped floor the last substep walked or stood on; its velocity runs
    /// along that floor while Mario's own speed stays level.
    slope_walk: Option<Vec3>,
    /// Sunshine: Mario's level velocity while slipping (`mSlideVelX`, `mSlideVelZ`).
    sun_slide: Option<Vec3>,
    /// Per collapsible mesh: seconds left once triggered (negative: not stood on yet) and whether it is gone.
    #[serde(skip)]
    collapse_timer: Vec<f32>,
    #[serde(skip)]
    collapsed: Vec<bool>,
    /// Per collapsing mesh: `CollapsePlane::exeDPDStop` star-pointer pause state.
    #[serde(skip)]
    collapse_paused: Vec<bool>,
    /// Per moving mesh: motion clock, trigger state machine, seesaw tilt and carpet fall.
    #[serde(skip)]
    mesh_dyn: Vec<MeshDyn>,
    /// Super Mario Sunshine's rail and roll actors collide where they were last drawn, at the end of the control
    /// before, though they move at every update (`player_physics.sun_body`; empty without it).
    #[serde(skip)]
    mesh_shown: Vec<MeshDyn>,
    /// The pole being climbed (index into `level.poles`), the height of the character's centre above
    /// its base, the downward slide speed, and a short lockout after letting go.
    #[serde(skip)]
    npc_throw: npc_throw::NpcThrow,
    #[serde(skip)]
    pole: Option<usize>,
    #[serde(skip)]
    pole_pos: f32,
    #[serde(skip)]
    pole_slide: f32,
    #[serde(skip)]
    pole_block: f32,
    /// Fractional health from recovery hearts.
    #[serde(skip)]
    heal_acc: f32,
    #[serde(skip)]
    long_jump: bool,
    #[serde(skip)]
    air_reaction: Option<AirReaction>,
    /// The burning wall a flight met on the last control.
    #[serde(skip)]
    lava_wall: Option<Vec3>,
    /// A lava flight that came down on the last control.
    #[serde(skip)]
    lava_landing: Option<AirReaction>,
    #[serde(skip)]
    n64_turnaround: n64_turnaround::Turnaround,
    /// The normal of the latest floor contact.
    #[serde(skip)]
    floor_normal: Vec3,
    #[serde(skip)]
    last_landing: f32,
    #[serde(skip)]
    heart_cooldown: Vec<f32>,
    #[serde(skip)]
    heart_touched: Vec<bool>,
    /// Per flame jet: seconds into its cycle (negative: idle).
    #[serde(skip)]
    jet_time: Vec<f32>,
    #[serde(skip)]
    electric_disabled: Vec<bool>,
    #[serde(skip)]
    lava_prominences: Vec<lava_prominence::ProminenceState>,
    #[serde(skip)]
    lava_prominence_triples: Vec<lava_prominence::ProminenceTripleState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    galaxy_burn: Option<galaxy_fire::Burn>,
    #[serde(skip)]
    toggle_prev: Vec<bool>,
    /// The character's position after every action, for the replay clones.
    #[serde(skip)]
    history: Vec<Vec3>,
    #[serde(skip)]
    route_best: f32,
    #[serde(skip)]
    goal_best: f32,
    #[serde(skip)]
    novelty: BTreeMap<(i32, i32, i32), u32>,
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
    ds_silver_stars: Vec<Option<ds_silver_star::SilverStar>>,
    /// The Super Mario 64 DS Amps of the variant, and the controls Mario stays shocked.
    #[serde(skip)]
    ds_amps: Vec<ds_amp::Amp>,
    #[serde(skip)]
    ds_throwers: Vec<ds_thrower::Thrower>,
    #[serde(skip)]
    ds_flames: Vec<ds_flame::Emitter>,
    #[serde(skip)]
    ds_fires: Vec<ds_flame::Fire>,
    #[serde(skip)]
    ds_enemy_spawners: Vec<ds_spawn::Spawner>,
    #[serde(skip)]
    sm64_bullies: Vec<sm64_enemies::SmallBully>,
    #[serde(skip)]
    sm64_fireball_spawners: Vec<sm64_enemies::FireballSpawner>,
    #[serde(skip)]
    sm64_fireballs: Vec<sm64_enemies::BouncingFlame>,
    #[serde(skip)]
    sm64_coins: Vec<sm64_enemies::MovingYellowCoin>,
    #[serde(skip)]
    sms_hamukuris: Vec<sms_enemies::SmsHamuKuri>,
    #[serde(skip)]
    galaxy_enemies: Vec<galaxy_enemies::GalaxyEnemy>,
    #[serde(skip)]
    sms_launchers: Vec<sms_enemies::SmsLauncher>,
    #[serde(skip)]
    sms_sambo_heads: Vec<sms_enemies::SmsSamboHead>,
    #[serde(skip)]
    sms_tobi_puku_pads: Vec<sms_enemies::SmsTobiPukuPad>,
    #[serde(skip)]
    sms_tobi_pukus: Vec<sms_enemies::SmsTobiPuku>,
    #[serde(skip)]
    sms_tabe_pukus: Vec<sms_enemies::SmsTabePuku>,
    #[serde(skip)]
    sms_hana_sambos: Vec<sms_enemies::SmsHanaSambo>,
    #[serde(skip)]
    ds_shock: u8,
    #[serde(skip)]
    pub collectible_ttl: Vec<u32>,
    #[serde(skip)]
    pub expired_collectibles: Vec<bool>,
    #[serde(skip)]
    pub activated_switches: Vec<bool>,
    #[serde(skip)]
    ds_switches: Vec<ds_switch::DsSwitch>,
    #[serde(skip)]
    flip_panel_groups: Vec<flip_panel::FlipPanelGroupState>,
    #[serde(skip)]
    pub broken_breakables: Vec<bool>,
    /// Per compiled switch area: whether it currently writes its signal.
    #[serde(skip)]
    area_on: Vec<bool>,
    #[serde(skip)]
    spin_switch_left: Vec<f32>,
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
    /// Fire bars with `near` that Mario has woken.
    #[serde(skip)]
    fire_awake: Vec<bool>,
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
    /// Properties of the surface supporting the character.
    #[serde(skip)]
    ground_props: SurfaceProps,
    #[serde(skip)]
    wall_normal: Vec3,
    #[serde(skip)]
    coyote: f32,
    #[serde(skip)]
    wall_timer: f32,
    #[serde(skip)]
    jump_held: bool,
    #[serde(skip)]
    ground_brake: Option<f32>,
    #[serde(skip)]
    ground_drive: Option<GroundDrive>,
    #[serde(skip)]
    galaxy_crawl: galaxy_crawl::Crawl,
    #[serde(skip)]
    n64_jump_ascent: bool,
    /// The last jump from the floor was a triple jump (Super Mario 64 DS gravity).
    #[serde(skip)]
    ds_triple: bool,
    /// The flight in progress began as a side flip (Super Mario 64 DS).
    #[serde(skip)]
    ds_side_flip: bool,
    /// The ported Super Mario 64 DS movement, while it has Mario (`player_physics.ds_motion`).
    #[serde(skip)]
    ds_driven: Option<ds_drive::Driven>,
    /// Super Mario 64's own Mario, while he has the character (`player_physics.n64_body`).
    #[serde(skip)]
    n64_driven: Option<n64_body::Driven>,
    /// Super Mario Sunshine's own Mario, while he has the character (`player_physics.sun_body`).
    #[serde(skip)]
    sun_driven: Option<sun_body::Driven>,
    /// The palm leaf under him.
    sun_leaf: Option<usize>,
    /// Where the palms last looked for him.
    sun_near_leaf: Option<Vec3>,
    /// What became of the goop.
    #[serde(skip)]
    sun_smears: sun_goop::Smears,
    /// The wall the contacts of this control met, for the ported movement's next one.
    #[serde(skip)]
    ds_touch: Option<Vec3>,
    /// Set only during the contacts of a fall that has no floor under it.
    #[serde(skip)]
    passing_ledge: bool,
    /// Set only during the contacts of the ported walk.
    #[serde(skip)]
    walk_floor: Option<WalkFloor>,
    /// Foot contact of the current control (`player_physics.galaxy_foot`), outside water.
    #[serde(skip)]
    foot_rules: Option<crate::level::GalaxyFoot>,
    /// Height of the floor the foot stands on, during the contacts of a Galaxy walk.
    #[serde(skip)]
    foot_floor: Option<f32>,
    /// Whether the current contact pass reached `resolve`.
    #[serde(skip)]
    resolved: bool,
    /// With `n64_walking`, the height a flight falls from: the highest point since it
    /// began or began a new action.
    #[serde(skip)]
    n64_peak: f32,
    /// Controls a hard enough landing keeps Mario squished.
    #[serde(skip)]
    squished: u32,
    /// N64 raw health (0x880 = 8 wedges) and pending `hurtCounter` drain ticks.
    #[serde(skip)]
    n64_health_raw: i32,
    #[serde(skip)]
    n64_hurt_counter: u16,
    /// Active N64 slope-sliding state (`player_physics.n64_slope_sliding`).
    #[serde(skip)]
    n64_slide: n64_slope::N64Slide,
    /// The ledge the walk just stepped down from, while the sphere still touches it.
    #[serde(skip_serializing_if = "Option::is_none")]
    stepped_from: Option<StepEdge>,
    #[serde(skip)]
    spin_held: bool,
    /// The shake that asks the game for a spin, under `player_physics.galaxy_shake`.
    #[serde(skip)]
    galaxy_shake: galaxy_shake::Shake,
    /// Controls since the first spin of this flight began its lift; none before it and after it ends.
    air_spin_index: Option<u32>,
    /// The flight's spin was spent.
    air_spin_done: bool,
    /// The lift began in the second frame of the last control.
    #[serde(skip)]
    air_spin_late: bool,
    /// So the lift runs a frame behind the controls: each has half of two of its speeds.
    #[serde(skip)]
    air_spin_halves: bool,
    /// Frames of this flight that still refuse a spin, after a jump off a steep floor.
    #[serde(skip)]
    air_spin_refused: u32,
    /// Frames in which that jump ignores the stick, for the flight that begins.
    #[serde(skip)]
    steep_still: u32,
    /// The stick of the last control, on the plane of his feet.
    #[serde(skip)]
    last_stick: Vec3,
    air_spin_pending: bool,
    #[serde(skip)]
    air_spin_from_long_jump: bool,
    /// How far walls have pushed a run out of them during the last frame.
    #[serde(skip)]
    wall_push: Vec3,
    /// He spins on the ground during this control (`galaxy_walk.turn`).
    #[serde(skip)]
    galaxy_walk_spins: bool,
    slope: galaxy_slope::Slope,
    /// He has landed above the floor and is still on his way down to it.
    #[serde(skip)]
    sinking: bool,
    /// How the next frame draws him to a tilted floor (`stance.ahead`).
    drawn: Vec3,
    /// An ordinary jump came before the pound, and counts for the next one.
    pound_counts: bool,
    /// The jump button went down just before a landing, under `player_physics.galaxy_jump`.
    #[serde(skip)]
    jump_stored: bool,
    /// The button was let go since the last jump began, under `player_physics.galaxy_jump`.
    #[serde(skip)]
    jump_let_go: bool,
    /// The last frame of a rise was cut for that.
    jump_cuts: bool,
    /// The stick and the crouch button of the last control. The Galaxy games read the controller a
    /// frame late, so the first half of a control still runs on them.
    pad_was: [f32; 2],
    crouch_was: bool,
    /// What he does at a wall (`galaxy_wall`).
    #[serde(skip)]
    galaxy_wall: galaxy_wall::Wall,
    /// Super Mario Galaxy 1/2 ledge hang (`galaxy_foot.hang`).
    #[serde(skip)]
    galaxy_hang: galaxy_hang::Hang,
    /// How far the sphere of his body has shrunk, under `galaxy_foot.stance`.
    #[serde(skip)]
    low_body: galaxy_stance::LowBody,
    /// What a low roof does to a ride on a moving floor, under `galaxy_foot.stance`.
    #[serde(skip)]
    roof: galaxy_roof::Roof,
    /// An electric shock that holds him (`galaxy_shock`).
    #[serde(skip)]
    galaxy_shock: Option<galaxy_shock::Shock>,
    /// What an enemy's blow does to him (`galaxy_blow`).
    #[serde(skip)]
    galaxy_blow: Option<galaxy_blow::Blow>,
    #[serde(skip)]
    galaxy_actors: Vec<galaxy_actors::Actor>,
    /// The last readings of his gravity (`galaxy_gravity`).
    #[serde(skip)]
    gravity_turn: galaxy_gravity::GravityTurn,
    /// A run along a floor that has become a wall (`galaxy_foot.stance.head`).
    #[serde(skip)]
    head_run: Option<galaxy_head::HeadRun>,
    /// A dangerous floor below the edge pushed him out in this frame.
    lured: bool,
    /// Which way his body points while it stands up after a turn of gravity (`galaxy_head`).
    #[serde(skip)]
    head_leans: Option<Vec3>,
    #[serde(skip)]
    airborne_from_jump: bool,
    #[serde(skip)]
    directional_spin: Option<galaxy_spin::DirectionalSpin>,
    /// Controls left of a pause that stops the whole world.
    #[serde(skip)]
    world_pause: u32,
    /// The run that a Galaxy jump interrupted, and how far its drive had built up.
    #[serde(skip)]
    galaxy_run: Option<(Vec3, Option<GroundDrive>)>,
    /// Controls that a run has spent with crouch held.
    #[serde(skip)]
    galaxy_crouch: u32,
    galaxy_swing: galaxy_air::Swing,
    /// The run that goes on past a ledge, none while he flies or falls (`galaxy_air`).
    galaxy_coast: Option<galaxy_air::Coast>,
    /// This run's factors on the uncertain Galaxy air measurements (`galaxy_air_dr`).
    galaxy_air_draw: [f32; 4],
    /// The random numbers of `galaxy_stray`, 0 for a run that never strays.
    #[serde(skip)]
    galaxy_stray: u64,
    /// Stick of the last frame on the way down, which carries the extra speed of `galaxy_air`.
    #[serde(skip)]
    galaxy_lean: Option<Vec3>,
    /// The air spin of this flight already cut the speed.
    #[serde(skip)]
    galaxy_spun: bool,
    /// The flight under the frame law, and the moving floor it left (`galaxy_flight`).
    #[serde(skip)]
    galaxy_flight: Option<galaxy_flight::Flight>,
    #[serde(skip)]
    galaxy_ride: Option<galaxy_flight::Ride>,
    /// Controls left of a spin on the ground, which holds or slows the walk.
    ground_spin_left: u32,
    galaxy_walk: galaxy_walk::Walk,
    /// The walking velocity a landing resumes with on the next control (Galaxy keeps still for the rest of the landing control).
    landing_resume: Option<Vec3>,
    /// The control after a landing keeps the landing speed before the walk speeds up again.
    landing_hold: bool,
    /// A Galaxy backflip is not cut short when the button is let go.
    backflip_hold: bool,
    /// Controls since a DS ground pound began.
    pound_index: Option<u32>,
    /// Controls left before a delayed Galaxy backflip launches.
    backflip_wait: u32,
    /// Controls since a Galaxy backflip launched.
    backflip_air: u32,
    /// Metres of the launch control's rise a long jump has not made yet.
    launch_lag: f32,
    /// Metres of the launch control's run it has not made yet.
    launch_lag_forward: f32,
    /// Elapsed controls (legacy) or Wii frames.
    galaxy_pound_index: Option<u32>,
    #[serde(skip)]
    galaxy_pound_release: u32,
    /// He sits on the floor after a pound, under `galaxy_moves.pound_fall_frame`.
    #[serde(skip)]
    pound_rest: Option<PoundRest>,
    /// Controls a Galaxy turn has swung the heading.
    turn_index: u32,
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
    #[serde(skip)]
    ttc_rng: ttc::Random,
    #[serde(skip)]
    ds_rng: ds_thwomp::Random,
}
impl State {
    /// Carries an earlier episode's progress into a state built from an *edited* level
    /// (the editor's live reload). Kinematics, clock and score always transfer; every
    /// per-object table transfers only when the edited level still has the same number of
    /// objects, so adding or removing one resets that table instead of misaligning it.
    pub fn adopt(&mut self, old: &State) {
        self.position = old.position;
        self.velocity = old.velocity;
        self.up = old.up;
        self.facing = old.facing;
        self.grounded = old.grounded;
        self.time = old.time;
        self.steps = old.steps;
        self.health = old.health.min(self.max_health);
        self.coins = old.coins;
        self.red_coins = old.red_coins;
        self.purple_coins = old.purple_coins;
        self.blue_coins = old.blue_coins;
        self.one_ups = old.one_ups;
        self.stars = old.stars;
        self.deaths = old.deaths;
        self.enemy_kills = old.enemy_kills;
        if self.avatar.base_character == old.avatar.base_character {
            self.avatar = old.avatar.clone();
        }
        if self.collected.len() == old.collected.len()
            && self.collectible_spawned.len() == old.collectible_spawned.len()
            && self.collectible_positions.len() == old.collectible_positions.len()
            && self.collectible_ttl.len() == old.collectible_ttl.len()
            && self.expired_collectibles.len() == old.expired_collectibles.len()
        {
            self.collected = old.collected.clone();
            self.collectible_spawned = old.collectible_spawned.clone();
            self.collectible_positions = old.collectible_positions.clone();
            self.collectible_ttl = old.collectible_ttl.clone();
            self.expired_collectibles = old.expired_collectibles.clone();
        }
        if self.enemy_health.len() == old.enemy_health.len() {
            self.enemy_health = old.enemy_health.clone();
        }
        if self.visited_waypoints.len() == old.visited_waypoints.len() {
            self.visited_waypoints = old.visited_waypoints.clone();
            self.next_waypoint = old.next_waypoint;
        }
        if self.activated_switches.len() == old.activated_switches.len() {
            self.activated_switches = old.activated_switches.clone();
        }
        if self.broken_breakables.len() == old.broken_breakables.len() {
            self.broken_breakables = old.broken_breakables.clone();
        }
        if self.mesh_dyn.len() == old.mesh_dyn.len() {
            for (new, old) in self.mesh_dyn.iter_mut().zip(&old.mesh_dyn) {
                new.clock = old.clock;
            }
        }
    }
    /// Optional normalized mechanics features, independent of the stable 64-value ABI.
    pub fn mechanics_features(&self, c: &CompiledLevel) -> [f32; FEATURE_DIM] {
        let tank = c.level.fludd.as_ref().map_or(0.0, |f| f.water_max);
        let hover = c
            .level
            .fludd
            .as_ref()
            .and_then(|f| f.nozzles.get("hover"))
            .and_then(|p| p.max_active_seconds)
            .unwrap_or(HOVER_SECONDS);
        let cloud = c.level.cloud.unwrap_or_default().charges as f32;
        let flutter = c.level.yoshi.unwrap_or_default().flutter_seconds;
        [
            self.in_water as u8 as f32,
            if tank > 0.0 { self.water / tank } else { 0.0 },
            match self.nozzle.as_str() {
                "hover" => 1.0 / 3.0,
                "rocket" => 2.0 / 3.0,
                "turbo" => 1.0,
                _ => 0.0,
            },
            if tank > 0.0 && self.nozzle == "hover" && hover > 0.0 && !self.hover_spent {
                (1.0 - self.fludd_active_time / hover).clamp(0.0, 1.0)
            } else {
                0.0
            },
            self.diving as u8 as f32,
            self.wall_sliding as u8 as f32,
            self.riding_yoshi as u8 as f32,
            self.yoshi_flutter_left / flutter,
            self.cloud_form as u8 as f32,
            self.cloud_charges as f32 / cloud,
            self.cloud_platforms.len() as f32 / cloud,
            (self.launcher.is_some() || self.gravity_road.is_some()) as u8 as f32,
        ]
    }
    /// Seconds the mechanisms have already run (`random_initial_phase_s`); none for seed 0.
    fn initial_phase(c: &CompiledLevel, seed: u64) -> f32 {
        let span = c
            .level
            .player_physics
            .map_or(0.0, |p| p.random_initial_phase_s);
        if !(span > 0.0 && span.is_finite()) || seed == 0 {
            return 0.0;
        }
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) * span
    }
    pub fn new(c: &CompiledLevel, seed: u64) -> Self {
        let phase = Self::initial_phase(c, seed);
        let gravity = c.gravity_at(c.spawn.position);
        let up = -if gravity.length_squared() > 1e-6 {
            gravity.normalize()
        } else {
            c.level.gravity.vector.normalize()
        };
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
        let mut ds_rng = ds_thwomp::Random(seed as u32);
        let ds_throwers = ds_thrower::all(c, &mut ds_rng);
        Self {
            cloud_form: false,
            galaxy_burn: None,
            gravity_road: None,
            road_speed: 0.0,
            road_ticks: 0,
            road_acc: 0.0,
            road_disabled: vec![false; c.gravity_roads.len()],
            avatar: crate::avatar::AvatarState::new(c.character),
            cloud_charges: 0,
            cloud_group_cooldown: 0,
            on_cloud: None,
            landed_air_spin: false,
            riding_yoshi: false,
            launch_elapsed: 0.0,
            launcher: None,
            yoshi_flutter_left: 0.0,
            nozzle: c.level.fludd.as_ref().map_or_else(String::new, |f| {
                if f.start_with_spray {
                    "spray".into()
                } else {
                    f.nozzle.clone()
                }
            }),
            secondary_nozzle: c
                .level
                .fludd
                .as_ref()
                .map_or_else(String::new, |f| f.nozzle.clone()),
            fludd_active_time: 0.0,
            diving: false,
            sun_dive: Default::default(),
            wall_sliding: false,
            spraying: false,
            spray_origin: Vec3::ZERO,
            spray_end: Vec3::ZERO,
            nozzle_switch_held: false,
            dive_held: false,
            wall_slide_time: 0.0,
            aim_pitch: 0.0,
            enemy_wet: vec![0.0; c.level.enemies.len()],
            yoshi_egg: None,
            yoshi_flutter_used: false,
            yoshi_flight: None,
            yoshi_tongue: None,
            yoshi_panic: None,
            yoshi_remount_delay: 0.0,
            cloud_platforms: Vec::new(),
            route_progress,
            novelty_cells: 0,
            in_water: false,
            water: c.level.fludd.as_ref().map_or(0.0, |f| f.water_max),
            sunshine_air: c.sunshine.then(|| sunshine_air::SunshineAir::new(8)),
            rocket_charge: 0.0,
            hover_target: f32::NAN,
            hover_spent: false,
            slope_walk: None,
            sun_slide: None,
            collapse_timer: vec![-1.0; c.collapse_meshes.len()],
            collapsed: vec![false; c.collapse_meshes.len()],
            collapse_paused: vec![false; c.collapse_meshes.len()],
            mesh_shown: Vec::new(),
            mesh_dyn: c
                .moving_meshes
                .iter()
                .map(|mesh| {
                    let mut d = MeshDyn::default();
                    if let Some(spec) = c.level.meshes[mesh.mesh]
                        .motion
                        .as_ref()
                        .and_then(|m| m.ride_cloud.as_ref())
                    {
                        let original = &c.level.meshes[mesh.mesh];
                        d.ride_cloud.init(
                            spec,
                            original.position,
                            Quat::from_euler(
                                EulerRot::XYZ,
                                original.rotation.x,
                                original.rotation.y,
                                original.rotation.z,
                            ),
                        );
                    }
                    if let Some(spec) = c.level.meshes[mesh.mesh]
                        .motion
                        .as_ref()
                        .and_then(|m| m.ttc.as_ref())
                    {
                        d.ttc.init(spec);
                    }
                    if let Some(spec) = c.level.meshes[mesh.mesh]
                        .motion
                        .as_ref()
                        .and_then(|m| m.ds_clock.as_ref())
                    {
                        d.ds_clock.init(spec, c.level.ds_measured_clock);
                    }
                    if let Some(spec) = c.level.meshes[mesh.mesh]
                        .motion
                        .as_ref()
                        .and_then(|m| m.sand_block.as_ref())
                    {
                        d.sand.init(spec);
                    }
                    let original = &c.level.meshes[mesh.mesh];
                    if let Some(spec) = original.motion.as_ref().and_then(|m| m.fruit_boat.as_ref())
                    {
                        d.fruit_boat.init(spec, original.rotation.y);
                    }
                    if let Some(spec) = original
                        .motion
                        .as_ref()
                        .and_then(|m| m.float_on_sea.as_ref())
                    {
                        let default_rot = Quat::from_euler(
                            EulerRot::XYZ,
                            original.rotation.x,
                            original.rotation.y,
                            original.rotation.z,
                        );
                        d.float_on_sea.init(spec, default_rot);
                    }
                    if c.level.meshes[mesh.mesh].assembly.is_some() {
                        d.vel = if (seed ^ mesh.mesh as u64) & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                    }
                    if let Some(rail) = c.level.meshes[mesh.mesh]
                        .motion
                        .as_ref()
                        .and_then(|m| m.sunshine_rail())
                    {
                        let original = &c.level.meshes[mesh.mesh];
                        if original
                            .motion
                            .as_ref()
                            .is_some_and(|m| m.rail_block.is_some())
                        {
                            d.normal_lift.init_block(
                                rail,
                                original.position,
                                original.rotation,
                                c.player_physics.sun_body,
                            );
                        } else {
                            d.normal_lift
                                .init(rail, original.position, c.player_physics.sun_body);
                        }
                    }
                    if c.level.meshes[mesh.mesh].runs_from_entry() {
                        d.clock = phase;
                    }
                    d
                })
                .collect(),
            npc_throw: Default::default(),
            pole: None,
            pole_pos: 0.0,
            pole_slide: 0.0,
            pole_block: 0.0,
            heal_acc: 0.0,
            long_jump: false,
            air_reaction: None,
            lava_wall: None,
            lava_landing: None,
            last_landing: -10.0,
            heart_cooldown: vec![0.0; c.level.hearts.len()],
            heart_touched: vec![false; c.level.hearts.len()],
            jet_time: vec![-1.0; c.jets.len()],
            electric_disabled: vec![false; c.electric_rails.len()],
            lava_prominences: c
                .lava_prominences
                .iter()
                .map(|p| {
                    lava_prominence::ProminenceState::new(
                        &c.level.hazards[p.index],
                        p.signal.is_some(),
                    )
                })
                .collect(),
            lava_prominence_triples: c
                .lava_prominence_triples
                .iter()
                .map(|p| lava_prominence::ProminenceTripleState::new(&c.level.hazards[p.index], p))
                .collect(),
            toggle_prev: vec![false; c.logic.len()],
            history: if c.clones.is_empty() {
                Vec::new()
            } else {
                Vec::with_capacity(c.max_steps as usize + 1)
            },
            route_best,
            goal_best: f32::INFINITY,
            novelty: BTreeMap::new(),
            novelty_paid: 0.0,
            idle: 0,
            position: c.spawn.position,
            velocity: Vec3::ZERO,
            up,
            facing,
            grounded: false,
            health: c
                .level
                .player_physics
                .and_then(|p| p.max_health)
                .unwrap_or(8),
            max_health: c
                .level
                .player_physics
                .and_then(|p| p.max_health)
                .unwrap_or(8),
            base_max_health: c
                .level
                .player_physics
                .and_then(|p| p.max_health)
                .unwrap_or(8),
            coins: 0,
            red_coins: 0,
            purple_coins: 0,
            one_ups: 0,
            blue_coins: 0,
            stars: 0,
            time: phase,
            air_time: 0.0,
            walk_phase: 0.0,
            warp_cooldown: 0.0,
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
            ds_amps: ds_amp::all(&c.level, &c.variant),
            ds_throwers,
            ds_flames: ds_flame::all(c),
            ds_fires: Vec::new(),
            ds_enemy_spawners: ds_spawn::all(c),
            sm64_bullies: sm64_enemies::all_bullies(c),
            sm64_fireball_spawners: sm64_enemies::all_fireball_spawners(c),
            sm64_fireballs: Vec::new(),
            sm64_coins: Vec::new(),
            sms_hamukuris: sms_enemies::all_hamukuris(c),
            galaxy_enemies: galaxy_enemies::all(c),
            galaxy_actors: galaxy_actors::all(c, phase),
            sms_launchers: sms_enemies::all_launchers(c),
            sms_sambo_heads: sms_enemies::all_sambo_heads(c),
            sms_tobi_puku_pads: sms_enemies::all_tobi_puku_pads(c),
            sms_tobi_pukus: Vec::new(),
            sms_tabe_pukus: sms_enemies::all_tabe_pukus(c),
            sms_hana_sambos: sms_enemies::all_hana_sambos(c),
            ds_shock: 0,
            ds_silver_stars: c
                .level
                .collectibles
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    (c.goal != Some(i) && active(&item.variants, &c.variant))
                        .then(|| ds_silver_star::SilverStar::from_item(&c.level, item))
                        .flatten()
                })
                .collect(),
            expired_collectibles: vec![false; c.level.collectibles.len()],
            activated_switches: vec![false; c.level.switches.len()],
            ds_switches: ds_switch::all(c),
            flip_panel_groups: flip_panel::all(c),
            broken_breakables: vec![false; c.level.breakables.len()],
            area_on: vec![false; c.areas.len()],
            spin_switch_left: vec![0.0; c.areas.len()],
            signals: vec![false; c.signal_names.len()],
            field_active: c.field_active0.clone(),
            field_offset: c.field_offset0.clone(),
            follow_clock: vec![0.0; c.field_active0.len()],
            follow_on: vec![false; c.field_active0.len()],
            logic_on: vec![false; c.logic.len()],
            timer_left: vec![-1.0; c.logic.len()],
            fire_awake: vec![false; c.fire_bars.len()],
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
            ground_props: SurfaceProps::default(),
            wall_normal: Vec3::ZERO,
            coyote: 0.0,
            wall_timer: 0.0,
            jump_held: false,
            ground_brake: None,
            ground_drive: None,
            galaxy_crawl: Default::default(),
            n64_jump_ascent: false,
            ds_triple: false,
            ds_side_flip: false,
            ds_driven: None,
            n64_driven: None,
            sun_driven: None,
            sun_leaf: None,
            sun_near_leaf: None,
            sun_smears: Default::default(),
            ds_touch: None,
            passing_ledge: false,
            walk_floor: None,
            foot_rules: None,
            foot_floor: None,
            resolved: false,
            near: None,
            stepped_from: None,
            n64_peak: 0.0,
            squished: 0,
            n64_health_raw: 0x880,
            n64_hurt_counter: 0,
            n64_slide: Default::default(),
            n64_turnaround: Default::default(),
            floor_normal: Vec3::Y,
            spin_held: false,
            galaxy_shake: galaxy_shake::Shake::drawn(phase),
            air_spin_index: None,
            air_spin_done: false,
            air_spin_late: false,
            air_spin_halves: false,
            air_spin_refused: 0,
            steep_still: 0,
            last_stick: Vec3::ZERO,
            air_spin_pending: false,
            air_spin_from_long_jump: false,
            jump_stored: false,
            jump_let_go: false,
            jump_cuts: false,
            pad_was: [0.0; 2],
            crouch_was: false,
            sinking: false,
            drawn: Vec3::ZERO,
            pound_counts: false,
            wall_push: Vec3::ZERO,
            galaxy_walk_spins: false,
            slope: Default::default(),
            galaxy_wall: Default::default(),
            galaxy_hang: Default::default(),
            low_body: Default::default(),
            roof: Default::default(),
            galaxy_shock: None,
            galaxy_blow: None,
            gravity_turn: Default::default(),
            head_run: None,
            lured: false,
            head_leans: None,
            airborne_from_jump: false,
            directional_spin: None,
            world_pause: 0,
            galaxy_run: None,
            galaxy_crouch: 0,
            galaxy_coast: None,
            galaxy_air_draw: galaxy_air::draw(
                c.level.player_physics.map_or(0.0, |p| p.galaxy_air_dr),
                seed,
            ),
            galaxy_stray: galaxy_stray::start(
                c.level.player_physics.map_or(0.0, |p| p.galaxy_stray),
                seed,
            ),
            galaxy_swing: Default::default(),
            galaxy_lean: None,
            galaxy_spun: false,
            galaxy_flight: None,
            galaxy_ride: None,
            ground_spin_left: 0,
            galaxy_walk: Default::default(),
            landing_resume: None,
            landing_hold: false,
            backflip_hold: false,
            pound_index: None,
            backflip_wait: 0,
            backflip_air: 0,
            launch_lag: 0.0,
            launch_lag_forward: 0.0,
            galaxy_pound_index: None,
            galaxy_pound_release: 0,
            pound_rest: None,
            turn_index: 0,
            crouch_held: false,
            ground_pound: false,
            jump_combo: 0,
            last_jump: -10.0,
            invulnerable: 0.0,
            spin_cooldown: 0.0,
            seed,
            ttc_rng: ttc::Random(seed as u16),
            ds_rng,
        }
    }
    /// The controls of one decision for this environment: the `first` actions, then
    /// the `held` ones, until `repeat` controls or the end of the episode. Returns the
    /// summed reward. The CPU batch and the GPU kernels both step through this.
    pub(crate) fn decide(
        &mut self,
        c: &CompiledLevel,
        first: &[f32],
        held: &[f32],
        repeat: usize,
        ground_crouch: bool,
    ) -> f32 {
        let width = first.len();
        let mut total = 0.0;
        for control in 0..repeat {
            let mut action = [0.0; EXTENDED_ACTION_DIM];
            action[..width].copy_from_slice(if control == 0 { first } else { held });
            if ground_crouch {
                action[3] *= self.grounded as u8 as f32;
            }
            total += self.step(c, &action[..width]);
            if self.terminated || self.truncated {
                break;
            }
        }
        total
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
        self.n64_driven = None;
        self.sun_driven = None;
        self.position = spawn.position;
        self.velocity = Vec3::ZERO;
        let gravity = c.gravity_with(spawn.position, &self.field_active, &self.field_offset);
        self.up = -if gravity.length_squared() > 1e-6 {
            gravity.normalize()
        } else {
            c.level.gravity.vector.normalize()
        };
        let (_, forward) = tangent(self.up);
        self.facing = Quat::from_axis_angle(self.up, spawn.yaw) * forward;
        self.max_health = self.base_max_health;
        self.health = self.base_max_health;
        self.air_time = 0.0;
        self.walk_phase = 0.0;
        self.warp_cooldown = 0.0;
        self.sunshine_air = c.sunshine.then(|| sunshine_air::SunshineAir::new(8));
        if self.riding_yoshi {
            self.leave_yoshi();
        }
        if self.yoshi_panic.take().is_some()
            && c.level.yoshi.is_some_and(|yoshi| yoshi.panic.is_some())
        {
            if let Some(egg) = self.yoshi_egg {
                self.collectible_positions[egg] = c.level.collectibles[egg].position;
            }
        }
        self.cloud_form = false;
        self.cloud_charges = 0;
        self.cloud_group_cooldown = 0;
        self.on_cloud = None;
        self.landed_air_spin = false;
        self.cloud_platforms.clear();
        self.avatar.clear_power();
        self.avatar.character = self.avatar.base_character;
        self.launcher = None;
        self.gravity_road = None;
        self.road_speed = 0.0;
        self.pole = None;
        self.terminated = false;
        self.grounded = false;
        self.support = None;
        self.ground_velocity = Vec3::ZERO;
        self.wall_normal = Vec3::ZERO;
        self.coyote = 0.0;
        self.wall_timer = 0.0;
        self.jump_held = false;
        self.ground_brake = None;
        self.ground_drive = None;
        self.galaxy_crawl = Default::default();
        self.galaxy_burn = None;
        self.n64_jump_ascent = false;
        self.spin_held = false;
        self.galaxy_shake = Default::default();
        self.air_spin_index = None;
        self.air_spin_done = false;
        self.air_spin_late = false;
        self.air_spin_halves = false;
        self.air_spin_refused = 0;
        self.steep_still = 0;
        self.last_stick = Vec3::ZERO;
        self.air_spin_pending = false;
        self.air_spin_from_long_jump = false;
        self.jump_stored = false;
        self.jump_let_go = false;
        self.jump_cuts = false;
        self.pad_was = [0.0; 2];
        self.crouch_was = false;
        self.sinking = false;
        self.wall_push = Vec3::ZERO;
        self.galaxy_walk_spins = false;
        self.slope = Default::default();
        self.galaxy_wall_reset();
        self.low_body = Default::default();
        self.roof = Default::default();
        self.galaxy_shock = None;
        self.galaxy_blow = None;
        self.gravity_turn = Default::default();
        self.head_run = None;
        self.head_leans = None;
        self.lured = false;
        self.airborne_from_jump = false;
        self.directional_spin = None;
        self.world_pause = 0;
        self.galaxy_run = None;
        self.galaxy_crouch = 0;
        self.galaxy_lean = None;
        self.galaxy_spun = false;
        self.galaxy_coast = None;
        self.galaxy_swing = Default::default();
        self.ground_spin_left = 0;
        self.galaxy_walk = Default::default();
        self.galaxy_flight = None;
        self.galaxy_ride = None;
        self.landing_resume = None;
        self.landing_hold = false;
        self.backflip_hold = false;
        self.pound_index = None;
        self.backflip_wait = 0;
        self.backflip_air = 0;
        self.launch_lag = 0.0;
        self.launch_lag_forward = 0.0;
        self.galaxy_pound_index = None;
        self.pound_rest = None;
        self.turn_index = 0;
        self.npc_throw = Default::default();
        self.hover_target = f32::NAN;
        self.hover_spent = false;
        self.slope_walk = None;
        self.sun_slide = None;
        if !self.sun_dive.is_none() {
            self.set_sun_dive(Default::default());
        }
        if self.nozzle == "hover" {
            self.fludd_active_time = 0.0;
        }
        self.crouch_held = false;
        self.ground_pound = false;
        self.long_jump = false;
        self.air_reaction = None;
        self.lava_wall = None;
        self.lava_landing = None;
        self.n64_health_raw = 0x880;
        self.n64_hurt_counter = 0;
        self.n64_slide = Default::default();
        self.n64_turnaround = Default::default();
        self.ds_driven = None;
        self.n64_driven = None;
        self.sun_driven = None;
        self.ds_touch = None;
        self.ds_shock = 0;
        self.invulnerable = 1.0;
        self.spin_cooldown = 0.0;
        true
    }
    fn actor(&self, i: usize) -> Option<&galaxy_enemies::GalaxyEnemy> {
        self.galaxy_enemies
            .binary_search_by_key(&i, |g| g.enemy)
            .ok()
            .map(|k| &self.galaxy_enemies[k])
    }
    fn enemy_visible(&self, i: usize) -> bool {
        self.enemy_health[i] > 0
            && self
                .actor(i)
                .is_none_or(|a| a.brain.mode != actor_ai::Mode::Hidden)
            && self.galaxy_actor(i).is_none_or(|a| a.visible())
    }
    fn galaxy_actor(&self, i: usize) -> Option<&galaxy_actors::Actor> {
        self.galaxy_actors
            .binary_search_by_key(&i, |a| a.enemy)
            .ok()
            .map(|k| &self.galaxy_actors[k])
    }
    /// All consumers should use the same live position.
    #[inline(always)]
    pub(super) fn enemy_position(&self, c: &CompiledLevel, i: usize, phase: f32) -> Vec3 {
        if let Some(amp) = self.ds_amps.iter().find(|amp| amp.enemy == i) {
            amp.position()
        } else if let Some(thrower) = self.ds_throwers.iter().find(|thrower| thrower.enemy == i) {
            thrower.position
        } else if let Some(bully) = self.sm64_bullies.iter().find(|bully| bully.enemy == i) {
            bully.position
        } else if let Some(hamu) = self.sms_hamukuris.iter().find(|h| h.enemy == Some(i)) {
            hamu.position
        } else if let Some(sambo) = self.sms_sambo_heads.iter().find(|s| s.enemy == i) {
            sambo.position
        } else if let Some(tabe) = self.sms_tabe_pukus.iter().find(|t| t.enemy == i) {
            tabe.position
        } else if let Some(hana) = self.sms_hana_sambos.iter().find(|h| h.enemy == i) {
            hana.position
        } else if let Some(gal) = self.actor(i) {
            gal.position
        } else if let Some(actor) = self.galaxy_actor(i) {
            actor.position
        } else {
            c.level.enemies[i].at(phase)
        }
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
    fn leave_yoshi(&mut self) {
        use crate::avatar::PowerUp;
        if matches!(
            self.avatar.power,
            PowerUp::Dash | PowerUp::Blimp | PowerUp::Bulb
        ) {
            self.avatar.clear_power();
        }
        self.riding_yoshi = false;
        self.yoshi_flight = None;
        self.yoshi_tongue = None;
        self.yoshi_panic = None;
        self.yoshi_flutter_left = 0.0;
        self.yoshi_remount_delay = 0.5;
        if let Some(i) = self.yoshi_egg {
            self.collected[i] = false;
            self.collectible_positions[i] = self.position;
        }
    }
    fn update_yoshi_panic(&mut self, c: &CompiledLevel) {
        let (Some(mut panic), Some(egg), Some(settings)) = (
            self.yoshi_panic.take(),
            self.yoshi_egg,
            c.level.yoshi.and_then(|yoshi| yoshi.panic),
        ) else {
            return;
        };
        panic.elapsed += CONTROL_DT;
        if panic.elapsed >= settings.seconds {
            self.collectible_positions[egg] = c.level.collectibles[egg].position;
            return;
        }
        let heading =
            (panic.heading - self.up * panic.heading.dot(self.up)).normalize_or(self.facing);
        let current = self.collectible_positions[egg];
        let travel = settings.speed * CONTROL_DT;
        let next = current + heading * travel;
        let origin = next + self.up * BODY_RADIUS;
        let floor = self.source_floor_distance(c, origin, 1.8);
        let wall_reach = travel + BODY_RADIUS;
        if (0.05..1.8).contains(&floor)
            && self.ray_distance(c, current, heading, wall_reach) >= wall_reach
        {
            self.collectible_positions[egg] = origin + self.up * (BODY_RADIUS - floor);
            panic.heading = heading;
        } else {
            panic.heading = self.up.cross(heading);
        }
        self.yoshi_panic = Some(panic);
    }
    fn recover_hp(&mut self, amount: u32) {
        if let Some(air) = self.sunshine_air.as_mut().filter(|air| air.underwater) {
            air.recover(amount);
        } else {
            self.health = self.health.saturating_add(amount).min(self.max_health);
        }
    }
    fn damage(&mut self, direction: Vec3) {
        if self.galaxy_burn.is_some() {
            return;
        }
        if self.invulnerable > 0.0 || self.avatar.invincible() || self.ds_burning() {
            return;
        }
        if self.sun_struck(-direction, sun_motion::ENEMY_HARM) {
            return;
        }
        if self.n64_struck(direction, 2) {
            self.invulnerable = 1.0;
            return;
        }
        self.avatar.clear_power();
        self.avatar.character = self.avatar.base_character;
        self.long_jump = false;
        self.air_reaction = None;
        self.ground_brake = None;
        self.ground_drive = None;
        self.galaxy_crawl = Default::default();
        self.n64_jump_ascent = false;
        if self.riding_yoshi {
            self.leave_yoshi();
            self.yoshi_panic = Some(galaxy_yoshi::Panic {
                elapsed: 0.0,
                heading: direction,
            });
        } else if let Some(air) = self.sunshine_air.as_mut().filter(|air| air.underwater) {
            air.damage(2);
        } else {
            let loss = if self.base_max_health <= 3 { 1 } else { 2 };
            self.health = self.health.saturating_sub(loss);
            if self.base_max_health <= 3 && self.health <= self.base_max_health {
                self.max_health = self.base_max_health;
            }
        }
        self.cloud_form = false;
        self.cloud_charges = 0;
        self.invulnerable = 1.0;
        self.velocity += direction.normalize_or_zero() * 5.0 + self.up * 5.0;
        if self.health == 0 || self.sunshine_air.as_ref().is_some_and(|air| air.depleted()) {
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
        self.collectible_positions[i] = rule.offset
            + match rule.at {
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
                let source = match c.collectible_rules[i].trigger {
                    SpawnTrigger::EnemyDefeated(enemy) if self.enemy_health[enemy] != 0 => continue,
                    SpawnTrigger::EnemyDefeated(enemy) => {
                        self.enemy_position(c, enemy, self.time * c.time_scale)
                    }
                    _ => Vec3::ZERO,
                };
                self.spawn_collectible(c, i, source);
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
            SpawnTrigger::Requirements | SpawnTrigger::EnemyDefeated(_) => return,
        };
        for &i in items {
            self.spawn_collectible(c, i, source_position);
        }
    }
    /// `landed` is true on the substep where the pound hits the ground; switches
    /// need that impact, while breakables are smashed on contact during the dive.
    #[inline(never)]
    fn interact_ground_pound(&mut self, c: &CompiledLevel, landed: bool) {
        if landed {
            self.interact_switches(c, true);
        }
        for (j, &i) in c.breakables.iter().enumerate() {
            if !(matches!(
                c.level.breakables[i].attack.as_str(),
                "ground_pound" | "any"
            ) || (c.level.physics_profile == "mario64_ds"
                && c.level.breakables[i].attack == "head_hit")
                || (c.level.breakables[i].attack == "wario"
                    && self.avatar.character == crate::avatar::Character::Wario))
                || self.broken_breakables[i]
                || c.breakable_shapes[j]
                    .contact(self.position, BODY_RADIUS)
                    .is_none()
            {
                continue;
            }
            self.break_object(c, i);
        }
    }
    #[inline(never)]
    fn interact_switches(&mut self, c: &CompiledLevel, pounding: bool) {
        if pounding && !self.ds_switches.is_empty() {
            self.ground_pound_ds_switches(c);
        }
        for &i in &c.switches {
            if c.level.switches[i].ds_switch.is_some() {
                continue;
            }
            if self.activated_switches[i] || (!pounding && c.level.switches[i].kind != "step") {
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
    }
    fn break_object(&mut self, c: &CompiledLevel, i: usize) {
        self.broken_breakables[i] = true;
        if let Some(signal) = c.breakable_signals[i] {
            self.signals[signal] = true;
        }
        self.spawn_source_collectibles(
            c,
            SpawnTrigger::Breakable(i),
            c.level.breakables[i].position,
        );
    }
    /// Whether the laws measured with Mario hold for this character too. Luigi follows them with
    /// the constants of his table.
    fn moves_as_measured(&self, physics: &crate::level::PlayerPhysics) -> bool {
        match self.avatar.character {
            crate::avatar::Character::Mario => true,
            crate::avatar::Character::Luigi => physics.galaxy_luigi.is_some(),
            _ => false,
        }
    }
    /// Whether the ported SB4E01 Cloud Mario laws (`cloud.source_laws`) are active.
    pub(super) fn cloud_source_laws(&self, c: &CompiledLevel) -> bool {
        self.cloud_form && c.level.cloud.is_some_and(|cloud| cloud.source_laws)
    }
    /// Whether the measured Galaxy spin lift applies to this Mario, whose spin otherwise gets the generic boost.
    fn air_spin_measured(&self, c: &CompiledLevel, physics: &crate::level::PlayerPhysics) -> bool {
        let cloud_ok = self.cloud_source_laws(c);
        physics.air_spin_response.is_some()
            && c.level.physics_profile == "galaxy"
            && self.moves_as_measured(physics)
            && (self.avatar.power == crate::avatar::PowerUp::None || cloud_ok)
            && !self.riding_yoshi
            && (!self.cloud_form || cloud_ok)
    }
    /// Spends the flight's spin. With `lifts` it starts on the next control that looks for it.
    fn ask_air_spin(&mut self, response: crate::level::AirSpinResponse, lifts: bool) {
        self.air_spin_done = true;
        self.air_spin_pending = lifts;
        if self.long_jump
            && response
                .long_jump_drive
                .is_some_and(|drive| drive.measured_directions)
        {
            let carried = self.velocity - self.up * self.velocity.dot(self.up);
            self.directional_spin = Some(galaxy_spin::DirectionalSpin::new(
                carried.normalize_or(self.facing),
            ));
        }
    }
    #[inline(never)]
    fn interact_spin(&mut self, c: &CompiledLevel) {
        for (j, &i) in c.breakables.iter().enumerate() {
            if !self.broken_breakables[i]
                && matches!(c.level.breakables[i].attack.as_str(), "spin" | "any")
                && c.breakable_shapes[j]
                    .contact(self.position, BODY_RADIUS + 0.8)
                    .is_some()
            {
                self.break_object(c, i);
            }
        }
        // Petari `AssemblyBlock.cpp:74` (`MR::addBodyMessageSensorMapObj`) + `MarioActor::reactionSpin`:
        // a grounded spin hitting a non-supporting solid `AssemblyBlock` (such as the low overhead
        // `AssemblyBlockPartsTimerA` in Center's `KoopaBattleVs3BZone`) rebounds Mario backward at
        // `8.0 u/f = 4.8 m/s` without damage (measured live in Dolphin `d5` `2701 -> 2702`: `-7.99 u/f`).
        if self.grounded
            && self
                .foot_rules
                .and_then(|foot| foot.stance)
                .is_some_and(|stance| stance.head)
        {
            const SPIN_REBOUND: f32 = 4.8;
            const SPIN_REACH: f32 = 1.4;
            let centre = self.position + self.up * (0.6 - self.body_radius());
            let mut rebound = None;
            c.near_moving.near(Aabb::sphere(centre, SPIN_REACH), |j| {
                if rebound.is_some() || self.support == Some(Support::Mesh(j)) {
                    return;
                }
                let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
                if mesh.assembly.is_none() || !self.mesh_solid(c, j) {
                    return;
                }
                let (pos, rot) = self.mesh_pose(c, j);
                let scale = self.mesh_scale(c, j);
                let local = rot.conjugate() * (centre - pos) / scale;
                let max_s = scale.x.max(scale.y).max(scale.z).max(1e-4);
                let mut hit = false;
                c.moving_meshes[j].local_bvh.query(
                    Aabb::sphere(local, SPIN_REACH / max_s),
                    |shape| {
                        if !hit
                            && shape
                                .scaled_triangle_contact(local * scale, SPIN_REACH, scale)
                                .is_some()
                        {
                            hit = true;
                        }
                    },
                );
                if hit {
                    let away = centre - pos;
                    let flat = (away - self.up * away.dot(self.up))
                        .try_normalize()
                        .unwrap_or(-self.facing);
                    rebound = Some(flat);
                }
            });
            if let Some(away) = rebound {
                let vertical = self.up * self.velocity.dot(self.up);
                self.velocity = away * SPIN_REBOUND + vertical;
                self.galaxy_walk.stops();
            }
        }
    }
    /// The sphere he takes items with. In the Galaxy games it reaches a metre from a point 0.6 m
    /// above his feet (MarioActor::calcCenterPos, updateHitSensor).
    fn touches_with(&self) -> (Vec3, f32) {
        const HEIGHT: f32 = 0.6;
        const RADIUS: f32 = 1.0;
        if self.foot_rules.is_some_and(|foot| foot.stance.is_some()) && !self.riding_yoshi {
            let centre = self.position + self.up * (HEIGHT - self.body_radius());
            (centre, RADIUS)
        } else {
            (self.position, self.body_radius())
        }
    }
    fn collect_collectible(&mut self, c: &CompiledLevel, i: usize, reward: &mut f32) {
        self.take_item(c, i, reward, false);
    }
    fn take_item(&mut self, c: &CompiledLevel, i: usize, reward: &mut f32, by_tongue: bool) {
        if self.collected[i]
            || !self.collectible_spawned[i]
            || !self.requirements_met(&c.level.collectibles[i])
            || self.ds_silver_stars[i].is_some_and(|star| !star.pickup_ready)
        {
            return;
        }
        let item = &c.level.collectibles[i];
        if item.kind == "yoshi_egg"
            && (self.riding_yoshi || !self.spin_held || self.yoshi_remount_delay > 0.0)
        {
            return;
        }
        let (centre, radius) = self.touches_with();
        if !by_tongue
            && centre.distance_squared(self.collectible_positions[i])
                > (radius + item.radius).powi(2)
        {
            return;
        }
        if matches!(
            item.kind.as_str(),
            "dash_pepper" | "blimp_fruit" | "bulb_berry"
        ) && !self.riding_yoshi
        {
            return;
        }
        self.collected[i] = true;
        self.collectible_ttl[i] = 0;
        match item.kind.as_str() {
            _ if self.pickup_power(c, &item.kind) => {
                self.collectible_ttl[i] = item.respawn_steps;
            }
            "nozzle_hover" | "nozzle_rocket" | "nozzle_turbo" => {
                self.secondary_nozzle = item.kind.strip_prefix("nozzle_").unwrap().into();
                self.nozzle = self.secondary_nozzle.clone();
                self.fludd_active_time = 0.0;
                self.rocket_charge = 0.0;
                self.end_hover();
            }
            "finish" => {
                if c.goal == Some(i) {
                    self.success = true;
                    self.terminated = true;
                    *reward += 25.0;
                }
            }
            "yoshi_egg" => {
                self.avatar.clear_power();
                self.riding_yoshi = true;
                self.yoshi_egg = Some(i);
                self.yoshi_panic = None;
                self.yoshi_flutter_used = false;
                self.yoshi_flutter_left = 0.0;
                self.cloud_form = false;
                self.cloud_charges = 0;
            }
            "cloud_flower" => {
                self.avatar.clear_power();
                self.cloud_form = !self.in_water;
                if self.cloud_form {
                    self.avatar.power = crate::avatar::PowerUp::Cloud;
                    self.world_pause = c.level.cloud.unwrap_or_default().change_controls;
                }
                self.cloud_charges = if self.in_water {
                    0
                } else {
                    c.level.cloud.unwrap_or_default().charges
                };
                self.collectible_ttl[i] = item.respawn_steps;
            }
            "red_coin" => {
                self.red_coins += 1;
                self.coins += item.value;
                self.recover_hp(1);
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
                self.recover_hp(1);
                *reward += 0.1;
            }
            "one_up" => {
                self.one_ups += item.value;
                *reward += 0.1;
            }
            "life_up" => {
                if self.base_max_health <= 3 {
                    self.max_health = self.max_health.max(6);
                }
                self.health = self.max_health;
                *reward += 0.2;
            }
            _ => {
                self.stars += 1;
                *reward += 10.0;
                if self.ds_silver_stars[i].is_none() && (c.goal.is_none() || c.goal == Some(i)) {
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
    #[inline(never)]
    fn update_switch_areas(&mut self, c: &CompiledLevel, spin: bool) {
        let feet = self.position - self.up * BODY_RADIUS;
        for (k, area) in c.areas.iter().enumerate() {
            let spec = &c.level.switch_areas[area.index];
            if area.latch && self.area_on[k] {
                continue;
            }
            let enabled = area.enable.is_none_or(|s| self.signals[s]);
            if self.spin_switch_left[k] > 0.0 {
                if enabled {
                    self.spin_switch_left[k] -= DT * c.time_scale;
                    self.area_on[k] = self.spin_switch_left[k] <= 1e-6;
                }
                continue;
            }
            if spec.ground_only && !self.grounded {
                continue;
            }
            let inside = feet.distance_squared(area.centre) <= area.reach_squared && enabled && {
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
            if let Some(delay) = spec.spin_delay {
                if spin && inside {
                    self.spin_switch_left[k] = delay;
                }
            } else {
                self.area_on[k] = inside;
            }
        }
        self.signals.fill(false);
        for &i in &c.breakables {
            if self.broken_breakables[i] {
                if let Some(signal) = c.breakable_signals[i] {
                    self.signals[signal] = true;
                }
            }
        }
        for (k, area) in c.areas.iter().enumerate() {
            if self.area_on[k] {
                self.signals[area.signal] = true;
            }
        }
    }
    /// Refreshes gated gravity fields and moves followers from the signals of the previous
    /// substep. A follower restarts from its authored place on each rising edge of its run
    /// signal and freezes where it is when the signal drops.
    #[inline(never)]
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
                    self.follow_clock[i] = if self.steps == 0 {
                        follow.start_seconds
                    } else {
                        0.0
                    };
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
    #[inline(never)]
    fn update_signal_logic(&mut self, c: &CompiledLevel) {
        for (k, node) in c.logic.iter().enumerate() {
            let input = self.signals[node.input];
            match node.kind {
                LogicKind::Reverse => self.logic_on[k] = !input,
                LogicKind::Follow => self.logic_on[k] = input,
                LogicKind::Toggle => {
                    let rising = input && !self.toggle_prev[k];
                    self.toggle_prev[k] = input;
                    let duration = c.level.signal_logic[node.index].duration;
                    if rising {
                        self.logic_on[k] = !self.logic_on[k];
                        self.timer_left[k] = if self.logic_on[k] && duration > 0.0 {
                            duration
                        } else {
                            -1.0
                        };
                    }
                    if self.logic_on[k] && self.timer_left[k] > 0.0 {
                        self.timer_left[k] -= DT * c.time_scale;
                        if self.timer_left[k] <= 0.0 {
                            self.logic_on[k] = false;
                        }
                    }
                }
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
            if self.logic_on[k] && !node.held {
                self.signals[node.output] = true;
            }
        }
    }
    /// Rotates every awake fire bar and damages the player when the closest point of
    /// any stick is within the sensor reach. A sleeping bar neither rotates nor hurts.
    #[inline(never)]
    fn update_fire_bars(&mut self, c: &CompiledLevel) {
        for (k, bar) in c.fire_bars.iter().enumerate() {
            if bar.sleep.is_some_and(|s| !self.signals[s]) {
                continue;
            }
            let hazard = &c.level.hazards[bar.hazard];
            let Some(spec) = &hazard.fire_bar else {
                continue;
            };
            if let Some([start, stop]) = spec.near {
                let feet = self.position - self.up * self.body_radius();
                let distance = feet.distance(hazard.position);
                if !self.fire_awake[k] && distance < start {
                    self.fire_awake[k] = true;
                    // As its block, it takes two frames to come round to angle zero.
                    self.fire_angle[k] =
                        -spec.angular_speed * (sm64_actors::WAKE_FRAMES as f32 * CONTROL_DT);
                } else if self.fire_awake[k] && distance > stop {
                    self.fire_awake[k] = false;
                }
                if !self.fire_awake[k] {
                    continue;
                }
            }
            self.fire_angle[k] = (self.fire_angle[k] + spec.angular_speed * DT * c.time_scale)
                .rem_euclid(std::f32::consts::TAU);
            // A little more than the sphere for the taller body of `head_body_meets`.
            let reach = bar.reach + BODY_RADIUS + 1.0;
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
                let from = self.head_middle().unwrap_or(self.position);
                let t = ((from - start).dot(segment) / segment.length_squared().max(1e-12))
                    .clamp(0.0, 1.0);
                let nearest = start + segment * t;
                let offset = self.position - nearest;
                let near = offset.length_squared() < (BODY_RADIUS + spec.sensor_radius).powi(2);
                if (self.head_body_meets(nearest, spec.sensor_radius)).unwrap_or(near) {
                    self.flame_damage(c, offset);
                    break;
                }
            }
        }
    }
    /// The constants of Mario on Yoshi, while he rides him by the laws of the game.
    fn yoshi_table<'a>(&self, c: &'a CompiledLevel) -> Option<&'a crate::level::PlayerPhysics> {
        c.yoshi_physics.as_ref().filter(|_| self.riding_yoshi)
    }
    fn current_player_physics(&self, c: &CompiledLevel) -> crate::level::PlayerPhysics {
        let mut physics = c.character_physics[self.avatar.character as usize];
        if self.avatar.power == crate::avatar::PowerUp::Mega {
            physics.jump_speeds = physics.jump_speeds.map(|v| v * 1.25);
            physics.run_speed *= 1.25;
        }
        physics
    }
    /// Offline inspection of the same character/form parameter table used by
    /// step. Profile-specific integrators (e.g. Sunshine) still override rules.
    pub fn physics_parameters(&self, c: &CompiledLevel) -> serde_json::Value {
        serde_json::json!({
            "profile": c.level.physics_profile,
            "character": self.avatar.character,
            "body_radius": self.body_radius(),
            "player_physics": self.current_player_physics(c),
        })
    }
    fn ground_velocity(
        &mut self,
        response: GroundResponse,
        planar: Vec3,
        desired: Vec3,
        max_speed: f32,
        grip: f32,
    ) -> Vec3 {
        if std::mem::take(&mut self.landing_hold) {
            return planar;
        }
        let Some(spin) = response.spin.filter(|_| self.ground_spin_left > 0) else {
            return self.ground_walk(response, planar, desired, max_speed, grip);
        };
        // A spin holds a standing Mario still and keeps a moving one at the spin's speed or below.
        // The control of the press itself walks as usual.
        self.ground_spin_left -= 1;
        if self.ground_spin_left >= spin.controls {
            return self.ground_walk(response, planar, desired, max_speed, grip);
        }
        let speed = planar.length();
        if speed < 1e-4 {
            return Vec3::ZERO;
        }
        // Projecting a capped run onto a tilted floor and taking its length
        // again can round a few ulps above the cap. Skipping ground_walk here
        // also skips the turn, so keep the boundary stable across CPU and GPU.
        if speed > spin.speed * (1.0 + 8.0 * f32::EPSILON) {
            return planar / speed * (spin.speed + (speed - spin.speed) * spin.relax);
        }
        let walked = self.ground_walk(response, planar, desired, max_speed, grip);
        let length = walked.length();
        if length > spin.speed {
            walked / length * spin.speed
        } else {
            walked
        }
    }
    fn ground_walk(
        &mut self,
        response: GroundResponse,
        planar: Vec3,
        desired: Vec3,
        max_speed: f32,
        grip: f32,
    ) -> Vec3 {
        let walked = self.fitted_ground_walk(response, planar, desired, max_speed, grip);
        match response.galaxy_walk {
            Some(walk) => self.galaxy_walk_velocity(walk, planar, desired, walked),
            None => walked,
        }
    }
    fn fitted_ground_walk(
        &mut self,
        response: GroundResponse,
        planar: Vec3,
        mut desired: Vec3,
        max_speed: f32,
        grip: f32,
    ) -> Vec3 {
        let speed = planar.length();
        let mut gain = 1.0;
        let mut partial = None;
        if let Some(settings) = response.activation {
            let mut drive = self.ground_drive.unwrap_or_default();
            if let Some(bands) = &response.partial_walk {
                let amplitude = desired.length();
                let band = bands.select(amplitude, drive.walk_band);
                if band == 0 {
                    desired = Vec3::ZERO;
                } else {
                    drive.walk_band = band;
                    if amplitude >= bands.slow_start_below {
                        drive.slow_start = 0.0;
                    } else if drive.seconds == 0.0 {
                        drive.slow_start = bands.slow_start_delay;
                    }
                }
                partial = drive
                    .walk_band
                    .checked_sub(1)
                    .map(|index| bands.bands[index]);
            }
            if desired.length_squared() > 0.001 {
                drive.stick = desired;
                drive.release_left = settings.release_controls;
            } else if drive.release_left > 0 {
                drive.release_left -= 1;
                desired = drive.stick;
            } else {
                self.ground_drive = None;
                let remaining = (1.0 - settings.release_drag * grip * CONTROL_DT).max(0.0);
                return if speed * remaining <= 0.01 {
                    Vec3::ZERO
                } else {
                    planar * remaining
                };
            }
            let (delay, rise) = partial.map_or((settings.delay, settings.rise_time), |point| {
                (point.delay, point.rise_time)
            });
            let delay = delay + drive.slow_start;
            drive.seconds = (drive.seconds + CONTROL_DT).min(delay + rise);
            gain = ((drive.seconds - delay) / rise).clamp(0.0, 1.0).powi(2);
            self.ground_drive = Some(drive);
        } else if response.start_delay_controls > 0 || response.release_delay_controls > 0 {
            // Super Mario 64 DS: the walk begins and ends a few controls after the stick.
            // `seconds` counts the controls spent waiting at rest.
            let mut drive = self.ground_drive.unwrap_or_default();
            if desired.length_squared() > 0.001 {
                drive.stick = desired;
                drive.release_left = response.release_delay_controls;
            } else if drive.release_left > 0 {
                drive.release_left -= 1;
                desired = drive.stick;
            } else {
                drive.seconds = 0.0;
            }
            if desired.length_squared() > 0.001
                && speed < 0.0001
                && drive.seconds < response.start_delay_controls as f32
            {
                drive.seconds += 1.0;
                self.ground_drive = Some(drive);
                return Vec3::ZERO;
            }
            self.ground_drive = Some(drive);
        }
        if let Some(landing) = response.landing {
            let since_landing = ((self.time - self.last_landing) / CONTROL_DT - 0.001)
                .ceil()
                .max(1.0) as u32;
            if since_landing <= landing.hold_controls + 1 && speed > 0.0001 {
                if since_landing == 1 {
                    return planar;
                }
                let heading = planar / speed;
                if desired.length_squared() > 0.001 {
                    self.ground_brake = None;
                    let kept = landing.speed_limit.min(speed);
                    return heading * (speed - landing.deceleration * CONTROL_DT).max(kept);
                }
                let deceleration = *self.ground_brake.get_or_insert(landing.deceleration);
                return heading * (speed - deceleration * CONTROL_DT).max(0.0);
            }
        }
        let intensity = desired.length_squared();
        if intensity <= 0.001 {
            self.turn_index = 0;
            let first = self.ground_brake.is_none();
            let deceleration =
                *self
                    .ground_brake
                    .get_or_insert(if speed >= response.brake_threshold {
                        response.brake_deceleration
                    } else {
                        response.coast_deceleration
                    });
            if let Some(cap) = response.release_cap {
                if first && speed >= response.brake_threshold && speed > cap {
                    return planar.normalize_or_zero() * cap;
                }
            }
            return planar.normalize_or_zero()
                * (speed - deceleration * grip * CONTROL_DT).max(0.0);
        }
        self.ground_brake = None;
        let target_speed = max_speed * partial.map_or(intensity, |point| point.speed_fraction);
        let (drive_rate, drag) = partial.map_or((response.drive, response.drag), |point| {
            (point.drive, point.drag)
        });
        let dt = grip * CONTROL_DT;
        let gained = |speed: f32| match response.undriven_drag {
            Some(loss) => (drive_rate * gain - (loss + (drag - loss) * gain) * speed) * dt,
            None => (drive_rate - drag * speed).max(0.0) * dt * gain,
        };
        let direction = desired.normalize();
        if speed < 0.0001 {
            let start = (response.start_speed * gain).min(target_speed);
            return direction * (start + gained(start)).clamp(0.0, target_speed);
        }
        let heading = planar / speed;
        let alignment = heading.dot(direction);
        if let Some(turn) = response.turn.filter(|turn| speed >= turn.min_speed) {
            if let Some(law) = turn.swing {
                let kept = if speed > target_speed {
                    (speed - response.coast_deceleration * dt).max(target_speed)
                } else {
                    (speed + gained(speed)).min(target_speed)
                };
                self.facing = self
                    .galaxy_swing
                    .late_frame(law, self.up, heading, direction);
                return self.facing * kept;
            }
            if alignment < 0.9995 {
                // Galaxy swings the heading in growing steps and does not slow down for it.
                let step = turn.steps[(self.turn_index as usize).min(turn.steps.len() - 1)];
                self.turn_index += 1;
                let angle = alignment.clamp(-1.0, 1.0).acos();
                let swung = if step >= angle {
                    direction
                } else {
                    let side = (direction - heading * alignment).normalize_or_zero();
                    // Straight behind: turn towards the side the facing is not taking.
                    let side = if side == Vec3::ZERO {
                        self.up.cross(heading)
                    } else {
                        side
                    };
                    heading * step.cos() + side * step.sin()
                };
                let kept = if speed > target_speed {
                    (speed - response.coast_deceleration * dt).max(target_speed)
                } else {
                    (speed + gained(speed)).min(target_speed)
                };
                self.facing = swung;
                return swung * kept;
            }
        }
        self.turn_index = 0;
        if alignment < -0.75 {
            let deceleration = response
                .reverse_deceleration
                .unwrap_or(response.brake_deceleration);
            return heading * (speed - deceleration * dt).max(0.0);
        }
        let (turn_sin, turn_cos) = (response.turn_speed * dt)
            .min(std::f32::consts::PI)
            .sin_cos();
        let heading = if alignment >= turn_cos {
            direction
        } else {
            heading * turn_cos + (direction - heading * alignment).normalize_or_zero() * turn_sin
        };
        let speed = if speed > target_speed {
            (speed - response.coast_deceleration * dt).max(target_speed)
        } else {
            (speed + gained(speed)).min(target_speed)
        };
        heading * speed
    }
    fn measured_air_velocity(&self, response: AirResponse, planar: Vec3, desired: Vec3) -> Vec3 {
        let heading = (self.facing - self.up * self.facing.dot(self.up)).normalize_or_zero();
        let speed = planar.dot(heading);
        let stick = desired * desired.length();
        let forward_stick = stick.dot(heading);
        let sideways_stick = stick - heading * forward_stick;
        let mut forward = speed.signum()
            * (speed.abs() - response.coast_deceleration * CONTROL_DT).max(0.0)
            + response.drive * forward_stick * CONTROL_DT;
        if forward > response.forward_threshold {
            forward -= response.limit_deceleration * CONTROL_DT;
        } else if forward < -response.reverse_threshold {
            forward += response
                .reverse_limit_deceleration
                .unwrap_or(response.limit_deceleration)
                * CONTROL_DT;
        }
        if let Some(limit) = response.forward_limit {
            forward = forward.min(limit);
        }
        heading * forward + sideways_stick * response.lateral_speed
    }
    /// With `n64_walking`, whether the source's wall rules apply to this flight.
    fn source_flight(&self, physics: &crate::level::PlayerPhysics) -> bool {
        physics.n64_walking
            && !self.grounded
            && !self.in_water
            && !self.diving
            && !self.riding_yoshi
            && self.pole.is_none()
            && match self.air_reaction {
                Some(AirReaction::Pound { .. } | AirReaction::LavaBoost { .. }) => true,
                Some(
                    AirReaction::Jump
                    | AirReaction::Backflip
                    | AirReaction::Fall
                    | AirReaction::HitWall { .. }
                    | AirReaction::Bonk { .. },
                ) => !self.ground_pound,
                None => {
                    !self.ground_pound && self.long_jump && physics.long_jump_response.is_some()
                }
                _ => false,
            }
    }
    /// Whether this flight can catch a ledge: the source's actions that test for one.
    fn grabs_ledges(&self) -> bool {
        match self.air_reaction {
            // A triple jump does not.
            Some(AirReaction::Jump) => self.jump_combo != 3,
            Some(AirReaction::Fall) => true,
            None => self.long_jump,
            _ => false,
        }
    }
    /// `check_ledge_grab` after the lower wall test pushed a falling character by
    /// `push` out of the wall with normal `normal`: hang from the floor beyond it.
    fn grab_ledge(&mut self, c: &CompiledLevel, normal: Vec3, push: Vec3) -> bool {
        let radius = self.body_radius();
        let rising = self.velocity.dot(self.up) > 0.0;
        if rising || push.dot(self.velocity - self.up * self.velocity.dot(self.up)) > 0.0 {
            return false;
        }
        let ledge = self.position - normal * LEDGE_REACH;
        // `find_floor` from 160 units up also accepts floors 78 units above that.
        let top = LEDGE_SEARCH_HEIGHT + FLOOR_REACH_UP;
        let from = ledge + self.up * (top - radius);
        let reach = top - LEDGE_LEAST_HEIGHT;
        let depth = self.source_floor_distance(c, from, reach);
        if depth <= COLLISION_SKIN || depth >= reach {
            return false;
        }
        self.position = ledge + self.up * (top - depth - COLLISION_SKIN);
        self.facing = -normal;
        self.velocity = Vec3::ZERO;
        self.air_reaction = None;
        self.long_jump = false;
        self.n64_jump_ascent = false;
        self.n64_turnaround = n64_turnaround::Turnaround::Hanging {
            heading: -normal,
            control: 0,
        };
        true
    }
    /// `check_ledge_climb_down` after a control of slow walking.
    fn start_climb_down(&mut self, c: &CompiledLevel, time: f32) {
        let Some((heading, speed)) = self.n64_turnaround.walking() else {
            return;
        };
        if speed >= CLIMB_DOWN_SPEED {
            return;
        }
        let radius = self.body_radius();
        let walked = self.position;
        let side = self.source_walls(c, CLIMB_DOWN_TEST.0, CLIMB_DOWN_TEST.1, time);
        let pushed = self.position;
        self.position = walked;
        let Some(side) = side else {
            return;
        };
        let reach = radius + CLIMB_DOWN_DROP;
        let depth = self.source_floor_distance(c, pushed, reach);
        if depth < reach || side.normal.dot(heading) <= 0.0 {
            return;
        }
        self.position = pushed - side.normal * CLIMB_DOWN_INSET;
        self.facing = -side.normal;
        self.n64_turnaround = n64_turnaround::Turnaround::ClimbDown {
            heading: -side.normal,
            control: 0,
        };
    }
    /// Whether the floor 30 units behind a hanging character is less than a metre down.
    fn low_floor_behind(&self, c: &CompiledLevel) -> bool {
        let reach = self.body_radius() + LET_GO_DROP;
        let behind = self.position - self.facing * 0.3;
        self.source_floor_distance(c, behind, reach) < reach
    }
    /// `let_go_of_ledge`: step back off it and down, bonking softly.
    fn let_go_of_ledge(&mut self, c: &CompiledLevel, heading: Vec3) {
        let radius = self.body_radius();
        self.position -= heading * LET_GO_BACK;
        // A floor up to 78 units above the feet or 100 below takes them.
        let above = self.position + self.up * (FLOOR_REACH_UP - radius);
        let reach = FLOOR_REACH_UP + LET_GO_DROP;
        let depth = self.source_floor_distance(c, above, reach);
        let drop = if depth < reach {
            depth - FLOOR_REACH_UP
        } else {
            LET_GO_DROP
        };
        self.position -= self.up * drop;
        self.facing = heading;
        self.grounded = false;
        self.coyote = 0.0;
        self.n64_peak = self.position.dot(self.up);
        self.air_reaction = Some(AirReaction::Bonk {
            speed: -BONK_BACK,
            kicks: 0,
            knocked: false,
        });
    }

    /// A new crouch press in a jump or a fall that reads it starts the ground pound, on
    /// the same control as the jump's A if need be.
    fn start_source_pound(&mut self, physics: &crate::level::PlayerPhysics) {
        let reads_crouch = matches!(
            self.air_reaction,
            Some(AirReaction::Jump | AirReaction::Backflip | AirReaction::Fall)
        );
        if reads_crouch && self.source_flight(physics) {
            self.n64_peak = self.position.dot(self.up);
            self.air_reaction = Some(AirReaction::Pound { hung: 0 });
            self.ground_pound = true;
            self.long_jump = false;
            self.n64_jump_ascent = false;
        }
    }

    /// How much of its rise a jump keeps, which is half of it while squished.
    fn jump_scale(&self, physics: &crate::level::PlayerPhysics) -> f32 {
        if self.squished > 0 && physics.n64_walking {
            SQUISH_JUMP
        } else {
            1.0
        }
    }

    /// The controls after a wall stops a flight. On the first, A kicks off the wall;
    /// without it Mario bounces back, and A still kicks for a few controls.
    fn bounce_off_wall(
        &mut self,
        physics: &crate::level::PlayerPhysics,
        jump: &mut bool,
        planar: &mut Vec3,
        vertical: &mut Vec3,
    ) {
        let (speed, kicks, knocked) = match self.air_reaction {
            Some(AirReaction::HitWall { speed }) => (speed, None, speed >= KNOCKBACK_SPEED),
            Some(AirReaction::Bonk {
                speed,
                kicks,
                knocked,
            }) => (speed, Some(kicks), knocked),
            _ => return,
        };
        if *jump && kicks != Some(0) {
            // `ACT_WALL_KICK_AIR`: turn around and leave at 24 units/frame or more.
            self.n64_peak = self.position.dot(self.up);
            *jump = false;
            self.facing = -self.facing;
            *planar = self.facing * speed.max(physics.wall_jump_horizontal);
            *vertical = self.up * physics.wall_jump_speed * self.jump_scale(physics);
            self.air_reaction = Some(AirReaction::Jump);
            self.long_jump = false;
            self.jump_combo = 1;
            self.n64_jump_ascent = true;
            self.last_jump = self.time;
            self.wall_timer = 0.0;
            return;
        }
        let (speed, kicks) = match kicks {
            Some(kicks) => (speed, kicks.saturating_sub(1)),
            None => {
                self.n64_peak = self.position.dot(self.up);
                let rising = vertical.dot(self.up).max(0.0);
                *vertical -= self.up * rising;
                let back = if knocked {
                    -KNOCKBACK_BACK
                } else if speed > BONK_BACK {
                    -BONK_BACK
                } else {
                    speed
                };
                (back, LATE_KICK_CONTROLS)
            }
        };
        self.air_reaction = Some(AirReaction::Bonk {
            speed,
            kicks,
            knocked,
        });
        *planar = self.facing * speed;
    }
    /// A wall met head on by a flight that is still in the air at the end of a control.
    fn stop_at_wall(&mut self, normal: Vec3) {
        let reflected = normal * (2.0 * self.facing.dot(normal)) - self.facing;
        let rising = self.velocity.dot(self.up);
        let planar = self.velocity - self.up * rising;
        match self.air_reaction {
            Some(AirReaction::HitWall { .. }) => {}
            Some(AirReaction::LavaBoost {
                forward,
                rise,
                bounces,
                ..
            }) => {
                // `mario_bonk_reflection` turns him off the wall at the same speed.
                self.facing = -reflected;
                self.air_reaction = Some(AirReaction::LavaBoost {
                    heading: self.facing,
                    forward,
                    rise,
                    bounces,
                });
                self.velocity = self.facing * forward + self.up * rising;
            }
            Some(AirReaction::Pound { .. }) => {
                self.air_reaction = Some(AirReaction::Bonk {
                    speed: -KNOCKBACK_BACK,
                    kicks: 0,
                    knocked: true,
                });
                self.ground_pound = false;
                self.velocity = self.facing * -KNOCKBACK_BACK + self.up * rising.min(0.0);
            }
            Some(AirReaction::Bonk {
                speed,
                kicks,
                knocked,
            }) => {
                // A flight that is already bouncing back bounces again, losing its rise.
                self.facing = -reflected;
                self.air_reaction = Some(AirReaction::Bonk {
                    speed: -speed,
                    kicks,
                    knocked,
                });
                self.velocity = self.facing * -speed + self.up * rising.min(0.0);
            }
            _ => {
                let forward = planar.dot(self.facing);
                if forward > BONK_SPEED {
                    self.facing = reflected;
                    self.air_reaction = Some(AirReaction::HitWall { speed: forward });
                    self.long_jump = false;
                } else {
                    self.velocity -= planar;
                }
            }
        }
    }
    /// A Galaxy pound begins with this frame, the first one in which he hangs.
    fn starts_pound(&mut self, physics: &crate::level::PlayerPhysics) {
        let Some(moves) = physics.galaxy_moves else {
            return;
        };
        let lifts = physics
            .air_spin_response
            .zip(self.air_spin_index)
            .is_some_and(|(response, index)| index < response.lift_controls);
        self.galaxy_pound_release = moves
            .pound_spin_fall_frame
            .filter(|_| lifts)
            .or(moves.pound_fall_frame)
            .unwrap_or(0);
        // The frame of the button is the one before.
        self.galaxy_pound_index = Some(0);
        self.ground_pound = true;
        self.long_jump = false;
        self.air_reaction = None;
        self.air_spin_pending = false;
        self.air_spin_index = None;
        self.air_spin_from_long_jump = false;
        self.pound_counts = self.airborne_from_jump && !self.air_spin_done;
        self.airborne_from_jump = false;
        self.directional_spin = None;
    }
    /// A Galaxy pound meets the floor, which stops him.
    /// `second`: that happens in the second frame of the control, and it
    /// has fallen by `fell`.
    fn lands_pound(&mut self, physics: &crate::level::PlayerPhysics, second: bool, fell: f32) {
        // The landing begins in the frame that brings him this close to the floor.
        const CLOSE: f32 = 0.3;
        if let Some(first_fall) = physics.galaxy_moves.and_then(|m| m.pound_fall_frame) {
            self.pound_rest = Some(PoundRest {
                frames: !second as u32 + (fell < CLOSE) as u32,
                ended: None,
                pad: [0.0; 2],
                ramp: self.galaxy_walk.ramp(),
                spin: self.galaxy_pound_release > first_fall,
                shaken: false,
                fall: self.galaxy_pound_index.unwrap_or(0).saturating_sub(1),
            });
            self.velocity = Vec3::ZERO;
        }
    }
    /// What a speed copied from the game lacks in a flight that falls by substeps instead of the
    /// game's frames, such as a long jump: a quarter of a frame of gravity.
    fn unframed_fall(&self, c: &CompiledLevel) -> Vec3 {
        let physics = &c.player_physics;
        let framed = matches!(self.air_reaction, Some(AirReaction::SampledJump { .. }))
            || self.air_spin_index.is_some();
        if physics.galaxy_jump.is_none() || self.grounded || self.ground_pound || framed {
            return Vec3::ZERO;
        }
        let scale = if self.long_jump {
            physics.long_jump_gravity_scale
        } else {
            physics.air_gravity_scale
        };
        c.gravity_at(self.position) * (0.25 / 60.0 * scale)
    }
    /// Ends the pound, or the rest after it, that a pose copied from the game contradicts.
    fn follow_pound(&mut self, physics: &crate::level::PlayerPhysics) {
        let rise = self.velocity.dot(self.up);
        let level = (self.velocity - self.up * rise).length();
        let moves = rise > 0.1 || level > 0.3;
        if self.ground_pound && (self.grounded || moves) {
            if self.grounded && !moves {
                self.lands_pound(physics, true, f32::INFINITY);
            }
            self.ground_pound = false;
            self.galaxy_pound_index = None;
        }
        if self.pound_rest.is_some() && moves {
            self.pound_rest = None;
        }
    }
    /// One control on the floor after a pound: whether it still holds him. The jump button frees
    /// him from the 6th frame on; the stick from the 16th, or the 46th when the pound began in a
    /// spin, and he walks two frames later. If the floor leaves him, the pound goes on.
    fn pound_rests(&mut self, action: &[f32; 5], physics: &crate::level::PlayerPhysics) -> bool {
        let Some(mut rest) = self.pound_rest.take() else {
            return false;
        };
        if !self.grounded {
            if self.velocity.dot(self.up) <= 0.0 && !self.in_water && self.pole.is_none() {
                self.ground_pound = true;
                self.galaxy_pound_index = Some(rest.fall);
            }
            return false;
        }
        rest.frames += 2;
        rest.shaken |= action[4] > 0.5;
        // `frames` counts the second frame of this control; the button is read in the first.
        let jumps = action[2] > 0.5 && !self.jump_held && rest.frames > 6;
        let stick = action[0].hypot(action[1]).min(1.0);
        let walks = rest.ended.is_some();
        if let Some((pushed, late)) = rest.ended.filter(|_| !jumps && !rest.shaken) {
            self.galaxy_walk
                .gets_up(if late { stick } else { pushed }, late, rest.ramp);
            self.pad_was = rest.pad;
        }
        rest.pad = [action[0], action[1]];
        let held_for = if rest.spin { 46 } else { 16 };
        if stick > 0.1 && rest.frames >= held_for {
            rest.ended = Some((stick, rest.frames == held_for));
        }
        if jumps {
            if physics.galaxy_moves.is_some_and(|m| m.pound_jump_double) {
                // Petari `MarioJump.cpp:1776-1785` + `144`: jumping out of a ground-pound landing
                // enters `tryJump()` with `mMovementStates._5` active, incrementing `_430` to `1`
                // (double jump height `26.0 u/f = 15.6 m/s`).
                self.jump_combo = 1;
                self.last_landing = self.time;
            } else if rest.frames > 8 {
                // Too late for the next jump of the sequence (`mJumpConnectTime`).
                self.jump_combo = 0;
            }
            return false;
        }
        if walks {
            return false;
        }
        self.pound_rest = Some(rest);
        true
    }
    /// How a stick square to his front counts, from where the controller's axes lie: along the
    /// camera, or along the world without one.
    fn square_stick(&self, x: f32, z: f32) -> galaxy_flight::Square {
        let up = self.up;
        let (side, back) = tangent(up);
        let ahead = self
            .foot_rules
            .and_then(|foot| foot.view)
            .and_then(|view| (view - up * view.dot(up)).try_normalize())
            .unwrap_or(-back);
        let stick = side * x + back * z;
        galaxy_flight::Square::of(stick.dot(ahead.cross(up)), stick.dot(ahead))
    }
    /// How fast he may fall.
    fn fall_limit(&self, physics: &crate::level::PlayerPhysics) -> f32 {
        let pound = physics.galaxy_moves.and_then(|m| m.pound_fall_frame);
        if self.ground_pound && pound.is_some() {
            POUND_FALL_LIMIT
        } else {
            physics.terminal_speed
        }
    }
    fn apply_flight_gravity(&mut self, delta: Vec3, terminal_speed: f32) {
        self.velocity = (self.velocity + delta).clamp_length_max(65.0);
        let falling = self.velocity.dot(self.up);
        if falling < -terminal_speed {
            self.velocity -= self.up * (falling + terminal_speed);
        }
    }
    fn update_running_jump(
        &mut self,
        settings: RunningJumpResponse,
        planar: Vec3,
        desired: Vec3,
        turning_down: bool,
    ) -> Option<Vec3> {
        let Some(AirReaction::SampledJump {
            vertical,
            drive: Some(mut drive),
        }) = self.air_reaction
        else {
            return None;
        };
        let axis = (drive.heading - self.up * drive.heading.dot(self.up)).normalize_or_zero();
        let speed = planar.dot(axis);
        let strength = desired.length_squared();
        let neutral = strength <= 0.001;
        if speed <= 0.0001 || (!neutral && (strength < 0.9 || desired.dot(axis) < 0.98)) {
            self.air_reaction = Some(AirReaction::SampledJump {
                vertical,
                drive: None,
            });
            return None;
        }
        drive.released_frames = if neutral {
            drive.released_frames.saturating_add(1)
        } else {
            0
        };
        if settings.sweet_sweet_timing {
            drive.flight_frame += 1;
            let coast = drive.released_frames;
            // Early releases retain drive for two frames and coast; releases
            // after the measured braking transition lose speed on the next frame.
            let late_release = drive.flight_frame.saturating_sub(coast) >= 17;
            let applied_stick = if late_release { coast <= 1 } else { coast <= 2 };
            let mut next = if applied_stick {
                if drive.flight_frame >= 18 {
                    let target = if drive.since_apex.is_some() {
                        4.8
                    } else {
                        3.69
                    };
                    speed + (target - speed) * 0.02
                } else {
                    let gain = (4.68 - 0.12 * (speed - drive.takeoff_speed).max(0.0)).max(0.0);
                    speed + gain * (CONTROL_DT * 0.5)
                }
            } else if late_release && coast == 2 {
                (speed - 1.1).max(0.0) * 0.98
            } else if late_release || coast > 10 {
                speed * 0.98
            } else {
                speed
            };
            if turning_down && drive.since_apex.is_none() {
                drive.since_apex = Some(0);
                if applied_stick {
                    next += 1.17;
                }
            }
            self.air_reaction = Some(AirReaction::SampledJump {
                vertical,
                drive: Some(drive),
            });
            return Some(planar + axis * (next - speed));
        }
        let measured = settings.apex_boost > 0.0 || settings.descent_rate > 0.0;
        let mut boost = 0.0;
        if measured && drive.since_apex.is_none() && turning_down {
            drive.since_apex = Some(0);
            if !neutral {
                boost = settings.apex_boost;
            }
        } else if let Some(count) = drive.since_apex {
            drive.since_apex = Some(count + 1);
        }
        let next = if drive.released_frames <= settings.release_drive_frames {
            match drive.since_apex {
                // The control after the turn still drives, then the speed relaxes.
                Some(count) if count > 2 && settings.descent_rate > 0.0 => {
                    speed - settings.descent_rate * (speed - settings.descent_target) * 0.5
                }
                Some(0) => speed + boost,
                _ => {
                    let added_speed = (speed - drive.takeoff_speed).max(0.0);
                    speed
                        + (settings.drive_acceleration - settings.drive_drag * added_speed).max(0.0)
                            * (CONTROL_DT * 0.5)
                }
            }
        } else if drive.released_frames <= settings.release_drive_frames + settings.coast_frames
            || (measured && drive.since_apex.is_none())
        {
            speed
        } else if measured && settings.release_deceleration > 0.0 {
            (speed - settings.release_deceleration * 0.5).max(0.0)
        } else {
            speed * settings.release_speed_multiplier
        };
        self.air_reaction = Some(AirReaction::SampledJump {
            vertical,
            drive: Some(drive),
        });
        Some(planar + axis * (next - speed))
    }
    pub fn step(&mut self, c: &CompiledLevel, action: &[f32]) -> f32 {
        if self.done() {
            return 0.0;
        }
        if self.world_pause > 0 {
            // Mario changes form: neither he nor the platforms move.
            self.world_pause -= 1;
            self.steps += 1;
            self.truncated = self.steps >= c.max_steps;
            return 0.0;
        }
        if self.yoshi_panic.is_some() {
            self.update_yoshi_panic(c);
        }
        self.advance_ds_silver_stars(c);
        if !self.ds_amps.is_empty() {
            self.ds_amp_contacts();
        }
        if !self.ds_throwers.is_empty() {
            self.leave_ds_throwers(c);
        }
        let action = if self.ds_thrown() {
            &[0.0; ACTION_DIM]
        } else if self.ds_burning() {
            &[action[0], action[1], action[2], 0.0, 0.0]
        } else {
            action
        };
        let ability_reward = self.ability_begin(c, action);
        // The table is large: borrow it, and build a changed copy only for the form that needs one.
        let mega;
        let physics = if self.avatar.power == crate::avatar::PowerUp::Mega {
            mega = self.current_player_physics(c);
            &mega
        } else if let Some(yoshi) = self.yoshi_table(c) {
            yoshi
        } else {
            &c.character_physics[self.avatar.character as usize]
        };
        let body_radius = self.body_radius();
        self.strays(physics.galaxy_stray);
        self.sunshine_controls(c, action);
        self.update_sunshine_submersion(c);
        self.yoshi_remount_delay = (self.yoshi_remount_delay - CONTROL_DT).max(0.0);
        let before = self.goal_distance(c);
        let items_before =
            self.coins + self.red_coins + self.purple_coins + self.blue_coins + self.stars;
        let mut progressed = false;
        let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
        let whole_action = action;
        let action = [
            finite(action[0]).clamp(-1.0, 1.0),
            finite(action[1]).clamp(-1.0, 1.0),
            finite(action[2]),
            finite(action[3]),
            finite(action[4]),
        ];
        if action[4] > 0.5 && !self.spin_held && self.galaxy_burn.is_none() {
            self.try_talk_to_thrower(c);
        }
        // Held or flying Mario takes only the stick.
        let mut action = action;
        if self.npc_throw.busy() {
            action[2..].fill(0.0);
        }
        // A shocked Mario takes nothing but the button he may still be holding.
        if self.ds_shock > 0 {
            action = [0.0, 0.0, action[2], 0.0, 0.0];
        }
        // Knocked down by a wall, he can only get up, with an ordinary jump.
        let mut lies = false;
        if let Some(rule) = physics.galaxy_wall.filter(|_| self.galaxy_blown()) {
            let press = action[2] > 0.5 && !self.jump_held;
            lies = !(press && self.galaxy_gets_up(rule));
            action = [0.0, 0.0, action[2], 0.0, 0.0];
        }
        // So does a blow; a slide on his feet ends with a jump after a while.
        if let Some(rule) = physics
            .galaxy_blow
            .filter(|_| self.galaxy_blow.is_some_and(|blow| blow.holds()))
        {
            let press = action[2] > 0.5 && !self.jump_held;
            lies = !(press && self.blow_lets_jump(rule));
            action = [0.0, 0.0, action[2], 0.0, 0.0];
        }
        if self.galaxy_shock.is_some() {
            lies = true;
            action = [0.0, 0.0, action[2], 0.0, 0.0];
        }
        self.galaxy_walk.turn.square = self.square_stick(action[0], action[1]);
        if self.pound_rests(&action, &c.player_physics) {
            lies = true;
            action = [0.0, 0.0, action[2], 0.0, 0.0];
        }
        // The backflip that he crouched for starts with the first frame of this control.
        let mut flips_now = false;
        // Which way he faces before the stick of this control turns him.
        let faced = self.facing;
        if let Some(moves) = physics
            .galaxy_moves
            .filter(|m| m.backflip_delay > 0 && self.yoshi_table(c).is_none())
        {
            // The backflip's launch comes some controls after its press.
            let crouched = self.crouch_held || !self.galaxy_jumps(c, physics);
            if self.backflip_wait > 0 {
                self.backflip_wait -= 1;
                if self.backflip_wait == 0 {
                    flips_now = true;
                    action[2] = 1.0;
                    action[3] = 1.0;
                } else {
                    action[2] = 0.0;
                }
            } else if action[2] > 0.5
                && action[3] > 0.5
                && !self.jump_held
                && self.grounded
                && crouched
                && self.too_slow_for_long_jump(c, physics)
            {
                self.backflip_wait = moves.backflip_delay;
                action[2] = 0.0;
            }
        }
        let previous_jump_held = self.jump_held;
        let mut jump = action[2] > 0.5 && !previous_jump_held && !lies;
        let jump_rule = physics
            .galaxy_jump
            .filter(|_| self.galaxy_jumps(c, physics));
        let stored_jump = jump_rule.is_some_and(|rule| self.stored_jump(c, rule, jump));
        jump |= stored_jump;
        if jump && self.galaxy_burn.is_some_and(|burn| burn.can_jump()) {
            self.galaxy_burn = None;
        }
        let tongue = self.riding_yoshi && c.level.yoshi.is_some_and(|spec| spec.measured_tongue);
        let coasts = self.galaxy_air_of(physics).is_some_and(|air| {
            !self.airborne_from_jump
                && self.galaxy_coast.is_some_and(|coast| {
                    // A state copied from the game may fall already.
                    coast.frames < air.coast
                        && (self.velocity.dot(self.up) - coast.rise).abs() < 0.3
                })
        });
        let flying = !self.grounded && !coasts;
        let pressed = action[4] > 0.5 && !self.spin_held && self.galaxy_burn.is_none();
        let shaken = physics.galaxy_shake && c.level.physics_profile == "galaxy";
        self.galaxy_walk.shaken = shaken && pressed && self.grounded;
        // A spin in the air may start with the second frame of the control.
        let mut late_spin = false;
        let cloud_laws = self.cloud_source_laws(c);
        let cloud_charges = cloud_laws && self.cloud_charges > 0;
        let action_edge = if shaken {
            let landed_spun =
                std::mem::take(&mut self.landed_air_spin) || (self.grounded && self.air_spin_done);
            let body = galaxy_shake::Body {
                flying,
                landed_spun,
                able: self.galaxy_burn.is_none()
                    && !(flying
                        && ((self.air_spin_done && !cloud_charges) || self.air_spin_refused > 0)),
                cloud_charges,
            };
            let frame = self
                .galaxy_shake
                .control(action[4] > 0.5, action[2] > 0.5, body);
            late_spin = frame == Some(1) && flying && !tongue;
            frame.is_some() && !late_spin
        } else {
            pressed
        };
        if tongue {
            self.yoshi_tongue = match self.yoshi_tongue {
                Some(move_state) => move_state.advance(),
                None if action_edge => Some(galaxy_yoshi::Tongue::START),
                None => None,
            };
        }
        let spin = action_edge
            && (shaken || self.spin_cooldown <= 0.0)
            && c.level.physics_profile == "galaxy"
            && !tongue;
        let spin_edge = action_edge && !tongue;
        // A shake in the air makes Yoshi rise once in every flight.
        let mut yoshi_spin = (self.yoshi_table(c).is_some()
            && !tongue
            && flying
            && !self.air_spin_done
            && (action_edge || late_spin))
            .then_some(usize::from(late_spin));
        self.jump_held = action[2] > 0.5;
        let pad_before = std::mem::replace(&mut self.pad_was, [action[0], action[1]]);
        let crouch_before = std::mem::replace(&mut self.crouch_was, action[3] > 0.5);
        self.spin_held = action[4] > 0.5;
        if self.gravity_road.is_none() {
            // The flight of a star was timed from the button.
            let launch = if shaken { pressed && !tongue } else { spin };
            if let Some(reward) = self.step_launchers(c, launch) {
                self.ground_brake = None;
                self.ground_drive = None;
                self.air_reaction = None;
                self.galaxy_burn = None;
                self.n64_jump_ascent = false;
                return reward;
            }
        }
        if let Some(reward) = self.step_gravity_roads(c) {
            self.ground_brake = None;
            self.ground_drive = None;
            self.air_reaction = None;
            self.galaxy_burn = None;
            self.n64_jump_ascent = false;
            return reward;
        }
        if !self.grounded {
            if self.ground_spin_left > 0 && self.galaxy_coast.is_some() && !shaken {
                // A spin that began on the floor lifts nobody who walks off with it.
                self.air_spin_done = true;
            }
            self.ground_spin_left = 0;
        } else if let Some(resume) = self.landing_resume.take() {
            let up = self.up;
            self.velocity = resume + up * self.velocity.dot(up);
            self.landing_hold = physics
                .ground_response
                .is_none_or(|ground| ground.undriven_drag.is_none());
        }
        if spin_edge
            && self.grounded
            && c.level.physics_profile == "galaxy"
            && self.moves_as_measured(physics)
            && (self.avatar.power == crate::avatar::PowerUp::None || cloud_laws)
            && (!self.riding_yoshi || self.yoshi_table(c).is_some())
        {
            if let Some(spin_response) = physics.ground_response.and_then(|g| g.spin) {
                // The shake already waited for the control in which the game answers the button.
                self.ground_spin_left = spin_response.controls + u32::from(!shaken);
            }
        }
        if spin || (cloud_laws && late_spin) {
            self.interact_spin(c);
            self.spin_cooldown = 0.6;
            if cloud_laws {
                if self.cloud_charges > 0 && self.cloud_group_cooldown == 0 {
                    let cfg = c.level.cloud.unwrap_or_default();
                    self.cloud_charges -= 1;
                    self.cloud_group_cooldown = galaxy_cloud::GROUP_COOLDOWN_FRAMES;
                    if self.cloud_platforms.len() >= galaxy_cloud::POOL_LIMIT {
                        self.cloud_platforms.remove(0);
                        self.on_cloud = self.on_cloud.and_then(|idx| idx.checked_sub(1));
                    }
                    let feet = self.position - self.up * body_radius;
                    let rotation = Quat::from_rotation_arc(Vec3::Y, self.up);
                    let src = galaxy_cloud::SourceCloud::new(feet, cfg.size, self.grounded);
                    let (pos, size) = src.box_center_and_size(self.up);
                    self.cloud_platforms.push(CloudPlatform {
                        position: pos,
                        rotation,
                        size,
                        seconds_left: src.seconds_left(),
                        spawn_age: None,
                        source: Some(src),
                    });
                    if self.grounded {
                        self.on_cloud = Some(self.cloud_platforms.len() - 1);
                    }
                }
            } else if self.cloud_form && self.cloud_charges > 0 && !self.grounded {
                let cfg = c.level.cloud.unwrap_or_default();
                self.cloud_charges -= 1;
                if self.cloud_platforms.len() >= cfg.charges as usize {
                    self.cloud_platforms.remove(0);
                }
                let delay = if cfg.measured_spawn {
                    CloudPlatform::SPAWN_DELAY
                } else {
                    0.0
                };
                self.cloud_platforms.push(CloudPlatform {
                    position: self.position - self.up * (body_radius + cfg.size.y * 0.5 - 0.0001),
                    rotation: Quat::from_rotation_arc(Vec3::Y, self.up),
                    size: cfg.size,
                    seconds_left: cfg.lifetime + delay,
                    spawn_age: cfg.measured_spawn.then_some(0.0),
                    source: None,
                });
                if !cfg.measured_spawn {
                    self.velocity -= self.up * self.velocity.dot(self.up);
                    self.grounded = true;
                    self.support = None;
                    self.coyote = 0.1;
                }
            } else if !self.grounded && !self.air_spin_measured(c, physics) {
                self.velocity += self.up * 2.0;
            }
        }
        let crouch_down = action[3] > 0.5;
        // `update_mario_button_inputs` reads neither Z nor B while Mario is squished.
        let crouch = crouch_down && !(self.squished > 0 && physics.n64_walking);
        let crouch_pressed = crouch && !self.crouch_held;
        // A steep floor may turn a crouched jump into an ordinary one, or end the sequence of jumps.
        let steep_stick = {
            let (right, forward) = tangent(self.up);
            let stick = right * action[0] + forward * action[1];
            std::mem::replace(&mut self.last_stick, stick)
        };
        if self.air_spin_refused != u32::MAX {
            self.air_spin_refused = self.air_spin_refused.saturating_sub(2);
        }
        // Galaxy jumps before it crouches: pressed together, slowly, the buttons are a plain jump.
        let too_slow = || self.too_slow_for_long_jump(c, physics);
        let too_soon = jump_rule.is_some() && self.backflip_wait == 0 && crouch_pressed;
        let crouch = crouch && !(jump && self.grounded && too_soon && too_slow());
        let steep_jump = self.steep_jump(steep_stick, crouch).filter(|_| jump);
        let crouch = crouch && steep_jump.is_none_or(|steep| steep.crouches);
        let mut gets_off = false;
        if self.riding_yoshi && crouch && jump {
            let rides = self.yoshi_table(c).is_some();
            let boost =
                (!self.grounded || rides) && c.level.yoshi.is_some_and(|spec| spec.source_laws);
            let walk = physics.ground_response.and_then(|g| g.galaxy_walk);
            let run = self.galaxy_walk.speed(walk) * galaxy_yoshi::YOSHI_JUMP_SHARE;
            self.leave_yoshi();
            if boost {
                let mut horiz = self.velocity - self.up * self.velocity.dot(self.up);
                if rides && self.grounded {
                    horiz = horiz.normalize_or_zero() * run;
                }
                // He hops backwards off the saddle.
                let lateral =
                    self.facing.normalize_or_zero() * -galaxy_yoshi::YOSHI_DISMOUNT_LATERAL;
                self.velocity = horiz + lateral + self.up * galaxy_yoshi::YOSHI_DISMOUNT_UP;
                if rides {
                    gets_off = true;
                    // The first frame of a jump comes before the hop, unless he crouched already.
                    let jumps = self.grounded && !self.crouch_held;
                    let rise = galaxy_yoshi::YOSHI_SINGLE_JUMP * 0.01 * f32::from(u8::from(jumps));
                    self.position += self.up * (galaxy_yoshi::YOSHI_DISMOUNT_RISE + rise);
                    self.velocity += self.up * galaxy_yoshi::YOSHI_DISMOUNT_EARLY;
                    self.air_reaction = Some(AirReaction::SampledJump {
                        vertical: crate::level::StationaryJumpResponse {
                            launch_speed: galaxy_yoshi::YOSHI_DISMOUNT_UP,
                            gravity_scale: galaxy_yoshi::YOSHI_DISMOUNT_GRAVITY,
                            release_multiplier: 1.0,
                        },
                        drive: None,
                    });
                }
                self.grounded = false;
                self.support = None;
                self.coyote = 0.0;
                self.airborne_from_jump = true;
                self.last_jump = self.time;
            }
        }
        let (crouch, jump_now) = (crouch && !gets_off, jump && !gets_off);
        jump = jump_now;
        let pre_pound_reaction = self.air_reaction;
        let pre_pound_long_jump = self.long_jump;
        // In Galaxy the button that crouches pounds in the air whatever the jump button does, once
        // the run past a ledge has ended.
        let galaxy_air = self.galaxy_air_of(physics);
        let running_on = self
            .galaxy_coast
            .is_some_and(|coast| galaxy_air.is_none_or(|air| coast.frames <= air.coast));
        let mut pounds = crouch
            && !self.crouch_held
            && (!jump || galaxy_air.is_some())
            && self.pole.is_none()
            && !self.source_flight(physics)
            && self.galaxy_burn.is_none();
        // Under the game's own walk he reads that button too in the second frame of the control.
        let pounds_late = pounds
            && self.galaxy_jumps(c, physics)
            && physics
                .galaxy_moves
                .is_some_and(|moves| moves.pound_fall_frame.is_some())
            && physics
                .ground_response
                .and_then(|ground| ground.galaxy_walk?.turn)
                .is_some();
        pounds &= !pounds_late;
        // The ported movement starts its own.
        pounds &= !(physics.ds_body && self.ds_driven.is_some());
        pounds &= self.n64_driven.is_none() && self.sun_driven.is_none();
        if pounds && !self.grounded && !running_on && !self.refuses_pound(c, galaxy_air) {
            self.ground_pound = true;
            self.long_jump = false;
            self.air_reaction = None;
        }
        let previous_crouch_held = self.crouch_held;
        self.crouch_held = crouch_down;
        self.low_body.control(
            self.grounded,
            crouch_down,
            self.long_jump,
            self.galaxy_wall.is_blown(),
        );
        let mut ds_drive: Option<ds_drive::Drive> = None;
        // Where the platform under him stood when the control began, for the game's own collision.
        let mut ds_ride = None;
        let mut n64_ride = None;
        let half_control = SUBSTEPS / 2;
        let yoshi_source_laws =
            self.riding_yoshi && c.level.yoshi.is_some_and(|spec| spec.source_laws);
        let measured_yoshi = self.riding_yoshi
            && c.level
                .yoshi
                .is_some_and(|spec| spec.measured_flutter || spec.source_laws);
        let mut yoshi_rise = None;
        let mut long_spin_planar = Vec3::ZERO;
        let mut directional_spin_y = None;
        let mut galaxy_fire_drive: Option<galaxy_fire::Drive> = None;
        // The ported walk walked off a ledge on an earlier substep of this control.
        let mut walked_off = false;
        // The ground pound hangs still on this control.
        let mut pound_hangs = false;
        // He has turned right round to jump and hangs still until the next frame.
        let mut turn_hangs = false;
        // A flight caught a ledge on an earlier substep of this control.
        let mut ledge_grabbed = false;
        // Forward speed carried into touchdown by airborne `check_horizontal_wind`.
        let mut wind_landing_forward: Option<f32> = None;
        // N64 flame burn and slope slide per-control overrides.
        let mut n64_burn_drive: Option<(Vec3, f32, Option<f32>)> = None;
        let mut n64_slope_drive: Option<Vec3> = None;
        // The lava flies Mario on this control.
        let mut lava_flies = false;
        // Walls the ported walk and its flights met on this control.
        let mut walk_wall = None;
        let mut flight_wall = None;
        let cloud_jump = c.level.cloud.filter(|_| self.cloud_form).and_then(|cloud| {
            cloud.stationary_jump.map(|mut jump| {
                // The Cloud form applies its configured gravity factor later in the step.
                if physics.galaxy_air.is_none() {
                    jump.gravity_scale /= cloud.gravity_scale;
                }
                jump
            })
        });
        let stationary_jump = cloud_jump.or(physics.stationary_jump_response);
        let sampled_launch = if (stationary_jump.is_some()
            || physics.running_jump_response.is_some())
            && jump
            && !crouch
            && self.grounded
            && !self.in_water
            && !self.diving
            && self.pole.is_none()
            && self.jump_scale(physics) == 1.0
            && self.moves_as_measured(physics)
            && (self.avatar.power == crate::avatar::PowerUp::None || cloud_jump.is_some())
            && !self.riding_yoshi
        {
            let since = if physics.combo_from_landing {
                self.last_landing
            } else {
                self.last_jump
            };
            let planar = self.velocity - self.up * self.velocity.dot(self.up);
            let speed = planar.length();
            let single = self.time - since >= physics.combo_seconds
                || (physics.combo_min_speed > 0.0 && speed <= physics.combo_min_speed);
            // After a jump a quick landing and press make the double jump; the next one is ordinary again.
            let double = (!self.cloud_form || cloud_laws)
                && !single
                && physics.double_jump_response.is_some()
                && self.jump_combo % 2 == 1;
            // With the double jump measured, a press right after a double jump is an ordinary jump.
            let ordinary = single
                || ((!self.cloud_form || cloud_laws)
                    && physics.double_jump_response.is_some()
                    && !double);
            let number = jump_rule.map(|rule| self.galaxy_jump_number(rule, !single, speed));
            let double = number.map_or(double, |number| number > 1);
            let ordinary = number.map_or(ordinary, |number| number == 1);
            let strength = action[0] * action[0] + action[1] * action[1];
            if cloud_jump.is_some() && physics.galaxy_air.is_some() && !cloud_laws {
                cloud_jump.map(|vertical| (vertical, None))
            } else if (ordinary || double) && speed <= 0.1 && strength <= 0.001 {
                if double {
                    physics
                        .double_jump_response
                        .map(|vertical| (vertical, None))
                } else {
                    stationary_jump.map(|vertical| (vertical, None))
                }
            } else if (!self.cloud_form || cloud_laws)
                && (ordinary || double)
                && speed > 0.1
                && strength >= 0.9
            {
                let (right, forward) = tangent(self.up);
                let stick = (right * action[0] + forward * action[1]).normalize_or_zero();
                // A run that is still swinging round to the stick jumps along the run (Galaxy).
                let swinging = physics
                    .ground_response
                    .and_then(|ground| ground.turn)
                    .is_some_and(|turn| speed >= turn.min_speed);
                let heading = if swinging { planar / speed } else { stick };
                physics
                    .running_jump_response
                    .filter(|_| {
                        swinging
                            || (planar.dot(heading) >= 0.98 * speed
                                && self.facing.dot(heading) >= 0.0)
                    })
                    .map(|response| {
                        let vertical = if double {
                            physics.double_jump_response.unwrap_or(response.vertical)
                        } else {
                            response.vertical
                        };
                        (vertical, Some(heading))
                    })
            } else {
                None
            }
        } else {
            None
        };
        // Every strength of the stick jumps as high.
        let mut sampled_launch = match jump_rule {
            // So does one just past an edge.
            Some(rule) if jump && !crouch && (self.grounded || self.coyote > 0.0) => {
                let speed = (self.velocity - self.up * self.velocity.dot(self.up)).length();
                let quick = self.time - self.last_landing < physics.combo_seconds
                    && steep_jump.is_none_or(|steep| steep.no_spin != u32::MAX);
                let number = self.galaxy_jump_number(rule, quick, speed);
                sampled_launch
                    .or_else(|| {
                        let level_law = self.galaxy_air_of(physics)?.frame_law;
                        level_law
                            .and(stationary_jump)
                            .map(|vertical| (vertical, None))
                    })
                    .map(|(mut vertical, heading)| {
                        vertical.launch_speed = if number == 1 && cloud_laws {
                            c.level
                                .cloud
                                .and_then(|cl| cl.stationary_jump)
                                .map_or(galaxy_cloud::CLOUD_SINGLE_JUMP_SPEED, |j| j.launch_speed)
                        } else {
                            rule.speeds[number as usize - 1]
                        };
                        if number == 3 {
                            // Letting go of the button does not cut the third jump.
                            vertical.release_multiplier = 1.0;
                        }
                        (vertical, heading)
                    })
            }
            _ => sampled_launch,
        };
        let reads_late = physics
            .ground_response
            .and_then(|ground| ground.galaxy_walk)
            .is_some_and(|walk| walk.turn.is_some());
        let mut jump_substep = if stored_jump || flips_now {
            0
        } else if sampled_launch.is_some() || reads_late {
            half_control
        } else {
            0
        };
        // The level speed of a jump made in this control.
        let mut takeoff = None;
        // Whether he stood still when the control began.
        let rests = reads_late && self.grounded && {
            const RESTS: f32 = 0.05;
            let velocity = self.velocity;
            (velocity - self.up * velocity.dot(self.up)).length() < RESTS
        };
        let mut reward = -0.002 + ability_reward;
        if let Some(shot) = self.yoshi_tongue.filter(|shot| shot.can_catch()) {
            if self.tongue_contact(c, shot.reach(), true, &mut reward) {
                if let Some(shot) = &mut self.yoshi_tongue {
                    shot.caught();
                }
            }
        }
        let mut release_after_control = false;
        let mut turnaround_motion = None;
        let mut flight_landed = false;
        let mut flight_gravity = Vec3::ZERO;
        let wall_rule = physics.galaxy_wall.filter(|_| {
            c.level.physics_profile == "galaxy"
                && !self.riding_yoshi
                && !matches!(
                    self.avatar.power,
                    crate::avatar::PowerUp::Bee | crate::avatar::PowerUp::Boo
                )
        });
        let mut wall_motion = None;
        let mut hang_motion: Option<galaxy_hang::Motion> = None;
        let hang_jump_edge = action[2] > 0.5 && !previous_jump_held;
        let mut sun_enemies_stepped = false;
        let mut rebound_next = None;
        // A standing Mario pushed by ground wind moves, but carries no speed from it.
        let mut wind_push: Option<(Vec3, bool)> = None;
        // His place at the start of the 60 Hz frame, and his rise if he was in the air.
        let mut frame_start = (self.position, None);
        // What a wall gives back of the speed of a flight at the end of the frame.
        let mut slid_speed = Vec3::ZERO;
        // What the walls push his head at in this frame alone.
        let mut head_pushes = Vec3::ZERO;
        for sub in 0..SUBSTEPS {
            if sub % half_control == 0 {
                let rise = (!self.grounded).then(|| self.velocity.dot(self.up));
                frame_start = (self.position, rise);
            }
            if sub == half_control
                && pounds_late
                && !self.grounded
                && !self.ground_pound
                && !(jump && self.coyote > 0.0)
                && !self.refuses_pound(c, galaxy_air)
                && self
                    .galaxy_coast
                    .is_none_or(|coast| galaxy_air.is_some_and(|air| coast.frames > air.coast))
            {
                self.starts_pound(physics);
            }
            if sub == half_control && self.grounded && self.jump_stored && !crouch {
                // He landed in the first frame of the control and jumps in the second.
                let level_law = self.galaxy_air_of(physics).and_then(|air| air.frame_law);
                if let (Some(rule), Some(mut vertical)) =
                    (jump_rule, level_law.and(stationary_jump))
                {
                    self.velocity += self.landing_resume.take().unwrap_or_default();
                    let speed = (self.velocity - self.up * self.velocity.dot(self.up)).length();
                    let quick = self
                        .steep_jump(steep_stick, crouch)
                        .is_none_or(|steep| steep.no_spin != u32::MAX);
                    let number = self.galaxy_jump_number(rule, quick, speed);
                    vertical.launch_speed = if number == 1 && cloud_laws {
                        c.level
                            .cloud
                            .and_then(|cl| cl.stationary_jump)
                            .map_or(galaxy_cloud::CLOUD_SINGLE_JUMP_SPEED, |j| j.launch_speed)
                    } else {
                        rule.speeds[number as usize - 1]
                    };
                    self.jump_stored = false;
                    jump = true;
                    jump_substep = half_control;
                    sampled_launch = Some((vertical, None));
                }
            }
            let previously_grounded = self.grounded;
            self.update_gravity_fields(c);
            let sampled_gravity =
                c.gravity_with(self.position, &self.field_active, &self.field_offset);
            // MarioActor::updateGravityVec uses _240 (the last direction)
            // when calcGravityVectorOrZero finds no field. The uniform vector
            // supplies the reference acceleration magnitude, not a new axis.
            let gravity =
                if c.level.gravity.retain_direction && sampled_gravity.length_squared() <= 1e-6 {
                    -self.up * c.level.gravity.vector.length()
                } else {
                    sampled_gravity
                };
            let gravity = match physics.galaxy_gravity {
                Some(rule) if gravity.length_squared() > 1e-6 => {
                    let down = if sub % half_control == 0 {
                        self.galaxy_gravity_frame(c, rule, body_radius)
                    } else {
                        -self.up
                    };
                    down * gravity.length()
                }
                _ => gravity,
            };
            if gravity.length_squared() > 1e-6 {
                let old_up = std::mem::replace(&mut self.up, -gravity.normalize());
                self.head_turns(old_up, action[0] != 0.0 || action[1] != 0.0);
            }
            let water_surface = if c.water.is_empty() {
                None
            } else {
                c.water_surface_with(self.position, &self.signals)
            };
            let in_water = water_surface.is_some()
                && !self.avatar.metal()
                && self.avatar.power != crate::avatar::PowerUp::Ice;
            self.in_water = in_water;
            self.foot_rules = physics.galaxy_foot.filter(|_| !in_water);
            if let Some(foot) = self.foot_rules.as_mut() {
                let near = |point: &crate::level::CameraPoint| {
                    point.position.distance_squared(self.position)
                };
                let looks = c.level.camera_path.iter();
                if let Some(point) = looks.min_by(|a, b| near(a).total_cmp(&near(b))) {
                    foot.view = Some(point.look);
                }
            }
            if in_water {
                self.yoshi_flight = None;
                self.galaxy_burn = None;
                self.ground_pound = false;
                self.air_reaction = None;
                self.cloud_form = false;
                self.cloud_charges = 0;
                if self.avatar.power == crate::avatar::PowerUp::Cloud {
                    self.avatar.clear_power();
                }
            }
            // Super Mario 64 DS was measured with Mario alone, as the Galaxy walk was.
            let ds_measured = c.level.physics_profile != "mario64_ds"
                || self.avatar.character == crate::avatar::Character::Mario;
            let launched = self.update_thrower_hold(c, body_radius);
            let (right, forward) = tangent(self.up);
            let pad = if reads_late && sub < half_control {
                pad_before
            } else {
                [action[0], action[1]]
            };
            let mut desired = (right * pad[0] + forward * pad[1]).clamp_length_max(1.0);
            if let Some(view) = self.pictured() {
                let pad = desired;
                if self.grounded {
                    desired = self.laid_by_view(view, desired);
                }
                self.galaxy_walk.laid = desired != pad;
            }
            // Petari `PlaneModeCube` (`PlaneModeArea`): outside Launch Star flight, project stick
            // and velocity onto the 2D plane and pull position linearly toward the plane centre
            // (`d.dot(axis_z) = 0`) at 0.60 m/s (1.0 cm/frame, measured in Dolphin RMGE01).
            if self.launcher.is_none() {
                let plane = c.level.plane_areas.iter().find_map(|area| {
                    let d = self.position - area.center;
                    let dz = d.dot(area.axis_z);
                    (d.dot(area.axis_x).abs() <= area.half_extents.x
                        && d.dot(area.axis_y).abs() <= area.half_extents.y
                        && dz.abs() <= area.half_extents.z)
                        .then_some((area.axis_z, dz))
                });
                if let Some((n, dz)) = plane {
                    desired -= n * desired.dot(n);
                    self.velocity -= n * self.velocity.dot(n);
                    let max_pull = 0.60 * DT;
                    self.position -= n * dz.clamp(-max_pull, max_pull);
                }
            }
            if sub % half_control == 0 && measured_yoshi && !in_water {
                if self
                    .yoshi_flight
                    .is_some_and(|flight| flight.landed(self.grounded))
                {
                    self.yoshi_flight = None;
                    self.yoshi_flutter_left = 0.0;
                }
                if sub == 0 && jump && self.grounded {
                    if yoshi_source_laws {
                        let since = if physics.combo_from_landing {
                            self.last_landing
                        } else {
                            self.last_jump
                        };
                        let in_combo = self.time - since < physics.combo_seconds;
                        // `SB4E01 0x80399e60`: Yoshi caps jump combo at 2 (single 22.0, double 26.0).
                        let double_jump = in_combo && self.jump_combo == 1;
                        self.jump_combo = if double_jump { 2 } else { 1 };
                        self.last_jump = self.time;
                        self.yoshi_flight = Some(galaxy_yoshi::Flight::new_source(double_jump));
                    } else {
                        self.yoshi_flight = Some(Default::default());
                    }
                } else if yoshi_source_laws && !self.grounded && self.yoshi_flight.is_none() {
                    self.yoshi_flight = Some(galaxy_yoshi::Flight::from_fall_source(
                        self.velocity.dot(self.up),
                    ));
                }
                if yoshi_spin.is_some_and(|half| sub == half * half_control) {
                    yoshi_spin = None;
                    if let Some(flight) = &mut self.yoshi_flight {
                        flight.spins();
                        self.air_spin_done = true;
                    }
                }
                yoshi_rise = self
                    .yoshi_flight
                    .as_mut()
                    .map(|flight| flight.advance(self.jump_held));
                if yoshi_rise.is_some_and(|rise| rise > 0.0) {
                    self.grounded = false;
                    self.support = None;
                    self.coyote = 0.0;
                }
                if let Some(flight) = self.yoshi_flight {
                    self.yoshi_flutter_left = flight.remaining_seconds();
                }
            }
            if sub % half_control == 0 {
                galaxy_fire_drive = self.galaxy_fire_drive(desired);
                self.slope.frame_starts(self.position, self.grounded);
            }
            if self.squished > 0 && physics.n64_walking {
                // The responses square the stick, so half of it asks for a quarter.
                desired *= 0.5;
            }
            if sub % half_control == 0 {
                let law = physics.galaxy_air.and_then(|air| air.frame_law);
                self.head_run_ends(law.map_or(1.0, |law| law.drop_share));
            }
            let mut vertical = self.up * self.velocity.dot(self.up);
            let mut planar = self.velocity - vertical;
            let mut carried_planar = planar;
            // Unless something else has taken the velocity over since, a walk along a slope
            // hands back the level speed it came from.
            let walking_floor = self
                .slope_walk
                .take()
                .filter(|&floor| self.velocity.dot(floor).abs() < 1e-3);
            if let Some(floor) = walking_floor {
                planar /= floor.dot(self.up);
                vertical = Vec3::ZERO;
            }
            let below = self.slope.run_below(self.velocity);
            if let Some(run) = below.filter(|_| self.grounded) {
                planar = run;
                vertical = Vec3::ZERO;
            } else if let Some(foot) = self.foot_rules.filter(|_| self.grounded) {
                // The walk keeps its speed along the slope.
                let along = self.velocity.normalize_or_zero();
                let mut heading = planar.normalize_or_zero();
                let wanted = desired.normalize_or_zero();
                if let Some(drift) = self.cross_slope_drift(foot, wanted) {
                    // A drifting run still heads across the slope.
                    let (ahead, aside) = (along.dot(wanted), along.dot(drift));
                    if ahead > 0.0 && aside > 0.0 && aside < 1.5 * ahead * drift.length_squared() {
                        heading = wanted;
                    }
                }
                let run_speed = if foot.tangent_speed {
                    // A fall into a new support can leave a velocity component
                    // into its normal. Only motion along the surface is a run.
                    let normal = self.floor_normal;
                    (self.velocity - normal * self.velocity.dot(normal)).length()
                } else {
                    self.velocity.length()
                };
                planar = heading * run_speed;
                vertical = Vec3::ZERO;
            }
            let mut speed = planar.length();
            if !self.grounded || in_water || self.diving && self.sun_dive.is_none() {
                self.sun_slide = None;
            }
            if sub % half_control == 0 {
                self.roof_frame(c, crouch);
            }
            let ride_from = self.position;
            // The game's own collision carries him itself, once a control.
            let ds_rides = physics.ds_body && self.ds_driven.is_some()
                || self.n64_driven.is_some()
                || self.sun_driven.is_some();
            if self.grounded && !ds_rides {
                self.position += self.ground_velocity * DT;
            }
            let old_pose = match self.support {
                Some(Support::Platform(i)) => {
                    Some(c.level.platforms[i].pose(self.time * c.time_scale))
                }
                Some(Support::Mesh(i)) => Some(self.mesh_pose(c, i)),
                _ => None,
            };
            let old_scale = match self.support {
                Some(Support::Mesh(j)) => self.mesh_scale(c, j),
                _ => Vec3::ONE,
            };
            if let (0, Some(support), Some((at, turned))) = (sub, self.support, old_pose) {
                ds_ride = Some((support, at, turned));
            }
            if sub == 0 && physics.n64_body {
                n64_ride = self.n64_begin(c, physics);
            }
            if sub == 0 && physics.sun_body {
                self.sun_begin(c, physics);
            }
            if sub == 0 && physics.sun_body {
                self.mesh_shown.clone_from(&self.mesh_dyn);
            }
            self.update_mesh_dynamics(c);
            if let (Some(support), Some((oldp, oldq))) =
                (self.support.filter(|_| !ds_rides), old_pose)
            {
                let (newp, newq) = match support {
                    Support::Platform(i) => {
                        c.level.platforms[i].pose((self.time + DT) * c.time_scale)
                    }
                    Support::Mesh(i) => self.mesh_pose(c, i),
                    Support::Collapse(_) => (Vec3::ZERO, Quat::IDENTITY),
                };
                // An open `path_loop` rail (such as Sweet Sweet's entrance conveyors) wraps
                // discontinuously from the end of the rail back to its start. Never teleport
                // a grounded rider across that wrap; release support so collision resolves
                // against whatever floor remains beneath the player.
                let wrapped = newp.distance(oldp) > 4.0
                    || matches!(support, Support::Platform(i) if c.level.platforms[i].motion.as_ref().is_some_and(|m|
                        m.path_loop && m.path.len() >= 2
                        && newp.distance(oldp) > m.path_speed.abs() * DT * c.time_scale.abs() * 4.0 + 0.5))
                    || matches!(support, Support::Mesh(i) if {
                        let mesh = &c.level.meshes[c.moving_meshes[i].mesh];
                        mesh.motion.as_ref().is_some_and(|m| {
                            m.path_loop
                                && m.path.len() >= 2
                                && newp.distance(oldp)
                                    > m.path_speed.abs() * DT * c.time_scale.abs() * 4.0 + 0.5
                        })
                    });
                if wrapped {
                    self.support = None;
                } else {
                    let contact = self.carry_offset(c, Some(support));
                    let local = oldq.conjugate() * (self.position - contact - oldp);
                    let new_scale = match support {
                        Support::Mesh(j) => self.mesh_scale(c, j),
                        _ => Vec3::ONE,
                    };
                    self.position = contact
                        + if old_scale == Vec3::ONE && new_scale == Vec3::ONE {
                            newp + newq * local
                        } else {
                            newp + newq * (local / old_scale * new_scale)
                        };
                }
            }
            if self.grounded {
                self.roof_carries(self.position - ride_from);
                let velocity = (self.position - ride_from) / DT;
                self.galaxy_ride = self
                    .support
                    .filter(|_| velocity.length_squared() > 1e-6)
                    .map(|support| galaxy_flight::Ride { velocity, support });
            }
            if self.grounded || self.in_water || self.pole.is_some() {
                self.hover_target = f32::NAN;
                self.hover_spent = false;
                self.n64_jump_ascent = false;
                self.ds_triple = false;
                self.ds_side_flip = false;
            }
            let (pole_velocity, pole_blocks_jump) =
                self.update_pole(c, &action, jump && sub == 0, crouch);
            if sub == 0 {
                lava_flies = self.lava_boost_control(c, desired, planar);
                if lava_flies {
                    vertical = self.up * self.velocity.dot(self.up);
                    planar = self.velocity - vertical;
                } else {
                    n64_burn_drive = self.n64_burn_control(desired, jump && !previous_jump_held);
                    if n64_burn_drive.is_none() && physics.n64_slope_sliding {
                        n64_slope_drive = self.n64_slope_slide_control(c, desired, planar);
                    } else {
                        self.n64_slide.active = false;
                    }
                }
            }
            // `act_lava_boost` and `ACT_BURNING_*` handle their own inputs.
            let mut jump = jump
                && !pole_blocks_jump
                && !lava_flies
                && n64_burn_drive.is_none()
                // The landing of a pound in the first frame has not freed him yet.
                && self.pound_rest.is_none();
            // `canSlipJump`: no jump off a floor that always slips.
            if c.sunshine && self.grounded && self.sunshine_forced_slip(c) {
                jump = false;
                self.coyote = 0.0;
            }
            let dive_moves = c.sunshine_dive && {
                let right_forward = tangent(self.up);
                let stick = (right_forward.0 * action[0] + right_forward.1 * action[1])
                    .clamp_length_max(1.0);
                self.sunshine_dive_update(c, stick, &mut jump, &mut planar, &mut vertical)
            };
            let mut jump_crouch = crouch;
            let mut launched_running = false;
            // A jump or kick leaves the floor on this substep.
            let mut launched_jump = false;
            if pole_blocks_jump && self.pole.is_none() {
                vertical = self.up * self.velocity.dot(self.up);
                planar = self.velocity - vertical;
            }
            let mut side_flip_heading = None;
            if sub == 0 && self.source_flight(physics) {
                self.bounce_off_wall(physics, &mut jump, &mut planar, &mut vertical);
            }
            if sub == 0 && physics.jump_response.is_some() {
                // Walking gives way to a turnaround, after the controls a landing keeps.
                let walking = self.grounded
                    && !in_water
                    && !self.diving
                    && !self.ground_pound
                    && !self.riding_yoshi
                    && self.pole.is_none();
                let since_landing = ((self.time - self.last_landing) / CONTROL_DT - 0.001)
                    .ceil()
                    .max(1.0) as u32;
                if walking && self.n64_turnaround.ignores_jump(since_landing, crouch) {
                    jump = false;
                }
                let turnaround = if !walking {
                    self.n64_turnaround = Default::default();
                    Default::default()
                } else if physics.n64_walking && self.n64_turnaround.on_ledge() {
                    let low_behind = matches!(
                        self.n64_turnaround,
                        n64_turnaround::Turnaround::Hanging { .. }
                    ) && self.low_floor_behind(c);
                    self.n64_turnaround
                        .ledge(desired, jump, crouch_pressed, low_behind)
                } else if since_landing < self.n64_turnaround.landing_controls() {
                    self.n64_turnaround.land(
                        since_landing,
                        desired,
                        planar,
                        jump,
                        n64_turnaround::Floor::from_grip(self.ground_props.grip),
                    )
                } else {
                    // The source walk is ported for flat, firm ground.
                    let walk = physics.n64_walking
                        && (!crouch || self.n64_turnaround.owns_held_crouch(planar))
                        && !c.slide
                        && self.ground_props.slow >= 1.0
                        && self.floor_normal.dot(self.up) > FLAT_FLOOR_COS;
                    if physics.n64_walking && !walk {
                        self.n64_turnaround.leave_walking();
                    }
                    self.n64_turnaround.advance(
                        desired,
                        planar,
                        self.up,
                        jump,
                        walk,
                        n64_turnaround::Crouch {
                            pressed: crouch_pressed,
                            held: crouch,
                            facing: self.facing,
                            floor: n64_turnaround::Floor::from_grip(self.ground_props.grip),
                        },
                    )
                };
                if turnaround.ignores_crouch && physics.n64_walking {
                    jump_crouch = false;
                }
                if let Some(crouch_jump) = turnaround.crouch_jump {
                    // The source's action decides which jump A starts.
                    jump_crouch = crouch_jump;
                    if !crouch_jump && jump {
                        // A from walking, crawling or a slide is a first jump, even
                        // within the combo time of the last landing.
                        self.jump_combo = 0;
                    }
                }
                if self.squished > 0 && jump && physics.n64_walking {
                    self.jump_combo = 0;
                }
                if turnaround.lost_jump {
                    jump = false;
                }
                self.position += turnaround.shift;
                if let Some(heading) = turnaround.let_go {
                    self.let_go_of_ledge(c, heading);
                    vertical = Vec3::ZERO;
                    planar = heading * -BONK_BACK;
                    speed = BONK_BACK;
                }
                side_flip_heading = turnaround.side_flip;
                if let Some((heading, forward)) = turnaround.takeoff {
                    // The source jumps with its forward speed; the sideways part is gone.
                    planar = heading * forward;
                    speed = forward;
                    self.facing = heading;
                }
                turnaround_motion = turnaround.motion.filter(|_| physics.n64_turnaround_motion);
            }
            if sub == 0 {
                ds_drive = self.ds_drive(
                    c,
                    physics,
                    &action,
                    previous_jump_held,
                    previous_crouch_held,
                    desired,
                    planar,
                    vertical,
                );
                if physics.n64_body {
                    ds_drive = self.n64_drive();
                }
                if physics.sun_body {
                    ds_drive = self.sun_drive();
                }
                if ds_drive.is_some_and(|drive| drive.takes_off) {
                    self.grounded = false;
                    self.support = None;
                    self.coyote = 0.0;
                    self.last_jump = self.time;
                }
            }
            // The ported movement makes its own jumps.
            jump &= ds_drive.is_none();
            jump &= self.galaxy_burn.is_none() && self.yoshi_flight.is_none();
            if jump && sub == jump_substep {
                if in_water && !self.grounded && !c.sunshine {
                    // A swim stroke.
                    vertical = self.up * SWIM_STROKE;
                    self.coyote = 0.0;
                } else if self.grounded || self.coyote > 0.0 {
                    let mut jump_speed;
                    self.long_jump = false;
                    self.air_reaction = None;
                    self.n64_jump_ascent = false;
                    self.ds_triple = false;
                    self.ds_side_flip = false;
                    launched_jump = true;
                    let steep = self
                        .steep_jump(steep_stick, jump_crouch)
                        .filter(|_| side_flip_heading.is_none());
                    let walk_turn = jump_rule
                        .and(physics.ground_response)
                        .and_then(|ground| ground.galaxy_walk?.turn);
                    let turn_jump = walk_turn
                        .and_then(|_| {
                            let view = self.pictured();
                            let pad = galaxy_turn::picture_pad(self.up, view, desired);
                            self.galaxy_walk.turn.jumps_back(pad)
                        })
                        .zip(stationary_jump)
                        .zip(self.galaxy_air_of(physics).and_then(|air| air.frame_law));
                    let steep = steep.filter(|_| turn_jump.is_none());
                    // Under the game's own walk a jump takes the speed he runs at, which is a
                    // frame ahead of the one that has moved him.
                    let own_run = physics
                        .ground_response
                        .and_then(|ground| ground.galaxy_walk)
                        .filter(|_| jump_rule.is_some())
                        .and_then(|walk| self.galaxy_leaves(&walk, desired, crouch));
                    let own_run = if rests && jump_rule.is_some() {
                        // From a stand he jumps straight up and keeps facing the same way.
                        self.facing = faced;
                        self.galaxy_walk.turn.front = faced;
                        Some(Vec3::ZERO)
                    } else {
                        own_run
                    };
                    let speed = own_run.map_or(speed, |run| run.length());
                    self.air_spin_refused = steep.map_or(0, |steep| steep.no_spin);
                    self.steep_still = steep.map_or(0, |steep| steep.still);
                    if let Some(((back, vertical), law)) = turn_jump {
                        // The game's 32 units per frame, before the gravity of the first frame.
                        const TURN_JUMP: f32 = 19.2;
                        let ride = self.galaxy_ride.take().map_or(Vec3::ZERO, |r| r.velocity);
                        let rise = ride.dot(self.up);
                        let fall = gravity.length() * vertical.gravity_scale / 60.0;
                        jump_speed = TURN_JUMP + rise.max(0.0) + fall;
                        let level = ride - self.up * rise;
                        let view = self.pictured();
                        let pad = galaxy_turn::picture_pad(self.up, view, desired);
                        let flight = galaxy_flight::Flight::turning(
                            &law,
                            back,
                            level,
                            pad,
                            self.up,
                            jump_speed,
                            self.galaxy_walk.turn.square,
                        );
                        planar = flight.level();
                        self.galaxy_walk.turn.jump();
                        self.galaxy_flight = Some(flight);
                        self.galaxy_run = None;
                        self.facing = back;
                        self.jump_combo = 0;
                        self.air_reaction = Some(AirReaction::SampledJump {
                            vertical: StationaryJumpResponse {
                                launch_speed: jump_speed,
                                // Letting go of the button does not cut it.
                                release_multiplier: 1.0,
                                ..vertical
                            },
                            drive: None,
                        });
                        turn_hangs = true;
                        self.position = frame_start.0;
                    } else if let Some(heading) = side_flip_heading {
                        jump_speed = physics.sideflip_speed;
                        planar = heading * physics.sideflip_horizontal;
                        self.facing = heading;
                        self.air_reaction = Some(AirReaction::Jump);
                        if physics.combo_from_landing {
                            self.jump_combo = 0;
                        }
                    } else if jump_crouch && speed > self.long_jump_run(c, physics) {
                        jump_speed = physics.long_jump_speed;
                        let forward = if physics.long_jump_multiplier > 0.0 {
                            (speed * physics.long_jump_multiplier).min(physics.long_jump_forward)
                        } else {
                            physics.long_jump_forward
                        };
                        let mut heading = planar.normalize_or_zero();
                        if self.grounded && sub == 0 {
                            if let Some(law) = physics
                                .ground_response
                                .and_then(|ground| ground.turn)
                                .filter(|turn| speed >= turn.min_speed)
                                .and_then(|turn| turn.swing)
                                .filter(|law| law.turn_on_long_jump)
                            {
                                // The first frame still follows the previous stick. Use a
                                // copy so no pending second ground frame survives takeoff.
                                let mut swing = self.galaxy_swing;
                                heading = swing.late_frame(law, self.up, heading, Vec3::ZERO);
                            }
                        }
                        planar = heading * forward;
                        if physics.long_jump_response.is_some() && ds_measured {
                            self.facing = planar.normalize_or_zero();
                        }
                        if let Some(moves) = physics.galaxy_moves {
                            self.launch_lag = moves.long_jump_lag;
                            self.launch_lag_forward = moves.long_jump_lag_forward;
                        }
                        self.long_jump = true;
                        if physics.combo_from_landing {
                            self.jump_combo = 0;
                        }
                    } else if jump_crouch {
                        jump_speed = physics.backflip_speed;
                        planar = -self.facing * physics.backflip_horizontal;
                        self.backflip_hold =
                            c.level.physics_profile == "galaxy" && physics.air_gravity_scale != 1.0;
                        self.backflip_air = 0;
                        if physics.backflip_response.is_some() && ds_measured {
                            self.air_reaction = Some(AirReaction::Backflip);
                        }
                        if physics.combo_from_landing {
                            self.jump_combo = 0;
                        }
                    } else if physics.jump_response.is_none()
                        && walk_turn.is_none()
                        && desired.length_squared() > 0.5
                        && self.facing.dot(desired.normalize())
                            < if physics.ground_response.is_some_and(|g| g.turn.is_some()) {
                                // A swinging run only flips in the first controls of the reversal.
                                -0.9
                            } else {
                                -0.6
                            }
                        && speed > 5.0
                    {
                        jump_speed = physics.sideflip_speed;
                        planar = desired.normalize() * physics.sideflip_horizontal;
                        if physics.air_jump_response.is_some() && ds_measured {
                            // The flight turns to the new heading and follows its own response.
                            self.facing = desired.normalize();
                            self.air_reaction = Some(AirReaction::Jump);
                            self.ds_side_flip = true;
                        }
                        if physics.combo_from_landing {
                            self.jump_combo = 0;
                        }
                    } else {
                        let since = if physics.combo_from_landing {
                            self.last_landing
                        } else {
                            self.last_jump
                        };
                        self.jump_combo = if let Some(rule) = jump_rule {
                            let quick = self.time - self.last_landing < physics.combo_seconds
                                && steep.is_none_or(|steep| steep.no_spin != u32::MAX);
                            self.galaxy_jump_number(rule, quick, speed)
                        } else if self.time - since < physics.combo_seconds
                            && (c.sunshine
                                || physics.combo_min_speed == 0.0
                                || speed > physics.combo_min_speed)
                        {
                            (self.jump_combo
                                % if physics.double_jump_response.is_some() {
                                    2
                                } else {
                                    3
                                })
                                + 1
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
                            if self.jump_combo == 3 && speed < physics.triple_min_speed {
                                self.jump_combo = 1;
                            }
                            self.ds_triple = self.jump_combo == 3 && jump_rule.is_none();
                            if let Some((vertical, heading)) = sampled_launch {
                                jump_speed = vertical.launch_speed;
                                let drive = heading.map(|heading| {
                                    let speed = planar.dot(heading);
                                    if physics
                                        .running_jump_response
                                        .is_some_and(|r| r.sweet_sweet_timing)
                                    {
                                        // The first airborne Wii frame carries a measured fraction
                                        // of the takeoff speed plus a small forward impulse.
                                        planar += heading * (0.27 - 0.10 * speed);
                                    }
                                    RunningJumpDrive {
                                        heading,
                                        takeoff_speed: planar.dot(heading)
                                            * physics.jump_horizontal_factor,
                                        released_frames: 0,
                                        since_apex: None,
                                        flight_frame: 1,
                                    }
                                });
                                launched_running = drive.is_some();
                                self.air_reaction =
                                    Some(AirReaction::SampledJump { vertical, drive });
                            } else {
                                jump_speed = physics.jump_speeds[(self.jump_combo - 1) as usize]
                                    + physics
                                        .jump_run_factors
                                        .map_or(physics.jump_run_factor, |values| {
                                            values[(self.jump_combo - 1) as usize]
                                        })
                                        * speed;
                            }
                            if !(physics.n64_walking
                                && c.has_wind
                                && self.ground_props.wind != Vec3::ZERO)
                            {
                                planar *= physics.jump_horizontal_factor;
                            }
                            if let Some(run) = own_run {
                                let law = self.galaxy_air_of(physics).and_then(|air| air.frame_law);
                                let share = law.map_or(1.0, |law| law.jump_share);
                                // A body that leans with a ramp jumps along it.
                                let leaned =
                                    self.galaxy_walk.turn.leaned(self.up, run / speed.max(1e-6));
                                let rise = leaned.dot(self.up);
                                let run = if rise == 0.0 {
                                    run
                                } else {
                                    (leaned - self.up * rise) * speed
                                };
                                if rise != 0.0 {
                                    jump_speed += rise * speed * share;
                                    if let Some(AirReaction::SampledJump { vertical, .. }) =
                                        &mut self.air_reaction
                                    {
                                        vertical.launch_speed = jump_speed;
                                    }
                                }
                                planar = run * share;
                                self.galaxy_run = Some((run, None));
                                takeoff = Some(planar);
                            }
                            if let Some(steep) = steep {
                                if let Some((speed, share)) = steep.weak {
                                    jump_speed = speed;
                                    if let Some(AirReaction::SampledJump { vertical, .. }) =
                                        &mut self.air_reaction
                                    {
                                        vertical.launch_speed = speed;
                                    }
                                    planar *= share;
                                    self.galaxy_walk.loses(share);
                                    self.galaxy_run = None;
                                    self.jump_combo = 0;
                                }
                                planar += steep.slide;
                                takeoff = takeoff.map(|_| planar);
                            }
                            if physics.jump_response.is_some()
                                || (physics.air_jump_response.is_some() && ds_measured)
                            {
                                // The flight keeps the takeoff heading, forwards or backwards.
                                if planar.length_squared() > 1e-6 {
                                    let heading = planar.normalize();
                                    self.facing = if heading.dot(self.facing) < 0.0 {
                                        -heading
                                    } else {
                                        heading
                                    };
                                }
                                self.air_reaction = Some(AirReaction::Jump);
                            }
                            self.n64_jump_ascent = (physics.n64_jump_release
                                || physics.jump_response.is_some())
                                && self.jump_combo <= 2;
                        }
                    }
                    vertical = self.up * jump_speed * self.jump_scale(physics);
                    self.last_jump = self.time;
                    self.grounded = false;
                    self.coyote = 0.0;
                    self.support = None;
                } else if self.wall_timer > 0.0
                    // The walls of `galaxy_wall` have a jump of their own.
                    && physics.galaxy_wall.is_none()
                    && !self.hover_spent
                    && self.hover_target.is_nan()
                    && !self.source_flight(physics)
                {
                    self.long_jump = false;
                    self.air_reaction = None;
                    self.n64_jump_ascent = false;
                    self.ds_triple = false;
                    launched_jump = true;
                    if physics.combo_from_landing {
                        self.jump_combo = 0;
                    }
                    planar = self.wall_normal * physics.wall_jump_horizontal;
                    vertical = self.up
                        * if c.sunshine {
                            SUN_JUMP2
                        } else {
                            physics.wall_jump_speed
                        };
                    self.wall_timer = 0.0;
                }
            }
            if sub == 0 {
                if crouch_pressed {
                    self.start_source_pound(physics);
                }
                if let Some(AirReaction::Pound { hung }) = self.air_reaction {
                    planar = Vec3::ZERO;
                    if hung < POUND_HOVER_CONTROLS {
                        pound_hangs = true;
                        if hung < POUND_RISE_CONTROLS {
                            self.position +=
                                self.up * (POUND_RISE - POUND_RISE_STEP * f32::from(hung));
                        }
                        vertical = -self.up * POUND_FALL_SPEED;
                        self.air_reaction = Some(AirReaction::Pound { hung: hung + 1 });
                    }
                }
            }
            let yoshi_dashing =
                yoshi_source_laws && self.avatar.power == crate::avatar::PowerUp::Dash;
            let mut max_speed = if yoshi_dashing {
                galaxy_yoshi::YOSHI_WALK_SPEED * galaxy_yoshi::YOSHI_DASH_MULT
            } else if self.grounded && crouch {
                4.0
            } else if yoshi_source_laws {
                galaxy_yoshi::YOSHI_WALK_SPEED
            } else {
                physics.run_speed
            };
            let mut acceleration = if self.grounded { 50.0 } else { 17.0 };
            let ground_grip = if self.grounded {
                self.ground_props.grip
            } else {
                1.0
            };
            if self.grounded {
                max_speed *= self.ground_props.slow;
                acceleration *= ground_grip;
                // The source's walk is not pushed by ground wind; a standing Mario is.
                if !physics.n64_walking {
                    planar += self.ground_props.wind * DT;
                }
            }
            if in_water {
                max_speed = SWIM_SPEED;
                acceleration = 20.0;
            }
            if self.diving {
                acceleration = 0.0;
            }
            // FLUDD (Sunshine): the spin button works the equipped nozzle.
            let mut fludd_gravity = None;
            let mut hovering = false;
            let mut dashing = false;
            let own_gun = self.sun_driven.is_some();
            if let Some(fludd) = c.level.fludd.as_ref().filter(|_| c.sunshine && !own_gun) {
                let pressing =
                    action[4] > 0.5 && self.water > 0.0 && !self.diving && !self.sun_dive.locks();
                let settings = fludd.nozzles.get(self.nozzle.as_str());
                if in_water {
                    self.water = (self.water + WATER_REFILL_PER_SECOND * DT).min(fludd.water_max);
                }
                if !pressing {
                    self.rocket_charge = 0.0;
                    self.fludd_active_time = 0.0;
                }
                match self.nozzle.as_str() {
                    // TMario::rocketCheck and checkPumpEnable refuse the hover nozzle in ROCKET_LANDING.
                    "hover"
                        if pressing
                            && !self.hover_spent
                            && !self.grounded
                            && !in_water
                            && settings
                                .and_then(|p| p.max_active_seconds)
                                .is_none_or(|t| self.fludd_active_time < t) =>
                    {
                        // Hover (rocketing() for the hover nozzle): vy = mAccelRate * (target - y), the target being
                        // mHHoverHeight above where it started; forward speed decays by mBrake and is steered by
                        // the stick. The water rate is a gameplay approximation.
                        self.water -= fludd.water_max
                            * settings
                                .and_then(|p| p.drain_fraction_per_second)
                                .unwrap_or(1.0 / HOVER_SECONDS)
                            * DT;
                        self.fludd_active_time += DT;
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
                        if self.rocket_charge
                            >= settings
                                .and_then(|p| p.charge_seconds)
                                .unwrap_or(ROCKET_CHARGE)
                        {
                            self.rocket_charge = 0.0;
                            self.water -= fludd.water_max
                                * settings
                                    .and_then(|p| p.rocket_cost_fraction)
                                    .unwrap_or(ROCKET_COST);
                            vertical = self.up * ROCKET_SPEED;
                            self.grounded = false;
                            self.support = None;
                        }
                    }
                    "turbo" if pressing && self.grounded => {
                        self.rocket_charge += DT;
                        if self.rocket_charge
                            >= settings.and_then(|p| p.charge_seconds).unwrap_or(0.0)
                            && settings
                                .and_then(|p| p.max_active_seconds)
                                .is_none_or(|t| self.fludd_active_time < t)
                        {
                            self.water -= fludd.water_max
                                * settings
                                    .and_then(|p| p.drain_fraction_per_second)
                                    .unwrap_or(1.0 / TURBO_SECONDS)
                                * DT;
                            self.fludd_active_time += DT;
                            dashing = true;
                        }
                    }
                    "spray" if pressing && !in_water => {
                        self.spraying = true;
                        self.water -= fludd.water_max
                            * settings
                                .and_then(|p| p.drain_fraction_per_second)
                                .unwrap_or(0.02)
                            * DT;
                        let direction =
                            self.facing * self.aim_pitch.cos() + self.up * self.aim_pitch.sin();
                        let recoil = settings.map_or(0.0, |p| p.recoil);
                        planar -= self.facing * (direction.dot(self.facing) * recoil * DT);
                        vertical -= self.up
                            * (direction.dot(self.up)
                                * settings.map_or(0.0, |p| p.vertical_recoil)
                                * DT);
                    }
                    _ => {}
                }
                self.water = self.water.max(0.0);
            }
            if !hovering {
                self.end_hover();
            }
            // Slide terrain: no ground friction and only gentle steering while moving.
            let sliding = c.slide && self.grounded && planar.length() > 1.0;
            let sunshine_ground = c.sunshine && self.grounded && !in_water && !sliding;
            let sunshine_swim = c.sunshine && in_water;
            // Galaxy's walk was measured with Mario; Luigi keeps his own traction.
            let coast = self
                .galaxy_air_of(physics)
                .filter(|_| !in_water && !launched_jump && !self.grounded)
                .and_then(|air| {
                    let rise = vertical.dot(self.up);
                    self.galaxy_coasts(
                        c,
                        air,
                        Self::edge_jump(physics, air),
                        rise,
                        sub % half_control == 0,
                    )
                });
            let coasting = coast.is_some();
            if let Some(rise) = coast {
                vertical = self.up * rise;
            }
            let measured_ground = physics.ground_response.filter(|_| {
                (self.grounded || coasting)
                    && !in_water
                    && !sliding
                    && !self.diving
                    && (!matches!(c.level.physics_profile.as_str(), "galaxy" | "mario64_ds")
                        || self.moves_as_measured(physics))
            });
            let can_sample_flight =
                !self.grounded && !in_water && !self.diving && self.pole.is_none();
            let (measured_flight, rebound) = if can_sample_flight && ds_measured {
                match self.air_reaction {
                    Some(AirReaction::Backflip) => (physics.backflip_response, None),
                    Some(AirReaction::Jump | AirReaction::Fall) => {
                        let jump = physics.jump_response.or(physics.air_jump_response);
                        (
                            if self.ds_side_flip {
                                physics.side_flip_response.or(jump)
                            } else {
                                jump
                            },
                            None,
                        )
                    }
                    Some(AirReaction::Rebound(velocity)) => (None, Some(velocity)),
                    Some(
                        AirReaction::SampledJump { .. }
                        | AirReaction::HitWall { .. }
                        | AirReaction::LavaBoost { .. }
                        | AirReaction::N64Burn { .. },
                    ) => (None, None),
                    Some(AirReaction::Bonk { speed, .. }) => (None, Some(self.facing * speed)),
                    Some(AirReaction::Pound { .. }) => (None, Some(Vec3::ZERO)),
                    None if self.long_jump => (physics.long_jump_response, None),
                    None => (None, None),
                }
            } else {
                (None, None)
            };
            let sampled_flight = match self.air_reaction {
                Some(AirReaction::SampledJump { vertical, .. }) if can_sample_flight => {
                    Some(vertical)
                }
                _ => None,
            };
            let running_velocity = physics.running_jump_response.and_then(|settings| {
                if !can_sample_flight
                    || !matches!(
                        self.air_reaction,
                        Some(AirReaction::SampledJump { drive: Some(_), .. })
                    )
                {
                    None
                } else if !launched_running && (sub == 0 || sub == half_control) {
                    // The control's average vertical speed is below zero from here on.
                    let turning_down =
                        vertical.dot(self.up) - 0.5 * CONTROL_DT * gravity.length() <= 0.0;
                    self.update_running_jump(settings, planar, desired, turning_down)
                } else {
                    Some(planar)
                }
            });
            // With one gravity step per control the flight moves after its step, not before.
            let discrete_gravity = physics.discrete_gravity.filter(|_| {
                ds_measured
                    && ds_drive.is_none()
                    && self.avatar.power == crate::avatar::PowerUp::None
                    && !self.riding_yoshi
                    && !self.cloud_form
                    && !c.sunshine
            });
            // The game steps gravity before the move of every frame but the one that takes off.
            let framed_flight = jump_rule.is_some() && sampled_flight.is_some();
            let takes_off = launched_jump && sub == jump_substep;
            let deferred_flight = (lava_flies && !self.grounded)
                || (measured_flight.is_some()
                    || rebound.is_some()
                    || sampled_flight.is_some() && !framed_flight)
                    && discrete_gravity.is_none();
            if measured_ground.is_none() {
                self.ground_brake = None;
                self.ground_drive = None;
                self.galaxy_crawl = Default::default();
            }
            if dive_moves {
                // The dive's own states have settled the level velocity.
            } else if sunshine_ground
                && !self.diving
                && (self.sun_slide.is_some() || self.sunshine_slips(c))
            {
                planar = self.sunshine_slide(c, planar, desired, false);
            } else if sunshine_ground || sunshine_swim {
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
                    } else if forward > target
                        && (mag <= 0.001 || self.floor_normal.dot(self.up) >= SUN_BRAKE_FLOOR)
                    {
                        // doRunning brakes speed above the stick's only on floors this level. The game
                        // subtracts mDecBrake above the target and so oscillates around it; settling at the
                        // target instead keeps the cruising speed steady.
                        forward = (forward - SUN_RUN_BRAKE).max(target);
                    }
                    forward = forward.clamp(0.0, SUN_RUN_CAP);
                }
                planar = direction * forward;
            } else if let Some(velocity) = rebound {
                if sub == 0 {
                    planar = velocity - self.up * velocity.dot(self.up);
                }
            } else if let Some(response) = measured_flight {
                // The control that leaves the floor keeps its takeoff speed (DS).
                if sub == 0 && !(launched_jump && discrete_gravity.is_some()) {
                    let air_wind = if physics.n64_walking && c.has_wind {
                        self.floor_wind(c, self.position, 100.0)
                    } else {
                        Vec3::ZERO
                    };
                    if air_wind != Vec3::ZERO {
                        // `check_horizontal_wind`: adds 1.2 units/frame along `pushAngle`
                        // (0.36 m/s per control), caps horizontal speed at 48 units/frame
                        // (14.4 m/s), caps `forwardVel` projection at 32 units/frame (9.6 m/s),
                        // and skips normal airborne steering.
                        let mut vel = planar + air_wind * CONTROL_DT;
                        let speed = vel.length();
                        if speed > 14.4 {
                            vel *= 14.4 / speed;
                        }
                        let capped = speed.min(9.6);
                        wind_landing_forward = Some(if speed > 1e-6 {
                            vel.dot(self.facing) * (capped / speed)
                        } else {
                            0.0
                        });
                        planar = vel;
                    } else {
                        planar = self.measured_air_velocity(response, planar, desired);
                    }
                }
            } else if let Some(velocity) = running_velocity {
                planar = velocity;
            } else if let Some(motion) =
                turnaround_motion.filter(|_| self.grounded && !in_water && !sliding)
            {
                if sub == 0 {
                    planar = motion.velocity;
                    self.facing = motion.facing;
                }
                self.ground_brake = None;
                self.ground_drive = None;
            } else if let Some(response) = measured_ground {
                // A turned-around stick brakes first and leaves the facing alone (DS).
                let reversing = response.reverse_deceleration.is_some()
                    && planar.length_squared() > 1e-8
                    && desired.length_squared() > 0.001
                    && planar.normalize().dot(desired.normalize()) < -0.75;
                // Measure and update at control boundaries while collision retains its substeps.
                if sub == 0 {
                    let scale = response
                        .top_speed
                        .map_or(1.0, |top| top / physics.run_speed);
                    let keeps = response.crouch_keeps_speed
                        || response
                            .crouch_keeps_run_above
                            .is_some_and(|run| planar.length() >= run);
                    let ground_max = if keeps && crouch {
                        physics.run_speed * self.ground_props.slow * scale
                    } else {
                        max_speed * scale
                    };
                    let crawl = match response.galaxy_crawl_speed {
                        Some(speed)
                            if c.level.physics_profile == "galaxy"
                                && self.avatar.power == crate::avatar::PowerUp::None
                                && !self.riding_yoshi
                                && self.ground_spin_left == 0
                                && !self.landing_hold =>
                        {
                            self.galaxy_crawl.control(
                                crouch,
                                keeps,
                                planar,
                                desired,
                                [response.galaxy_crawl_min_speed.unwrap_or(0.0), speed]
                                    .map(|speed| speed * self.ground_props.slow),
                                self.up,
                            )
                        }
                        _ => {
                            self.galaxy_crawl = Default::default();
                            None
                        }
                    };
                    planar = if let Some(velocity) = crawl {
                        self.ground_brake = None;
                        self.ground_drive = None;
                        velocity
                    } else if let Some(loss) = response.undriven_drag {
                        self.galaxy_run_velocity(
                            response,
                            loss,
                            planar,
                            desired,
                            [crouch && keeps, crouch_before],
                            [ground_max, ground_grip],
                        )
                    } else {
                        self.ground_velocity(response, planar, desired, ground_max, ground_grip)
                    };
                } else if sub == half_control && response.undriven_drag.is_some() {
                    // A landing in the first frame of a control runs on in the second.
                    if let Some(resume) = self.landing_resume.take() {
                        planar = self.galaxy_landed_frame(response, resume, desired, crouch);
                    } else if let Some(run) = self.galaxy_second_frame(response, desired, crouch) {
                        planar = run;
                    } else if let Some(law) = response.turn.and_then(|turn| turn.swing) {
                        planar = self.galaxy_swing.second_frame(law, self.up, planar);
                        if let Some((run, _)) = &mut self.galaxy_run {
                            *run = planar;
                        }
                    }
                }
                let turns = response.galaxy_walk.is_some_and(|walk| walk.turn.is_some());
                if desired.length_squared() > 0.001 && !reversing && !turns {
                    let turning = self.facing.lerp(desired.normalize(), (DT * 14.0).min(1.0));
                    self.facing = (turning - self.up * turning.dot(self.up)).normalize_or_zero();
                }
            } else if hovering {
                if desired.length_squared() > 0.001 {
                    let turning = self.facing.lerp(desired.normalize(), (DT * 14.0).min(1.0));
                    self.facing = (turning - self.up * turning.dot(self.up)).normalize_or_zero();
                }
            } else if desired.length_squared() > 0.001 {
                if sliding || (self.long_jump && physics.long_jump_preserve_speed) {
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
                let traction = if self.avatar.character == crate::avatar::Character::Luigi {
                    0.65
                } else {
                    1.0
                };
                planar *= (1.0 - 12.0 * ground_grip * DT * traction).max(0.0);
            }
            if physics.n64_walking && self.grounded && !in_water && !sliding {
                if sub == 0 {
                    wind_push = None;
                    let wind = self.ground_props.wind;
                    if wind != Vec3::ZERO {
                        // `mario_update_windy_ground`: a standing Mario is pushed 3.2 plus the
                        // frame counter mod 4 units/frame; a moving one by half its speed
                        // (8 units/frame when backing) times the cosine to the wind. The
                        // push moves him but is no speed he carries.
                        let direction = wind.normalize_or_zero();
                        let forward = planar.dot(self.facing);
                        let along = self.facing.dot(direction).abs();
                        let standing =
                            planar.length_squared() < 1e-8 && desired.length_squared() < 1e-6;
                        wind_push = Some(if standing {
                            (direction * ((3.2 + (self.steps % 4) as f32) * 0.3), true)
                        } else if forward > 0.0 {
                            (direction * (0.5 * forward * along), false)
                        } else {
                            (direction * (8.0 * 0.3 * along), false)
                        });
                    }
                }
                if let Some((push, standing)) = wind_push {
                    if standing {
                        planar = push;
                    } else if sub == 0 {
                        planar += push;
                    }
                }
            }
            if let Some(drive) = ds_drive {
                planar = drive.planar;
                self.facing = drive.facing;
                self.long_jump = drive.long_jump;
                self.air_reaction = None;
                if physics.ds_body || physics.n64_body || physics.sun_body {
                    self.ground_pound = drive.pounds;
                }
                if let Some(stage) = drive.stage {
                    self.jump_combo = stage;
                    self.ds_triple = stage == 3;
                }
                if let Some(rise) = drive.vertical.filter(|_| sub == 0) {
                    vertical = self.up * rise;
                }
            }
            if in_water && !c.sunshine {
                planar *= (1.0 - 1.5 * DT).max(0.0);
            }
            if let (true, Some((heading, forward, rise))) = (lava_flies, self.lava_flight()) {
                planar = heading * forward;
                self.facing = heading;
                if sub == 0 {
                    vertical = self.up * rise;
                }
            } else if let Some((heading, forward, rise)) = n64_burn_drive {
                planar = heading * forward;
                self.facing = heading;
                if let Some(vy) = rise.filter(|_| sub == 0) {
                    vertical = self.up * vy;
                }
            } else if let Some(slide_planar) = n64_slope_drive {
                planar = slide_planar;
            }
            let mut pound_holds = false;
            let mut pound_measured = false;
            if self.ground_pound
                && !self.grounded
                && !matches!(self.air_reaction, Some(AirReaction::Pound { .. }))
            {
                let measured = physics
                    .ground_pound_response
                    .filter(|_| c.level.physics_profile == "mario64_ds" && ds_measured);
                if let Some(pound) = measured {
                    pound_measured = true;
                    // The DS pound hops, hangs for a control and then falls faster each control.
                    if sub == 0 {
                        self.pound_index = Some(self.pound_index.map_or(0, |index| index + 1));
                    }
                    let index = self.pound_index.unwrap_or(0);
                    planar = Vec3::ZERO;
                    if index == 0 || index == pound.hop_controls + 1 {
                        if sub == 0 {
                            vertical = Vec3::ZERO;
                        }
                    } else if index <= pound.hop_controls {
                        vertical = self.up * pound.rise_speed;
                        pound_holds = true;
                    } else if index == pound.hop_controls + 2 && sub == 0 {
                        vertical = -self.up * pound.fall_speed;
                    }
                } else if let Some(moves) = physics.galaxy_moves {
                    planar = Vec3::ZERO;
                    pound_holds = true;
                    if let Some(first_fall_frame) = moves.pound_fall_frame {
                        if sub == 0 || sub == half_control {
                            if let Some(frame) = &mut self.galaxy_pound_index {
                                *frame += 1;
                            } else {
                                let next_spin = self.air_spin_index.map(|i| i + 1);
                                let spin = physics.air_spin_response.zip(next_spin);
                                let spin_lift = spin.is_some_and(|(r, i)| i < r.lift_controls);
                                self.galaxy_pound_release = moves
                                    .pound_spin_fall_frame
                                    .filter(|_| spin_lift)
                                    .unwrap_or(first_fall_frame);
                                self.galaxy_pound_index = Some(0);
                                if let Some((response, i)) = spin {
                                    let speed = response.speed(i).unwrap_or(response.release_speed);
                                    let within_frame =
                                        if spin_lift { response.step * 0.25 } else { 0.0 };
                                    vertical = self.up * (speed + within_frame);
                                } else if !matches!(
                                    pre_pound_reaction,
                                    Some(AirReaction::SampledJump { .. })
                                ) {
                                    let scale = if pre_pound_long_jump {
                                        physics.long_jump_gravity_scale
                                    } else {
                                        physics.air_gravity_scale
                                    };
                                    vertical +=
                                        self.up * gravity.dot(self.up) * (CONTROL_DT * 0.5 * scale);
                                }
                                self.air_spin_pending = false;
                                self.air_spin_index = None;
                                self.air_spin_from_long_jump = false;
                                self.airborne_from_jump = false;
                                self.directional_spin = None;
                            }
                        }
                        let frame = self.galaxy_pound_index.unwrap_or(0);
                        if let Some(fall) = frame.checked_sub(self.galaxy_pound_release) {
                            vertical = -self.up * galaxy_pound_fall_speed(fall);
                        } else if frame != 0 {
                            vertical = Vec3::ZERO;
                        }
                    } else {
                        if sub == 0 {
                            self.galaxy_pound_index =
                                Some(self.galaxy_pound_index.map_or(0, |index| index + 1));
                        }
                        let index = self.galaxy_pound_index.unwrap_or(0);
                        vertical = if index == 0 {
                            -self.up * moves.pound_press_speed
                        } else if index <= moves.pound_hang_controls {
                            Vec3::ZERO
                        } else {
                            let step = (index - moves.pound_hang_controls - 1) as usize;
                            -self.up * moves.pound_fall[step.min(moves.pound_fall.len() - 1)]
                        };
                    }
                } else {
                    vertical = -self.up * 24.0;
                }
            } else if !self.ground_pound {
                self.pound_index = None;
                self.galaxy_pound_index = None;
            }
            let rising_speed = vertical.dot(self.up);
            if self.ground_pound || rising_speed <= 0.0 {
                self.n64_jump_ascent = false;
            }
            if sub == 0 {
                // The reference moves for one control before cutting vertical speed.
                release_after_control =
                    self.n64_jump_ascent && !self.jump_held && rising_speed > 6.0;
            }
            let mut gscale = if self.n64_jump_ascent && release_after_control {
                0.0
            } else if !self.n64_jump_ascent
                && !self.jump_held
                && rising_speed > 0.0
                && !self.backflip_hold
            {
                1.65
            } else {
                1.0
            };
            if self.long_jump && (physics.long_jump_gravity_scale != 1.0 || deferred_flight) {
                gscale = physics.long_jump_gravity_scale;
            } else if deferred_flight && !(self.n64_jump_ascent && release_after_control) {
                gscale = 1.0;
            }
            if !self.long_jump {
                gscale *= physics.air_gravity_scale;
            }
            if launched_jump || self.grounded {
                self.jump_let_go = false;
                self.jump_cuts = false;
            }
            if let Some(response) = sampled_flight {
                // The measured input transition arrives between the two 60 Hz samples.
                let held = if sub < half_control {
                    previous_jump_held
                } else {
                    self.jump_held
                };
                let held = if jump_rule.is_some() {
                    // Letting go counts from the frame after the one that sees it, for the rest
                    // of the rise and whatever he presses later.
                    let rises = !self.jump_let_go;
                    self.jump_cuts = !rises;
                    self.jump_let_go |= sub % half_control == 0 && !launched_jump && !held;
                    rises
                } else {
                    held
                };
                gscale = response.gravity_scale
                    * if !held && rising_speed > 0.0 {
                        response.release_multiplier
                    } else {
                        1.0
                    };
            }
            if let Some(scale) = self.sunshine_dive_gravity() {
                gscale = scale;
            }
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
            let mut swim_jumped = false;
            if let (true, Some(surface)) = (c.sunshine, water_surface) {
                // doSwimming: swim gravity, then buoyancy that grows with depth up to mFloatHeight, then the
                // vertical brake, then the jump gravity that fallProcess adds. Holding jump swims up, crouching sinks.
                let feet = self.position.dot(self.up) - body_radius;
                let still = desired.length_squared() < 1e-6;
                let buoyancy = if still {
                    SUN_SWIM_WAIT_BUOYANCY
                } else {
                    SUN_SWIM_MOVE_BUOYANCY
                };
                let mut vy = vertical.dot(self.up) - SUN_SWIM_GRAVITY;
                vy += ((surface - feet) / SUN_SWIM_FLOAT).clamp(0.0, 1.0) * buoyancy * SUN_UNIT;
                if c.sunshine_swim && sub == 0 && jump && !previous_jump_held {
                    // `TMario::checkSwimJump` / `swimPaddleStart` / `swimUp` (`MarioSwim.cpp:95-125, 191-282`)
                    // `mPaddleSpeedUp = 0.3`, `mPaddleJumpUp = 1.0`, `mFloatUp = 2.0`.
                    let depth = surface - feet;
                    if depth <= SUN_SWIM_FLOAT + 0.15 && still {
                        // Surface jump out of water (`MARIO_STATUS_JUMP`): leaves swimming state
                        // so `swimMain`'s surface clamp does not zero the upward launch.
                        swim_jumped = true;
                        self.position +=
                            self.up * (surface + 0.05 - self.position.dot(self.up)).max(0.0);
                        vy = 12.0;
                    } else if still {
                        // `swimUp`: `mVel.y += mFloatUp` (2.0 u/frame * 30 * 0.01 = 0.6 m/s)
                        vy += 2.0 * 30.0 * 0.01;
                    } else {
                        // `swimPaddleStart`: forward stroke boost + upward lift
                        let dir = desired.normalize_or(self.facing);
                        planar += dir * (0.3 * 30.0 * 0.01);
                        vy += 1.0 * 30.0 * 0.01;
                    }
                } else if self.jump_held {
                    vy += SUN_SWIM_UP;
                }
                if crouch {
                    vy -= SUN_SWIM_SINK;
                }
                vy = if swim_jumped {
                    vy
                } else {
                    vy * SUN_SWIM_VERTICAL_BRAKE - SUN_JUMP_GRAVITY
                };
                vertical = self.up * vy;
                gscale = 0.0;
            }
            if coasting {
                gscale = 0.0;
            }
            if sub == half_control {
                self.galaxy_swing.stick = desired.normalize_or_zero();
            }
            if let Some(air) = physics.galaxy_air.filter(|_| self.cloud_form) {
                if !self.grounded && !in_water && vertical.dot(self.up) <= 0.0 {
                    gscale *= air.cloud_fall;
                }
            } else if self.cloud_form {
                let cloud = c.level.cloud.unwrap_or_default();
                if !self.grounded && !in_water && vertical.dot(self.up) <= 0.0 {
                    gscale = cloud
                        .fall_gravity_scale
                        .unwrap_or(gscale * cloud.gravity_scale);
                } else {
                    gscale *= cloud.gravity_scale;
                }
            }
            if c.sunshine
                && !self.grounded
                && self.wall_timer > 0.0
                && !self.hover_spent
                && vertical.dot(self.up) <= 0.0
                && !in_water
                && !hovering
                && !self.diving
                && !self.sun_dive.locks()
            {
                self.wall_sliding = true;
                self.wall_slide_time += DT;
                let ticks = self.wall_slide_time / DT;
                vertical = self.up
                    * if ticks < 10.0 {
                        0.0
                    } else {
                        -(ticks + 10.0).min(60.0) * 0.5 * SUN_UNIT
                    };
                gscale = 0.0;
            } else {
                self.wall_sliding = false;
                self.wall_slide_time = 0.0;
            }
            if self.riding_yoshi && !measured_yoshi {
                if self.grounded {
                    self.yoshi_flutter_used = false;
                    self.yoshi_flutter_left = 0.0;
                } else if self.jump_held
                    && self.velocity.dot(self.up) <= 0.0
                    && !self.yoshi_flutter_used
                {
                    self.yoshi_flutter_used = true;
                    self.yoshi_flutter_left = c.level.yoshi.unwrap_or_default().flutter_seconds;
                }
                if self.yoshi_flutter_left > 0.0 {
                    if self.jump_held {
                        vertical = self.up * c.level.yoshi.unwrap_or_default().flutter_speed;
                        gscale = 0.0;
                    } else {
                        self.yoshi_flutter_left = 0.0;
                    }
                    self.yoshi_flutter_left = (self.yoshi_flutter_left - DT).max(0.0);
                }
            }
            let mut gravity_dt = DT;
            if let Some(rule) = discrete_gravity.filter(|_| {
                !self.grounded
                    && !in_water
                    && !hovering
                    && (!self.ground_pound || pound_measured)
                    && !self.diving
            }) {
                // One step per control, before the move: the launch control takes the full
                // step, and so does a fall; a rise takes the held or the released step.
                gravity_dt = CONTROL_DT;
                gscale = if sub != 0 {
                    0.0
                } else if self.long_jump {
                    physics.long_jump_gravity_scale
                } else if launched_jump || rising_speed <= 0.0 {
                    1.0
                } else if self.jump_held || self.ds_triple {
                    rule.held_rising
                } else {
                    rule.released_rising
                };
            }
            if pound_holds {
                gscale = 0.0;
            }
            if let Some(response) = physics.air_spin_response {
                if self.grounded {
                    self.air_spin_done = false;
                    self.air_spin_refused = 0;
                    self.air_spin_late = false;
                    self.air_spin_halves = false;
                    self.air_spin_index = None;
                    self.air_spin_pending = false;
                    self.air_spin_from_long_jump = false;
                    self.airborne_from_jump = false;
                    self.directional_spin = None;
                } else if sub == 0 {
                    let starts = spin_edge
                        && (!self.air_spin_done || cloud_charges)
                        && self.air_spin_measured(c, physics)
                        && !in_water
                        && self.pole.is_none()
                        && !self.ground_pound
                        && !(shaken && !flying);
                    if starts && shaken {
                        self.galaxy_coast = None;
                        self.ask_air_spin(response, true);
                    }
                    if self.air_spin_pending {
                        // The press control fell as usual; the lift starts on this one.
                        self.air_spin_pending = false;
                        self.air_spin_index = Some(0);
                        self.air_spin_from_long_jump =
                            self.long_jump && response.long_jump_drive.is_some();
                        if self.air_spin_from_long_jump || physics.galaxy_air.is_some() {
                            self.long_jump = false;
                            self.launch_lag = 0.0;
                        }
                    } else if std::mem::take(&mut self.air_spin_late) {
                        // This control still has a frame of the first one of the lift.
                        self.air_spin_halves = true;
                    } else if let Some(index) = self.air_spin_index {
                        if response.speed(index + 1).is_some() {
                            self.air_spin_index = Some(index + 1);
                        } else {
                            // Gravity takes over from the measured release speed.
                            self.air_spin_index = None;
                            vertical = self.up * response.release_speed;
                            if self.air_spin_halves {
                                vertical += gravity * gscale * (0.5 * CONTROL_DT);
                            }
                        }
                    }
                    if starts && !shaken {
                        self.ask_air_spin(response, !coasting);
                    }
                } else if sub == half_control
                    && late_spin
                    && (!self.air_spin_done || cloud_charges)
                    && self.air_spin_measured(c, physics)
                    && !in_water
                    && self.pole.is_none()
                    && !self.ground_pound
                {
                    self.galaxy_coast = None;
                    self.ask_air_spin(response, false);
                    self.air_spin_index = Some(0);
                    self.air_spin_late = true;
                    self.air_spin_from_long_jump =
                        self.long_jump && response.long_jump_drive.is_some();
                    if self.air_spin_from_long_jump || physics.galaxy_air.is_some() {
                        self.long_jump = false;
                        self.launch_lag = 0.0;
                    }
                }
                if let Some(speed) = self.air_spin_index.and_then(|index| response.speed(index)) {
                    let next = self
                        .air_spin_index
                        .filter(|_| self.air_spin_halves)
                        .map(|index| response.speed(index + 1).unwrap_or(response.release_speed));
                    vertical = self.up * next.map_or(speed, |next| 0.5 * (speed + next));
                    gscale = 0.0;
                }
                if let Some(drive) = response
                    .long_jump_drive
                    .filter(|_| self.air_spin_from_long_jump)
                {
                    if sub == 0 {
                        let carried = self.velocity - self.up * self.velocity.dot(self.up);
                        if drive.measured_directions
                            && self.air_spin_index == Some(0)
                            && self.directional_spin.is_none()
                        {
                            self.directional_spin = Some(galaxy_spin::DirectionalSpin::new(
                                carried.normalize_or(self.facing),
                            ));
                        }
                        if let Some((motion, vertical_speed)) = self
                            .directional_spin
                            .as_mut()
                            .and_then(|spin| spin.advance(self.up, desired, carried))
                        {
                            long_spin_planar = motion;
                            directional_spin_y = Some(vertical_speed);
                        } else {
                            long_spin_planar = match self.air_spin_index {
                                Some(0) => carried.normalize_or(self.facing) * drive.initial_speed,
                                Some(index) if index < response.lift_controls => (carried
                                    + desired * drive.acceleration_per_control)
                                    .clamp_length_max(drive.max_speed),
                                Some(index) if index == response.lift_controls => carried,
                                Some(_) => carried + desired * drive.tail_acceleration_per_control,
                                None => carried * drive.coast_multiplier,
                            };
                        }
                    }
                    planar = long_spin_planar;
                    if let Some(lift) = directional_spin_y {
                        vertical = self.up * lift;
                        gscale = 0.0;
                    }
                } else if let Some(drive) = response
                    .jump_spin_drive
                    .filter(|_| !self.air_spin_from_long_jump && self.air_spin_done)
                {
                    if sub == 0 {
                        let carried = self.velocity - self.up * self.velocity.dot(self.up);
                        long_spin_planar = match self.air_spin_index {
                            Some(0) => {
                                let mag = carried.length().min(drive.initial_speed);
                                carried.normalize_or(self.facing) * mag
                            }
                            Some(index) if index < response.lift_controls => (carried
                                + desired * drive.acceleration_per_control)
                                .clamp_length_max(drive.max_speed),
                            Some(_) => (carried + desired * drive.tail_acceleration_per_control)
                                .clamp_length_max(drive.max_speed),
                            None => {
                                (carried * drive.coast_multiplier).clamp_length_max(drive.max_speed)
                            }
                        };
                    }
                    planar = long_spin_planar;
                }
            }
            if self.grounded {
                self.airborne_from_jump = false;
            } else if vertical.dot(self.up) > 2.0 && self.head_run.is_none() {
                self.airborne_from_jump = true;
            }
            if let Some(cap) = physics.air_fall_max_speed {
                if !self.grounded
                    && !self.airborne_from_jump
                    && !self.long_jump
                    && self.air_spin_index.is_none()
                    && !self.air_spin_done
                    && vertical.dot(self.up) < -1.0
                {
                    planar = planar.clamp_length_max(cap);
                }
            }
            if let Some(moves) = physics.galaxy_moves {
                let frames = physics.galaxy_air.is_some_and(|a| a.frame_law.is_some());
                if self.backflip_hold && !frames && !self.grounded && sub == 0 {
                    // The backflip keeps its backward speed, then loses a share of it every control.
                    self.backflip_air += 1;
                    if self.backflip_air > moves.backflip_hold {
                        planar *= moves.backflip_decay;
                    }
                }
            }
            if let Some(moves) = physics
                .galaxy_moves
                .filter(|_| physics.galaxy_air.is_none())
            {
                if self.long_jump
                    && !self.grounded
                    && sub == 0
                    && self.launch_lag == 0.0
                    && desired.length_squared() > 0.25
                {
                    // With the stick held a long jump speeds up on the way up and slows on the way down.
                    let gain = if vertical.dot(self.up) > 0.0 {
                        moves.long_jump_rise_gain
                    } else {
                        -moves.long_jump_fall_loss
                    };
                    planar += planar.normalize_or_zero() * gain;
                }
            }
            if self.grounded || coasting || self.head_run.is_some() {
                self.galaxy_lean = None;
                self.galaxy_spun = false;
                self.galaxy_flight = None;
            } else if let Some(air) = self.galaxy_air_of(physics).filter(|air| {
                !launched_jump
                    && !in_water
                    && !self.ground_pound
                    && (!self.backflip_hold || air.frame_law.is_some())
                    && (!self.riding_yoshi || self.yoshi_table(c).is_some())
                    && self.launch_lag == 0.0
                    && self.pole.is_none()
                    && self.launcher.is_none()
                    && self.galaxy_burn.is_none()
                    && matches!(
                        self.avatar.power,
                        crate::avatar::PowerUp::None | crate::avatar::PowerUp::Cloud
                    )
            }) {
                if self.galaxy_coast.take().is_some() && !self.airborne_from_jump {
                    // The run is over: he starts to fall with what is left of it.
                    carried_planar *= air.frame_law.map_or(air.fall_entry, |law| law.drop_share);
                    vertical = Vec3::ZERO;
                }
                planar = if sub == 0 || sub == half_control {
                    let lift = physics.air_spin_response.map_or(0, |r| r.lift_controls);
                    let flight = self.yoshi_flight.filter(|_| self.yoshi_table(c).is_some());
                    let rise = flight.map_or(rising_speed, |flight| flight.rose());
                    let planar = carried_planar;
                    // The stick does nothing right after gravity turned.
                    let desired = if self.gravity_turn.left > 0 {
                        Vec3::ZERO
                    } else {
                        desired
                    };
                    match air.frame_law {
                        Some(law) => {
                            let moved =
                                self.galaxy_frame_flight(c, air, law, planar, desired, rise, lift);
                            let lift = moved.dot(self.up);
                            vertical += self.up * lift;
                            moved - self.up * lift
                        }
                        None => self.galaxy_flight(c, air, planar, desired, rise, lift),
                    }
                } else {
                    carried_planar
                };
            } else if !turn_hangs {
                self.galaxy_flight = None;
            }
            if let Some(level) = takeoff.filter(|_| !self.grounded) {
                // Nothing but the run moves him before the next frame of the flight.
                planar = level;
            }
            self.ability_motion(
                &action,
                desired,
                yoshi_source_laws,
                physics.galaxy_powers && c.level.physics_profile == "galaxy",
                &mut planar,
                &mut vertical,
                &mut gscale,
            );
            self.thrown_motion(desired, &mut planar, &mut gscale);
            if let Some(rise) = yoshi_rise.filter(|_| self.yoshi_flight.is_some()) {
                vertical = self.up * rise;
                gscale = 0.0;
            }
            if let Some(drive) = galaxy_fire_drive.filter(|_| self.galaxy_burn.is_some()) {
                planar = drive.planar;
                self.facing = drive.facing;
                if !self.grounded {
                    if let Some(rise) = drive.rise {
                        vertical = self.up * rise;
                        gscale = 0.0;
                    }
                } else {
                    vertical = Vec3::ZERO;
                }
            }
            if sub % half_control == 0 && self.foot_rules.is_some_and(|foot| foot.hang) {
                let rise = vertical.dot(self.up);
                let edge = hang_jump_edge && sub == 0;
                hang_motion = self.galaxy_hang_frame(c, desired, rise, edge, in_water);
            }
            if let Some(motion) = hang_motion {
                match motion {
                    galaxy_hang::Motion::Held | galaxy_hang::Motion::Climbed => {
                        planar = Vec3::ZERO;
                        vertical = Vec3::ZERO;
                        gscale = 0.0;
                        flight_gravity = Vec3::ZERO;
                    }
                    galaxy_hang::Motion::Climbing(vel) => {
                        planar = vel - self.up * vel.dot(self.up);
                        vertical = Vec3::ZERO;
                        gscale = 0.0;
                        flight_gravity = Vec3::ZERO;
                    }
                    galaxy_hang::Motion::SlipUp(vel) => {
                        planar = vel - self.up * vel.dot(self.up);
                        vertical = self.up * vel.dot(self.up);
                        gscale = 0.0;
                        flight_gravity = Vec3::ZERO;
                    }
                    galaxy_hang::Motion::Drop => {
                        planar = Vec3::ZERO;
                        vertical = Vec3::ZERO;
                    }
                }
            }
            if let Some(rule) = wall_rule.filter(|_| {
                !in_water
                    && self.pole.is_none()
                    && self.launcher.is_none()
                    && !self.diving
                    && hang_motion.is_none()
            }) {
                if sub == 0 && spin || sub == half_control && late_spin {
                    self.galaxy_wall_spin(rule);
                }
                if sub % half_control == 0 {
                    // The game reads the buttons one frame after they go down.
                    let pressed = jump && sub == half_control;
                    let rise = vertical.dot(self.up);
                    let shock = physics
                        .galaxy_shock
                        .and_then(|shock| self.galaxy_shock_frame(shock));
                    let blow = || {
                        let rule = physics.galaxy_blow?;
                        let law = self.galaxy_air_of(physics).and_then(|air| air.frame_law);
                        self.galaxy_blow_step(rule, law, desired)
                    };
                    wall_motion = shock.or_else(blow).or_else(|| {
                        self.galaxy_wall_frame(c, rule, desired, (rise, planar), pressed)
                    });
                    if let Some(motion) = wall_motion {
                        self.galaxy_leaves_flight(rule, motion, gravity.length());
                    }
                }
                if let Some(motion) = wall_motion {
                    let (galaxy_wall::Motion::Held(velocity)
                    | galaxy_wall::Motion::Jump(velocity)
                    | galaxy_wall::Motion::Punch(velocity)
                    | galaxy_wall::Motion::Down(velocity)
                    | galaxy_wall::Motion::Stomp(velocity)
                    | galaxy_wall::Motion::Thrown(velocity)) = motion;
                    planar = velocity - self.up * velocity.dot(self.up);
                    if !matches!(motion, galaxy_wall::Motion::Down(_)) {
                        vertical = self.up * velocity.dot(self.up);
                        gscale = 0.0;
                        flight_gravity = Vec3::ZERO;
                    }
                }
            }
            if framed_flight && (sub % half_control == 0 || takes_off) {
                vertical *= self.roof_cuts(c, vertical);
                if let Some((share, stops)) = self.turned_fall(c, body_radius) {
                    gscale *= share;
                    if stops {
                        vertical = Vec3::ZERO;
                    }
                }
            }
            self.velocity = planar + vertical;
            if walked_off || pound_hangs || turn_hangs || ledge_grabbed {
                // The source skips the rest of the ground step; gravity starts in the air.
                // A hanging ground pound takes no air step at all, and a ledge grab
                // ends the one it happens on.
                gscale = 0.0;
            }
            if ledge_grabbed {
                self.velocity = Vec3::ZERO;
                flight_gravity = Vec3::ZERO;
            }
            // In the air the ported movement brings its own gravity. Once he lands partway through a
            // control, the level's gravity holds him on the floor for the rest of it.
            if !self.grounded && ds_drive.is_some_and(|drive| drive.vertical.is_some()) {
                gscale = 0.0;
            }
            // So does the lava's flight or N64 airborne burn.
            if !self.grounded && (lava_flies || n64_burn_drive.is_some_and(|(_, _, r)| r.is_some()))
            {
                gscale = 0.0;
            }
            if framed_flight {
                gravity_dt = if sub % half_control == 0 && !takes_off {
                    half_control as f32 * DT
                } else {
                    0.0
                };
            }
            let mut gravity_step = gravity * gravity_dt * gscale;
            // Not leaving the floor; resolving a contact leaves rounding either way.
            let stays_down = vertical.dot(self.up) <= 1e-4;
            // `TMario::walkProcess` moves a Mario on the ground by the level speed times the
            // upward part of the floor normal and takes the height from the floor; gravity
            // only presses him into it, whether he runs or stands. So does the DS game.
            let ds_ground = ds_drive.filter(|drive| drive.vertical.is_none() && !in_water);
            let n64_slope_ground = physics.n64_slope_sliding && self.grounded && !in_water;
            let foot_walks = self.foot_rules.is_some() && self.grounded && stays_down;
            if self.pound_rest.is_some() && foot_walks {
                // Not even a steep floor moves him.
                self.velocity = Vec3::ZERO;
                self.slope = Default::default();
                gravity_step = Vec3::ZERO;
            } else if let Some(foot) = self.foot_rules.filter(|_| foot_walks) {
                let heading = planar.normalize_or_zero();
                let heading = self.galaxy_walk.turn.leaned(self.up, heading);
                let along = heading - self.floor_normal * heading.dot(self.floor_normal)
                    + self.cross_slope_drift(foot, heading).unwrap_or(Vec3::ZERO);
                self.velocity = along.normalize_or_zero() * planar.length();
                gravity_step = Vec3::ZERO;
                if let Some(rule) = foot.slope {
                    let moves = if sub % half_control == 0 {
                        let shove = physics
                            .galaxy_wall
                            .and_then(|wall| self.steep_shove(c, wall));
                        self.slope_frame(rule, planar, self.velocity, desired, shove)
                    } else {
                        self.slope.holds()
                    };
                    if moves.is_none() && self.galaxy_run.is_some() {
                        self.slope.tilts(planar, self.velocity);
                    }
                    self.velocity = moves.unwrap_or(self.velocity);
                }
                if sub % half_control == 0 {
                    self.roof_stops(c, half_control as f32 * DT);
                }
            } else if let Some(floor) = walking_floor.filter(|_| {
                (sunshine_ground || ds_ground.is_some() || n64_slope_ground)
                    && self.grounded
                    && stays_down
            }) {
                self.velocity = planar * floor.dot(self.up) - self.up * planar.dot(floor);
                gravity_step = -floor * gravity_step.length();
            } else if physics.galaxy_floor_stick
                && self.grounded
                && !in_water
                && stays_down
                && self.floor_normal.dot(self.up) > 0.55
            {
                // SMG1/SMG2 grounded slope adhesion: gravity presses Mario into the floor normal
                // rather than inducing artificial downhill sliding on rotating prisms and curved planets.
                gravity_step = -self.floor_normal * gravity_step.length();
            }
            if deferred_flight {
                // Move at the previous control's vertical velocity, with normal collision substeps.
                flight_gravity += gravity_step;
            } else {
                flight_gravity = Vec3::ZERO;
                self.velocity += gravity_step;
            }
            let fall_limit = self.fall_limit(physics);
            self.velocity = self.velocity.clamp_length_max(fall_limit.max(65.0));
            let falling = self.velocity.dot(self.up);
            if falling < -fall_limit && galaxy_fire_drive.is_none() {
                self.velocity -= self.up * (falling + fall_limit);
            }
            if let Some(v) = pole_velocity {
                self.velocity = v;
            }
            if c.sunshine {
                let down = self.velocity.dot(self.up);
                if down < -SUN_FALL_MAX {
                    self.velocity -= self.up * (down + SUN_FALL_MAX);
                }
            }
            let head_push = self.head_frame(c, sub % half_control == 0, launched_jump);
            if sub % half_control == 0
                && !self.grounded
                && self.galaxy_flight.is_some()
                && self.foot_rules.is_some_and(|foot| foot.stance.is_some())
            {
                slid_speed = self.slide_past(c);
            }
            head_pushes += head_push;
            // The game's own collision moves him whole at the end of the control. The framework's then finds only
            // what hurts him where he stands.
            let own_body = physics.ds_body || physics.n64_body || physics.sun_body;
            let ds_parked = (own_body && ds_drive.is_some()).then(|| {
                if physics.sun_body {
                    self.sun_body_step(c, whole_action, sub);
                    if self.has_sms_enemies() && !self.terminated {
                        self.advance_sms_enemies(c);
                        sun_enemies_stepped = true;
                    }
                } else if sub + 1 == SUBSTEPS {
                    if physics.n64_body {
                        self.n64_body_step(c, physics, &action, n64_ride);
                    } else {
                        self.ds_body_step(c, ds_ride);
                    }
                }
                self.ds_park()
            });
            let previous_position = self.position;
            let approach_velocity = self.velocity;
            let incoming = self.velocity.dot(self.up);
            let hang_holds = matches!(
                hang_motion,
                Some(galaxy_hang::Motion::Held | galaxy_hang::Motion::Climbed)
            );
            if walked_off || pound_hangs || turn_hangs || ledge_grabbed || hang_holds {
            } else if flight_landed {
                // perform_air_step ends at the quarter step that lands.
                self.position += self.up * (incoming * DT);
            } else {
                let delta = self.velocity * DT;
                let disp = delta.length();
                let horiz_disp = (delta - self.up * delta.dot(self.up)).length();
                // A Galaxy pound falls more than his own size in a substep. `galaxy_foot` looks for
                // the floor along his whole way.
                let plunges = self.fall_limit(physics) > physics.terminal_speed
                    && self.foot_rules.is_none()
                    && disp > body_radius * 0.9;
                if horiz_disp > body_radius * 0.55 || plunges {
                    let hit_dist = self.ray_distance(c, self.position, delta, disp + body_radius);
                    if hit_dist < disp + body_radius {
                        // The pound sinks a little into the floor it is to land on.
                        let sink = if plunges { 0.05 } else { 0.0 };
                        let stop = (hit_dist - body_radius + sink).max(0.0);
                        self.position += delta.normalize_or_zero() * stop;
                    } else {
                        self.position += delta;
                    }
                } else {
                    self.position += delta;
                }
            }
            if let (true, Some(surface)) = (c.sunshine && !swim_jumped, water_surface) {
                // swimMain: the feet are held at least mFloatHeight below the surface.
                let limit = surface - SUN_SWIM_FLOAT + body_radius;
                let height = self.position.dot(self.up);
                if height > limit {
                    self.position -= self.up * (height - limit);
                    if self.velocity.dot(self.up) > 0.0 {
                        self.velocity -= self.up * self.velocity.dot(self.up);
                    }
                }
            }
            c.bvh.follow(
                self.near.get_or_insert_with(Default::default),
                Aabb::sphere(self.position, NEAR_REACH),
                NEAR_MARGIN,
            );
            // The source tests walls before it looks for the floor.
            let source_walk = physics.n64_walking
                && turnaround_motion.is_some()
                && !self.n64_turnaround.on_ledge()
                && self.grounded
                && !in_water;
            let source_air = !walked_off && !pound_hangs && self.source_flight(physics);
            if source_walk || source_air {
                let tests = if source_walk {
                    GROUND_WALL_TESTS
                } else {
                    AIR_WALL_TESTS
                };
                let platform_time = (self.time + DT) * c.time_scale;
                let first = self.source_walls(c, tests[0].0, tests[0].1, platform_time);
                let before_second = self.position;
                let second = self.source_walls(c, tests[1].0, tests[1].1, platform_time);
                // The walk keeps the upper wall; a flight the upper one, then the lower.
                // A flight that grabs ledges never bonks on the lower wall alone: it
                // looks for a ledge above it.
                let grabbing = source_air && self.grabs_ledges();
                let wall = if source_walk {
                    second
                } else if grabbing {
                    first
                } else {
                    first.or(second)
                };
                if let Some(lower) = second.filter(|_| grabbing && first.is_none()) {
                    let push = self.position - before_second;
                    ledge_grabbed = self.grab_ledge(c, lower.normal, push);
                }
                for contact in [first, second].into_iter().flatten() {
                    if contact.lethal {
                        self.terminated = true;
                    }
                    if contact.burning && self.lava_boosts(c) {
                        if source_air {
                            self.lava_wall = Some(contact.normal);
                        }
                    } else if contact.damage {
                        self.damage(contact.normal);
                    }
                }
                if source_walk {
                    // `perform_ground_step` reports the wall of its last quarter only.
                    walk_wall = None;
                }
                if let Some(contact) = wall {
                    self.wall_normal = contact.normal;
                    self.wall_timer = WALL_CONTACT_GRACE;
                    if physics.ds_motion {
                        self.ds_touch = Some(contact.normal);
                    }
                    let into = self.facing.dot(contact.normal);
                    if source_walk && into.abs() > GROUND_HEAD_ON {
                        walk_wall = Some(contact.normal);
                    } else if source_air && into < -AIR_HEAD_ON {
                        flight_wall = Some(contact.normal);
                    }
                }
            }
            // The source's walk looks for the floor under Mario's centre at every
            // quarter step: it stays on a floor a short way down and falls past a ledge.
            if physics.n64_walking && turnaround_motion.is_some() && self.grounded && !in_water {
                let reach = body_radius + STEP_DOWN + 2.0 * COLLISION_SKIN;
                let floor = self.source_floor_distance(c, self.position, reach);
                if floor >= reach {
                    self.position += self.up * (previous_position - self.position).dot(self.up);
                    self.velocity -= self.up * self.velocity.dot(self.up);
                    self.grounded = false;
                    self.coyote = 0.0;
                    // A knockback that slides off a ledge stays one in the air.
                    self.air_reaction = Some(match self.n64_turnaround {
                        n64_turnaround::Turnaround::Knockback { speed, .. } => AirReaction::Bonk {
                            speed: KNOCKBACK_BACK.copysign(speed),
                            kicks: 0,
                            knocked: true,
                        },
                        _ => AirReaction::Fall,
                    });
                    self.n64_turnaround = Default::default();
                    self.n64_jump_ascent = false;
                    // A freefall's landing gives a double jump, as a single jump's does.
                    self.jump_combo = 1;
                    turnaround_motion = None;
                    walked_off = true;
                } else if floor > body_radius + 2.0 * COLLISION_SKIN {
                    // Only a floor that dropped pulls the character down; a sphere
                    // climbing a low step also has the old floor below its centre.
                    let before = self.source_floor_distance(c, previous_position, reach);
                    let moved = previous_position - self.position;
                    let drop = moved.dot(self.up) + floor - before;
                    let travel = (moved - self.up * moved.dot(self.up)).length();
                    if before < reach && drop > STEP_DROP + STEP_SLOPE * travel {
                        self.stepped_from = Some(StepEdge {
                            height: previous_position.dot(self.up) - before,
                            touching: false,
                            fresh: true,
                        });
                        // Into the contact skin, so this floor holds the walk at once.
                        self.position -= self.up * (floor - body_radius + COLLISION_SKIN);
                    }
                }
            }
            // The source's walk stands on the floor under its centre and meets walls
            // only through its wall tests.
            self.walk_floor = None;
            if walked_off {
                // The control that leaves the floor keeps its height and meets no edge.
                self.walk_floor = Some(WalkFloor {
                    height: self.position.dot(self.up) - body_radius,
                    walking: true,
                    left: true,
                });
            } else if physics.n64_walking
                && !self.n64_turnaround.on_ledge()
                && self.grounded
                && !in_water
            {
                let reach = body_radius + 2.0 * COLLISION_SKIN;
                let floor = self.source_floor_distance(c, self.position, reach);
                if floor < reach {
                    self.walk_floor = Some(WalkFloor {
                        height: self.position.dot(self.up) - floor,
                        walking: turnaround_motion.is_some(),
                        left: false,
                    });
                }
            }
            let supported_before_collision = self.grounded;
            let floor_props = self.ground_props;
            self.grounded = false;
            self.support = None;
            self.ground_velocity = Vec3::ZERO;
            self.ground_props = SurfaceProps::default();
            if self.avatar.power == crate::avatar::PowerUp::Ice {
                if let Some(surface) = c.water_surface_with(
                    self.position - Vec3::Y * (body_radius + 0.1),
                    &self.signals,
                ) {
                    if previous_position.y - body_radius >= surface - 0.05
                        && self.position.y - body_radius < surface
                        && self.velocity.y <= 0.0
                    {
                        self.position.y = surface + body_radius;
                        self.velocity.y = 0.0;
                        self.grounded = true;
                        self.ground_props.grip = 0.12;
                    }
                }
            }
            if c.level.physics_profile == "mario64_ds"
                || c.sunshine
                || self.avatar.power != crate::avatar::PowerUp::None
                || self.avatar.metal()
            {
                self.ability_breakables(c);
            }
            // The source lands on exact contact at any quarter step, as a fall from a
            // ledge a whole number of quarter steps high does.
            let touchdown_probe = deferred_flight
                && !self.grounded
                && incoming < 0.0
                && (sub + 1 == SUBSTEPS || physics.n64_walking);
            if touchdown_probe {
                // A flight can return to its takeoff height exactly, within the contact skin.
                self.position -= self.up * (2.0 * COLLISION_SKIN);
            }
            let feet = self.position - self.up * body_radius;
            for cloud in &mut self.cloud_platforms {
                cloud.follow_launch(feet);
            }
            if sub % half_control == 0 {
                self.cloud_group_cooldown = self.cloud_group_cooldown.saturating_sub(1);
                let up = self.up;
                let cloud_wind = c.level.cloud.and_then(|cfg| cfg.wind);
                let rider_idx = supported_before_collision
                    .then_some(self.on_cloud)
                    .flatten();
                let mut carry = Vec3::ZERO;
                for (i, cloud) in self.cloud_platforms.iter_mut().enumerate() {
                    if let Some(src) = &mut cloud.source {
                        let riding = rider_idx == Some(i);
                        let delta = src.step_frame(
                            feet,
                            up,
                            supported_before_collision,
                            riding,
                            cloud_wind,
                        );
                        src.sync_cloud_box(cloud.rotation, &mut cloud.position, &mut cloud.size);
                        cloud.seconds_left = src.seconds_left();
                        if riding {
                            carry += delta;
                        }
                    }
                }
                // `SpinCloudBlock::receiveMsgEnemyAttack`: any living enemy overlapping a solid
                // cloud destroys it immediately.
                if !self.cloud_platforms.is_empty() && !c.enemies.is_empty() {
                    let t_now = self.time * c.time_scale;
                    for ci in 0..self.cloud_platforms.len() {
                        let Some(src) = self.cloud_platforms[ci].source else {
                            continue;
                        };
                        if !src.solid() {
                            continue;
                        }
                        let box_shape = Shape::Box {
                            center: self.cloud_platforms[ci].position,
                            half: self.cloud_platforms[ci].size * 0.5,
                            rotation: self.cloud_platforms[ci].rotation,
                        };
                        let mut hit = false;
                        for &ei in &c.enemies {
                            if self.enemy_health[ei] == 0 {
                                continue;
                            }
                            let epos = self.enemy_position(c, ei, t_now);
                            let eradius = c.level.enemies[ei].radius;
                            if box_shape.contact(epos, eradius).is_some() {
                                hit = true;
                                break;
                            }
                        }
                        if hit {
                            if let Some(src) = &mut self.cloud_platforms[ci].source {
                                src.phase = galaxy_cloud::CloudPhase::Dead;
                            }
                            self.cloud_platforms[ci].seconds_left = 0.0;
                        }
                    }
                }
                if carry != Vec3::ZERO {
                    self.position += carry;
                }
            }
            // Every flight lands where the source finds the floor under its centre
            // point, even where the sphere would slide off an edge. With no floor there,
            // the sphere passes whatever is beside it, which the wall tests keep it
            // clear of: the source only ever collides with floors under that point.
            let source_air_step = self.source_flight(physics);
            let mut fall_lands = false;
            if source_air_step && !walked_off && !pound_hangs && incoming < 0.0 {
                let above = self.position + self.up * (FLOOR_REACH_UP - body_radius);
                let reach = FLOOR_REACH_UP + 2.0 * COLLISION_SKIN;
                let floor = self.source_floor_distance(c, above, reach);
                // A ray that starts inside a box reports zero: that floor is too high.
                if floor > COLLISION_SKIN && floor < reach {
                    self.position += self.up * (FLOOR_REACH_UP - floor + COLLISION_SKIN);
                    fall_lands = true;
                }
            }
            self.passing_ledge = source_air_step
                && (fall_lands || {
                    let reach = body_radius / 0.55 + 0.05;
                    self.source_floor_distance(c, self.position, reach) >= reach
                });
            if let Some(edge) = &mut self.stepped_from {
                edge.touching = false;
            }
            self.foot_floor = None;
            if let Some(foot) = self.foot_rules {
                let frame = sub % half_control + 1 == half_control;
                let idle = desired == Vec3::ZERO;
                self.stand_on_foot(
                    c,
                    foot,
                    foot_walks,
                    previous_position,
                    incoming,
                    frame.then_some(frame_start),
                    idle,
                );
            }
            let broad = Aabb::sphere(self.position, body_radius + 0.6);
            if dashing {
                self.interact_motion_breakables(c, "turbo");
            }
            if self.diving {
                self.interact_motion_breakables(c, "dive");
            }
            if c.sunshine && !self.diving && self.velocity.dot(self.up) < 0.0 {
                self.interact_stomp_breakables(c);
            }
            for _ in 0..2 {
                self.resolved = false;
                for i in 0..self.cloud_platforms.len() {
                    let cloud = &self.cloud_platforms[i];
                    if !cloud.cloud_solid() || (!self.cloud_form && cloud.source.is_none()) {
                        continue;
                    }
                    let shape = Shape::Box {
                        center: cloud.position,
                        half: cloud.size * 0.5,
                        rotation: cloud.rotation,
                    };
                    if let Some((normal, depth)) = shape.contact(self.position, body_radius) {
                        if normal.dot(self.up) > 0.55 && self.velocity.dot(self.up) <= 0.0 {
                            if cloud.source.is_some()
                                && !self.cloud_form
                                && self.avatar.power != crate::avatar::PowerUp::Bee
                            {
                                if let Some(src) = &mut self.cloud_platforms[i].source {
                                    src.phase = galaxy_cloud::CloudPhase::Dead;
                                }
                                self.cloud_platforms[i].seconds_left = 0.0;
                                continue;
                            }
                            self.resolve(normal, depth, None, Vec3::ZERO, SurfaceProps::default());
                        }
                    }
                }
                let near = self.near.take();
                c.bvh.query_near(near.as_deref(), broad, |shape| {
                    if let Shape::Triangle { props, .. } = shape {
                        if self.ability_passes_surface(*props) {
                            return;
                        }
                    }
                    let still = (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE);
                    let body = self.body_meets(shape, still, no_wall_jump(shape));
                    if let Some((normal, depth)) = shape.contact(self.position, body_radius) {
                        let face = self.walk_face(shape, Vec3::ONE);
                        let Some((normal, depth)) = self.walk_contact(normal, depth, face) else {
                            return;
                        };
                        if self.n64_driven.is_none()
                            && self.sun_driven.is_none()
                            && matches!(shape, Shape::Triangle { lethal: true, .. })
                        {
                            self.terminated = true;
                        }
                        self.touch_damage(c, shape, normal);
                        let velocity = if let Shape::Triangle {
                            surface_velocity, ..
                        } = shape
                        {
                            *surface_velocity
                        } else {
                            Vec3::ZERO
                        };
                        let props = if let Shape::Triangle { props, .. } = shape {
                            *props
                        } else {
                            SurfaceProps::default()
                        };
                        if !body {
                            self.resolve(normal, depth, None, velocity, props);
                        }
                    }
                });
                self.near = near;
                for (j, &i) in c.moving.iter().enumerate() {
                    if !broad.overlaps(c.moving_bounds[j]) {
                        continue;
                    }
                    let shape =
                        Shape::platform(&c.level.platforms[i], (self.time + DT) * c.time_scale);
                    if let Some((normal, depth)) = shape.contact(self.position, body_radius) {
                        self.resolve(
                            normal,
                            depth,
                            Some(Support::Platform(i)),
                            Vec3::ZERO,
                            SurfaceProps::default(),
                        );
                    }
                }
                if !c.collapse_meshes.is_empty() {
                    self.collapsing_contacts(c, broad, body_radius);
                }
                if !c.moving_meshes.is_empty() {
                    self.moving_contacts(c, broad, body_radius, supported_before_collision);
                }
                if !self.resolved {
                    // Every effect of a contact goes through `resolve`. Without one
                    // a second pass would find exactly what this one did.
                    break;
                }
            }
            if sub % half_control + 1 == half_control {
                let returns = std::mem::take(&mut slid_speed);
                self.head_rests(std::mem::take(&mut head_pushes));
                if !self.grounded {
                    self.velocity += returns;
                }
            }
            self.passing_ledge = false;
            self.walk_floor = None;
            if !self.grounded && incoming <= 0.0 && self.galaxy_burn.is_some() {
                self.find_galaxy_fire_floor(c, previous_position, body_radius);
            }
            let walking_on = self.air_reaction.is_none();
            self.stepped_from = self
                .stepped_from
                .filter(|edge| (edge.touching || edge.fresh) && walking_on)
                .map(|edge| StepEdge {
                    fresh: false,
                    ..edge
                });
            if touchdown_probe && !self.grounded {
                self.position += self.up * (2.0 * COLLISION_SKIN);
            }
            if fall_lands || ledge_grabbed {
                self.velocity -= self.up * self.velocity.dot(self.up);
                if !self.grounded {
                    self.grounded = true;
                    self.floor_normal = self.up;
                }
            }
            if let Some(settings) = physics.air_wall_rebound.filter(|_| {
                !physics.n64_walking
                    && self.long_jump
                    && deferred_flight
                    && rebound_next.is_none()
                    && !self.grounded
                    && self.wall_timer == WALL_CONTACT_GRACE
            }) {
                let normal = (self.wall_normal - self.up * self.wall_normal.dot(self.up))
                    .normalize_or_zero();
                let into_wall = -approach_velocity.dot(normal);
                if into_wall >= settings.min_impact_speed {
                    let approach_speed = (approach_velocity - self.up * incoming).length();
                    let speed = if into_wall >= settings.full_impact_speed
                        && into_wall >= settings.full_alignment * approach_speed
                    {
                        settings.full_speed
                    } else {
                        settings.glancing_speed
                    };
                    rebound_next = Some(normal * speed);
                }
            }
            if let Some(parked) = ds_parked {
                self.ds_unpark(parked);
            }
            // Collapsing meshes: standing on one starts its countdown; at zero it is gone for good.
            if let (true, Some(Support::Collapse(j))) = (self.grounded, self.support) {
                if self.collapse_timer[j] < 0.0 && !self.collapsed[j] {
                    self.collapse_timer[j] = c.collapse_meshes[j].seconds;
                }
            }
            for j in 0..self.collapsed.len() {
                if let (true, Some((low, high))) = (self.collapsed[j], c.collapse_meshes[j].respawn)
                {
                    let distance = self.position.distance(c.collapse_meshes[j].centre);
                    if distance > low && distance < high {
                        self.collapsed[j] = false;
                        self.collapse_timer[j] = -1.0;
                    }
                }
            }
            for j in 0..self.collapse_timer.len() {
                let paused = self.collapse_paused.get(j).copied().unwrap_or(false);
                if self.collapse_timer[j] >= 0.0 && !self.collapsed[j] && !paused {
                    self.collapse_timer[j] -= DT;
                    if self.collapse_timer[j] <= 0.0 {
                        self.collapsed[j] = true;
                    }
                }
            }
            if !launched {
                self.land_thrown(incoming);
            }
            if c.sunshine_dive && !in_water && !own_body {
                self.sunshine_dive_contacts(planar);
            }
            if c.sunshine && !in_water && !own_body {
                // A jump, a dive or a launch has already left the floor before the contacts.
                let walked = sunshine_ground && supported_before_collision;
                // Off the floor with nothing but a wall met: anything else met is being climbed.
                let clear =
                    self.velocity == approach_velocity || self.wall_timer == WALL_CONTACT_GRACE;
                if (walked && (self.grounded || clear))
                    || approach_velocity.dot(self.floor_normal) <= 1e-3 && self.grounded
                {
                    self.sunshine_walk(c, body_radius, planar, walked, walking_floor.is_some());
                }
            }
            if let Some(drive) = ds_ground {
                // A slide that leaves the floor is the machine's to put back.
                let walked = supported_before_collision && !drive.slides;
                self.ds_walk(
                    c,
                    body_radius,
                    planar,
                    walked,
                    walking_floor.is_some(),
                    floor_props,
                );
            } else if n64_slope_ground && self.grounded {
                self.ds_walk(
                    c,
                    body_radius,
                    planar,
                    supported_before_collision,
                    walking_floor.is_some(),
                    floor_props,
                );
            }
            if physics.n64_touchdown_stop
                && deferred_flight
                && !previously_grounded
                && self.grounded
            {
                flight_landed = true;
            }
            let long_landing = self.long_jump && physics.long_jump_response.is_some();
            if physics.n64_landing_recovery
                && !previously_grounded
                && self.grounded
                && (long_landing
                    || matches!(
                        self.air_reaction,
                        Some(
                            AirReaction::Jump
                                | AirReaction::Backflip
                                | AirReaction::Fall
                                | AirReaction::HitWall { .. }
                                | AirReaction::Bonk { .. }
                                | AirReaction::Pound { .. }
                        )
                    ))
            {
                // The flight kept this facing; the ground code has not turned it yet.
                let fallen = self.n64_peak - self.position.dot(self.up);
                let hurt =
                    physics.n64_walking && incoming <= -DAMAGE_FALL_SPEED && fallen > DAMAGE_FALL;
                let hard = hurt && fallen > HARD_FALL;
                if hurt && !self.avatar.invincible() {
                    self.health = self.health.saturating_sub(if hard { 4 } else { 2 });
                    if self.health == 0 {
                        self.terminated = true;
                    }
                }
                if hurt && !hard {
                    self.squished = SQUISH_CONTROLS;
                }
                self.n64_turnaround = match self.air_reaction {
                    _ if hard => n64_turnaround::Turnaround::knocked_landing(
                        self.facing,
                        self.velocity.dot(self.facing),
                        true,
                    ),
                    Some(AirReaction::Bonk { knocked: true, .. }) => {
                        n64_turnaround::Turnaround::knocked_landing(
                            self.facing,
                            self.velocity.dot(self.facing),
                            false,
                        )
                    }
                    Some(AirReaction::Pound { .. }) => n64_turnaround::Turnaround::PoundLanding {
                        heading: self.facing,
                        control: 0,
                    },
                    _ => n64_turnaround::Turnaround::Touchdown {
                        flips: matches!(self.air_reaction, Some(AirReaction::Backflip)),
                        heading: self.facing,
                        long: long_landing,
                    },
                };
            }
            let ground_pound_attack = self.ground_pound;
            if self.grounded {
                if !previously_grounded {
                    if self.air_spin_done && self.cloud_source_laws(c) {
                        self.landed_air_spin = true;
                    }
                    self.last_landing = self.time;
                    let counts = std::mem::take(&mut self.pound_counts)
                        || self.airborne_from_jump && !self.air_spin_done;
                    if jump_rule.is_some() && !counts {
                        // Only an ordinary jump counts for the next one.
                        self.jump_combo = 0;
                    }
                    if let Some(forward) = wind_landing_forward.take() {
                        self.velocity =
                            self.facing * forward + self.up * self.velocity.dot(self.up);
                    }
                    if self.air_spin_from_long_jump && self.directional_spin.take().is_some() {
                        self.velocity = self.up * self.velocity.dot(self.up);
                        self.landing_resume = None;
                        self.ground_drive = None;
                    } else if self.galaxy_coast.is_some() {
                        // He never stopped running.
                    } else if let Some((response, loss)) = physics
                        .ground_response
                        .and_then(|ground| Some((ground, ground.undriven_drag?)))
                    {
                        let up = self.up;
                        let planar = self.velocity - up * self.velocity.dot(up);
                        self.velocity = up * self.velocity.dot(up);
                        let top = response.top_speed.unwrap_or(f32::INFINITY);
                        let lands_at = jump_rule
                            .and_then(|rule| rule.landing_stick)
                            .and_then(|enough| self.galaxy_lands_at(enough, desired, top));
                        let resume = self.galaxy_landing(response, loss, planar, crouch, lands_at);
                        self.landing_resume = Some(resume);
                    } else if let Some([scale, offset]) =
                        physics.ground_response.and_then(|g| g.landing_map)
                    {
                        if c.level.physics_profile == "galaxy" && self.moves_as_measured(physics) {
                            let up = self.up;
                            let planar = self.velocity - up * self.velocity.dot(up);
                            let speed = planar.length();
                            if speed > 1e-4 {
                                let landed = (scale * speed + offset).clamp(0.0, speed);
                                let resume = planar * (landed / speed);
                                self.velocity = up * self.velocity.dot(up);
                                self.landing_resume = Some(resume);
                                // The walk goes on at full drive: the stick was held through the jump.
                                if let Some(activation) =
                                    physics.ground_response.and_then(|g| g.activation)
                                {
                                    self.ground_drive = Some(GroundDrive {
                                        seconds: activation.delay + activation.rise_time,
                                        stick: planar / speed,
                                        release_left: activation.release_controls,
                                        ..GroundDrive::default()
                                    });
                                }
                            }
                        }
                    }
                }
                self.long_jump = false;
                self.backflip_hold = false;
                if ground_pound_attack && !in_water {
                    let fell = (frame_start.0 - self.position).dot(self.up);
                    self.lands_pound(physics, sub >= half_control, fell);
                }
                self.galaxy_pound_index = None;
                // The lava decides on the next control what its landing does.
                if matches!(self.air_reaction, Some(AirReaction::LavaBoost { .. })) {
                    self.lava_landing = self.air_reaction;
                }
                if !matches!(self.air_reaction, Some(AirReaction::N64Burn { .. })) {
                    self.air_reaction = None;
                }
                self.coyote = if c.sunshine && self.sunshine_forced_slip(c) {
                    0.0
                } else if let Some(air) = self.galaxy_air_of(physics) {
                    self.galaxy_coast = Some(galaxy_air::Coast {
                        frames: if self.lured { air.coast + 1 } else { 0 },
                        rise: self.velocity.dot(self.up),
                        at_rest: self.ground_velocity.length_squared() < 1e-6,
                    });
                    if self.lured {
                        0.0
                    } else {
                        Self::edge_jump(physics, air)
                    }
                } else {
                    0.10
                };
                self.ground_pound = false;
            } else {
                self.coyote = (self.coyote - DT).max(0.0);
            }
            self.wall_timer = (self.wall_timer - DT).max(0.0);
            self.invulnerable = (self.invulnerable - DT).max(0.0);
            self.spin_cooldown = if shaken {
                0.6 * self.galaxy_shake.wait as f32 / galaxy_shake::WAIT as f32
            } else {
                (self.spin_cooldown - DT).max(0.0)
            };
            self.time += DT;
            if self.grounded {
                self.air_time = 0.0;
                let horiz = (self.velocity - self.up * self.velocity.dot(self.up)).length();
                let gait = pose::Gait::of(&c.level.physics_profile, horiz);
                self.walk_phase = (self.walk_phase + gait.cadence * DT).fract();
            } else {
                self.air_time += DT;
            }
            self.update_switch_areas(c, spin && sub == 0);
            self.update_signal_logic(c);
            self.galaxy_floor_burns(c);
            self.update_fire_bars(c);
            self.update_flame_jets(c);
            self.update_lava_prominences(c);
            self.update_electric_rails(c, action[3] > 0.5 && self.grounded);
            if self.galaxy_burn.is_none() {
                self.try_grab_pole(c);
            }
            self.update_sunshine_submersion(c);
            self.update_hearts(c);
            self.warp_cooldown = (self.warp_cooldown - DT).max(0.0);
            if self.warp_cooldown <= 0.0 {
                for &wi in &c.warps {
                    let w = &c.level.warps[wi];
                    if self.position.distance_squared(w.position)
                        <= (w.radius + body_radius).powi(2)
                    {
                        self.position = w.destination;
                        self.support = None;
                        self.grounded = false;
                        self.up = (-self.gravity_here(c, self.position)).normalize_or(self.up);
                        self.velocity = Vec3::ZERO;
                        let (_, fwd) = tangent(self.up);
                        self.facing = Quat::from_axis_angle(self.up, w.yaw) * fwd;
                        self.warp_cooldown = 0.5;
                        break;
                    }
                }
            }
            if self.warp_cooldown <= 0.0 {
                for &ci in &c.cannons {
                    let cn = &c.level.cannons[ci];
                    if self.position.distance_squared(cn.position)
                        <= (cn.radius + body_radius).powi(2)
                    {
                        self.support = None;
                        self.velocity = cn.launch_velocity;
                        self.grounded = false;
                        self.warp_cooldown = 0.5;
                        break;
                    }
                }
            }
            for (index, shape) in c.hazards.iter().enumerate() {
                if (c.hazard_void[index] || !self.avatar.invincible())
                    && shape.contact(self.position, body_radius).is_some()
                {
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
                if enemy.ds_amp.is_some()
                    || enemy.ds_flame.is_some()
                    || enemy.sm64_bully.is_some()
                    || enemy.sm64_bouncing_fireball.is_some()
                    || enemy.sms_hamukuri.is_some()
                    || enemy.sms_launcher.is_some()
                    || enemy.sms_sambo_head.is_some()
                    || enemy.sms_tobi_puku_pad.is_some()
                    || enemy.sms_tabe_puku.is_some()
                    || enemy.sms_hana_sambo.is_some()
                    || enemy.galaxy_ai.is_some()
                    || enemy.galaxy_actor.is_some()
                {
                    continue;
                }
                if let Some(spec) = &enemy.ds_throw {
                    if !spec.mobile && sub + 1 == SUBSTEPS {
                        self.touch_ds_thrower(enemy.position, spec);
                    }
                    continue;
                }
                let position = enemy.at(self.time * c.time_scale);
                let offset = self.position - position;
                let d = offset.length();
                if d < body_radius + enemy.radius || (spin && sub == 0 && d < enemy.radius + 1.8) {
                    let stomp = offset.dot(self.up) > enemy.radius * 0.45
                        && self.velocity.dot(self.up) < -1.0;
                    if self.avatar.contact_attack() && enemy.kind != "thwomp" {
                        self.enemy_health[i] = 0;
                        self.enemy_kills += 1;
                        reward += 0.5;
                    } else if enemy.kind != "thwomp"
                        && (stomp
                            || (spin && sub == 0)
                            || (crouch && self.velocity.dot(self.up) < -10.0))
                        && self.invulnerable <= 0.0
                    {
                        self.enemy_health[i] -= 1;
                        if stomp {
                            // The bounce is TMario's TRAMPLE jump, which can hover again.
                            self.hover_spent = false;
                        }
                        if self.air_reaction.is_some() || rebound_next.is_some() {
                            self.air_reaction = None;
                            self.long_jump = false;
                            rebound_next = None;
                        }
                        if !self.sun_tramples() {
                            self.velocity += self.up * (10.0 - self.velocity.dot(self.up));
                        }
                        self.n64_jump_ascent = false;
                        self.invulnerable = 0.25;
                        if self.enemy_health[i] == 0 {
                            self.enemy_kills += 1;
                            reward += 0.5;
                        }
                    } else if self.enemy_wet[i] <= 0.0 {
                        self.damage(offset);
                    }
                }
            }
            if !self.galaxy_enemies.is_empty() {
                reward += galaxy_enemies::step_all(self, c, spin, crouch, sub);
            }
            let hurts = c.character_physics[self.avatar.character as usize]
                .galaxy_blow
                .is_some();
            if (hurts || !self.galaxy_actors.is_empty()) && sub % half_control + 1 == half_control {
                self.step_galaxy_actors(c, action[2] > 0.5);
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
                    > (body_radius + waypoint.radius).powi(2)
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
            if self.grounded {
                self.interact_switches(c, false);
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
            if self.grounded || self.velocity.dot(self.up) >= 0.0 {
                self.n64_peak = self.position.dot(self.up);
            }
            if sampled_flight.is_some() && sub + 1 == half_control {
                if matches!(self.air_reaction, Some(AirReaction::SampledJump { .. }))
                    && !self.grounded
                {
                    self.apply_flight_gravity(flight_gravity, physics.terminal_speed);
                }
                flight_gravity = Vec3::ZERO;
            }
        }
        if flight_gravity != Vec3::ZERO
            && (self.long_jump || self.air_reaction.is_some())
            && !self.grounded
            && !self.in_water
            && !self.terminated
            && self.pole.is_none()
        {
            self.apply_flight_gravity(flight_gravity, physics.terminal_speed);
        }
        if lava_flies {
            self.lava_boost_fall();
        } else if n64_burn_drive.is_some_and(|(_, _, r)| r.is_some()) {
            self.n64_burn_fall();
        }
        self.tick_n64_hurt_counter(c);
        if self.launch_lag != 0.0 || self.launch_lag_forward != 0.0 {
            // The launch began part-way into its control: that control rose and ran less than a whole one.
            if !self.grounded && !self.terminated {
                let planar = self.velocity - self.up * self.velocity.dot(self.up);
                self.position -= self.up * self.launch_lag
                    + planar.normalize_or_zero() * self.launch_lag_forward;
            }
            self.launch_lag = 0.0;
            self.launch_lag_forward = 0.0;
        }
        if let Some((push, _)) = wind_push.filter(|_| self.grounded) {
            // The push moved Mario but is no speed he carries on.
            self.velocity -= push;
        }
        if let Some(velocity) = rebound_next.filter(|_| {
            self.long_jump
                && !self.grounded
                && !self.in_water
                && !self.terminated
                && self.pole.is_none()
        }) {
            self.long_jump = false;
            self.air_reaction = Some(AirReaction::Rebound(velocity));
        }
        if physics.n64_walking && self.grounded && !self.terminated && !self.in_water {
            self.start_climb_down(c, self.time * c.time_scale);
        }
        if let Some(normal) = flight_wall.filter(|_| self.source_flight(physics)) {
            self.stop_at_wall(normal);
        }
        if let Some(normal) = walk_wall.filter(|_| self.grounded) {
            if let Some((heading, speed)) = self.n64_turnaround.meet_wall(normal) {
                let planar = self.velocity - self.up * self.velocity.dot(self.up);
                self.velocity += heading * speed - planar;
            }
        }
        if release_after_control && self.n64_jump_ascent && !self.grounded && !self.terminated {
            let rising_speed = self.velocity.dot(self.up);
            if rising_speed > 6.0 {
                self.velocity -= self.up * (rising_speed * 0.75);
            }
        }
        self.squished = self.squished.saturating_sub(1);
        if self.advance_sunshine_air(c) {
            reward -= 5.0;
        }
        self.steps += 1;
        self.spray_water(c);
        for cloud in &mut self.cloud_platforms {
            cloud.advance(c.level.cloud);
        }
        if self.grounded && self.support.is_none() {
            let feet = self.position - self.up * body_radius;
            let mut stood_on = None;
            for (i, cloud) in self.cloud_platforms.iter_mut().enumerate() {
                let Some(src) = &mut cloud.source else {
                    continue;
                };
                if !src.solid() {
                    continue;
                }
                let local = cloud.rotation.conjugate() * (feet - cloud.position);
                let half = cloud.size * 0.5;
                if local.x.abs() <= half.x + 0.35
                    && local.z.abs() <= half.z + 0.35
                    && (local.y - half.y).abs() <= 0.35
                {
                    if !self.cloud_form && self.avatar.power != crate::avatar::PowerUp::Bee {
                        src.phase = galaxy_cloud::CloudPhase::Dead;
                        cloud.seconds_left = 0.0;
                    } else {
                        src.spring.on_floor_touch();
                        stood_on = Some(i);
                    }
                    break;
                }
            }
            if stood_on.is_some() {
                self.on_cloud = stood_on;
            } else if !self.on_cloud.is_some_and(|idx| {
                self.cloud_platforms
                    .get(idx)
                    .and_then(|c| c.source)
                    .is_some_and(|s| s.phase == galaxy_cloud::CloudPhase::Pending)
            }) {
                self.on_cloud = None;
            }
        } else if !self.grounded {
            self.on_cloud = None;
        }
        let mut orig_idx = 0usize;
        let mut kept_idx = 0usize;
        let mut new_on_cloud = None;
        let old_on_cloud = self.on_cloud;
        self.cloud_platforms.retain(|cloud| {
            let alive = cloud.source.map_or(cloud.seconds_left > 0.0, |s| s.alive());
            if alive {
                if old_on_cloud == Some(orig_idx) {
                    new_on_cloud = Some(kept_idx);
                }
                kept_idx += 1;
            }
            orig_idx += 1;
            alive
        });
        self.on_cloud = new_on_cloud;
        for &i in &c.coins {
            if (c.level.collectibles[i].kind == "cloud_flower"
                || crate::avatar::PowerUp::item_allowed(
                    &c.level.collectibles[i].kind,
                    &c.level.physics_profile,
                ))
                && self.collected[i]
                && self.collectible_ttl[i] > 0
            {
                self.collectible_ttl[i] -= 1;
                if self.collectible_ttl[i] == 0 {
                    self.collected[i] = false;
                }
            }
        }
        if let Some(fludd) = &c.level.fludd {
            for &i in &c.refills {
                let refill = &c.level.refills[i];
                if self.position.distance(refill.position) <= body_radius + refill.radius {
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
        self.ds_thwomp_crushes(c);
        if !self.ds_amps.is_empty() {
            self.advance_ds_amps();
        }
        if !self.ds_throwers.is_empty() && !self.terminated {
            self.advance_ds_throwers(c);
        }
        if !self.ds_flames.is_empty() && !self.terminated {
            self.advance_ds_flames(c);
            if self.terminated && self.try_respawn(c) {
                reward -= 5.0;
            }
        }
        if !self.ds_enemy_spawners.is_empty() && !self.terminated {
            self.advance_ds_enemy_spawners(c);
            if self.terminated && self.try_respawn(c) {
                reward -= 5.0;
            }
        }
        if (!self.sm64_bullies.is_empty() || !self.sm64_fireball_spawners.is_empty())
            && !self.terminated
        {
            self.advance_sm64_enemies(c);
            if self.terminated && self.try_respawn(c) {
                reward -= 5.0;
            }
        }
        if self.has_sms_enemies() && !self.terminated && !sun_enemies_stepped {
            // Every movement tick of the game with its own Mario, once per control before that.
            for _ in 0..(CONTROL_DT / c.sun_actor_dt).round() as u32 {
                if !self.terminated {
                    self.advance_sms_enemies(c);
                }
            }
            if self.terminated && self.try_respawn(c) {
                reward -= 5.0;
            }
        } else if sun_enemies_stepped && self.terminated && self.try_respawn(c) {
            reward -= 5.0;
        }
        if !self.ds_switches.is_empty() && !self.terminated {
            self.advance_ds_switches(c);
        }
        if !self.flip_panel_groups.is_empty() && !self.terminated {
            self.advance_flip_panels(c);
        }
        if self.terminated && !self.success {
            reward -= 5.0;
        }
        reward
    }
    fn has_sms_enemies(&self) -> bool {
        !self.sms_hamukuris.is_empty()
            || !self.sms_launchers.is_empty()
            || !self.sms_sambo_heads.is_empty()
            || !self.sms_tobi_puku_pads.is_empty()
            || !self.sms_tabe_pukus.is_empty()
            || !self.sms_hana_sambos.is_empty()
    }
    /// Pushes the character out of the nearby collapsing meshes. Courses without
    /// any skip this, which keeps it out of the way of the step's other contacts.
    #[inline(never)]
    fn collapsing_contacts(&mut self, c: &CompiledLevel, broad: Aabb, body_radius: f32) {
        c.near_collapsing.near(broad, |j| {
            let collapsing = &c.collapse_meshes[j];
            if self.collapsed[j]
                || !collapsing.require.is_none_or(|s| self.signals[s])
                || !collapsing.block.is_none_or(|s| !self.signals[s])
                || !broad.overlaps(collapsing.bounds)
            {
                return;
            }
            let (position, rotation, scale) = self.collapse_pose(c, j);
            let local = rotation.conjugate() * (self.position - position);
            let unscaled = local / scale;
            let query = if collapsing.local_bvh.is_some() {
                let radius = Vec3::splat(body_radius) / scale;
                Aabb {
                    min: unscaled - radius,
                    max: unscaled + radius,
                }
            } else {
                broad
            };
            collapsing
                .local_bvh
                .as_ref()
                .unwrap_or(&collapsing.bvh)
                .query(query, |shape| {
                    if let Shape::Triangle { props, .. } = shape {
                        if self.ability_passes_surface(*props) {
                            return;
                        }
                    }
                    let pose = if collapsing.local_bvh.is_some() {
                        (position, rotation, scale)
                    } else {
                        (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE)
                    };
                    let body = self.body_meets(shape, pose, no_wall_jump(shape));
                    let contact = if collapsing.local_bvh.is_some() {
                        shape
                            .scaled_triangle_contact(local, body_radius, scale)
                            .map(|(normal, depth)| (rotation * normal, depth))
                    } else {
                        shape.contact(self.position, body_radius)
                    };
                    if let Some((normal, depth)) = contact {
                        let face = if collapsing.local_bvh.is_some() {
                            self.walk_face(shape, scale).map(|face| rotation * face)
                        } else {
                            self.walk_face(shape, Vec3::ONE)
                        };
                        let Some((normal, depth)) = self.walk_contact(normal, depth, face) else {
                            return;
                        };
                        if self.n64_driven.is_none()
                            && self.sun_driven.is_none()
                            && matches!(shape, Shape::Triangle { lethal: true, .. })
                        {
                            self.terminated = true;
                        }
                        self.touch_damage(c, shape, normal);
                        let props = if let Shape::Triangle { props, .. } = shape {
                            *props
                        } else {
                            SurfaceProps::default()
                        };
                        if !body {
                            let support = Some(Support::Collapse(j));
                            self.resolve(normal, depth, support, Vec3::ZERO, props);
                        }
                    }
                });
        });
    }
    /// The same for the nearby moving meshes.
    #[inline(never)]
    fn moving_contacts(
        &mut self,
        c: &CompiledLevel,
        broad: Aabb,
        body_radius: f32,
        supported_before_collision: bool,
    ) {
        c.near_moving.near(broad, |j| {
            let moving = &c.moving_meshes[j];
            if !broad.overlaps(moving.bounds) || !self.mesh_solid(c, j) {
                return;
            }
            let mesh = &c.level.meshes[moving.mesh];
            if self.velocity.y > 0.0
                && !supported_before_collision
                && !self.grounded
                && mesh.motion.as_ref().is_some_and(|m| m.ride_cloud.is_some())
            {
                // The sphere adapter has uphill tangential Y velocity
                // even while walking. Only airborne ascent maps to the
                // source actor's rising-Mario pass-through condition.
                return;
            }
            let (position, rotation) = self.mesh_pose(c, j);
            let scale = self.mesh_scale(c, j);
            let local_position = rotation.conjugate() * (self.position - position) / scale;
            moving
                .local_bvh
                .query(Aabb::sphere(local_position, body_radius + 0.6), |shape| {
                    if let Shape::Triangle { props, .. } = shape {
                        if self.ability_passes_surface(*props) {
                            return;
                        }
                    }
                    let pose = (position, rotation, scale);
                    let body = self.body_meets(shape, pose, no_wall_jump(shape));
                    let local = rotation.conjugate() * (self.position - position);
                    let contact = if scale == Vec3::ONE {
                        shape.contact(local, body_radius)
                    } else {
                        shape.scaled_triangle_contact(local, body_radius, scale)
                    };
                    if let Some((normal, depth)) = contact {
                        let face = self.walk_face(shape, scale).map(|face| rotation * face);
                        let Some((world, depth)) =
                            self.walk_contact(rotation * normal, depth, face)
                        else {
                            return;
                        };
                        if self.n64_driven.is_none()
                            && self.sun_driven.is_none()
                            && matches!(shape, Shape::Triangle { lethal: true, .. })
                        {
                            self.terminated = true;
                        }
                        self.touch_damage(c, shape, world);
                        let props = if let Shape::Triangle { props, .. } = shape {
                            *props
                        } else {
                            SurfaceProps::default()
                        };
                        if !body {
                            self.resolve(
                                world,
                                depth,
                                Some(Support::Mesh(j)),
                                self.mesh_surface_velocity(c, j),
                                props,
                            );
                        }
                    }
                });
        });
    }
    /// A triangle's face normal, computed only while the ported walk needs it.
    fn walk_face(&self, shape: &Shape, scale: Vec3) -> Option<Vec3> {
        self.walk_floor.and_then(|_| shape.face_normal(scale))
    }

    /// The contact the ported walk takes with a triangle facing `face`, if any. A
    /// wall that does not rise above the floor is none to the source, and a moving
    /// walk meets walls only through the source's tests. An edge lying in a level
    /// floor that holds the walk, such as the diagonal between two of its triangles,
    /// pushes only up, as the face under the centre would; leaving a floor, the walk
    /// meets no edge or corner at its height.
    fn walk_contact(&self, normal: Vec3, depth: f32, face: Option<Vec3>) -> Option<(Vec3, f32)> {
        let (Some(face), Some(floor)) = (face, self.walk_floor) else {
            return Some((normal, depth));
        };
        let radius = self.body_radius();
        let height = self.position.dot(self.up);
        let point = height - normal.dot(self.up) * (radius - depth);
        let low = point <= floor.height + WALL_TOP_PADDING;
        if face.dot(self.up).abs() <= walls::WALL_NORMAL {
            return (!floor.walking && !low).then_some((normal, depth));
        }
        let edge = normal.dot(face).abs() < 0.99999;
        if floor.left {
            return (!(edge && low)).then_some((normal, depth));
        }
        if edge && face.dot(self.up).abs() > 0.99999 && (point - floor.height).abs() < SAME_FLOOR {
            let sunk = floor.height + radius - height;
            return (sunk > 0.0).then_some((self.up, sunk));
        }
        Some((normal, depth))
    }

    /// Under the frame law a pound never starts from a long jump without a spin, nor with the feet
    /// less than `POUND_HEIGHT` above a floor.
    fn refuses_pound(&self, c: &CompiledLevel, air: Option<crate::level::GalaxyAir>) -> bool {
        const POUND_HEIGHT: f32 = 1.0;
        if air.is_none_or(|air| air.frame_law.is_none()) {
            return false;
        }
        let reach = POUND_HEIGHT + self.body_radius();
        self.long_jump || self.ray_distance(c, self.position, -self.up, reach) < reach
    }

    /// Where the camera looks, if the height of its picture shortens the stick, as in Super Mario
    /// Galaxy 2. A run that leans lays the stick on the floor itself (`Turn::leans`).
    fn pictured(&self) -> Option<Vec3> {
        let view = self.foot_rules.and_then(|foot| foot.view);
        view.filter(|_| !self.leans())
    }
    /// Whether his body leans with a tilted floor (`stance.ahead`).
    fn leans(&self) -> bool {
        let stance = self.foot_rules.and_then(|foot| foot.stance);
        stance.is_some_and(|stance| stance.ahead)
    }

    /// The stick `desired` as the game turns it on a tilted floor: only one pushed straight ahead
    /// takes the turn that laying the camera's `view` on the floor makes.
    fn laid_by_view(&self, view: Vec3, desired: Vec3) -> Vec3 {
        let level = |v: Vec3| (v - self.up * v.dot(self.up)).normalize_or_zero();
        let ahead = level(view);
        if desired.dot(ahead) < 0.998 * desired.length() || ahead == Vec3::ZERO {
            return desired;
        }
        let normal = self.floor_normal;
        let laid = level(view - normal * view.dot(normal));
        if laid == Vec3::ZERO {
            return desired;
        }
        Quat::from_rotation_arc(ahead, laid) * desired
    }

    /// Downhill drift for a level `heading` straight across the floor's slope.
    fn cross_slope_drift(&self, foot: crate::level::GalaxyFoot, heading: Vec3) -> Option<Vec3> {
        if foot.view.is_some() {
            return None;
        }
        let normal = self.floor_normal;
        let down = normal * normal.dot(self.up) - self.up;
        let slope = down.length();
        let across = heading != Vec3::ZERO && heading.dot(normal).abs() < 0.03 * slope;
        (slope > 0.05 && across).then(|| {
            let steep = ((slope - 0.5) / (std::f32::consts::FRAC_1_SQRT_2 - 0.5)).clamp(0., 1.);
            down * (foot.cross_slope_drift + steep * foot.steep_drift_gain)
        })
    }

    /// Find the floor on the line through the feet, as the Galaxy walk and landing do.
    #[allow(clippy::too_many_arguments)]
    fn stand_on_foot(
        &mut self,
        c: &CompiledLevel,
        foot: crate::level::GalaxyFoot,
        walking: bool,
        before: Vec3,
        incoming: f32,
        frame: Option<(Vec3, Option<f32>)>,
        idle: bool,
    ) {
        let radius = self.body_radius();
        if frame.is_some() || !walking {
            self.lured = false;
        }
        let steepest = foot.stance.map_or(0.55, |_| galaxy_stance::STEEPEST);
        if walking && self.stands_on_a_slope(c, foot) {
            return;
        }
        if walking && self.reads_ahead(c, foot, frame.is_some()) {
            return;
        }
        // A jump leaves from where the last frame drew him.
        self.position += std::mem::take(&mut self.drawn);
        if let Some(stance) = foot.stance {
            let lands = !walking && incoming <= 0.0;
            if (walking && self.sinking || lands)
                && self.stance_holds(c, stance, walking, frame, idle)
            {
                return;
            }
            self.sinking = false;
        }
        let feet = self.position - self.up * radius;
        let (above, below) = if walking {
            (foot.step_up, foot.step_down)
        } else if incoming <= 0.0 {
            // From where the feet were. The margin catches a floor that rose to meet them.
            (
                (before - self.position).dot(self.up).max(0.0) + 0.15,
                2.0 * COLLISION_SKIN,
            )
        } else {
            return;
        };
        let origin = feet + self.up * above;
        let mut hit = self.floor_hit(c, origin, above + below);
        if !walking && incoming < 0.0 && foot.landing_reach > 0.0 && hit.is_none() {
            let side = self.up.cross(self.facing).normalize_or_zero();
            let forward = side.cross(self.up);
            for axis in [side, -side, forward, -forward] {
                let probe = origin + axis * foot.landing_reach;
                if let Some(edge) = self.floor_hit(c, probe, above + below) {
                    if edge.normal.dot(self.up) > steepest
                        && hit.as_ref().is_none_or(|old| edge.distance < old.distance)
                    {
                        hit = Some(edge);
                    }
                }
            }
        }
        let hit = hit.filter(|floor| floor.normal.dot(self.up) > steepest);
        // The game draws nobody down to a floor this steep: on a ridge he keeps his height.
        let hit = hit.filter(|floor| {
            foot.stance.is_none()
                || !walking
                || floor.distance <= above
                || floor.normal.dot(self.up) > galaxy_stance::DRAWS_DOWN
        });
        let Some(floor) = hit else {
            if let Some(stance) = foot.stance.filter(|_| walking) {
                self.stance_holds(c, stance, walking, frame, idle);
            }
            return;
        };
        self.position += self.up * (above - floor.distance);
        self.grounded = true;
        self.floor_normal = floor.normal;
        self.support = floor.support;
        self.ground_velocity = floor.velocity;
        self.ground_props = floor.props;
        self.foot_floor = Some((self.position - self.up * radius).dot(self.up));
        if !walking {
            self.velocity -= self.up * self.velocity.dot(self.up);
        }
    }

    fn resolve(
        &mut self,
        normal: Vec3,
        depth: f32,
        support: Option<Support>,
        surface_velocity: Vec3,
        props: SurfaceProps,
    ) {
        self.resolved = true;
        let slope = normal.dot(self.up);
        let mut depth = depth;
        if let Some(foot) = self.foot_rules {
            // Floors belong to the foot line. The body meets walls above a step.
            if slope > 0.55 {
                return;
            }
            let radius = self.body_radius();
            let point = self.position.dot(self.up) - slope * (radius - depth);
            if self
                .foot_floor
                .is_some_and(|height| point < height + foot.step_up)
            {
                return;
            }
            depth -= radius - foot.wall_radius;
            if depth <= 0.0 {
                return;
            }
        }
        // The walk and its falls test walls as the source does, so the sphere passes the
        // ledge they are leaving instead of sliding off it.
        if slope > -0.05 && slope < 0.999 {
            // The side of a ledge the character is leaving; a wall ahead is not one.
            let leaving = self.velocity.dot(normal - self.up * slope) >= 0.0;
            let radius = self.body_radius();
            let point = self.position.dot(self.up) - slope * (radius - depth);
            if let Some(edge) = &mut self.stepped_from {
                // Only its corner and its upright side; never a floor below it.
                let corner = (point - edge.height).abs() < 0.02;
                let side = slope.abs() <= 0.05 && point < edge.height;
                if leaving && (corner || side) {
                    edge.touching = true;
                    return;
                }
            }
            if self.passing_ledge && (slope > 0.05 || leaving) {
                return;
            }
        }
        self.position += normal * (depth + COLLISION_SKIN);
        let into = self.velocity.dot(normal);
        if into < 0.0 {
            self.velocity -= normal * into;
        }
        if slope > 0.55 {
            self.grounded = true;
            self.floor_normal = normal;
            self.support = support;
            self.ground_velocity = surface_velocity;
            self.ground_props = props;
        } else if slope.abs() < 0.25 {
            self.wall_normal = normal;
            self.wall_timer = if props.no_wall_jump {
                0.0
            } else {
                WALL_CONTACT_GRACE
            };
            if self.ds_driven.is_some() {
                self.ds_touch = Some(normal);
            }
        }
    }
    /// The nearest moving dangers in place of the nearest items: the offset to the closest point of a fire bar, of a
    /// jet or of a lava arc, and how that point moves. A jet, whose place is fixed, tells whether it burns and for how
    /// long it stays so. Bars standing together turn together and count once.
    fn observe_hazards(&self, c: &CompiledLevel, local: impl Fn(Vec3) -> Vec3, out: &mut [f32]) {
        const RANGE: f32 = 20.0;
        let mut near = [(RANGE, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO); 3];
        let mut insert = |place: Vec3, point: Vec3, rate: Vec3| {
            let offset = point - self.position;
            let mut entry = (offset.length(), place, offset, rate);
            // Only the closest of a group stays.
            for slot in &mut near {
                if slot.0 < RANGE && slot.1.distance_squared(place) < 9.0 {
                    if entry.0 >= slot.0 {
                        return;
                    }
                    slot.0 = RANGE;
                }
            }
            for slot in &mut near {
                if entry.0 < slot.0 {
                    std::mem::swap(slot, &mut entry);
                }
            }
        };
        let closest = |start: Vec3, segment: Vec3| {
            let along = (self.position - start).dot(segment) / segment.length_squared().max(1e-12);
            start + segment * along.clamp(0.0, 1.0)
        };
        for (k, bar) in c.fire_bars.iter().enumerate() {
            let hazard = &c.level.hazards[bar.hazard];
            let Some(spec) = &hazard.fire_bar else {
                continue;
            };
            let far = RANGE + bar.reach;
            if bar.sleep.is_some_and(|s| !self.signals[s])
                || (spec.near.is_some() && !self.fire_awake[k])
                || self.position.distance_squared(hazard.position) > far * far
            {
                continue;
            }
            let length = spec.ball_spacing * (spec.balls - 1) as f32;
            let centre = hazard.position + bar.up * spec.lift;
            let mut best = (f32::INFINITY, Vec3::ZERO);
            for stick in 0..spec.sticks {
                let turn = std::f32::consts::TAU * stick as f32 / spec.sticks as f32;
                let direction =
                    Quat::from_axis_angle(bar.up, self.fire_angle[k] + turn) * bar.front;
                let point = closest(centre + direction * spec.stick_distance, direction * length);
                let distance = point.distance_squared(self.position);
                if distance < best.0 {
                    best = (distance, point);
                }
            }
            let rate = bar.up.cross(best.1 - centre) * spec.angular_speed;
            insert(hazard.position, best.1, local(rate) / 10.0);
        }
        for (k, jet) in c.jets.iter().enumerate() {
            let hazard = &c.level.hazards[jet.hazard];
            let Some(spec) = &hazard.flame_jet else {
                continue;
            };
            if spec.angular_speed != 0.0 {
                continue;
            }
            let (t, burns) = (
                self.jet_time[k].max(0.0),
                spec.full_seconds + spec.shrink_seconds,
            );
            let burning = self.jet_time[k] >= 0.0 && t < burns;
            let left = if burning {
                burns - t
            } else {
                burns + spec.rest_seconds - t
            };
            let state = Vec3::new(if burning { 1.0 } else { -1.0 }, left / 3.0, 0.0);
            insert(
                hazard.position,
                closest(hazard.position, jet.front * spec.range),
                state,
            );
        }
        for state in &self.lava_prominences {
            if state.visible {
                insert(state.position, state.position, Vec3::ZERO);
            }
        }
        if c.level.observe_dangers {
            for actor in self.galaxy_actors.iter().filter(|a| a.visible()) {
                let home = c.level.enemies[actor.enemy].position;
                let speed = local(actor.velocity * galaxy_actors::PER_SECOND);
                insert(home, actor.position, speed / 10.0);
            }
        }
        for (j, &(distance, _, offset, rate)) in near.iter().enumerate() {
            if distance < RANGE {
                put3(out, 24 + j * 6, local(offset) / 10.0);
                put3(out, 27 + j * 6, rate);
            }
        }
    }
    /// `floor_danger` of the place he reaches in half a second and of four places around him. The rays of the policy
    /// only measure distances.
    fn observe_floors(&self, c: &CompiledLevel, x: Vec3, z: Vec3, out: &mut [f32]) {
        const SIDE: f32 = 2.5;
        const DEPTH: f32 = 15.0;
        let ahead = (self.velocity - self.up * self.velocity.dot(self.up)) * 0.5;
        let probes = [
            (14, ahead),
            (15, x * SIDE),
            (16, x * -SIDE),
            (42, z * SIDE),
            (43, z * -SIDE),
        ];
        for (slot, offset) in probes {
            let from = self.position + offset + self.up * 0.5;
            out[slot] = self.floor_danger(c, from, DEPTH);
        }
    }
    pub fn observe(&self, c: &CompiledLevel, out: &mut [f32]) {
        out.fill(0.0);
        put3(out, 0, self.position / 50.0);
        put3(out, 3, self.velocity / 20.0);
        put3(out, 6, self.up);
        put3(out, 9, self.facing);
        out[12] = (self.grounded || self.galaxy_on_edge()) as u8 as f32;
        out[13] = self.health as f32 / (self.max_health.max(1) as f32);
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
        let items: &[usize] = if c.level.observe_hazards {
            self.observe_hazards(c, local, out);
            if c.level.observe_dangers {
                self.observe_floors(c, x, z, out);
            }
            &[]
        } else {
            &c.coins
        };
        for &i in items {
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
                "cloud_flower" => 0.6,
                _ if crate::avatar::PowerUp::item_allowed(&item.kind, &c.level.physics_profile) => {
                    0.65
                }
                _ => 1.0,
            };
            out[28 + j * 5] = self.requirements_met(item) as u8 as f32;
        }
        let mut near = [(f32::INFINITY, usize::MAX); 2];
        for &i in &c.enemies {
            if self.enemy_visible(i) {
                insert_near(
                    &mut near,
                    (
                        self.position
                            .distance_squared(self.enemy_position(c, i, phase)),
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
            put3(
                out,
                44 + j * 5,
                local(self.enemy_position(c, i, phase) - self.position) / 50.0,
            );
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
        for j in 0..c.moving_meshes.len() {
            // A palm has a dozen leaves, and none of them goes anywhere.
            if c.is_leaf(j) {
                continue;
            }
            // Most are parts of floors far away, too far to be one of the nearest wherever they float now.
            let (home, floats) = c.mesh_waits[j];
            if self.mesh_state(c, j).phase == 0 {
                let least = (self.position.distance(home) - floats) * 0.9999;
                if least > 0.0 && least * least > near[1].0 {
                    continue;
                }
            }
            insert_near(
                &mut near,
                (
                    self.position.distance_squared(self.mesh_position(c, j)),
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
                    self.mesh_position(c, j),
                    p.motion.as_ref().map_or(0.0, |m| {
                        if let Some(spec) = &m.ds_thwomp {
                            let d = &self.mesh_dyn[j].ds_thwomp;
                            return if d.state == 0 && d.texture == 0 && d.hold == 0 {
                                10.0 * spec.unit_scale * 30.0
                            } else {
                                d.speed as f32 / 4096.0 * spec.unit_scale * 30.0
                            };
                        }
                        if let Some(spec) = &m.ride_cloud {
                            return self.mesh_dyn[j].ride_cloud.observation_rate(spec)
                                * (CONTROL_DT / c.sun_actor_dt);
                        }
                        if let Some(rail) = m.sunshine_rail() {
                            return self.mesh_dyn[j].normal_lift.observation_rate(rail)
                                * (CONTROL_DT / c.sun_actor_dt);
                        }
                        if let Some(spec) = &m.ds_clock {
                            return self.mesh_dyn[j].ds_clock.observation_rate(spec);
                        }
                        if let Some(rotation) = &m.sampled_rotation {
                            return rotation.contact_rate(self.mesh_dyn[j].sample_frame);
                        }
                        m.ttc
                            .as_ref()
                            .map_or(m.speed, |spec| self.mesh_dyn[j].ttc.observation_rate(spec))
                    }),
                )
            };
            put3(out, 54 + j * 4, local(position - self.position) / 50.0);
            out[57 + j * 4] = speed * c.time_scale / 10.0;
        }
        if c.level.observe_turning {
            self.observe_turning(c, out);
        }
        out[62] = self.spin_cooldown / 0.6;
        out[63] = self.invulnerable;
    }
    /// Write source-order active moving mesh poses as position + xyzw quaternion.
    pub fn write_motion_poses(&self, c: &CompiledLevel, out: &mut [f32]) {
        assert_eq!(out.len(), c.moving_meshes.len() * 7);
        for (j, row) in out.as_chunks_mut::<7>().0.iter_mut().enumerate() {
            let (position, rotation) = self.mesh_pose(c, j);
            row[..3].copy_from_slice(&position.to_array());
            row[3..].copy_from_slice(&rotation.to_array());
        }
    }
    pub fn set_collapse_paused(&mut self, index: usize, paused: bool) {
        if let Some(slot) = self.collapse_paused.get_mut(index) {
            *slot = paused;
        }
    }
    pub fn collapse_paused(&self, index: usize) -> bool {
        self.collapse_paused.get(index).copied().unwrap_or(false)
    }
    fn collapse_pose(&self, c: &CompiledLevel, j: usize) -> (Vec3, Quat, Vec3) {
        let body = &c.collapse_meshes[j];
        let (position, rotation) = (body.position, body.rotation);
        if body.local_bvh.is_none() {
            return (position, rotation, Vec3::ONE);
        }
        let progress = if self.collapsed[j] {
            1.0
        } else if self.collapse_timer[j] < 0.0 {
            0.0
        } else {
            (1.0 - self.collapse_timer[j] / body.seconds).clamp(0.0, 1.0)
        };
        let scale = 1.0 - (1.0 - body.shrink_to) * progress;
        (position, rotation, Vec3::new(scale, 1.0, scale))
    }
    /// The rider's point that follows a resizing support. A crumbling sand
    /// block carries the contact under the feet, so its sinking top neither
    /// scales the body into the block nor leaves it hanging.
    fn carry_offset(&self, c: &CompiledLevel, support: Option<Support>) -> Vec3 {
        match support {
            // The floor carries the foot, not the body above it.
            Some(_) if self.foot_rules.is_some() => self.up * self.body_radius(),
            Some(Support::Mesh(j))
                if c.level.meshes[c.moving_meshes[j].mesh]
                    .motion
                    .as_ref()
                    .is_some_and(|m| m.sand_block.is_some()) =>
            {
                self.up * self.body_radius()
            }
            _ => Vec3::ZERO,
        }
    }
    /// The state that moving mesh `j` collides with.
    fn mesh_state(&self, c: &CompiledLevel, j: usize) -> &MeshDyn {
        let live = c.level.meshes[c.moving_meshes[j].mesh]
            .motion
            .as_ref()
            .is_some_and(|m| {
                // `calcCurrentMtx` and `controlLeaf` turn these without waiting for them to be drawn.
                let panel = |part: &_| !matches!(part, crate::level::SunPart::Hatch { .. });
                m.fruit_boat.is_some()
                    || m.float_on_sea.is_some()
                    || m.sun_part.as_ref().is_some_and(panel)
            });
        match self.mesh_shown.get(j) {
            Some(shown) if !live => shown,
            _ => &self.mesh_dyn[j],
        }
    }
    /// How high the collision a sand block appears with stands over the block.
    fn sand_rise(&self, c: &CompiledLevel, j: usize) -> f32 {
        c.level.meshes[c.moving_meshes[j].mesh]
            .motion
            .as_ref()
            .and_then(|m| m.sand_block.as_ref())
            .filter(|_| c.player_physics.sun_body)
            .map_or(0.0, |spec| self.mesh_dyn[j].sand.rise(spec))
    }
    fn mesh_scale(&self, c: &CompiledLevel, j: usize) -> Vec3 {
        if let Some(spec) = c.level.meshes[c.moving_meshes[j].mesh]
            .motion
            .as_ref()
            .and_then(|m| m.sand_block.as_ref())
        {
            return Vec3::new(1.0, self.mesh_dyn[j].sand.collision_scale(spec), 1.0);
        }
        if let Some(spec) = c.level.meshes[c.moving_meshes[j].mesh]
            .motion
            .as_ref()
            .and_then(|m| m.ride_cloud.as_ref())
        {
            let cloud = &self.mesh_state(c, j).ride_cloud;
            let scale = Vec3::new(cloud.scale, 1.0, cloud.scale);
            if c.player_physics.sun_body {
                scale * cloud.breath(spec)
            } else {
                scale
            }
        } else {
            Vec3::ONE
        }
    }
    /// Surface motion relative to the mesh pose, such as a conveyor belt.
    /// Rigid rotation and translation already carry the rider through the pose change.
    fn mesh_surface_velocity(&self, c: &CompiledLevel, j: usize) -> Vec3 {
        let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
        let Some(motion) = mesh.motion.as_ref() else {
            return mesh.surface_velocity;
        };
        if let Some(spec) = motion.ds_clock.as_ref().filter(|s| s.actor == "belt") {
            return motion.axis * self.mesh_dyn[j].ds_clock.belt_velocity(spec);
        }
        if let Some(spec) = motion.ttc.as_ref().filter(|s| s.actor == "treadmill") {
            return motion.axis * self.mesh_dyn[j].ttc.velocity * spec.scale * 30.0;
        }
        mesh.surface_velocity
    }
    /// Current pose of moving mesh `j`: its motion at the mesh clock, plus the seesaw tilt and the fall.
    fn mesh_pose(&self, c: &CompiledLevel, j: usize) -> (Vec3, Quat) {
        let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
        let d = self.mesh_state(c, j);
        if let Some(pose) = mesh.sampled_pose(d.sample_frame) {
            return pose;
        }
        if let Some(motion) = &mesh.motion {
            if let Some(spec) = &motion.ds_thwomp {
                return (
                    Vec3::new(mesh.position.x, d.ds_thwomp.position(spec), mesh.position.z),
                    Quat::from_euler(
                        EulerRot::XYZ,
                        mesh.rotation.x,
                        mesh.rotation.y,
                        mesh.rotation.z,
                    ),
                );
            }
            if let Some(spec) = &motion.ride_cloud {
                return (
                    d.ride_cloud.position + Vec3::Y * d.ride_cloud.displacement(spec),
                    d.ride_cloud.rotation,
                );
            }
            if motion.fruit_boat.is_some() {
                return (mesh.position, d.fruit_boat.rotation);
            }
            if motion.float_on_sea.is_some() {
                return (
                    mesh.position + Vec3::Y * d.float_on_sea.y_offset,
                    d.float_on_sea.rotation,
                );
            }
            if motion.lava_step {
                return (
                    mesh.position + motion.axis * d.lava_step.depth,
                    Quat::from_euler(
                        EulerRot::XYZ,
                        mesh.rotation.x,
                        mesh.rotation.y,
                        mesh.rotation.z,
                    ),
                );
            }
            if motion.rail_block.is_some()
                || motion
                    .normal_lift
                    .as_ref()
                    .is_some_and(|r| r.curve.is_some())
            {
                return (
                    d.normal_lift.collision_position,
                    d.normal_lift.collision_rotation,
                );
            }
            if motion.normal_lift.is_some() {
                return (
                    d.normal_lift.collision_position,
                    Quat::from_euler(
                        EulerRot::XYZ,
                        mesh.rotation.x,
                        mesh.rotation.y,
                        mesh.rotation.z,
                    ),
                );
            }
            if motion.ttc.is_some() {
                let (base, axis) = c.ttc_frames[j];
                return (
                    self.mesh_position(c, j),
                    Quat::from_axis_angle(axis, d.ttc.angle * std::f32::consts::TAU / 65536.0)
                        * base,
                );
            }
            if motion.ds_clock.is_some() {
                let (base, axis) = c.ttc_frames[j];
                return (
                    self.mesh_position(c, j),
                    crate::level::axis_rotation(axis, d.ds_clock.turned()) * base,
                );
            }
            if let (Some(spec), Some((position, rotation))) =
                (&motion.sun_part, c.sand_block_poses[j])
            {
                let (slide, turn) = d.part.pose(spec);
                return (position + rotation * slide, rotation * turn);
            }
            if let Some((position, rotation)) = c.sand_block_poses[j] {
                return (position + Vec3::Y * self.sand_rise(c, j), rotation);
            }
        }
        if let Some(a) = &mesh.assembly {
            let rotation = Quat::from_euler(
                EulerRot::XYZ,
                mesh.rotation.x,
                mesh.rotation.y,
                mesh.rotation.z,
            );
            let home = mesh.position + a.home_offset;
            let home_rotation = a
                .home_rotation
                .map_or(rotation, |r| Quat::from_euler(EulerRot::XYZ, r.x, r.y, r.z));
            let rate = (d.phase_time / a.step_seconds).clamp(0.0, 1.0);
            let (position, rotation) = match d.phase {
                1 => (
                    home.lerp(mesh.position, rate),
                    home_rotation.slerp(rotation, rate),
                ),
                2 | 4 => (mesh.position, rotation),
                3 => (
                    mesh.position.lerp(home, rate),
                    rotation.slerp(home_rotation, rate),
                ),
                _ => {
                    let (offset, turn) = a.float_at(d.float_frame, d.vel);
                    (
                        home + a.float_axis.normalize() * offset,
                        home_rotation * turn,
                    )
                }
            };
            return (position, rotation);
        }
        let (mut position, mut rotation) = mesh.pose(d.clock * c.time_scale);
        if let Some(motion) = mesh
            .motion
            .as_ref()
            .filter(|m| c.player_physics.sun_body && m.kind == "rotate")
        {
            // TRollBlock keeps its angle between 0 and 360 degrees.
            let turned = motion.speed * d.clock * c.time_scale;
            let turned = normal_lift::table_angle(turned.to_degrees().rem_euclid(360.0));
            let r = mesh.rotation;
            let base = Quat::from_euler(EulerRot::XYZ, r.x, r.y, r.z);
            rotation = crate::level::axis_rotation(motion.axis.normalize(), turned) * base;
        }
        if let Some(motion) = mesh.motion.as_ref().filter(|m| m.sm64.is_some()) {
            (position, rotation) = d.sm64.pose(motion, position, rotation);
        }
        if mesh.motion.as_ref().is_some_and(|m| m.kind == "seesaw") {
            rotation *= Quat::from_rotation_x(d.ticks * std::f32::consts::TAU / 65536.0);
        }
        position.y -= d.fall;
        (position, rotation)
    }
    /// The position `mesh_pose` gives, for callers that need no rotation: the
    /// observation asks for every moving mesh's on every control.
    fn mesh_position(&self, c: &CompiledLevel, j: usize) -> Vec3 {
        let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
        let d = self.mesh_state(c, j);
        if let Some(motion) = &mesh.motion {
            if motion.sampled_rotation.is_some() || motion.fruit_boat.is_some() {
                return mesh.position;
            }
            if motion.float_on_sea.is_some() {
                return mesh.position + Vec3::Y * d.float_on_sea.y_offset;
            }
            if motion.lava_step {
                return mesh.position + motion.axis * d.lava_step.depth;
            }
            if let Some(spec) = &motion.ds_thwomp {
                return Vec3::new(mesh.position.x, d.ds_thwomp.position(spec), mesh.position.z);
            }
            if let Some(spec) = &motion.ride_cloud {
                return d.ride_cloud.position + Vec3::Y * d.ride_cloud.displacement(spec);
            }
            if motion.rail_block.is_some() || motion.normal_lift.is_some() {
                return d.normal_lift.collision_position;
            }
            if matches!(
                motion.sm64,
                Some(crate::level::Sm64Motion::FallingWall { .. })
            ) {
                return mesh.position + Vec3::Y * d.sm64.shake();
            }
            if let Some(spec) = &motion.ds_clock {
                let shift = d.ds_clock.displacement(spec);
                return mesh.position
                    + match spec.actor.as_str() {
                        "cube" | "elevator" => Vec3::Y * shift,
                        "plunger" => motion.axis.normalize() * shift,
                        _ => Vec3::ZERO,
                    };
            }
            if let Some(spec) = &motion.ttc {
                return mesh.position
                    + match spec.actor.as_str() {
                        "rotating_solid" | "pit_block" | "elevator" => {
                            Vec3::Y * d.ttc.offset * spec.scale
                        }
                        "moving_bar" => motion.axis * d.ttc.offset * spec.scale,
                        _ => Vec3::ZERO,
                    };
            }
            if let (Some(spec), Some((position, rotation))) =
                (&motion.sun_part, c.sand_block_poses[j])
            {
                return position + rotation * d.part.pose(spec).0;
            }
            if let Some((position, _)) = c.sand_block_poses[j] {
                return position + Vec3::Y * self.sand_rise(c, j);
            }
        }
        if mesh.assembly.is_some() {
            return self.mesh_pose(c, j).0;
        }
        let mut position = mesh.position_at(d.clock * c.time_scale);
        position.y -= d.fall;
        position
    }
    /// Whether moving mesh `j` exists and is solid now (assembly parts are not while flying, asleep or gone).
    fn mesh_solid(&self, c: &CompiledLevel, j: usize) -> bool {
        let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
        if mesh
            .motion
            .as_ref()
            .is_some_and(|m| m.sunshine_rail().is_some())
        {
            return self.mesh_dyn[j].normal_lift.solid();
        }
        if mesh.motion.as_ref().is_some_and(|m| m.sand_block.is_some()) {
            return self.mesh_dyn[j].sand.solid();
        }
        if let Some(spec) = mesh.motion.as_ref().and_then(|m| m.sun_part.as_ref()) {
            return self.mesh_dyn[j].part.solid(spec);
        }
        if mesh.motion.as_ref().is_some_and(|m| m.drop_cycle.is_some()) {
            // It rests on him while he is flat.
            return !self.blow_flattens();
        }
        if mesh.assembly.is_none() {
            return true;
        }
        let d = &self.mesh_dyn[j];
        matches!(d.phase, 0 | 2) && self.mesh_awake(c, j)
    }
    /// Assembly parts with a `sleep_signal` exist only while it is on.
    fn mesh_awake(&self, c: &CompiledLevel, j: usize) -> bool {
        c.moving_sleep[j].is_none_or(|s| self.signals[s])
    }
    /// Whether moving mesh `j` is drawn (assembly parts are hidden when asleep or vanished).
    pub(crate) fn mesh_visible(&self, c: &CompiledLevel, j: usize) -> bool {
        let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
        if mesh.motion.as_ref().is_some_and(|m| m.ride_cloud.is_some()) {
            return self.mesh_dyn[j].ride_cloud.draw;
        }
        if mesh.motion.as_ref().is_some_and(|m| m.sand_block.is_some()) {
            return self.mesh_dyn[j].sand.solid();
        }
        if mesh
            .motion
            .as_ref()
            .is_some_and(|m| m.sunshine_rail().is_some())
        {
            return self.mesh_dyn[j].normal_lift.visible();
        }
        mesh.assembly.is_none() || (self.mesh_dyn[j].phase != 4 && self.mesh_awake(c, j))
    }
    /// One substep of a Super Mario 64 DS mechanism or Thwomp, which run their actors' methods
    /// at 30 Hz.
    #[inline(always)]
    fn tick_ds_actor(&mut self, j: usize, motion: &crate::level::Motion, time_scale: f32) {
        let d = &mut self.mesh_dyn[j];
        d.acc += DT * time_scale;
        while d.acc >= CONTROL_DT - 1e-6 {
            d.acc -= CONTROL_DT;
            if let Some(spec) = &motion.ds_thwomp {
                d.ds_thwomp.tick(spec, &mut self.ds_rng);
            } else if let Some(spec) = &motion.ds_clock {
                d.ds_clock.tick(spec, &mut self.ds_rng);
            }
        }
    }

    /// Advances the dynamic state of every moving mesh by one substep.
    ///
    /// * Free-running meshes just advance their clock.
    /// * A `trigger_delay` mesh waits (clock 0) until the character has stood on it for that long,
    ///   then travels; at the end of a `path_once` trip it parks, falls (`fall_gravity`), goes back
    ///   once vacated (`trigger_return`), or resets after `reset_seconds` without anyone on it.
    /// * A seesaw runs SM64's `bhv_seesaw_platform_update` at 30 Hz: it tilts towards the character
    ///   standing on it and otherwise oscillates back to level.
    /// * Assembly parts (Galaxy's `AssemblyBlock`) run their wait/assemble/vanish or return cycle.
    fn update_mesh_dynamics(&mut self, c: &CompiledLevel) {
        for &j in &c.ds_random_order {
            if let Some(motion) = &c.level.meshes[c.moving_meshes[j].mesh].motion {
                self.tick_ds_actor(j, motion, c.time_scale);
            }
        }
        let mut master_treadmill = None;
        for j in 0..c.moving_meshes.len() {
            let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
            if let Some(a) = &mesh.assembly {
                let awake = self.mesh_awake(c, j);
                let distance = self.position.distance(mesh.position);
                let dead = self.terminated;
                let d = &mut self.mesh_dyn[j];
                d.phase_time += DT;
                if !awake {
                    if d.phase != 4 {
                        d.phase = 0;
                        d.phase_time = 0.0;
                    }
                    continue;
                }
                match d.phase {
                    0 if distance < a.search_distance && !dead => {
                        d.phase = 1;
                        d.phase_time = 0.0;
                    }
                    1 if d.phase_time >= a.step_seconds => {
                        d.phase = 2;
                        d.phase_time = 0.0;
                    }
                    2 => match a.timer_seconds {
                        Some(t) if d.phase_time >= t => d.phase = 4,
                        None if distance > a.search_distance + 0.5 && !dead => {
                            d.phase = 3;
                            d.phase_time = 0.0;
                        }
                        _ => {}
                    },
                    3 if d.phase_time >= a.step_seconds => {
                        d.phase = 0;
                        d.phase_time = 0.0;
                    }
                    _ => {}
                }
                // Only the few that are near need the pose of this frame: `mesh_pose` works it out.
                if d.phase == 0 {
                    d.float_frame = (d.phase_time * 60.0 + 1e-4).floor() as u32;
                }
                continue;
            }
            let Some(motion) = &mesh.motion else { continue };
            if let Some(rotation) = &motion.sampled_rotation {
                let standing =
                    self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j);
                let d = &mut self.mesh_dyn[j];
                if rotation.on_contact && d.sample_frame == 0 && d.acc == 0.0 && !standing {
                    continue;
                }
                d.acc += DT * c.time_scale;
                while d.acc >= CONTROL_DT - 1e-6 {
                    d.acc -= CONTROL_DT;
                    d.sample_frame += 1;
                }
                continue;
            }
            if motion.ds_thwomp.is_some() || motion.ds_clock.is_some() {
                // With the measured clock they have already moved, in the game's order.
                if c.ds_random_order.is_empty() {
                    self.tick_ds_actor(j, motion, c.time_scale);
                }
                continue;
            }
            if let Some(spec) = &motion.sm64 {
                if !matches!(spec, crate::level::Sm64Motion::Track { .. }) {
                    // Mario's distance is from his feet.
                    let feet = self.position - self.up * self.body_radius();
                    let distance = feet.distance(mesh.position);
                    let d = &mut self.mesh_dyn[j];
                    d.acc += DT * c.time_scale;
                    while d.acc >= CONTROL_DT - 1e-6 {
                        d.acc -= CONTROL_DT;
                        d.sm64.tick(spec, distance);
                    }
                    continue;
                }
            }
            if let Some(spec) = &motion.ride_cloud {
                let standing = self
                    .sun_rides(j, self.mesh_dyn[j].ride_cloud.riding)
                    .unwrap_or(
                        self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j),
                    );
                let rises = self.sun_rises();
                let d = &mut self.mesh_dyn[j];
                d.acc += DT * c.time_scale;
                while d.acc >= c.sun_actor_dt - 1e-6 {
                    d.acc -= c.sun_actor_dt;
                    d.ride_cloud.through = rises;
                    d.ride_cloud.tick(spec, mesh.position, standing);
                }
                continue;
            }
            if let Some(spec) = &motion.fruit_boat {
                let standing =
                    self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j);
                let feet = self.position - self.up * self.body_radius();
                let d = &mut self.mesh_dyn[j];
                d.acc += DT * c.time_scale;
                while d.acc >= c.sun_actor_dt - 1e-6 {
                    d.acc -= c.sun_actor_dt;
                    d.fruit_boat
                        .tick(spec, mesh.position, mesh.rotation.y, feet, standing);
                }
                continue;
            }
            if let Some(spec) = &motion.float_on_sea {
                let standing =
                    self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j);
                let feet = self.position - self.up * self.body_radius();
                let default_rot = Quat::from_euler(
                    EulerRot::XYZ,
                    mesh.rotation.x,
                    mesh.rotation.y,
                    mesh.rotation.z,
                );
                let d = &mut self.mesh_dyn[j];
                d.acc += DT * c.time_scale;
                while d.acc >= c.sun_actor_dt - 1e-6 {
                    d.acc -= c.sun_actor_dt;
                    d.float_on_sea
                        .tick(spec, mesh.position, default_rot, feet, standing);
                }
                continue;
            }
            if motion.lava_step {
                let standing =
                    self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j);
                let d = &mut self.mesh_dyn[j];
                d.acc += DT * c.time_scale;
                while d.acc >= 0.5 * CONTROL_DT - 1e-6 {
                    d.acc -= 0.5 * CONTROL_DT;
                    d.lava_step.tick(standing);
                }
                continue;
            }
            if let Some(spec) = &motion.sun_part {
                let rises = self.sun_rises();
                let d = &mut self.mesh_dyn[j];
                d.acc += DT * c.time_scale;
                while d.acc >= c.sun_actor_dt - 1e-6 {
                    d.acc -= c.sun_actor_dt;
                    d.part.tick(spec, rises);
                }
                continue;
            }
            if let Some(spec) = &motion.sand_block {
                let near = self.mesh_dyn[j].sand.touched;
                let standing = self.sun_is_on(j).map(|on| on && near).unwrap_or(
                    self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j),
                );
                let d = &mut self.mesh_dyn[j];
                d.acc += DT * c.time_scale;
                while d.acc >= c.sun_actor_dt - 1e-6 {
                    d.acc -= c.sun_actor_dt;
                    d.sand.tick(spec, standing);
                }
                continue;
            }
            if let Some(rail) = motion.sunshine_rail() {
                let standing = self
                    .sun_rides(j, self.mesh_dyn[j].normal_lift.riding)
                    .unwrap_or(
                        self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j),
                    );
                let d = &mut self.mesh_dyn[j];
                d.acc += DT * c.time_scale;
                while d.acc >= c.sun_actor_dt - 1e-6 {
                    d.acc -= c.sun_actor_dt;
                    d.normal_lift.tick(rail, mesh.position, standing);
                }
                continue;
            }
            if let Some(spec) = &motion.ttc {
                let d = &mut self.mesh_dyn[j];
                if spec.actor == "treadmill" {
                    if let Some(master) = master_treadmill {
                        d.ttc = master;
                        continue;
                    }
                }
                d.acc += DT * c.time_scale;
                while d.acc >= CONTROL_DT - 1e-6 {
                    d.acc -= CONTROL_DT;
                    d.ttc.tick(spec, &mut self.ttc_rng);
                }
                if spec.actor == "treadmill" {
                    master_treadmill = Some(d.ttc);
                }
                continue;
            }
            let standing =
                self.grounded && matches!(self.support, Some(Support::Mesh(k)) if k == j);
            let player = self.position;
            let d = &mut self.mesh_dyn[j];
            if motion.kind == "seesaw" {
                d.acc += DT;
                while d.acc >= CONTROL_DT - 1e-6 {
                    d.acc -= CONTROL_DT;
                    seesaw_frame(d, standing, mesh, motion, player);
                }
                continue;
            }
            let Some(delay) = motion.trigger_delay else {
                // Free-running mesh. Absent activation (`Always`) runs the clock
                // from stage entry; `Distance` starts it once the player comes
                // within `meters` of the mesh. Center's `KoopaVs3RotateStepD` is
                // left camera-dependent and deferred (no route-specific phase
                // injection), so it keeps free-running here and is overridden at
                // impact by GALAXY_FIRE_USE_DISK_ANGLE.
                let active = match mesh.motion.as_ref().and_then(|m| m.activation.as_ref()) {
                    None | Some(crate::level::MeshActivation::Always) => true,
                    Some(crate::level::MeshActivation::Distance { meters }) => {
                        self.position.distance(mesh.position) <= *meters
                    }
                    Some(crate::level::MeshActivation::Beyond { direction, offset }) => {
                        d.clock > 0.0 || player.dot(*direction) >= *offset
                    }
                };
                if active {
                    d.clock += DT;
                }
                continue;
            };
            let duration = if motion.path_once {
                motion.path_duration()
            } else {
                f32::INFINITY
            };
            let reset = |d: &mut MeshDyn| *d = MeshDyn::default();
            match d.mode {
                0 => {
                    if standing {
                        d.stand += DT;
                        if d.stand >= delay {
                            d.mode = 1;
                        }
                    } else {
                        d.stand = 0.0;
                    }
                }
                1 => {
                    let before = d.clock;
                    d.clock += DT;
                    if let Some(spec) = &motion.sm64 {
                        d.acc += DT;
                        while d.acc >= CONTROL_DT - 1e-6 {
                            d.acc -= CONTROL_DT;
                            let (from, to) = (before.min(duration), d.clock.min(duration));
                            let step = motion.path_position(mesh.position, to)
                                - motion.path_position(mesh.position, from);
                            d.sm64.steer(spec, step);
                        }
                        // An abandoned platform starts over wherever it has got to.
                        d.idle = if standing { 0.0 } else { d.idle + DT };
                        if motion.reset_seconds.is_some_and(|s| d.idle >= s) {
                            reset(d);
                            continue;
                        }
                    }
                    if d.clock >= duration {
                        d.clock = duration;
                        d.idle = 0.0;
                        d.mode = if motion.fall_gravity.is_some() {
                            4
                        } else if motion.trigger_return || motion.reset_seconds.is_some() {
                            2
                        } else {
                            6
                        };
                    }
                }
                2 => {
                    if standing {
                        d.idle = 0.0;
                    } else {
                        d.idle += DT;
                        if motion.trigger_return {
                            d.mode = 3;
                        } else if motion.reset_seconds.is_some_and(|s| d.idle >= s) {
                            reset(d);
                        }
                    }
                }
                3 => {
                    d.clock -= DT;
                    if d.clock <= 0.0 {
                        d.clock = 0.0;
                        d.mode = 5;
                    }
                }
                4 => {
                    d.fall_vel += motion.fall_gravity.unwrap_or(0.0) * DT;
                    d.fall += d.fall_vel * DT;
                    if standing {
                        d.idle = 0.0;
                    } else {
                        d.idle += DT;
                        if motion.reset_seconds.is_some_and(|s| d.idle >= s) {
                            reset(d);
                        }
                    }
                }
                5 if !standing => {
                    d.mode = 0;
                    d.stand = 0.0;
                }
                _ => {}
            }
        }
        for tree in &c.trees {
            if tree.rests(tree.leaves.iter().map(|&j| &self.mesh_dyn[j].part)) {
                for &j in &tree.leaves {
                    self.mesh_dyn[j].part.sleep();
                }
            }
        }
    }
    /// Climbing a pole: returns the velocity that holds the character on it (or None) and whether
    /// the pole consumed the jump button.
    #[inline(never)]
    fn update_pole(
        &mut self,
        c: &CompiledLevel,
        action: &[f32; 5],
        jump: bool,
        crouch: bool,
    ) -> (Option<Vec3>, bool) {
        self.pole_block = (self.pole_block - DT).max(0.0);
        let Some(k) = self.pole else {
            return (None, false);
        };
        if self.n64_driven.is_some()
            || self.sun_driven.is_some()
            || self
                .ds_driven
                .is_some_and(|driven| self.ds_ready(&driven.body))
        {
            // The game's own collision holds him on it.
            return (None, false);
        }
        let pole = &c.level.poles[k];
        if c.sunshine_pole {
            // `TMario::barWait` / `TMario::barClimb` (`doldecomp/sms src/Player/MarioSpecial.cpp:22-175`,
            // `MarioInit.cpp:708-712`): `mClimbSp = 0.035`, `mRotateSp = 3.0`, stick in [-128, 128]
            // at 30 Hz and 0.01 m/unit.
            const SMS_STICK: f32 = 128.0;
            const SMS_UNIT: f32 = 0.01;
            const SMS_CLIMB_SP: f32 = 0.035;
            const SMS_ROTATE_SP: f32 = 3.0;
            if jump {
                // `mInput & 0x2`: step back 200 u, flip 180 deg, enter wall-jump.
                self.pole = None;
                self.pole_block = 0.4;
                self.position -= self.facing * (200.0 * SMS_UNIT);
                self.facing = -self.facing;
                self.velocity = self.facing * 10.0 + self.up * 12.0;
                self.coyote = 0.0;
                return (None, true);
            }
            if crouch || self.health == 0 || self.pole_pos <= 100.0 * SMS_UNIT {
                // `mInput & 0x8000` or `mHolderHeightDiff <= 100.0f`: release with -2 u/frame (-0.6 m/s).
                self.pole = None;
                self.pole_block = 0.4;
                self.position -= self.facing * (200.0 * SMS_UNIT);
                self.velocity = -self.facing * 0.6;
                return (None, true);
            }
            let stick_v = action[1] * SMS_STICK;
            let stick_h = action[0] * SMS_STICK;
            if stick_v > 16.0 {
                // `barClimb`: `mPosition.y += mStickV * mClimbSp` per 30 Hz frame.
                self.pole_slide = 0.0;
                self.pole_pos += stick_v * SMS_CLIMB_SP * SMS_UNIT * 30.0 * DT;
                if self.pole_pos > pole.height {
                    // Exiting top of pole transitions to `MARIO_STATUS_JUMP` with zero horizontal speed.
                    self.pole = None;
                    self.pole_block = 0.4;
                    self.position = pole.position + Vec3::Y * pole.height;
                    self.velocity = self.up * 11.0;
                    self.coyote = 0.0;
                    return (None, true);
                }
            } else if stick_v < -16.0 {
                // `barWait` slip: `mVel.y += mStickV / 512.0f` per 30 Hz frame.
                let accel = (-stick_v / 512.0) * SMS_UNIT * 30.0 * 30.0;
                self.pole_slide = (self.pole_slide + accel * DT).min(4.8);
                self.pole_pos -= self.pole_slide * DT;
            } else {
                self.pole_slide = 0.0;
            }
            if stick_h.abs() > 1e-3 {
                // `mFaceAngle.y += (s16)(mStickH * mRotateSp)` per 30 Hz frame.
                let d_yaw =
                    (stick_h * SMS_ROTATE_SP) * (std::f32::consts::TAU / 65536.0) * 30.0 * DT;
                let rot = Quat::from_axis_angle(self.up, d_yaw);
                self.facing = (rot * self.facing).normalize_or(self.facing);
            }
            let target = pole.position + Vec3::Y * self.pole_pos;
            return (Some((target - self.position) / DT), true);
        }
        if jump {
            // A wall kick away from the pole (`act_holding_pole`: A press).
            self.pole = None;
            self.pole_block = 0.4;
            self.facing = -self.facing;
            self.velocity = self.facing * 10.0 + self.up * 12.0;
            self.coyote = 0.0;
            return (None, true);
        }
        if crouch || self.health == 0 {
            // Z lets go (`ACT_SOFT_BONK`, forward speed -2 units/frame).
            self.pole = None;
            self.pole_block = 0.4;
            self.velocity = -self.facing * 0.6;
            return (None, true);
        }
        let stick = action[1];
        if stick > 0.25 {
            // `oMarioPolePos += stickY / 8` units per frame at a full stick of 64.
            self.pole_slide = 0.0;
            self.pole_pos += 2.4 * stick * DT;
        } else if stick < -0.25 {
            // The slide speed grows by `2 * stickY / 256` units/frame per frame up to 16 units/frame.
            self.pole_slide = (self.pole_slide + 4.5 * -stick * DT).min(4.8);
            self.pole_pos -= self.pole_slide * DT;
        } else {
            self.pole_slide = 0.0;
        }
        self.pole_pos = self.pole_pos.min(pole.height - 1.0);
        if self.pole_pos <= BODY_RADIUS {
            self.pole = None;
            self.pole_block = 0.4;
            self.velocity = Vec3::ZERO;
            return (None, false);
        }
        let target = pole.position + Vec3::Y * self.pole_pos;
        (Some((target - self.position) / DT), true)
    }
    /// An airborne character touching a pole grabs it (`interact_pole`).
    fn try_grab_pole(&mut self, c: &CompiledLevel) {
        if let Some(k) = self.pole {
            // Like SM64 set_pole_position after its ceiling clamp, keep the
            // hidden anchor at the resolved body height. Upward input must not
            // wind it through a ceiling and pull the body onto the far side.
            self.pole_pos = self.position.y - c.level.poles[k].position.y;
            return;
        }
        if self.grounded || self.coyote > 0.0 || self.terminated || self.pole_block > 0.0 {
            return;
        }
        if self.n64_driven.is_some()
            || self.sun_driven.is_some()
            || self
                .ds_driven
                .is_some_and(|driven| self.ds_ready(&driven.body))
        {
            return;
        }
        for &k in &c.poles {
            let pole = &c.level.poles[k];
            let dx = self.position.x - pole.position.x;
            let dz = self.position.z - pole.position.z;
            let reach = pole.radius + 0.37;
            let height = self.position.y - pole.position.y;
            if dx * dx + dz * dz < reach * reach && height > BODY_RADIUS && height < pole.height {
                self.pole = Some(k);
                self.pole_pos = height.min(pole.height - 1.0);
                self.pole_slide = 0.0;
                self.velocity = Vec3::ZERO;
                self.position.x = pole.position.x;
                self.position.z = pole.position.z;
                self.coyote = 0.0;
                self.ground_pound = false;
                self.long_jump = false;
                self.air_reaction = None;
                break;
            }
        }
    }
    /// Flame jets (`bhvFlamethrower`): idle until the character is close, then a jet for a while.
    #[inline(never)]
    fn update_flame_jets(&mut self, c: &CompiledLevel) {
        for k in 0..c.jets.len() {
            let hazard = &c.level.hazards[c.jets[k].hazard];
            let Some(spec) = &hazard.flame_jet else {
                continue;
            };
            if self.jet_time[k] < 0.0 {
                if self.position.distance(hazard.position) >= spec.trigger_distance {
                    continue;
                }
                self.jet_time[k] = 0.0;
            }
            self.jet_time[k] += DT * c.time_scale;
            let t = self.jet_time[k];
            if t >= spec.full_seconds + spec.shrink_seconds + spec.rest_seconds {
                self.jet_time[k] = -1.0;
                continue;
            }
            if t >= spec.full_seconds + spec.shrink_seconds {
                continue;
            }
            let mut length = spec.range * (t / spec.grow_seconds).min(1.0);
            if t > spec.full_seconds {
                // The flames' lifetime falls from 15 to 2 frames while the jet dies out.
                let f = (t - spec.full_seconds) / spec.shrink_seconds.max(1e-6);
                length *= 1.0 - f * (13.0 / 15.0);
            }
            let front = if spec.angular_speed != 0.0 {
                Quat::from_axis_angle(Vec3::Y, spec.angular_speed * self.time) * c.jets[k].front
            } else {
                c.jets[k].front
            };
            let segment = front * length;
            let along = ((self.position - hazard.position).dot(segment)
                / segment.length_squared().max(1e-12))
            .clamp(0.0, 1.0);
            let offset = self.position - (hazard.position + segment * along);
            if offset.length_squared() < (BODY_RADIUS + spec.radius).powi(2) {
                self.flame_damage(c, offset);
            } else if let (Some(tip_off), Some(tip_r)) = (spec.tip_offset, spec.tip_radius) {
                // `LavaSteam.cpp`: detached `0.70 m` sphere at `4.0 m` above the `3.3 m` shaft.
                let scale = (length / spec.range.max(1e-6)).clamp(0.0, 1.0);
                let tip_pos = hazard.position + front * (tip_off * scale);
                let tip_offset = self.position - tip_pos;
                if tip_offset.length_squared() < (BODY_RADIUS + tip_r * scale).powi(2) {
                    self.flame_damage(c, tip_offset);
                }
            }
        }
    }
    fn rail_up(&self, c: &CompiledLevel, index: usize, point: Vec3) -> Vec3 {
        c.electric_rails[index]
            .fixed_up
            .unwrap_or_else(|| -self.gravity_here(c, point))
            .normalize_or(Vec3::Y)
    }
    #[inline(never)]
    fn update_electric_rails(&mut self, c: &CompiledLevel, squat: bool) {
        let shock = c.character_physics[self.avatar.character as usize].galaxy_shock;
        let body_radius = self.body_radius();
        for (k, compiled) in c.electric_rails.iter().enumerate() {
            if compiled.disable.is_some_and(|s| self.signals[s]) {
                self.electric_disabled[k] = true;
            }
            if compiled.sleep.is_some_and(|s| !self.signals[s]) {
                continue;
            }
            if self.position.cmplt(compiled.min).any() || self.position.cmpgt(compiled.max).any() {
                continue;
            }
            let rail = c.level.hazards[compiled.hazard]
                .electric_rail
                .as_ref()
                .unwrap();
            if self.electric_disabled[k] {
                if rail.inactive_post_push {
                    // Petari `ElectricRailPoint::attackSensor`: inactive posts push Mario out
                    // (`sendMsgPush`) without dealing electric damage.
                    let min_dist = body_radius + 0.35;
                    for &point in &compiled.posts {
                        let offset = self.position - point;
                        let dist_sq = offset.length_squared();
                        if dist_sq < min_dist * min_dist {
                            let radial = (offset - self.up * offset.dot(self.up))
                                .normalize_or(offset.normalize_or(self.facing));
                            self.position = point + radial * min_dist;
                            let into = self.velocity.dot(radial);
                            if into < 0.0 {
                                self.velocity -= radial * into;
                            }
                        }
                    }
                }
                continue;
            }
            for layer in 0..rail.layers {
                if !squat {
                    for edge in rail.path.windows(2) {
                        let a = edge[0] + self.rail_up(c, k, edge[0]) * layer as f32;
                        let b = edge[1] + self.rail_up(c, k, edge[1]) * layer as f32;
                        let segment = b - a;
                        let from = shock.map_or(self.position, |rule| self.shock_centre(rule));
                        let near = a + segment
                            * ((from - a).dot(segment) / segment.length_squared().max(1e-12))
                                .clamp(0.0, 1.0);
                        let touches = shock.map_or_else(
                            || {
                                self.position.distance_squared(near)
                                    < (body_radius + rail.radius).powi(2)
                            },
                            |rule| self.shock_reaches(rule, near, rail.radius),
                        );
                        if touches {
                            self.electric_damage(shock, self.position - near);
                            break;
                        }
                    }
                }
                // Endpoint actors keep their initial layer positions and still
                // attack a crouching player (35 game units).
                let start = layer as usize * rail.posts.len();
                for &point in &compiled.posts[start..start + rail.posts.len()] {
                    let touches = shock.map_or_else(
                        || self.position.distance_squared(point) < (body_radius + 0.35).powi(2),
                        |rule| self.shock_reaches(rule, point, 0.35),
                    );
                    if touches {
                        self.electric_damage(shock, self.position - point);
                        break;
                    }
                }
            }
        }
    }
    /// Recovery hearts heal while touched: one health unit per spin, and the spin rate grows with speed
    /// (`bhv_recovery_heart_loop`: `healCounter += 4` per turn, 4 counter units per health unit).
    #[inline(never)]
    fn update_hearts(&mut self, c: &CompiledLevel) {
        for &i in &c.hearts {
            let heart = &c.level.hearts[i];
            let touched = self.position.distance(heart.position) < heart.radius + BODY_RADIUS;
            if heart.kind == "ds" {
                self.heart_cooldown[i] = (self.heart_cooldown[i] - DT).max(0.0);
                if touched {
                    if !self.heart_touched[i] {
                        self.heart_cooldown[i] = 0.0;
                    }
                    if self.heart_cooldown[i] <= 1e-5 {
                        let units =
                            ((self.velocity - self.up * self.velocity.dot(self.up)).length() / 0.3)
                                .floor() as u32;
                        let amount = if units >= 8 { (units - 8) / 4 + 1 } else { 1 };
                        self.recover_hp(amount);
                        self.heart_cooldown[i] = 3.0;
                    }
                }
                self.heart_touched[i] = touched;
            } else if touched {
                let units_per_frame =
                    (self.velocity - self.up * self.velocity.dot(self.up)).length() * 100.0 / 30.0;
                let spins_per_second = 30.0 * (200.0 * units_per_frame + 1000.0) / 65536.0;
                self.heal_acc += spins_per_second * DT;
            }
        }
        while self.heal_acc >= 1.0 {
            self.heal_acc -= 1.0;
            self.recover_hp(1);
        }
    }
    /// The active damaging segments of flame jets, fire bars and electric rails, per hazard index:
    /// `(start, end, radius)`. Used by the JSON snapshot and the native renderer.
    pub fn hazard_segment_list(&self, c: &CompiledLevel) -> Vec<(usize, Vec<Segment>)> {
        let mut out = Vec::new();
        for (k, jet) in c.jets.iter().enumerate() {
            let hazard = &c.level.hazards[jet.hazard];
            let spec = hazard.flame_jet.as_ref().unwrap();
            let t = self.jet_time[k];
            if t < 0.0 || t >= spec.full_seconds + spec.shrink_seconds {
                continue;
            }
            let mut length = spec.range * (t / spec.grow_seconds).min(1.0);
            if t > spec.full_seconds {
                length *=
                    1.0 - (t - spec.full_seconds) / spec.shrink_seconds.max(1e-6) * (13.0 / 15.0);
            }
            let front = Quat::from_axis_angle(Vec3::Y, spec.angular_speed * self.time) * jet.front;
            out.push((
                jet.hazard,
                vec![(
                    hazard.position,
                    hazard.position + front * length,
                    spec.radius,
                )],
            ));
        }
        for (k, bar) in c.fire_bars.iter().enumerate() {
            if bar.sleep.is_some_and(|s| !self.signals[s]) {
                continue;
            }
            let hazard = &c.level.hazards[bar.hazard];
            let spec = hazard.fire_bar.as_ref().unwrap();
            if spec.near.is_some() && !self.fire_awake[k] {
                continue;
            }
            let front = Quat::from_axis_angle(bar.up, self.fire_angle[k]) * bar.front;
            let tip = spec.stick_distance + spec.ball_spacing * (spec.balls - 1) as f32;
            let lift = bar.up * spec.lift;
            let sticks = (0..spec.sticks)
                .map(|stick| {
                    let direction = Quat::from_axis_angle(
                        bar.up,
                        std::f32::consts::TAU * stick as f32 / spec.sticks as f32,
                    ) * front;
                    (
                        hazard.position + direction * spec.stick_distance + lift,
                        hazard.position + direction * tip + lift,
                        spec.sensor_radius,
                    )
                })
                .collect();
            out.push((bar.hazard, sticks));
        }
        for (k, compiled) in c.electric_rails.iter().enumerate() {
            if self.electric_disabled[k] || compiled.sleep.is_some_and(|s| !self.signals[s]) {
                continue;
            }
            let hazard = &c.level.hazards[compiled.hazard];
            let rail = hazard.electric_rail.as_ref().unwrap();
            let mut rails = Vec::new();
            for layer in 0..rail.layers {
                for edge in rail.path.windows(2) {
                    rails.push((
                        edge[0] + self.rail_up(c, k, edge[0]) * layer as f32,
                        edge[1] + self.rail_up(c, k, edge[1]) * layer as f32,
                        rail.radius,
                    ));
                }
                let start = layer as usize * rail.posts.len();
                for &p in &compiled.posts[start..start + rail.posts.len()] {
                    rails.push((p, p, 0.35));
                }
            }
            out.push((compiled.hazard, rails));
        }
        out
    }
    pub fn in_special_transit(&self) -> bool {
        self.gravity_road.is_some() || self.launcher.is_some()
    }
    pub fn active_signal_count(&self) -> u32 {
        self.signals.iter().filter(|&&b| b).count() as u32
    }
    pub fn json(&self, c: &CompiledLevel) -> serde_json::Value {
        let mut json = serde_json::to_value(self).unwrap();
        if self.foot_rules.is_some_and(|foot| foot.hang) {
            json["galaxy_hang"] = serde_json::json!({
                "hanging": self.galaxy_hang.is_active(),
                "phase": self.galaxy_hang.phase(),
                "frames": self.galaxy_hang.frames(),
                "cooldown": self.galaxy_hang.cooldown,
            });
        }
        if c.level.yoshi.is_some_and(|spec| spec.measured_tongue) {
            json["yoshi_tongue_reach"] =
                serde_json::json!(self.yoshi_tongue.map_or(0.0, |shot| shot.reach()));
            json["yoshi_tongue_phase"] =
                serde_json::json!(self.yoshi_tongue.map(|tongue| tongue.phase()));
        }
        if c.level.yoshi.is_some_and(|spec| spec.panic.is_some()) {
            json["yoshi_fleeing"] = serde_json::json!(self.yoshi_panic.is_some());
        }
        if let Some(air) = &self.sunshine_air {
            json["air"] = serde_json::json!({
                "remaining": air.remaining, "capacity": air.capacity,
                "fraction": air.fraction(), "underwater": air.underwater,
            });
        }
        json["launcher"] = serde_json::json!(self
            .launcher
            .map(|i| &c.level.launchers[c.launchers[i].index].id));
        json["gravity_road"] = serde_json::json!(self
            .gravity_road
            .map(|i| &c.level.gravity_roads[c.gravity_roads[i].index].id));
        json["disabled_gravity_roads"] = serde_json::json!(c
            .gravity_roads
            .iter()
            .enumerate()
            .filter(|(i, _)| self.road_disabled[*i])
            .map(|(_, r)| &c.level.gravity_roads[r.index].id)
            .collect::<Vec<_>>());
        json["wet_enemies"] = serde_json::json!(c
            .enemies
            .iter()
            .filter(|&&i| self.enemy_wet[i] > 0.0 && self.enemy_health[i] > 0)
            .map(|&i| &c.level.enemies[i].id)
            .collect::<Vec<_>>());
        // Render the actual runtime collision segments, including trigger timers
        // and sleep signals, rather than reimplementing them in each viewer.
        let segments: std::collections::BTreeMap<String, Vec<serde_json::Value>> = self
            .hazard_segment_list(c)
            .into_iter()
            .map(|(hazard, list)| {
                (
                    c.level.hazards[hazard].id.clone(),
                    list.into_iter()
                        .map(|(start, end, radius)| serde_json::json!({"start": start, "end": end, "radius": radius}))
                        .collect(),
                )
            })
            .collect();
        json["hazard_segments"] = serde_json::json!(segments);
        json["lava_prominences"] = serde_json::json!(c
            .lava_prominences
            .iter()
            .enumerate()
            .map(|(k, p)| (&c.level.hazards[p.index].id, &self.lava_prominences[k]))
            .collect::<std::collections::BTreeMap<_, _>>());
        json["lava_prominence_triples"] = serde_json::json!(c
            .lava_prominence_triples
            .iter()
            .enumerate()
            .map(|(k, p)| (
                &c.level.hazards[p.index].id,
                &self.lava_prominence_triples[k]
            ))
            .collect::<std::collections::BTreeMap<_, _>>());
        json["clone_positions"] = serde_json::json!(self
            .clone_positions(c)
            .iter()
            .map(|(i, p)| (c.level.clones[*i].id.clone(), serde_json::json!(p)))
            .collect::<std::collections::BTreeMap<_, _>>());
        json["pole"] = serde_json::json!(self.pole.map(|k| &c.level.poles[k].id));
        if !c.level.throwers.is_empty() {
            json["npc_throw"] = self.npc_throw.json(c);
        }
        let mut poses: std::collections::BTreeMap<String, serde_json::Value> =
            (0..c.moving_meshes.len())
                .map(|j| {
                    let (p, q) = self.mesh_pose(c, j);
                    (c.level.meshes[c.moving_meshes[j].mesh].id.clone(), {
                        let mut pose = serde_json::json!({"position":p,"rotation":q});
                        if c.level.meshes[c.moving_meshes[j].mesh]
                            .motion
                            .as_ref()
                            .is_some_and(|m| m.ride_cloud.is_some())
                        {
                            pose["scale"] = serde_json::json!(self.mesh_scale(c, j));
                        }
                        pose
                    })
                })
                .collect();
        let clouds:std::collections::BTreeMap<_,_>=c.moving_meshes.iter().enumerate().filter_map(|(j,moving)|{
            c.level.meshes[moving.mesh].motion.as_ref()?.ride_cloud.as_ref()?;
            let cloud=&self.mesh_dyn[j].ride_cloud;
            Some((c.level.meshes[moving.mesh].id.clone(),serde_json::json!({"wet_frames":cloud.wet,"cushion":cloud.cushion,"scale":cloud.scale})))
        }).collect();
        if !clouds.is_empty() {
            json["ride_clouds"] = serde_json::json!(clouds);
        }
        let boats: std::collections::BTreeMap<_, _> = c
            .moving_meshes
            .iter()
            .enumerate()
            .filter_map(|(j, moving)| {
                c.level.meshes[moving.mesh].motion.as_ref()?.fruit_boat.as_ref()?;
                let boat = &self.mesh_dyn[j].fruit_boat;
                Some((
                    c.level.meshes[moving.mesh].id.clone(),
                    serde_json::json!({"pitch_degrees": boat.pitch, "tilt_degrees": boat.tilt, "boarded": boat.boarded}),
                ))
            })
            .collect();
        if !boats.is_empty() {
            json["fruit_boats"] = serde_json::json!(boats);
        }
        let floats: std::collections::BTreeMap<_, _> = c
            .moving_meshes
            .iter()
            .enumerate()
            .filter_map(|(j, moving)| {
                c.level.meshes[moving.mesh]
                    .motion
                    .as_ref()?
                    .float_on_sea
                    .as_ref()?;
                let f = &self.mesh_dyn[j].float_on_sea;
                Some((
                    c.level.meshes[moving.mesh].id.clone(),
                    serde_json::json!({"y_offset": f.y_offset, "tilt_degrees": f.tilt_degrees()}),
                ))
            })
            .collect();
        if !floats.is_empty() {
            json["float_on_sea"] = serde_json::json!(floats);
        }
        let thwomps: std::collections::BTreeMap<_, _> = c
            .moving_meshes
            .iter()
            .enumerate()
            .filter_map(|(j, moving)| {
                c.level.meshes[moving.mesh]
                    .motion
                    .as_ref()?
                    .ds_thwomp
                    .as_ref()?;
                let d = &self.mesh_dyn[j].ds_thwomp;
                Some((
                    c.level.meshes[moving.mesh].id.clone(),
                    serde_json::json!({
                        "state": d.state, "timer": d.timer, "hold": d.hold,
                        "height_fixed": d.height, "speed_fixed": d.speed,
                        "texture_frame_fixed": d.texture,
                    }),
                ))
            })
            .collect();
        if !thwomps.is_empty() {
            json["ds_thwomps"] = serde_json::json!(thwomps);
            json["ds_rng_state"] = serde_json::json!(self.ds_rng.0);
        }
        if !self.ds_flames.is_empty() {
            self.ds_flame_json(c, &mut json);
        }
        if !self.sm64_bullies.is_empty() || !self.sm64_fireball_spawners.is_empty() {
            self.sm64_enemies_json(c, &mut json);
        }
        if !self.ds_switches.is_empty() {
            self.ds_switches_json(c, &mut json);
        }
        if !self.flip_panel_groups.is_empty() {
            self.flip_panels_json(&mut json);
        }
        if !self.sms_hamukuris.is_empty()
            || !self.sms_launchers.is_empty()
            || !self.sms_sambo_heads.is_empty()
            || !self.sms_tobi_puku_pads.is_empty()
            || !self.sms_tabe_pukus.is_empty()
            || !self.sms_hana_sambos.is_empty()
        {
            self.sms_enemies_json(c, &mut json);
        }
        if c.level
            .player_physics
            .is_some_and(|p| p.n64_hurt_counter || p.n64_flame_burn)
        {
            json["n64_health_raw"] = serde_json::json!(self.n64_health_raw);
            json["n64_hurt_counter"] = serde_json::json!(self.n64_hurt_counter);
        }
        if let Some(mario) = self.n64_json() {
            json["n64_mario"] = mario;
        }
        if let Some(mario) = self.sun_json() {
            json["sun_mario"] = mario;
        }
        if let Some((timer, work, step)) = self.ds_burn_status() {
            json["ds_burn"] = serde_json::json!({"timer": timer, "work": work, "step": step});
        }
        if !self.ds_enemy_spawners.is_empty() {
            self.ds_enemy_spawner_json(c, &mut json);
        }
        let clocks: std::collections::BTreeMap<_, _> = c
            .moving_meshes
            .iter()
            .enumerate()
            .filter_map(|(j, moving)| {
                c.level.meshes[moving.mesh]
                    .motion
                    .as_ref()?
                    .ds_clock
                    .as_ref()?;
                let d = &self.mesh_dyn[j].ds_clock;
                Some((
                    c.level.meshes[moving.mesh].id.clone(),
                    serde_json::json!({"angle": d.angle, "offset_fixed": d.offset, "rate": d.rate}),
                ))
            })
            .collect();
        if !clocks.is_empty() {
            json["ds_clocks"] = serde_json::json!(clocks);
            json["ds_rng_state"] = serde_json::json!(self.ds_rng.0);
        }
        if !self.ds_amps.is_empty() {
            let amps: std::collections::BTreeMap<_, _> = self
                .ds_amps
                .iter()
                .map(|amp| {
                    (
                        c.level.enemies[amp.enemy].id.clone(),
                        serde_json::json!({
                            "turn": amp.turn, "yaw": amp.yaw, "orbit": amp.orbit,
                            "timer": amp.timer, "active": amp.active, "offset_fixed": amp.offset,
                        }),
                    )
                })
                .collect();
            json["ds_amps"] = serde_json::json!(amps);
            json["ds_shock"] = serde_json::json!(self.ds_shock);
        }
        if !self.ds_throwers.is_empty() {
            let actors: std::collections::BTreeMap<_, _> = self
                .ds_throwers
                .iter()
                .map(|actor| (&c.level.enemies[actor.enemy].id, actor.json()))
                .collect();
            json["ds_throwers"] = serde_json::json!(actors);
            json["ds_rng_state"] = serde_json::json!(self.ds_rng.0);
        }
        let silver_stars: std::collections::BTreeMap<_, _> = self
            .ds_silver_stars
            .iter()
            .enumerate()
            .filter_map(|(i, star)| {
                let star = star.as_ref()?;
                Some((
                    c.level.collectibles[i].id.clone(),
                    star.diagnostics(self.collected[i]),
                ))
            })
            .collect();
        if !silver_stars.is_empty() {
            json["ds_silver_stars"] = serde_json::json!(silver_stars);
        }
        for &i in &c.moving {
            let platform = &c.level.platforms[i];
            let (p, q) = platform.pose(self.time * c.time_scale);
            poses.insert(
                platform.id.clone(),
                serde_json::json!({"position": p, "rotation": q}),
            );
        }
        for (j, body) in c.collapse_meshes.iter().enumerate() {
            if body.local_bvh.is_some() {
                let (p, q, scale) = self.collapse_pose(c, j);
                poses.insert(
                    c.level.meshes[body.mesh].id.clone(),
                    serde_json::json!({"position":p,"rotation":q,"scale":scale}),
                );
            }
        }
        json["mesh_poses"] = serde_json::json!(poses);
        json["hidden_meshes"] = serde_json::json!((0..c.moving_meshes.len())
            .filter(|&j| !self.mesh_visible(c, j))
            .map(|j| &c.level.meshes[c.moving_meshes[j].mesh].id)
            .collect::<Vec<_>>());
        json["non_solid_meshes"] = serde_json::json!((0..c.moving_meshes.len())
            .filter(|&j| !self.mesh_solid(c, j))
            .map(|j| &c.level.meshes[c.moving_meshes[j].mesh].id)
            .collect::<Vec<_>>());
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
        if !c.enemies.is_empty() {
            let poses: std::collections::BTreeMap<_, _> = c
                .enemies
                .iter()
                .filter(|&&i| self.enemy_health[i] != 0)
                .map(|&i| {
                    (
                        &c.level.enemies[i].id,
                        self.enemy_position(c, i, self.time * c.time_scale),
                    )
                })
                .collect();
            json["enemy_positions"] = serde_json::json!(poses);
            if !self.galaxy_enemies.is_empty() {
                let mut states = serde_json::Map::new();
                for a in &self.galaxy_enemies {
                    let i = a.enemy;
                    if self.enemy_health[i] > 0 {
                        states.insert(c.level.enemies[i].id.clone(),serde_json::json!({
                            "behavior":a.behavior, "mode":a.brain.mode,"timer":a.brain.timer,
                            "velocity":a.velocity,"health":self.enemy_health[i],"projectile":a.proj_pos
                        }));
                    }
                }
                json["enemy_ai"] = states.into();
            }
            if !self.galaxy_actors.is_empty() {
                let states: std::collections::BTreeMap<_, _> = self
                    .galaxy_actors
                    .iter()
                    .map(|a| {
                        let state = serde_json::json!({
                            "mode": a.mode, "frames": a.frames, "position": a.position,
                            "velocity": a.velocity, "front": a.front,
                        });
                        (&c.level.enemies[a.enemy].id, state)
                    })
                    .collect();
                json["galaxy_actors"] = serde_json::json!(states);
            }
        }
        json["chase_camera"] = self.chase_camera(c);
        if let Some(points) = self.sampled_pose(c) {
            json["pose_joints"] = serde_json::json!(points);
        }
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
/// Sizes and field offsets that must agree between the host and GPU builds, since the
/// GPU reads the host's compiled level and states.
#[cfg(any(feature = "gpu", target_arch = "nvptx64"))]
pub(crate) fn layout_words() -> [u64; crate::gpu_abi::LAYOUT_WORDS] {
    use core::mem::{offset_of, size_of};
    [
        size_of::<State>(),
        size_of::<CompiledLevel>(),
        size_of::<Level>(),
        size_of::<Bvh>(),
        size_of::<Shape>(),
        size_of::<MovingMesh>(),
        offset_of!(State, position),
        offset_of!(State, novelty),
        offset_of!(State, signals),
        offset_of!(State, ttc_rng),
        offset_of!(CompiledLevel, level),
        offset_of!(CompiledLevel, bvh),
        offset_of!(CompiledLevel, moving_meshes),
        offset_of!(CompiledLevel, max_steps),
        offset_of!(CompiledLevel, near_moving),
        offset_of!(CompiledLevel, clones),
        size_of::<RenderScene>(),
        size_of::<Camera>(),
    ]
    .map(|v| v as u64)
}
pub struct Batch {
    pub compiled: Arc<CompiledLevel>,
    pub states: Vec<State>,
    slot_characters: Vec<crate::avatar::Character>,
    /// Static camera geometry, prepared on the first `render` call.
    render_scene: std::sync::OnceLock<render::RenderScene>,
}
/// An immutable exact episode checkpoint. Geometry stays shared and is never copied.
pub struct Snapshot {
    key: [u8; 32],
    state: State,
}
impl Batch {
    /// Puts Mario at a pose (position, velocity, up) without touching the mechanisms.
    pub fn follow(
        &mut self,
        index: usize,
        pose: &[f32],
        grounded: bool,
        obs: &mut [f32],
    ) -> Result<(), String> {
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        let [position, velocity, up] = [0, 3, 6].map(|i| Vec3::from_slice(&pose[i..i + 3]));
        if !(position.is_finite() && velocity.is_finite() && (up.length() - 1.0).abs() < 1e-3) {
            return Err("invalid pose".into());
        }
        state.position = position;
        state.velocity = velocity;
        state.up = up;
        state.grounded = grounded;
        state.velocity += state.unframed_fall(&self.compiled);
        state.follow_pound(&self.compiled.player_physics);
        state.follow_hits();
        state.galaxy_walk.turn.follow();
        state.n64_driven = None;
        state.sun_driven = None;
        state.health = state.health.max(1);
        state.terminated = false;
        state.truncated = false;
        state.observe(&self.compiled, obs);
        Ok(())
    }
    /// Puts the player of a `ds_body` level exactly where the running game has him, his state included. `player` is
    /// position, facing, heading, speed, rise, gravity, terminal speed, action, timers, flags, floor and wall in the
    /// game's own integers.
    pub fn follow_ds(
        &mut self,
        index: usize,
        player: &[i32; 33],
        obs: &mut [f32],
    ) -> Result<(), String> {
        if !self.compiled.player_physics.ds_body {
            return Err("follow_ds needs a level with ds_body".into());
        }
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        state.follow_ds(&self.compiled, player);
        state.observe(&self.compiled, obs);
        Ok(())
    }
    /// Puts the Super Mario 64 DS Thwomps where a running game's stands, for a copy that follows it: `thwomp` holds
    /// its height over its home and speed in fx32, state, timer and hold.
    pub fn set_ds_thwomp(&mut self, index: usize, thwomp: &[i32; 5]) -> Result<(), String> {
        let c = &self.compiled;
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let motion = c.level.meshes[moving.mesh].motion.as_ref();
            if motion.is_some_and(|motion| motion.ds_thwomp.is_some()) {
                let actor = &mut state.mesh_dyn[j].ds_thwomp;
                actor.height = i64::from(thwomp[0]);
                actor.speed = thwomp[1];
                actor.state = thwomp[2] as u8;
                actor.timer = thwomp[3] as u8;
                actor.hold = thwomp[4] as u16;
            }
        }
        Ok(())
    }
    /// Puts the Heave-Ho of environment `index` where a running game's is (see `Thrower::follow`).
    pub fn set_ds_thrower(&mut self, index: usize, game: &[i32; 8]) -> Result<(), String> {
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        for actor in &mut state.ds_throwers {
            actor.follow(game);
        }
        Ok(())
    }
    /// Sets the motion clock of the mesh `id`, for a copy that follows a running game whose
    /// mechanism started at another time than here.
    pub fn set_mesh_clock(&mut self, index: usize, id: &str, seconds: f32) -> Result<(), String> {
        if !(seconds.is_finite() && seconds >= 0.0) {
            return Err("a mesh clock cannot be negative".into());
        }
        let (moving, meshes) = (&self.compiled.moving_meshes, &self.compiled.level.meshes);
        let mesh = moving
            .iter()
            .position(|moving| meshes[moving.mesh].id == id);
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        let clock = mesh.and_then(|mesh| state.mesh_dyn.get_mut(mesh));
        clock.ok_or_else(|| format!("no moving mesh {id}"))?.clock = seconds;
        Ok(())
    }
    /// Leaves the character `health` hits, at most those he has now, so that training may begin when he is nearly lost.
    pub fn set_health(&mut self, index: usize, health: u32, obs: &mut [f32]) -> Result<(), String> {
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        if health == 0 {
            return Err("health must be positive".into());
        }
        state.health = state.health.min(health);
        state.observe(&self.compiled, obs);
        Ok(())
    }
    /// Puts the jet of hazard `id` `seconds` after it began to burn, for a copy that follows a running game.
    pub fn set_flame_jet(&mut self, index: usize, id: &str, seconds: f32) -> Result<(), String> {
        let compiled = &self.compiled;
        let mut jets = compiled.jets.iter();
        let jet = jets.position(|jet| compiled.level.hazards[jet.hazard].id == id);
        let k = jet.ok_or_else(|| format!("no flame jet {id}"))?;
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        if !seconds.is_finite() {
            return Err("invalid flame jet time".into());
        }
        state.jet_time[k] = seconds;
        Ok(())
    }
    /// Puts the Galaxy enemy `id` where a running game has it, for a copy that follows it: `velocity` in the game's units
    /// per frame, and whether it is there at all.
    pub fn set_galaxy_actor(
        &mut self,
        index: usize,
        id: &str,
        position: Vec3,
        velocity: Vec3,
        there: bool,
    ) -> Result<(), String> {
        let enemies = &self.compiled.level.enemies;
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        let mut actors = state.galaxy_actors.iter_mut();
        let actor = actors.find(|actor| enemies[actor.enemy].id == id);
        let actor = actor.ok_or_else(|| format!("no Galaxy enemy {id}"))?;
        if !(position.is_finite() && velocity.is_finite()) {
            return Err("invalid enemy pose".into());
        }
        actor.follow(position, velocity, there);
        Ok(())
    }
    /// Turns the fire bar of hazard `id` so that its first stick points along `direction`, for a copy
    /// that follows a running game: there a bar only turns while the camera shows it.
    pub fn set_fire_bar(&mut self, index: usize, id: &str, direction: Vec3) -> Result<(), String> {
        let compiled = &self.compiled;
        let k = compiled
            .fire_bars
            .iter()
            .position(|bar| compiled.level.hazards[bar.hazard].id == id)
            .ok_or_else(|| format!("no fire bar {id}"))?;
        let bar = &compiled.fire_bars[k];
        let (along, across) = (
            direction.dot(bar.front),
            direction.dot(bar.up.cross(bar.front)),
        );
        if !(along.is_finite() && across.is_finite()) || along.hypot(across) < 0.1 {
            return Err("a fire bar points across its axis".into());
        }
        let state = self.states.get_mut(index).ok_or("no such environment")?;
        state.fire_angle[k] = across.atan2(along).rem_euclid(std::f32::consts::TAU);
        Ok(())
    }
    pub fn goal_position(&self) -> Vec3 {
        self.compiled
            .goal
            .map(|i| self.compiled.level.collectibles[i].position)
            .unwrap_or(Vec3::ZERO)
    }
    pub fn max_steps_limit(&self) -> u32 {
        self.compiled.max_steps
    }
    pub fn snapshot(&self, index: usize) -> Result<Snapshot, String> {
        Ok(Snapshot {
            key: self.compiled.snapshot_key,
            state: self
                .states
                .get(index)
                .ok_or("snapshot index out of range")?
                .clone(),
        })
    }
    pub fn restore(
        &mut self,
        snapshot: &Snapshot,
        mask: Option<&[u8]>,
        obs: &mut [f32],
    ) -> Result<(), String> {
        if snapshot.key != self.compiled.snapshot_key {
            return Err("snapshot belongs to a different level or variant".into());
        }
        if mask.is_some_and(|m| m.len() != self.states.len())
            || obs.len() != self.states.len() * OBS_DIM
        {
            return Err("invalid restore buffer length".into());
        }
        for (i, state) in self.states.iter_mut().enumerate() {
            if mask.is_none_or(|m| m[i] != 0) {
                *state = snapshot.state.clone();
            }
            state.observe(&self.compiled, &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
        }
        Ok(())
    }
    /// Puts `snapshots[k]` in environment `indices[k]`, each environment at most once, and writes the
    /// observations of those environments only.
    pub fn restore_many(
        &mut self,
        indices: &[usize],
        snapshots: &[&Snapshot],
        obs: &mut [f32],
    ) -> Result<(), String> {
        let n = self.states.len();
        if snapshots
            .iter()
            .any(|s| s.key != self.compiled.snapshot_key)
        {
            return Err("snapshot belongs to a different level or variant".into());
        }
        if indices.len() != snapshots.len() || obs.len() != n * OBS_DIM {
            return Err("invalid restore buffer length".into());
        }
        let mut chosen: Vec<Option<&Snapshot>> = vec![None; n];
        for (&i, &snapshot) in indices.iter().zip(snapshots) {
            if chosen
                .get_mut(i)
                .ok_or("restore index out of range")?
                .replace(snapshot)
                .is_some()
            {
                return Err("environment restored twice".into());
            }
        }
        let compiled = &self.compiled;
        self.states
            .par_iter_mut()
            .zip(obs.par_chunks_mut(OBS_DIM))
            .zip(chosen)
            .for_each(|((state, out), snapshot)| {
                if let Some(snapshot) = snapshot {
                    *state = snapshot.state.clone();
                    state.observe(compiled, out);
                }
            });
        Ok(())
    }
    /// Live-reload support: moves environment `index` of `source` (a batch built from an
    /// earlier version of this level) into this batch. See [`State::adopt`].
    pub fn adopt(&mut self, index: usize, source: &Snapshot) -> Result<(), String> {
        self.states
            .get_mut(index)
            .ok_or("adopt index out of range")?
            .adopt(&source.state);
        Ok(())
    }
    pub fn new(level: Level, variant: &str, count: usize, seed: u64) -> Result<Self, String> {
        if count == 0 {
            return Err("num_envs must be positive".into());
        }
        let compiled = Arc::new(CompiledLevel::new(level, variant)?);
        let states = (0..count)
            .map(|i| State::new(&compiled, seed.wrapping_add(i as u64)))
            .collect();
        let slot_characters = vec![compiled.character; count];
        Ok(Self {
            compiled,
            states,
            slot_characters,
            render_scene: std::sync::OnceLock::new(),
        })
    }
    /// Chase-camera images of every environment, `n * height * width * channels` bytes (HWC per frame).
    pub fn render(&self, camera: &Camera, out: &mut [u8]) -> Result<(), String> {
        let scene = self
            .render_scene
            .get_or_init(|| render::RenderScene::new(&self.compiled));
        render::render_batch(&self.compiled, scene, &self.states, camera, out)
    }
    /// The image of one environment (used with a camera placed by the caller).
    pub fn render_from(&self, index: usize, camera: &Camera, out: &mut [u8]) -> Result<(), String> {
        let state = self
            .states
            .get(index..index + 1)
            .ok_or("environment index out of range")?;
        let scene = self
            .render_scene
            .get_or_init(|| render::RenderScene::new(&self.compiled));
        render::render_batch(&self.compiled, scene, state, camera, out)
    }
    /// Exports near-clipped camera-space lit triangles for every environment into caller buffers.
    pub fn scene(
        &self,
        camera: &Camera,
        capacity: usize,
        counts: &mut [u32],
        triangles: &mut [f32],
        colors: &mut [f32],
    ) -> Result<bool, String> {
        let scene = self
            .render_scene
            .get_or_init(|| render::RenderScene::new(&self.compiled));
        render::scene_batch(
            &self.compiled,
            scene,
            &self.states,
            camera,
            capacity,
            counts,
            triangles,
            colors,
        )
    }
    /// Begins new episodes, in every environment or in those of `mask`. The rows of `obs` of the others stay as they are:
    /// they hold what the last step observed.
    pub fn reset(&mut self, mask: Option<&[u8]>, seed: u64, obs: &mut [f32]) {
        let (compiled, characters) = (&self.compiled, &self.slot_characters);
        self.states
            .par_iter_mut()
            .zip(obs.par_chunks_mut(OBS_DIM))
            .enumerate()
            .for_each(|(i, (s, out))| {
                if mask.is_none_or(|m| m[i] != 0) {
                    *s = State::new(compiled, seed.wrapping_add(i as u64));
                    s.avatar = crate::avatar::AvatarState::new(characters[i]);
                    s.observe(compiled, out);
                }
            });
    }
    /// Assigns per-slot character IDs (0=Mario, 1=Luigi, 2=Wario, 3=Yoshi) for heterogeneous
    /// multi-agent arenas, persists them across `reset`, and refreshes observations.
    pub fn set_characters(&mut self, ids: &[u32], obs: &mut [f32]) -> Result<(), String> {
        if ids.len() != self.states.len() || obs.len() != self.states.len() * OBS_DIM {
            return Err("invalid character ID or obs buffer length".into());
        }
        for (i, (&id, s)) in ids.iter().zip(self.states.iter_mut()).enumerate() {
            let ch = match id {
                0 => crate::avatar::Character::Mario,
                1 => crate::avatar::Character::Luigi,
                2 => crate::avatar::Character::Wario,
                3 => crate::avatar::Character::Yoshi,
                _ => return Err("unknown character ID".into()),
            };
            self.slot_characters[i] = ch;
            s.avatar = crate::avatar::AvatarState::new(ch);
            s.observe(&self.compiled, &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
        }
        Ok(())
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
        let width = actions.len() / self.states.len();
        assert!(
            (width == ACTION_DIM || width == EXTENDED_ACTION_DIM)
                && actions.len() == self.states.len() * width
        );
        let run =
            |(i, s): (usize, &mut State), out: &mut [f32], r: &mut f32, t: &mut u8, tr: &mut u8| {
                *r = s.step(c, &actions[i * width..(i + 1) * width]);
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
    /// One decision: up to `repeat` controls per environment, the `first` row on the
    /// first and the `held` row on the rest, stopping where the episode ends. Rewards
    /// are summed and the observation is built once, at the end. `ground_crouch`
    /// ignores crouch off the ground. Gives what `repeat` calls of [`Batch::step`] give
    /// when rewards are added while the episode lives.
    #[allow(clippy::too_many_arguments)]
    pub fn step_repeat(
        &mut self,
        first: &[f32],
        held: &[f32],
        repeat: usize,
        ground_crouch: bool,
        obs: &mut [f32],
        rewards: &mut [f32],
        term: &mut [u8],
        trunc: &mut [u8],
    ) {
        let c = &self.compiled;
        let width = first.len() / self.states.len();
        assert!(
            (width == ACTION_DIM || width == EXTENDED_ACTION_DIM)
                && first.len() == self.states.len() * width
                && held.len() == first.len()
        );
        let run =
            |(i, s): (usize, &mut State), out: &mut [f32], r: &mut f32, t: &mut u8, tr: &mut u8| {
                let row = i * width..(i + 1) * width;
                *r = s.decide(c, &first[row.clone()], &held[row], repeat, ground_crouch);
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
    /// Pairwise 3D elastic body-to-body collision inside contiguous `group_size` MARL arenas.
    /// Separates overlapping live agents symmetrically and exchanges velocity impulse along the
    /// contact normal, then refreshes observations for affected slots.
    pub fn collide_groups(
        &mut self,
        group_size: usize,
        radius: f32,
        restitution: f32,
        obs: &mut [f32],
    ) -> Result<usize, String> {
        if group_size < 2 || !self.states.len().is_multiple_of(group_size) {
            return Err("group_size must be >= 2 and divide num_envs".into());
        }
        if !radius.is_finite()
            || radius <= 0.0
            || !restitution.is_finite()
            || !(0.0..=1.0).contains(&restitution)
        {
            return Err("radius must be > 0 and restitution in [0, 1]".into());
        }
        let c = &self.compiled;
        let min_dist = 2.0 * radius;
        let mut contacts = 0usize;
        for (g_idx, group) in self.states.chunks_exact_mut(group_size).enumerate() {
            let base = g_idx * group_size;
            let mut touched = [false; 32];
            for a in 0..group_size {
                if group[a].done() {
                    continue;
                }
                for b in (a + 1)..group_size {
                    if group[b].done() {
                        continue;
                    }
                    let delta = group[b].position - group[a].position;
                    let dist = delta.length();
                    if dist < min_dist {
                        let normal = if dist > 1e-5 {
                            delta / dist
                        } else {
                            let angle = ((a * 7 + b * 13) as f32) * 1.1;
                            Vec3::new(angle.cos(), 0.0, angle.sin())
                        };
                        let half_pen = 0.5 * (min_dist - dist);
                        group[a].position -= normal * half_pen;
                        group[b].position += normal * half_pen;
                        let rel_vn = (group[b].velocity - group[a].velocity).dot(normal);
                        if rel_vn < 0.0 {
                            let imp = -0.5 * (1.0 + restitution) * rel_vn;
                            group[a].velocity =
                                (group[a].velocity - normal * imp).clamp_length_max(65.0);
                            group[b].velocity =
                                (group[b].velocity + normal * imp).clamp_length_max(65.0);
                        }
                        if a < touched.len() {
                            touched[a] = true;
                        }
                        if b < touched.len() {
                            touched[b] = true;
                        }
                        contacts += 1;
                    }
                }
            }
            for (slot, s) in group.iter().enumerate() {
                if slot >= touched.len() || touched[slot] {
                    let i = base + slot;
                    s.observe(c, &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                }
            }
        }
        Ok(contacts)
    }
}
