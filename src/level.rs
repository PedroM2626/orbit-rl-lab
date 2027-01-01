use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, path::Path};

fn one() -> f32 {
    1.0
}
fn radius() -> f32 {
    0.5
}
fn strength() -> f32 {
    28.0
}
fn steps() -> u32 {
    3600
}
fn health() -> u32 {
    1
}
fn box_shape() -> String {
    "box".into()
}
fn profile() -> String {
    "mario64".into()
}
fn gravity_vector() -> Vec3 {
    Vec3::new(0.0, -28.0, 0.0)
}
fn unit_size() -> Vec3 {
    Vec3::ONE
}
fn sphere_region() -> String {
    "sphere".into()
}
fn constant_mode() -> String {
    "constant".into()
}
fn reference_distance() -> f32 {
    20.0
}
fn authored_spawn_position() -> String {
    "authored".into()
}
fn hold_mode() -> String {
    "hold".into()
}
fn fire_balls() -> u32 {
    5
}
fn fire_sticks() -> u32 {
    1
}
fn fire_stick_distance() -> f32 {
    1.4
}
fn fire_ball_spacing() -> f32 {
    1.0
}
fn fire_lift() -> f32 {
    0.5
}
fn fire_sensor_radius() -> f32 {
    0.3
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spawn {
    pub position: Vec3,
    #[serde(default)]
    pub yaw: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Waypoint {
    pub id: String,
    pub position: Vec3,
    #[serde(default = "radius")]
    pub radius: f32,
    #[serde(default)]
    pub reward: f32,
    #[serde(default)]
    pub yaw: f32,
    #[serde(default)]
    pub spawn: bool,
    #[serde(default)]
    pub respawn: bool,
    #[serde(default)]
    pub ordered: bool,
    #[serde(default)]
    pub variants: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Variant {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character: Option<crate::avatar::Character>,
    #[serde(default)]
    pub name: String,
    #[serde(default = "one")]
    pub time_scale: f32,
    #[serde(default)]
    pub spawn: Option<Spawn>,
    #[serde(default)]
    pub spawn_waypoint: Option<String>,
    #[serde(default)]
    pub goal_star: Option<String>,
    /// Per-variant episode limit (e.g. a comet time limit); the level's `max_steps` otherwise.
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// Per-variant reward settings; keys present here replace the level's `reward` keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reward: Option<RewardConfig>,
}
fn goal_weight() -> f32 {
    0.02
}
fn goal_clamp() -> f32 {
    2.0
}
fn delta_mode() -> String {
    "delta".into()
}
/// Reward for approaching the goal star (or an explicit `target`) in 3D.
/// `mode: "delta"` pays the signed change in distance each action (the classic shaping);
/// `mode: "best"` pays only for new closest approaches, so it cannot be farmed by oscillating.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GoalProgress {
    #[serde(default = "goal_weight")]
    pub weight: f32,
    #[serde(default = "goal_clamp")]
    pub clamp: f32,
    #[serde(default = "delta_mode")]
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<Vec3>,
}
fn route_weight() -> f32 {
    0.05
}
fn route_corridor() -> f32 {
    3.0
}
fn route_lookahead() -> f32 {
    12.0
}
fn route_lookbehind() -> f32 {
    2.0
}
fn route_observe_distance() -> f32 {
    6.0
}
/// Continuous route reward: `weight` per meter of new progress along the polyline `points`.
/// Progress is a high-water mark of arc length: it is never paid twice and never taken back.
/// Only positions within `corridor` meters of the route, and within `lookahead`/`lookbehind`
/// meters of arc length around the high-water mark, earn credit, so shortcuts across the map and
/// respawns do not.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteReward {
    pub points: Vec<Vec3>,
    #[serde(default = "route_weight")]
    pub weight: f32,
    #[serde(default = "route_corridor")]
    pub corridor: f32,
    #[serde(default = "route_lookahead")]
    pub lookahead: f32,
    #[serde(default = "route_lookbehind")]
    pub lookbehind: f32,
    #[serde(default)]
    pub require_grounded: bool,
    /// When true, observation slots 18–21 point `observe_distance` meters ahead on the route
    /// (after the ordered waypoints are exhausted). Off by default: the agent then has to discover the path.
    #[serde(default)]
    pub observe: bool,
    #[serde(default = "route_observe_distance")]
    pub observe_distance: f32,
}
fn novelty_cell() -> f32 {
    2.0
}
fn novelty_bonus() -> f32 {
    0.02
}
/// Count-based exploration bonus: `bonus` for the first visit to each grid cell in an episode,
/// `bonus * revisit_decay^visits` afterwards (0 = first visit only), capped by `budget` per episode (0 = no cap).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NoveltyReward {
    #[serde(default = "novelty_cell")]
    pub cell: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertical_cell: Option<f32>,
    #[serde(default = "novelty_bonus")]
    pub bonus: f32,
    #[serde(default)]
    pub revisit_decay: f32,
    #[serde(default)]
    pub budget: f32,
    #[serde(default)]
    pub grounded_only: bool,
}
/// Optional reward settings; every key is independent and they combine additively with the
/// base reward (step cost, coins, stars, death) and with the per-waypoint `reward` values.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RewardConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_progress: Option<GoalProgress>,
    /// Multiplies every waypoint `reward` (0 disables waypoint rewards without removing the waypoints).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waypoint_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<RouteReward>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub novelty: Option<NoveltyReward>,
    /// Truncate the episode after this many actions without progress (a waypoint, route progress,
    /// a collectible, or a new closest approach to the goal). 0/absent: no idle limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_steps: Option<u32>,
}
impl RewardConfig {
    pub fn is_empty(&self) -> bool {
        self.goal_progress.is_none()
            && self.waypoint_scale.is_none()
            && self.route.is_none()
            && self.novelty.is_none()
            && self.idle_steps.is_none()
    }
    /// `self` overridden key by key with `over`.
    pub fn merged(&self, over: Option<&RewardConfig>) -> RewardConfig {
        let Some(o) = over else {
            return self.clone();
        };
        RewardConfig {
            goal_progress: o
                .goal_progress
                .clone()
                .or_else(|| self.goal_progress.clone()),
            waypoint_scale: o.waypoint_scale.or(self.waypoint_scale),
            route: o.route.clone().or_else(|| self.route.clone()),
            novelty: o.novelty.clone().or_else(|| self.novelty.clone()),
            idle_steps: o.idle_steps.or(self.idle_steps),
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        let check = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(msg.to_owned()) };
        if let Some(g) = &self.goal_progress {
            check(
                g.weight.is_finite() && g.clamp.is_finite() && g.clamp > 0.0,
                "reward.goal_progress weight/clamp must be finite (clamp > 0)",
            )?;
            check(
                matches!(g.mode.as_str(), "delta" | "best"),
                "reward.goal_progress.mode must be delta or best",
            )?;
            check(
                g.target.is_none_or(|t| t.is_finite()),
                "reward.goal_progress.target must be finite",
            )?;
        }
        if let Some(s) = self.waypoint_scale {
            check(s.is_finite(), "reward.waypoint_scale must be finite")?;
        }
        if let Some(r) = &self.route {
            check(
                r.points.len() >= 2,
                "reward.route needs at least two points",
            )?;
            check(
                r.points.iter().all(|p| p.is_finite()),
                "reward.route points must be finite",
            )?;
            check(
                r.points.windows(2).any(|w| w[0].distance(w[1]) > 1e-6),
                "reward.route must have a positive length",
            )?;
            check(
                r.weight.is_finite()
                    && r.corridor.is_finite()
                    && r.corridor > 0.0
                    && r.lookahead.is_finite()
                    && r.lookahead > 0.0
                    && r.lookbehind.is_finite()
                    && r.lookbehind >= 0.0
                    && r.observe_distance.is_finite()
                    && r.observe_distance >= 0.0,
                "reward.route weight/corridor/lookahead/lookbehind must be finite and positive",
            )?;
        }
        if let Some(n) = &self.novelty {
            check(
                n.cell.is_finite() && n.cell > 0.0,
                "reward.novelty.cell must be positive",
            )?;
            check(
                n.vertical_cell.is_none_or(|v| v.is_finite() && v > 0.0),
                "reward.novelty.vertical_cell must be positive",
            )?;
            check(
                n.bonus.is_finite()
                    && n.revisit_decay.is_finite()
                    && (0.0..1.0).contains(&n.revisit_decay)
                    && n.budget.is_finite()
                    && n.budget >= 0.0,
                "reward.novelty bonus/revisit_decay (0..1)/budget must be finite and non-negative",
            )?;
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gravity {
    #[serde(default)]
    pub mode: String,
    #[serde(default = "gravity_vector")]
    pub vector: Vec3,
    /// Galaxy keeps Mario's last gravity direction where no field applies.
    /// Spatial queries return zero there; the player retains its own direction.
    #[serde(default)]
    pub retain_direction: bool,
}
impl Default for Gravity {
    fn default() -> Self {
        Self {
            mode: "uniform".into(),
            vector: gravity_vector(),
            retain_direction: false,
        }
    }
}
/// Makes a gravity field ride a moving actor (Galaxy `MapParts_ID` follower). Only the
/// translation of `motion.path` is applied (a field never rotates with its carrier).
/// The carrier moves while `run_signal` is on (always when absent); each rising edge
/// restarts it from its initial position, as `MapPartsRailMover::start` does.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldFollow {
    pub motion: Motion,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_signal: Option<String>,
    /// Seconds the carrier has already moved when an episode starts with its switch on,
    /// because the game opens the stage before Mario can move.
    #[serde(default, skip_serializing_if = "is_zero_seconds")]
    pub start_seconds: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GravityField {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub center: Vec3,
    #[serde(default)]
    pub vector: Vec3,
    #[serde(default = "strength")]
    pub strength: f32,
    pub radius: f32,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub variants: Vec<String>,
    #[serde(default = "sphere_region")]
    pub region_shape: String,
    #[serde(default)]
    pub region_center: Option<Vec3>,
    #[serde(default = "unit_size")]
    pub half_extents: Vec3,
    #[serde(default)]
    pub rotation: Vec3,
    #[serde(default)]
    pub end: Vec3,
    #[serde(default)]
    pub inverse: bool,
    #[serde(default)]
    pub path: Vec<Vec3>,
    #[serde(default = "constant_mode")]
    pub falloff: String,
    #[serde(default)]
    pub distance_offset: f32,
    #[serde(default = "reference_distance")]
    pub reference_distance: f32,
    #[serde(default = "constant_mode")]
    pub distance_mode: String,
    /// Active only while this signal is on (`SW_A` of `GlobalGravityObj`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_signal: Option<String>,
    /// Inactive while this signal is on (`SW_B`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_signal: Option<String>,
    /// The field exists only while this signal is on (`SW_SLEEP`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sleep_signal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow: Option<FieldFollow>,
    #[serde(skip)]
    inverse_rotation: Option<Quat>,
}
impl GravityField {
    fn inverse_q(&self) -> Quat {
        self.inverse_rotation.unwrap_or_else(|| {
            Quat::from_euler(
                EulerRot::XYZ,
                self.rotation.x,
                self.rotation.y,
                self.rotation.z,
            )
            .conjugate()
        })
    }
    pub fn mass_position(&self, position: Vec3) -> Vec3 {
        if self.kind == "segment" {
            return closest_segment(position, self.center, self.end);
        }
        if self.kind == "wire" {
            let mut nearest = self.center;
            let mut distance = f32::INFINITY;
            for pair in self.path.windows(2) {
                let q = closest_segment(position, pair[0], pair[1]);
                let d = q.distance_squared(position);
                if d < distance {
                    nearest = q;
                    distance = d;
                }
            }
            return nearest;
        }
        self.center
    }
    /// A sphere that holds all of the region, by its centre and radius, for a quick test before `contains`.
    pub fn reach(&self) -> (Vec3, f32) {
        let center = self.region_center.unwrap_or(self.center);
        let (center, radius) = match (self.kind.as_str(), self.region_shape.as_str()) {
            (_, "unlimited") => (center, f32::INFINITY),
            ("wire", _) => {
                let mut points = self.path.clone();
                points.push(self.center);
                let low = points.iter().copied().reduce(Vec3::min).unwrap();
                let high = points.iter().copied().reduce(Vec3::max).unwrap();
                ((low + high) * 0.5, low.distance(high) * 0.5 + self.radius)
            }
            (_, "box") => (center, self.half_extents.length()),
            (_, "cylinder") => (center, self.radius.hypot(self.half_extents.y)),
            _ => (center, self.radius),
        };
        (center, radius * 1.001 + 0.01)
    }
    pub fn contains(&self, position: Vec3) -> bool {
        if self.region_shape == "unlimited" {
            return true;
        }
        if self.kind == "wire" {
            return position.distance_squared(self.mass_position(position))
                <= self.radius * self.radius;
        }
        if self.region_shape == "sphere" {
            return position.distance_squared(self.region_center.unwrap_or(self.center))
                <= self.radius * self.radius;
        }
        let local = self.inverse_q() * (position - self.region_center.unwrap_or(self.center));
        match self.region_shape.as_str() {
            "unlimited" => true,
            "box" => local.abs().cmple(self.half_extents).all(),
            "cylinder" => {
                local.x * local.x + local.z * local.z <= self.radius * self.radius
                    && local.y.abs() <= self.half_extents.y
            }
            _ => local.length_squared() <= self.radius * self.radius,
        }
    }
    pub fn acceleration(&self, position: Vec3) -> Vec3 {
        let result = match self.kind.as_str() {
            "point" | "segment" | "wire" => {
                (self.mass_position(position) - position).normalize_or_zero() * self.strength
            }
            _ => self.vector,
        };
        let result = if self.falloff == "inverse_square" {
            let distance = if self.kind == "uniform" {
                let local =
                    self.inverse_q() * (position - self.region_center.unwrap_or(self.center));
                self.reference_distance
                    + match self.distance_mode.as_str() {
                        "radial" => (local.x * local.x + local.z * local.z).sqrt(),
                        "local_x" => local.x.abs(),
                        "local_y" => local.y.abs(),
                        "local_z" => local.z.abs(),
                        _ => 0.0,
                    }
            } else {
                position.distance(self.mass_position(position))
            };
            result / (distance - self.distance_offset).max(0.01).powi(2)
        } else {
            result
        };
        if self.inverse {
            -result
        } else {
            result
        }
    }
}
fn closest_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let d = b - a;
    a + d * ((p - a).dot(d) / d.length_squared().max(1e-8)).clamp(0.0, 1.0)
}
/// A stop on a ping-pong rail (Galaxy `MapPartsRailMover` `point_arg5`): the platform halts
/// for `seconds` when it reaches `distance` metres along the path, in either direction.
/// A stop at distance 0 or at the path length is an end stop; the very first leg does not
/// stop at its own starting position.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PathPause {
    pub distance: f32,
    pub seconds: f32,
}
/// One piece of a precomputed stop-and-go timeline: ends at `end`, moving linearly
/// from path distance `from` to `to` (equal for a stop).
#[derive(Clone, Copy, Debug)]
struct Leg {
    end: f32,
    from: f32,
    to: f32,
}
fn seesaw_units() -> f32 {
    100.0
}
/// Rotation offsets at simulation control boundaries, with an optional startup segment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampledRotation {
    pub angles: Vec<f32>,
    /// Index of the first angle in the repeating segment.
    #[serde(default)]
    pub cycle_start: usize,
    /// Additional radians after each complete cycle.
    #[serde(default)]
    pub cycle_advance: f32,
    /// The angles wait at the first one until the character stands on the mesh, and nothing stops
    /// them after that (Galaxy's `AnmModelGroundOnMove`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub on_contact: bool,
}
impl SampledRotation {
    fn validate(&self) -> bool {
        self.cycle_start < self.angles.len()
            && self.angles.iter().all(|angle| angle.is_finite())
            && self.cycle_advance.is_finite()
    }
    /// Radians per second at `frame`, which only a mesh that waits for the character shows.
    pub(crate) fn contact_rate(&self, frame: u64) -> f32 {
        let at = |frame: u64| self.angles[(frame as usize).min(self.angles.len() - 1)];
        if self.on_contact {
            (at(frame + 1) - at(frame)) * 30.0
        } else {
            0.0
        }
    }
    fn angle(&self, frame: u64) -> f32 {
        if frame < self.angles.len() as u64 {
            return self.angles[frame as usize];
        }
        let elapsed = frame - self.cycle_start as u64;
        let period = (self.angles.len() - self.cycle_start) as u64;
        let index = self.cycle_start + (elapsed % period) as usize;
        let angle =
            self.angles[index] as f64 + (elapsed / period) as f64 * self.cycle_advance as f64;
        angle.rem_euclid(std::f64::consts::TAU) as f32
    }
}
/// When a rotating mesh's motion clock starts running. `Always` (the default)
/// free-runs from stage entry. `Distance` starts once the player comes within
/// `meters` of the mesh's position; once triggered it stays active for good,
/// matching an actor that unclips and never re-clips.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MeshActivation {
    #[default]
    Always,
    Distance {
        meters: f32,
    },
    /// Starts once the player's position reaches `offset` metres along `direction`, and never
    /// stops: a switch area across the way.
    Beyond {
        direction: Vec3,
        offset: f32,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Motion {
    pub kind: String,
    pub axis: Vec3,
    pub speed: f32,
    #[serde(default)]
    pub amplitude: f32,
    #[serde(default)]
    pub phase: f32,
    #[serde(default)]
    pub path: Vec<Vec3>,
    #[serde(default)]
    pub path_speed: f32,
    #[serde(default)]
    pub path_loop: bool,
    /// Smoothstep inside each rail segment, preserving waypoint arrival times.
    #[serde(default)]
    pub path_ease: bool,
    #[serde(default)]
    pub path_phase: f32,
    #[serde(default)]
    pub path_offset: Vec3,
    /// Stops on a non-looping path; empty keeps the plain constant-speed ping-pong.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub path_pauses: Vec<PathPause>,
    /// Travel the path once and stay at its last point instead of ping-ponging or looping.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub path_once: bool,
    /// Triggered motion (SM64 `PlatformOnTrack`): the motion clock stays at zero until the
    /// character has stood on the mesh for this many seconds, then runs from zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_delay: Option<f32>,
    /// After a triggered `path_once` trip ends, travel back to the start once nobody stands on the
    /// mesh (SM64's elevator), then wait to be triggered again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub trigger_return: bool,
    /// After a triggered trip ends, jump back to the start once nobody has stood on the mesh for
    /// this many seconds (SM64's carpets blink out and reset).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_seconds: Option<f32>,
    /// Gravity (m/s^2) that makes a triggered mesh fall when its path ends (SM64's carpets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fall_gravity: Option<f32>,
    /// When a rotating mesh starts moving. Absent (`Always`) means the clock runs
    /// from stage entry, which matches most imported platforms. Galaxy's
    /// camera-clipped actors (e.g. Center's `KoopaVs3RotateStepD`) stay frozen
    /// until they enter the view frustum, which the harness cannot observe, so
    /// Center's disk is left camera-dependent and deferred rather than given a
    /// route-specific phase injection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation: Option<MeshActivation>,
    /// `kind: "seesaw"`: game units per meter, to convert distances to the original's units.
    #[serde(default = "seesaw_units")]
    pub unit_scale: f32,
    /// SM64 Tick Tock Clock actor, advanced at the source's 30 Hz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttc: Option<TtcMotion>,
    /// Sunshine TNormalLift's linear graph, advanced at the actor's 30 Hz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_lift: Option<NormalLiftRail>,
    /// Sunshine TRailBlock graph, including per-edge speed and compound rotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rail_block: Option<NormalLiftRail>,
    /// Sunshine cloud: source rail, rider cushion and water-driven XZ growth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ride_cloud: Option<RideCloudMotion>,
    /// Sunshine sand block that crumbles once stood on, at the actor's 30 Hz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sand_block: Option<SandBlockMotion>,
    /// A turning fence or a palm leaf of Sunshine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_part: Option<SunPart>,
    /// Sunshine TFruitsBoat anchored on a dummy graph: sea pitch and rocking under Mario.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fruit_boat: Option<FruitBoatMotion>,
    /// Sunshine TMapObjFloatOnSea: TLeanBlock weight tilting + TMapObjWave vertical bobbing + landing dip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub float_on_sea: Option<FloatOnSeaMotion>,
    /// A step that floats on Galaxy's lava and sinks along `axis` under Mario.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lava_step: bool,
    /// Galaxy's Thwomp (`Dossun`): it hangs at the end of `axis`, falls and rises again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_cycle: Option<DropCycle>,
    /// DS Thwomp's untriggered 30 Hz rise/hover/slam/rest/recover cycle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_thwomp: Option<DsThwompMotion>,
    /// A DS Tick Tock Clock mechanism driven by its source state machine at 30 Hz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_clock: Option<DsClockMotion>,
    /// A Super Mario 64 actor with its own state, advanced at the source's 30 Hz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm64: Option<Sm64Motion>,
    /// A free-running triangle mesh with angles sampled once per 30 Hz motion tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampled_rotation: Option<SampledRotation>,
    #[serde(skip)]
    cumulative: Vec<f32>,
    /// Legs from the start phase to the first end arrival, then one full cycle.
    #[serde(skip)]
    prefix: Vec<Leg>,
    #[serde(skip)]
    cycle: Vec<Leg>,
}
/// Frames of 1/60 s that `Dossun` spends in each part of its cycle; the mesh's own place is the
/// lowest one, and `travel` metres along `axis` the highest.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DropCycle {
    pub travel: f32,
    /// Above, the warning included.
    pub above_frames: u32,
    pub fall_frames: u32,
    pub ground_frames: u32,
    pub rise_frames: u32,
    /// Frames of the cycle that are over at the start. The game stops it while nobody sees it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub start_frames: u32,
}
impl DropCycle {
    fn validate(&self) -> bool {
        self.travel.is_finite()
            && self.travel > 0.0
            && self.fall_frames > 0
            && self.rise_frames > 0
            && [
                self.above_frames,
                self.fall_frames,
                self.ground_frames,
                self.rise_frames,
                self.start_frames,
            ]
            .into_iter()
            .all(|n| n <= 6000)
    }
    /// Metres above the lowest place, `time` seconds after the cycle began above.
    pub fn height(&self, time: f32) -> f32 {
        use std::f32::consts::{FRAC_PI_2, PI};
        let [above, fall, ground, rise] = [
            self.above_frames,
            self.fall_frames,
            self.ground_frames,
            self.rise_frames,
        ]
        .map(|n| n as f32);
        let mut t =
            (time * 60.0 + self.start_frames as f32).rem_euclid(above + fall + ground + rise);
        if t < above {
            return self.travel;
        }
        t -= above;
        if t < fall {
            return self.travel * (t / fall * FRAC_PI_2).cos();
        }
        t -= fall;
        if t < ground {
            return 0.0;
        }
        t -= ground;
        self.travel * (1.0 - (t / rise * PI).cos()) * 0.5
    }
}
/// Super Mario 64 actors that `kind: "rotate"` with speed 0 hosts.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "actor", rename_all = "snake_case", deny_unknown_fields)]
pub enum Sm64Motion {
    /// The facing of a triggered `bhvPlatformOnTrack`: from `yaw` it turns across its
    /// path (`turn`) and rolls with its slope (`tilt`).
    Track {
        yaw: f32,
        #[serde(default)]
        turn: bool,
        #[serde(default)]
        tilt: bool,
    },
    /// `bhvLLLVolcanoFallingTrap`: a wall that falls about its X axis onto a bridge once
    /// Mario comes within `radius`.
    FallingWall { radius: f32 },
    /// A block that turns by `rate` radians a frame, from zero, once Mario comes within
    /// `start` meters, until he is `stop` meters away.
    NearSpin { rate: f32, start: f32, stop: f32 },
}
impl Sm64Motion {
    fn validate(&self) -> bool {
        match *self {
            Self::Track { yaw, .. } => yaw.is_finite(),
            Self::FallingWall { radius } => radius.is_finite() && radius > 0.0,
            Self::NearSpin { rate, start, stop } => {
                rate.is_finite()
                    && start.is_finite()
                    && start > 0.0
                    && stop >= start
                    && stop.is_finite()
            }
        }
    }
}
/// Keep the half angle in f32, then round the trig results only once. GNU
/// sincosf can differ by one ULP between glibc and MinGW. Rotating platforms
/// feed this error back into player position on every carried frame.
pub(crate) fn axis_rotation(axis: Vec3, angle: f32) -> Quat {
    let half = angle * 0.5;
    #[cfg(not(target_arch = "nvptx64"))]
    let (s, c) = (half as f64).sin_cos();
    #[cfg(target_arch = "nvptx64")]
    let (s, c) = half.sin_cos();
    Quat::from_xyzw(
        axis.x * s as f32,
        axis.y * s as f32,
        axis.z * s as f32,
        c as f32,
    )
}

impl Motion {
    pub(crate) fn sunshine_rail(&self) -> Option<&NormalLiftRail> {
        self.normal_lift.as_ref().or(self.rail_block.as_ref())
    }
    pub fn prepare(&mut self) {
        if let Some(cloud) = &mut self.ride_cloud {
            cloud.prepare();
        }
        if let Some(rail) = self.normal_lift.as_mut().filter(|rail| rail.spline) {
            rail.curve = rail.make_curve();
        }
        self.cumulative.clear();
        if !self.path.is_empty() {
            self.cumulative.push(0.0);
        }
        for pair in self.path.windows(2) {
            self.cumulative
                .push(self.cumulative.last().copied().unwrap_or(0.0) + pair[0].distance(pair[1]));
        }
        self.prefix.clear();
        self.cycle.clear();
        let length = self.cumulative.last().copied().unwrap_or(0.0);
        if self.path_pauses.is_empty() || self.path_loop || length < 1e-6 || self.path_speed <= 0.0
        {
            return;
        }
        let epsilon = 1e-4 * length.max(1.0);
        let stop_at = |d: f32| -> f32 {
            self.path_pauses
                .iter()
                .filter(|p| (p.distance - d).abs() <= epsilon)
                .map(|p| p.seconds)
                .sum()
        };
        let mut interior: Vec<PathPause> = self
            .path_pauses
            .iter()
            .copied()
            .filter(|p| p.distance > epsilon && p.distance < length - epsilon)
            .collect();
        interior.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        // Appends a leg-by-leg trip from `from` to `to`, stopping at interior pauses on the way.
        let travel = |legs: &mut Vec<Leg>, now: &mut f32, from: f32, to: f32| {
            let mut at = from;
            let ascending = to >= from;
            let mut stops: Vec<PathPause> = interior
                .iter()
                .copied()
                .filter(|p| {
                    if ascending {
                        p.distance > from + epsilon && p.distance < to
                    } else {
                        p.distance < from - epsilon && p.distance > to
                    }
                })
                .collect();
            if !ascending {
                stops.reverse();
            }
            for stop in stops {
                *now += (stop.distance - at).abs() / self.path_speed;
                legs.push(Leg {
                    end: *now,
                    from: at,
                    to: stop.distance,
                });
                at = stop.distance;
                *now += stop.seconds;
                legs.push(Leg {
                    end: *now,
                    from: at,
                    to: at,
                });
            }
            *now += (to - at).abs() / self.path_speed;
            legs.push(Leg {
                end: *now,
                from: at,
                to,
            });
        };
        let start = self.path_phase.clamp(0.0, length);
        let mut now = 0.0;
        let mut prefix = Vec::new();
        travel(&mut prefix, &mut now, start, length);
        let mut cycle = Vec::new();
        let mut cycle_time = 0.0;
        let end_stop = stop_at(length);
        cycle_time += end_stop;
        cycle.push(Leg {
            end: cycle_time,
            from: length,
            to: length,
        });
        travel(&mut cycle, &mut cycle_time, length, 0.0);
        cycle_time += stop_at(0.0);
        cycle.push(Leg {
            end: cycle_time,
            from: 0.0,
            to: 0.0,
        });
        travel(&mut cycle, &mut cycle_time, 0.0, length);
        self.prefix = prefix;
        self.cycle = cycle;
    }
    /// Path distance at `time` for a stop-and-go timeline.
    fn timeline_distance(&self, time: f32) -> f32 {
        let at = |legs: &[Leg], t: f32| -> f32 {
            let i = legs.partition_point(|leg| leg.end <= t).min(legs.len() - 1);
            let begin = if i == 0 { 0.0 } else { legs[i - 1].end };
            let span = legs[i].end - begin;
            if span <= 1e-9 {
                legs[i].to
            } else {
                legs[i].from + (legs[i].to - legs[i].from) * ((t - begin) / span).clamp(0.0, 1.0)
            }
        };
        let arrival = self.prefix.last().map_or(0.0, |leg| leg.end);
        if time < arrival {
            return at(&self.prefix, time);
        }
        let period = self.cycle.last().map_or(0.0, |leg| leg.end);
        if period <= 1e-9 {
            return self.cycle.last().map_or(0.0, |leg| leg.to);
        }
        at(&self.cycle, (time - arrival).rem_euclid(period))
    }
    /// Seconds a `path_once` trip takes (infinite without a usable path).
    pub fn path_duration(&self) -> f32 {
        let length: f32 = self.path.windows(2).map(|p| p[0].distance(p[1])).sum();
        if self.path.len() >= 2 && self.path_speed > 0.0 {
            length / self.path_speed
        } else {
            f32::INFINITY
        }
    }
    pub fn path_position(&self, default: Vec3, time: f32) -> Vec3 {
        if let Some(cycle) = &self.drop_cycle {
            return default + self.axis.normalize_or_zero() * cycle.height(time);
        }
        if self.path.len() < 2 || self.path_speed <= 0.0 {
            return default;
        }
        let fallback;
        let cumulative = if self.cumulative.len() == self.path.len() {
            &self.cumulative
        } else {
            let mut c = vec![0.0];
            for p in self.path.windows(2) {
                c.push(c.last().unwrap() + p[0].distance(p[1]));
            }
            fallback = c;
            &fallback
        };
        let length = *cumulative.last().unwrap();
        if length < 1e-6 {
            return self.path[0] + self.path_offset;
        }
        let mut d = if self.path_once {
            (time * self.path_speed + self.path_phase).clamp(0.0, length)
        } else if !self.cycle.is_empty() {
            self.timeline_distance(time.max(0.0))
        } else if self.path_loop {
            (time * self.path_speed + self.path_phase).rem_euclid(length)
        } else {
            (time * self.path_speed + self.path_phase).rem_euclid(2.0 * length)
        };
        if self.cycle.is_empty() && !self.path_loop && !self.path_once && d > length {
            d = 2.0 * length - d;
        }
        let next = cumulative
            .partition_point(|&value| value <= d)
            .clamp(1, self.path.len() - 1);
        let fraction = ((d - cumulative[next - 1])
            / (cumulative[next] - cumulative[next - 1]).max(1e-8))
        .clamp(0.0, 1.0);
        let fraction = if self.path_ease {
            fraction * fraction * (3.0 - 2.0 * fraction)
        } else {
            fraction
        };
        self.path[next - 1].lerp(self.path[next], fraction) + self.path_offset
    }
    fn validate(&self) -> bool {
        matches!(
            self.kind.as_str(),
            "rotate" | "ping_pong" | "swing" | "seesaw"
        ) && self.axis.is_finite()
            && self.axis.length() > 0.01
            && self.speed.is_finite()
            && self.amplitude.is_finite()
            && self.phase.is_finite()
            && self.path.iter().all(|p| p.is_finite())
            && self.path_speed.is_finite()
            && self.path_speed >= 0.0
            && self.path_phase.is_finite()
            && self.path_offset.is_finite()
            && match &self.activation {
                Some(MeshActivation::Beyond { direction, offset }) => {
                    offset.is_finite() && (direction.length() - 1.0).abs() < 1e-3
                }
                _ => true,
            }
            && self.path_pauses.iter().all(|p| {
                p.distance.is_finite()
                    && p.distance >= 0.0
                    && p.seconds.is_finite()
                    && p.seconds >= 0.0
            })
            && (!self.path_ease
                || (self.path.len() >= 2 && self.path_speed > 0.0 && self.path_pauses.is_empty()))
            && (self.path_pauses.is_empty() || !self.path_loop)
            && (!self.path_once || (!self.path_loop && self.path_pauses.is_empty()))
            && self.trigger_delay.is_none_or(|d| d.is_finite() && d >= 0.0)
            && (!self.trigger_return || (self.path_once && self.trigger_delay.is_some()))
            && self.reset_seconds.is_none_or(|s| {
                s.is_finite() && s > 0.0 && self.path_once && self.trigger_delay.is_some()
            })
            && self.fall_gravity.is_none_or(|g| {
                g.is_finite() && g > 0.0 && self.path_once && self.trigger_delay.is_some()
            })
            && self.unit_scale.is_finite()
            && self.unit_scale > 0.0
            && self.sampled_rotation.as_ref().is_none_or(|rotation| {
                rotation.validate()
                    && self.kind == "rotate"
                    && self.speed == 0.0
                    && self.phase == 0.0
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.ttc.is_none()
                    && self.sunshine_rail().is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
                    && self.ds_thwomp.is_none()
                    && self.ds_clock.is_none()
            })
            && self.ds_clock.as_ref().is_none_or(|clock| {
                clock.validate()
                    && self.kind == "rotate"
                    && self.speed == 0.0
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.ttc.is_none()
                    && self.normal_lift.is_none()
                    && self.rail_block.is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
                    && self.ds_thwomp.is_none()
            })
            && self.ds_thwomp.as_ref().is_none_or(|s| {
                s.unit_scale.is_finite()
                    && s.unit_scale > 0.0
                    && s.ground_y.is_finite()
                    && s.rise_y.is_finite()
                    && s.rise_y >= s.ground_y
                    && (s.rise_y - s.ground_y) / s.unit_scale <= 1_000_000.0
                    && s.texture_frames > 0
                    && self.kind == "ping_pong"
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.ttc.is_none()
                    && self.normal_lift.is_none()
                    && self.rail_block.is_none()
                    && self.ride_cloud.is_none()
            })
            && self.drop_cycle.as_ref().is_none_or(|cycle| {
                cycle.validate()
                    && self.kind == "ping_pong"
                    && self.amplitude == 0.0
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.sampled_rotation.is_none()
                    && self.ds_clock.is_none()
                    && self.ds_thwomp.is_none()
                    && self.ttc.is_none()
                    && self.sunshine_rail().is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
            })
            && self.ttc.as_ref().is_none_or(|t| {
                t.validate()
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.kind == "rotate"
            })
            && self.normal_lift.as_ref().is_none_or(|rail| {
                rail.validate()
                    && self.rail_block.is_none()
                    && self.ttc.is_none()
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.kind == "ping_pong"
            })
            && self.rail_block.as_ref().is_none_or(|rail| {
                rail.validate()
                    && self.normal_lift.is_none()
                    && self.ttc.is_none()
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.kind == "ping_pong"
                    && rail.nodes.iter().all(|node| {
                        node.flags & 0x800 == 0
                            && node.connections.iter().all(|&next| {
                                node.position.distance_squared(rail.nodes[next].position) > 1e-12
                            })
                    })
            })
            && self.ride_cloud.as_ref().is_none_or(|cloud| {
                cloud.validate()
                    && self.normal_lift.is_none()
                    && self.rail_block.is_none()
                    && self.ttc.is_none()
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.kind == "ping_pong"
            })
            && self.sand_block.as_ref().is_none_or(|sand| {
                sand.validate()
                    && self.normal_lift.is_none()
                    && self.rail_block.is_none()
                    && self.ride_cloud.is_none()
                    && self.ttc.is_none()
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.kind == "ping_pong"
                    && self.speed == 0.0
            })
            && self.sun_part.as_ref().is_none_or(|part| {
                part.validate()
                    && self.kind == "rotate"
                    && self.speed == 0.0
                    && self.phase == 0.0
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.ttc.is_none()
                    && self.sunshine_rail().is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
                    && self.sampled_rotation.is_none()
                    && self.ds_thwomp.is_none()
                    && self.ds_clock.is_none()
                    && self.sm64.is_none()
                    && self.fruit_boat.is_none()
                    && self.float_on_sea.is_none()
                    && !self.lava_step
            })
            && self.fruit_boat.as_ref().is_none_or(|boat| {
                boat.validate()
                    && self.kind == "ping_pong"
                    && self.speed == 0.0
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.ttc.is_none()
                    && self.sunshine_rail().is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
                    && self.sampled_rotation.is_none()
                    && self.ds_thwomp.is_none()
                    && self.ds_clock.is_none()
                    && self.float_on_sea.is_none()
            })
            && self.float_on_sea.as_ref().is_none_or(|f| {
                f.validate()
                    && self.kind == "ping_pong"
                    && self.speed == 0.0
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.ttc.is_none()
                    && self.sunshine_rail().is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
                    && self.sampled_rotation.is_none()
                    && self.ds_thwomp.is_none()
                    && self.ds_clock.is_none()
                    && self.fruit_boat.is_none()
            })
            && self.sm64.is_none_or(|spec| {
                spec.validate()
                    && self.kind == "rotate"
                    && self.speed == 0.0
                    && self.phase == 0.0
                    && self.ttc.is_none()
                    && self.sunshine_rail().is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
                    && self.sampled_rotation.is_none()
                    && self.ds_thwomp.is_none()
                    && self.ds_clock.is_none()
                    && self.fruit_boat.is_none()
                    && self.float_on_sea.is_none()
                    && match spec {
                        Sm64Motion::Track { .. } => self.path_once && self.trigger_delay.is_some(),
                        _ => self.path.is_empty() && self.trigger_delay.is_none(),
                    }
            })
            && (!self.lava_step
                || (self.kind == "rotate"
                    && self.speed == 0.0
                    && (self.axis.length() - 1.0).abs() < 1e-3
                    && self.path.is_empty()
                    && self.trigger_delay.is_none()
                    && self.ttc.is_none()
                    && self.sunshine_rail().is_none()
                    && self.ride_cloud.is_none()
                    && self.sand_block.is_none()
                    && self.sampled_rotation.is_none()
                    && self.ds_thwomp.is_none()
                    && self.ds_clock.is_none()
                    && self.sm64.is_none()
                    && self.fruit_boat.is_none()
                    && self.float_on_sea.is_none()))
            && (self.kind != "seesaw" || (self.path.is_empty() && self.trigger_delay.is_none()))
    }
    fn angle(&self, time: f32) -> f32 {
        if self.kind == "swing" {
            self.amplitude * (self.speed * time + self.phase).sin()
        } else {
            self.speed * time + self.phase
        }
    }
}
/// TFruitsBoat on a "(null)" graph. Wave and sensor lengths are in the source's units.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FruitBoatMotion {
    /// Meters per source unit.
    pub unit_scale: f32,
    /// TMapObjWave amplitudes of the sine waves along X and Z.
    pub wave_amplitude: [f32; 2],
    /// Wave phases (radians) at the start; the game draws them at random.
    #[serde(default)]
    pub wave_phase: [f32; 2],
    /// Hit sensor that keeps the collision following the model.
    pub attack_radius: f32,
    pub attack_height: f32,
}
impl FruitBoatMotion {
    fn validate(&self) -> bool {
        self.unit_scale.is_finite()
            && self.unit_scale > 0.0
            && self
                .wave_amplitude
                .iter()
                .chain(&self.wave_phase)
                .all(|v| v.is_finite())
            && self.attack_radius.is_finite()
            && self.attack_radius >= 0.0
            && self.attack_height.is_finite()
            && self.attack_height >= 0.0
    }
}
/// TMapObjFloatOnSea (`MapObjFloat.cpp` + `TLeanBlock` + `TMapObjWave`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FloatOnSeaMotion {
    pub unit_scale: f32,
    pub wave_amplitude: [f32; 2],
    #[serde(default)]
    pub wave_phase: [f32; 2],
    pub lean_rate: f32,
    pub restore_rate: f32,
    pub max_tilt_rad: f32,
    pub half_width_x: f32,
    pub half_width_z: f32,
    pub push_dip: f32,
}
impl FloatOnSeaMotion {
    fn validate(&self) -> bool {
        self.unit_scale.is_finite()
            && self.unit_scale > 0.0
            && self
                .wave_amplitude
                .iter()
                .chain(&self.wave_phase)
                .all(|v| v.is_finite())
            && [
                self.lean_rate,
                self.restore_rate,
                self.max_tilt_rad,
                self.half_width_x,
                self.half_width_z,
                self.push_dip,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && self.half_width_x > 0.0
            && self.half_width_z > 0.0
    }
}

/// A part of a Sunshine object that turns or moves. Only the game's own Mario sets it off.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "part", rename_all = "snake_case", deny_unknown_fields)]
pub enum SunPart {
    /// `TRevolvingFenceInner` that stands: half a turn about its own Y axis, `step` degrees an update.
    Panel { step: f32 },
    /// One that lies: it rolls once around. An update's angle about its own Y axis and its slide along Z, in metres.
    Hatch { roll: Vec<[f32; 2]> },
    /// A leaf of `TMapObjTree`, which swings about its own X axis: what an update adds to its speed while he stands on
    /// it (`touch`) and while he pounds it, in radians, and the spring that holds it. The tree only hears of him in the
    /// cylinder that stands on `foot`.
    Leaf {
        touch: f32,
        pound: f32,
        stiffness: f32,
        damping: f32,
        foot: [f32; 3],
        reach: f32,
        height: f32,
    },
    /// `TFenceWater` and, if it `lies`, `TFenceWaterH`: water at `target` turns it a quarter about its own Y or Z axis,
    /// `turn` degrees an update. It stays for `wait` updates and comes back by `back` degrees an update.
    Water {
        lies: bool,
        turn: f32,
        back: f32,
        wait: u32,
        /// The foot of a cylinder of `reach` and `height`, in the frame of the fence where it is now.
        target: [f32; 3],
        reach: f32,
        height: f32,
        /// Collision that is there only while the fence rests, or only while it does not.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        solid: Option<WhileIt>,
    },
    /// `TRailFence`: struck, it goes along `path`, in its own frame, `step` metres an update, waits at the end, and falls
    /// without collision until it is `depth` metres lower, where it is back in its place.
    Rail {
        path: Vec<[f32; 3]>,
        step: f32,
        wait: u32,
        gravity: f32,
        depth: f32,
        /// The origin of the game's world in the fence's frame. In the update in which it turns to the next node it
        /// goes the way the node lies from there, not from the fence.
        origin: [f32; 3],
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WhileIt {
    Rests,
    Moves,
}
impl SunPart {
    /// How far from its place it goes at most.
    pub fn strays(&self) -> f32 {
        match self {
            Self::Hatch { roll } => roll
                .iter()
                .map(|[_, slide]| slide.abs())
                .fold(0.0, f32::max),
            Self::Rail { path, step, .. } => {
                let far = |[x, y, z]: &[f32; 3]| x.hypot(*y).hypot(*z);
                path.iter().map(far).fold(0.0, f32::max) + 2.0 * step
            }
            _ => 0.0,
        }
    }

    fn validate(&self) -> bool {
        match self {
            Self::Panel { step } => step.is_finite() && *step > 0.0 && *step <= 180.0,
            Self::Hatch { roll } => {
                (2..=6000).contains(&roll.len()) && roll.iter().flatten().all(|v| v.is_finite())
            }
            Self::Leaf {
                touch,
                pound,
                stiffness,
                damping,
                foot,
                reach,
                height,
            } => {
                [touch, pound]
                    .iter()
                    .all(|v| v.is_finite() && **v >= 0.0 && **v < 1.0)
                    && *stiffness > 0.0
                    && *stiffness < 1.0
                    && (0.0..1.0).contains(damping)
                    && foot.iter().all(|v| v.is_finite())
                    && [reach, height].iter().all(|v| v.is_finite() && **v > 0.0)
            }
            Self::Water {
                turn,
                back,
                target,
                reach,
                height,
                ..
            } => {
                [turn, back]
                    .iter()
                    .all(|v| v.is_finite() && **v > 0.0 && **v <= 90.0)
                    && target.iter().all(|v| v.is_finite())
                    && [reach, height].iter().all(|v| v.is_finite() && **v > 0.0)
            }
            Self::Rail {
                path,
                step,
                gravity,
                depth,
                origin,
                ..
            } => {
                origin.iter().all(|v| v.is_finite())
                    && (2..=64).contains(&path.len())
                    && path.iter().flatten().all(|v| v.is_finite())
                    && [step, gravity, depth]
                        .iter()
                        .all(|v| v.is_finite() && **v > 0.0)
            }
        }
    }
}

/// TSandBlock parameters; scales are the actor's absolute Y scale.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SandBlockMotion {
    pub initial_scale: f32,
    /// Actor frames between the first step and the start of the collapse.
    pub wait_frames: u32,
    pub shrink_per_frame: f32,
    /// The block disappears once its scale drops below this.
    pub minimum_scale: f32,
    pub gone_frames: u32,
    pub restore_per_frame: f32,
}
impl SandBlockMotion {
    fn validate(&self) -> bool {
        [
            self.initial_scale,
            self.shrink_per_frame,
            self.minimum_scale,
            self.restore_per_frame,
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
            && self.minimum_scale < self.initial_scale
    }
}
/// One DS Tick Tock Clock mechanism and the table values it takes in a clock setting.
/// The rotation axis is the motion's `axis`; rotations are about it, in 16-bit angle units.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DsClockMotion {
    /// `gear`, `platform`, `hand`, `cube`, `pendulum`, `plunger`, `elevator` or `belt`.
    pub actor: String,
    /// `slow`, `fast`, `random` or `stopped`.
    pub clock: String,
    /// Metres per original world unit (4096 fixed-point units).
    pub unit_scale: f32,
    /// The table's speed or acceleration for this setting: gear yaw, platform step, pendulum push,
    /// belt speed or elevator speed, per frame.
    #[serde(default)]
    pub speed: i32,
    /// The hand's or cube's turn step, in angle units.
    #[serde(default)]
    pub step: i32,
    /// The table's wait in frames: hand dwell, cube wait, plunger wait.
    #[serde(default)]
    pub wait: i32,
    /// The yaw a hand was placed at, in angle units. The game turns it from there to zero before its first step.
    #[serde(default, skip_serializing_if = "no_start")]
    pub start: i32,
    /// Plunger strike or elevator range, in 20.12 units.
    #[serde(default)]
    pub travel: i64,
}
fn no_start(start: &i32) -> bool {
    *start == 0
}
impl DsClockMotion {
    fn validate(&self) -> bool {
        matches!(
            self.actor.as_str(),
            "gear" | "platform" | "hand" | "cube" | "pendulum" | "plunger" | "elevator" | "belt"
        ) && matches!(self.clock.as_str(), "slow" | "fast" | "random" | "stopped")
            && self.unit_scale.is_finite()
            && self.unit_scale > 0.0
            && self.travel >= 0
            && self.travel <= 0x7fff_ffff
            && (-0x10000..=0x10000).contains(&self.speed)
            && (-0x10000..=0x10000).contains(&self.step)
            && (-0x8000..0x8000).contains(&self.start)
            && (self.start == 0 || self.actor == "hand")
            && (0..=0x7fff).contains(&self.wait)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DsThwompMotion {
    /// Metres per original world unit. Ground probing is recorded by the importer.
    pub unit_scale: f32,
    pub ground_y: f32,
    pub rise_y: f32,
    /// BTP header's frame count; its clamped cursor also times the wind-up.
    pub texture_frames: u16,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NormalLiftNode {
    pub position: Vec3,
    pub connections: Vec<usize>,
    pub flags: u32,
    pub pitch: u16,
    pub yaw: u16,
    pub roll: u16,
    #[serde(
        default = "rail_default_speed",
        skip_serializing_if = "is_rail_default_speed"
    )]
    pub speed: u16,
}
fn rail_default_speed() -> u16 {
    u16::MAX
}
fn is_rail_default_speed(value: &u16) -> bool {
    *value == u16::MAX
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NormalLiftRail {
    pub nodes: Vec<NormalLiftNode>,
    /// Metres per original actor unit; speeds are units per actor update.
    pub unit_scale: f32,
    /// A graph named `S_`: the actor follows the natural cubic spline through its nodes and turns with it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spline: bool,
    #[serde(skip)]
    pub(crate) curve: Option<crate::spline::SplinePath>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RideCloudMotion {
    pub unit_scale: f32,
    pub water_radius: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rail: Option<NormalLiftRail>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spline: bool,
    /// The model's `cloud_wait` animation, one scale every sixtieth of a second: he stands on the animated model. Only
    /// levels with `sun_body` use it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub breath: Vec<Vec3>,
    #[serde(skip)]
    pub(crate) curve: Option<crate::spline::SplinePath>,
}
impl RideCloudMotion {
    fn prepare(&mut self) {
        self.curve = self.make_curve();
    }
    fn make_curve(&self) -> Option<crate::spline::SplinePath> {
        self.rail
            .as_ref()
            .filter(|_| self.spline)
            .and_then(NormalLiftRail::make_curve)
    }
    fn validate(&self) -> bool {
        self.unit_scale.is_finite()
            && self.unit_scale > 0.0
            && self.water_radius.is_finite()
            && self.water_radius > 0.0
            && self.breath.len() <= 3600
            && self
                .breath
                .iter()
                .all(|scale| scale.is_finite() && scale.min_element() > 0.0)
            && self.rail.as_ref().is_none_or(|rail| {
                (1..=4096).contains(&rail.nodes.len())
                    && rail.unit_scale == self.unit_scale
                    && rail.nodes.iter().all(|node| {
                        node.position.is_finite()
                            && node.connections.len() <= 8
                            && node.connections.iter().all(|&next| next < rail.nodes.len())
                    })
            })
            && (!self.spline || self.make_curve().is_some())
    }
}
impl NormalLiftRail {
    fn make_curve(&self) -> Option<crate::spline::SplinePath> {
        let nodes = &self.nodes;
        let closed = nodes.first().zip(nodes.last()).is_some_and(|(a, b)| {
            a.connections.len() <= 2
                && b.connections.len() <= 2
                && a.connections.contains(&(nodes.len() - 1))
                && b.connections.contains(&0)
        });
        crate::spline::SplinePath::new(
            &nodes.iter().map(|n| n.position).collect::<Vec<_>>(),
            closed,
        )
    }
    fn validate(&self) -> bool {
        self.unit_scale.is_finite()
            && (!self.spline || self.make_curve().is_some())
            && self.unit_scale > 0.0
            && (2..=4096).contains(&self.nodes.len())
            && self.nodes.iter().enumerate().all(|(index, node)| {
                node.position.is_finite()
                    && (1..=2).contains(&node.connections.len())
                    && node
                        .connections
                        .iter()
                        .all(|&next| next < self.nodes.len() && next != index)
                    && node.flags & !(0x80 | 0x100 | 0x800 | 0x1000) == 0
            })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TtcMotion {
    pub actor: String,
    pub clock: String,
    pub scale: f32,
    #[serde(default)]
    pub parameter: u32,
    #[serde(default = "four_sides")]
    pub sides: u32,
}
fn four_sides() -> u32 {
    4
}
impl TtcMotion {
    fn validate(&self) -> bool {
        matches!(
            self.actor.as_str(),
            "rotating_solid"
                | "pendulum"
                | "treadmill"
                | "moving_bar"
                | "cog"
                | "pit_block"
                | "elevator"
                | "clock_hand"
                | "spinner"
        ) && matches!(self.clock.as_str(), "slow" | "fast" | "random" | "stopped")
            && self.scale.is_finite()
            && self.scale > 0.0
            && matches!(self.sides, 3 | 4)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Platform {
    pub id: String,
    #[serde(default = "box_shape")]
    pub shape: String,
    pub position: Vec3,
    #[serde(default = "unit_size")]
    pub size: Vec3,
    #[serde(default = "radius")]
    pub radius: f32,
    #[serde(default)]
    pub rotation: Vec3,
    #[serde(default)]
    pub motion: Option<Motion>,
    #[serde(default)]
    pub material: String,
    #[serde(default)]
    pub variants: Vec<String>,
}
impl Platform {
    pub fn pose(&self, time: f32) -> (Vec3, Quat) {
        let q = Quat::from_euler(
            EulerRot::XYZ,
            self.rotation.x,
            self.rotation.y,
            self.rotation.z,
        );
        match &self.motion {
            Some(m) if m.kind == "rotate" || m.kind == "swing" => (
                m.path_position(self.position, time),
                axis_rotation(m.axis.normalize_or_zero(), m.angle(time)) * q,
            ),
            Some(m) => (
                m.path_position(self.position, time)
                    + m.axis.normalize_or_zero() * m.amplitude * (m.speed * time + m.phase).sin(),
                q,
            ),
            None => (self.position, q),
        }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Requirements {
    #[serde(default)]
    pub coins: u32,
    #[serde(default)]
    pub red_coins: u32,
    #[serde(default)]
    pub purple_coins: u32,
    #[serde(default)]
    pub blue_coins: u32,
    #[serde(default)]
    pub enemy_kills: u32,
    #[serde(default)]
    pub stars: u32,
    #[serde(default)]
    pub waypoints: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpawnRule {
    pub trigger: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default = "authored_spawn_position")]
    pub at: String,
    /// World-space displacement from the selected spawn anchor.
    #[serde(default)]
    pub offset: Vec3,
    #[serde(default)]
    pub lifetime_steps: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Collectible {
    pub id: String,
    pub kind: String,
    pub position: Vec3,
    #[serde(default = "radius")]
    pub radius: f32,
    #[serde(default = "health")]
    pub value: u32,
    #[serde(default)]
    pub requires: Requirements,
    #[serde(default)]
    pub spawn: Option<SpawnRule>,
    #[serde(default)]
    pub variants: Vec<String>,
    /// Optional regeneration delay after collection (used by Cloud Flowers).
    #[serde(default)]
    pub respawn_steps: u32,
    /// Import provenance. DS kind-1 Silver Stars opt into the nominal bounce
    /// adapter through their existing silver_star/param fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<serde_json::Value>,
}
/// Cloud Flower reference parameters. Charge count follows the official manual;
/// platform geometry, duration and gravity scale remain configurable approximations.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudConfig {
    pub charges: u32,
    pub lifetime: f32,
    pub size: Vec3,
    pub gravity_scale: f32,
    /// Optional gravity multiplier during descent in Cloud form.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fall_gravity_scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stationary_jump: Option<StationaryJumpResponse>,
    /// Duration of the final cosine shrink, while the cloud still supports Mario.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fade_seconds: Option<f32>,
    /// Controls for which the whole world stands still while Mario changes form.
    #[serde(skip_serializing_if = "is_zero")]
    pub change_controls: u32,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub measured_spawn: bool,
    /// Ported SB4E01 Cloud Mario movement and SpinCloudBlock laws (Ghidra + 60 Hz Dolphin).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub source_laws: bool,
    /// Optional horizontal wind drift velocity in m/s applied to active clouds under `source_laws`
    /// (`FluffFunction::calcFluffWindInfo`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind: Option<Vec3>,
}
impl Default for CloudConfig {
    fn default() -> Self {
        Self {
            charges: 3,
            lifetime: 10.0,
            size: Vec3::new(3.0, 0.25, 2.0),
            gravity_scale: 0.65,
            fall_gravity_scale: None,
            stationary_jump: None,
            fade_seconds: None,
            change_controls: 0,
            measured_spawn: false,
            source_laws: false,
            wind: None,
        }
    }
}
/// Reference flutter controls; timings are editable assumptions, not a port of Yoshi's actor.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct YoshiConfig {
    pub flutter_seconds: f32,
    pub flutter_speed: f32,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub measured_flutter: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub measured_tongue: bool,
    /// Enable full SMG2 (`SB4E01`) Ghidra-decompiled Yoshi laws: closed-form 60 Hz flutter
    /// (`0x803b12b0`, `0x8041bae0..0x8041bdb0`), `MarioConstTable[2]` (`0x8072ac18`) `10.8 m/s`
    /// walk speed, Dash Pepper `1.8x` (`19.44 m/s`, `0x8040f180`), 2-jump combo cap (`0x80399e60`),
    /// and midair dismount jump (`15.6 m/s` up + `2.1 m/s` lateral, `0x803b0ef0`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub source_laws: bool,
    /// Optional reference movement after a damaging hit dismounts the rider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub panic: Option<YoshiPanicConfig>,
}
impl Default for YoshiConfig {
    fn default() -> Self {
        Self {
            flutter_seconds: 0.8,
            flutter_speed: 1.5,
            measured_flutter: false,
            measured_tongue: false,
            source_laws: false,
            panic: None,
        }
    }
}

/// Where the Yoshi of Super Mario Sunshine waits, and where he looks: degrees from +z towards +x.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SunYoshi {
    pub position: Vec3,
    #[serde(default)]
    pub yaw: f32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct YoshiPanicConfig {
    pub seconds: f32,
    pub speed: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Switch {
    pub id: String,
    pub kind: String,
    pub position: Vec3,
    #[serde(default = "radius")]
    pub radius: f32,
    #[serde(default)]
    pub variants: Vec<String>,
    /// Optional SM64 DS `daObjSwitch_c` (`d_a_obj_switch.cpp`) state machine parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_switch: Option<DsSwitchSpec>,
}

/// Optional SM64 DS `daObjSwitch_c` parameters (`d_a_obj_switch.cpp:142-183`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DsSwitchSpec {
    /// 0 = permanent latch, 1 = hold while standing, 2 = timed (`STAR_SWITCH`).
    #[serde(default = "default_ds_switch_type")]
    pub switch_type: u8,
    /// Raw `param1 >> 8` byte: `0` or `0xff` means 400 frames at 30 Hz, else `raw * 10`.
    #[serde(default)]
    pub time_limit_raw: u8,
    #[serde(default = "default_ds_switch_unit")]
    pub unit_scale: f32,
}
fn default_ds_switch_type() -> u8 {
    2
}
fn default_ds_switch_unit() -> f32 {
    0.01
}
/// Galaxy `SwitchArea`: writes the named stage signal from the player's position.
///
/// `box` and `cylinder` volumes have their origin on the base (`position`) and grow
/// along the local +Y axis (`size.y` is the height); `sphere` is centred on `position`.
/// `box` uses the full extents in `size`; `cylinder` and `sphere` use `radius`.
/// `mode: "hold"` is on only while the player is inside; `"latch"` turns on at the
/// first entry and stays on for the episode.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwitchArea {
    pub id: String,
    pub signal: String,
    #[serde(default = "box_shape")]
    pub shape: String,
    pub position: Vec3,
    #[serde(default)]
    pub rotation: Vec3,
    #[serde(default = "unit_size")]
    pub size: Vec3,
    #[serde(default)]
    pub radius: f32,
    #[serde(default = "hold_mode")]
    pub mode: String,
    /// Only update while the player stands on the ground (`Obj_arg2` in Galaxy).
    #[serde(default)]
    pub ground_only: bool,
    /// The area is inert until this signal is on (`SW_B` in Galaxy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_signal: Option<String>,
    /// Optional time between a spin inside a latched area and its signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin_delay: Option<f32>,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// Galaxy 1 `FlipPanel` + `FlipPanelObserver` group (`Petari FlipPanel.cpp:43-360`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlipPanelGroupSpec {
    pub id: String,
    pub signal: String,
    #[serde(default = "default_flip_demo_delay")]
    pub demo_delay_frames: u32,
    pub panels: Vec<FlipPanelSpec>,
    #[serde(default)]
    pub variants: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlipPanelSpec {
    pub position: Vec3,
    #[serde(default = "default_up_vec")]
    pub up: Vec3,
    #[serde(default = "default_flip_half_extent")]
    pub half_extent: f32,
    #[serde(default)]
    pub reverse: bool,
}
fn default_flip_demo_delay() -> u32 {
    40
}
fn default_up_vec() -> Vec3 {
    Vec3::Y
}
fn default_flip_half_extent() -> f32 {
    1.5
}
/// Pure signal logic (Galaxy `SwitchSynchronizer`/`SwitchSynchronizerReverse`/`TimerSwitch`).
///
/// - `reverse`: `output` is the inverse of `input` (it is on while `input` is off).
/// - `follow`: `output` mirrors `input`.
/// - `timer`: `duration` seconds after `input` first turns on, `output` turns on and
///   stays on for the episode. `sleep_signal` pauses the countdown while it is off.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignalLogic {
    pub id: String,
    pub kind: String,
    pub output: String,
    pub input: String,
    #[serde(default)]
    pub duration: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sleep_signal: Option<String>,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// Parameters of a rotating fire bar (Galaxy `FireBar`). The bar rotates about the
/// hazard's local +Y axis starting from local +Z; each stick is a line of `balls`
/// fireballs, `ball_spacing` apart, starting `stick_distance` from the centre and
/// `lift` above it. Only the closest point of any stick to the player is lethal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FireBar {
    #[serde(default = "fire_balls")]
    pub balls: u32,
    #[serde(default = "fire_sticks")]
    pub sticks: u32,
    /// Radians per second; negative reverses the direction.
    pub angular_speed: f32,
    #[serde(default = "fire_stick_distance")]
    pub stick_distance: f32,
    #[serde(default = "fire_ball_spacing")]
    pub ball_spacing: f32,
    #[serde(default = "fire_lift")]
    pub lift: f32,
    #[serde(default = "fire_sensor_radius")]
    pub sensor_radius: f32,
    #[serde(default)]
    pub phase: f32,
    /// The balls appear only while Mario is near: within `[0]` meters they start over from
    /// angle zero, and past `[1]` they are gone (`bhvLLLRotatingBlockWithFireBars`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near: Option<[f32; 2]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Breakable {
    pub id: String,
    pub kind: String,
    pub position: Vec3,
    pub size: Vec3,
    #[serde(default)]
    pub variants: Vec<String>,
    /// Accepted attack: ground_pound (default), stomp, spin, water, turbo, dive, or any.
    #[serde(default = "pound_attack")]
    pub attack: String,
    /// Latched stage signal written when this object breaks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub break_signal: Option<String>,
}
fn pound_attack() -> String {
    "ground_pound".into()
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Enemy {
    pub id: String,
    pub kind: String,
    pub position: Vec3,
    #[serde(default = "radius")]
    pub radius: f32,
    #[serde(default = "health")]
    pub health: u32,
    #[serde(default)]
    pub patrol: Vec<Vec3>,
    #[serde(default)]
    pub speed: f32,
    #[serde(default)]
    pub variants: Vec<String>,
    /// What a `ds_amp` circles by; its `position` is the centre of the orbit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_amp: Option<DsAmp>,
    /// An optional throw sensor, oriented by its DS record's yaw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_throw: Option<DsThrow>,
    /// An optional aimed fire emitter using DS control timing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_flame: Option<DsFlame>,
    /// Optional Super Mario 64 `bhvSmallBully` parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm64_bully: Option<Sm64Bully>,
    /// Optional Super Mario 64 `bhvBouncingFireball` spawner parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sm64_bouncing_fireball: Option<Sm64BouncingFireball>,
    /// Optional Super Mario Sunshine `THamuKuri` / `THaneHamuKuri` parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sms_hamukuri: Option<SmsHamuKuriSpec>,
    /// Optional Super Mario Sunshine `THamuKuriLauncher` / `TLauncher` parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sms_launcher: Option<SmsLauncherSpec>,
    /// Optional Super Mario Sunshine `TSamboHead` (Pokey Head) parameters (`hanasambo.cpp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sms_sambo_head: Option<SmsSamboHeadSpec>,
    /// Optional Super Mario Sunshine `TTobiPukuLaunchPad` / `MoePukuLaunchPad` parameters (`tobiPuku.cpp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sms_tobi_puku_pad: Option<SmsTobiPukuPadSpec>,
    /// Optional Super Mario Sunshine `TTabePuku` (giant Cheep-Cheep) parameters (`TabePuku.cpp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sms_tabe_puku: Option<SmsTabePukuSpec>,
    /// Optional Super Mario Sunshine `THanaSambo` (tall Pokey) parameters (`hanasambo.cpp:542-980`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sms_hana_sambo: Option<SmsHanaSamboSpec>,
    /// Optional active Galaxy enemy AI (`HomingKiller`, `MagnumKiller`, `Telesa`, `Karon`, `PunchingKinoko`, `Kameck`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(alias = "actor_ai")]
    pub galaxy_ai: Option<GalaxyEnemySpec>,
    /// Optional Super Mario Galaxy enemy with the rules of its own code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub galaxy_actor: Option<GalaxyActor>,
}

/// An enemy of Super Mario Galaxy with the rules of its own code (Petari's `Karon.cpp` and
/// `HomingKiller.cpp`). Its blows need `player_physics.galaxy_blow`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GalaxyActor {
    /// A Dry Bones, with its feet at `position`.
    Karon {
        front: Vec3,
        /// The way it walks when it sees nobody. Without one it stays within 5 m of its place.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        rail: Vec<Vec3>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        rail_loop: bool,
        /// It stands still until this signal has been on.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        waits: Option<String>,
    },
    /// A Bullet Bill, with its cannon at `position`.
    Killer {
        front: Vec3,
        up: Vec3,
        /// It turns after him when he is nearer than this.
        #[serde(default = "killer_start")]
        start_distance: f32,
        /// Cosine of the angle it turns after him in one 60 Hz frame.
        #[serde(default = "killer_turn")]
        turn: f32,
        /// It keeps its line.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        straight: bool,
        /// It keeps its line, but also sees him behind it.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        wide: bool,
        /// The giant one, which keeps its line and goes through other enemies.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        magnum: bool,
        #[serde(default = "one")]
        scale: f32,
        /// The cannon shoots while this signal is on.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        appears: Option<String>,
    },
}
fn killer_start() -> f32 {
    20.0
}
fn killer_turn() -> f32 {
    0.9997
}
impl GalaxyActor {
    /// The signal that wakes it.
    pub fn signal(&self) -> Option<&str> {
        match self {
            Self::Karon { waits, .. } => waits.as_deref(),
            Self::Killer { appears, .. } => appears.as_deref(),
        }
    }
    fn validate(&self) -> bool {
        let way = |v: &Vec3| v.is_normalized();
        match self {
            Self::Karon { front, rail, .. } => {
                way(front) && rail.len() != 1 && rail.iter().all(|p| p.is_finite())
            }
            Self::Killer {
                front,
                up,
                start_distance,
                turn,
                scale,
                ..
            } => {
                way(front)
                    && way(up)
                    && (0.0..=1000.0).contains(start_distance)
                    && (-1.0..=1.0).contains(turn)
                    && (0.01..=100.0).contains(scale)
            }
        }
    }
}

/// Active AI parameters for imported Super Mario Galaxy enemies (`--active-enemies`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GalaxyEnemySpec {
    pub behavior: String,
    #[serde(default = "default_galaxy_enemy_speed")]
    pub speed: f32,
    #[serde(default = "default_galaxy_detect_radius")]
    pub detect_radius: f32,
    #[serde(default = "default_galaxy_patrol_radius")]
    pub patrol_radius: f32,
    #[serde(default = "default_galaxy_turn_rate")]
    pub turn_rate: f32,
    #[serde(default = "default_true")]
    pub stompable: bool,
}
fn default_galaxy_enemy_speed() -> f32 {
    4.0
}
fn default_galaxy_detect_radius() -> f32 {
    16.0
}
fn default_galaxy_patrol_radius() -> f32 {
    2.5
}
fn default_galaxy_turn_rate() -> f32 {
    1.8
}
fn default_true() -> bool {
    true
}

/// Optional Super Mario Sunshine `THanaSambo` parameters (`hanasambo.cpp:542-550`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SmsHanaSamboSpec {
    pub yaw: f32,
    pub unit_scale: f32,
}

/// Optional Super Mario Sunshine `TSamboHead` parameters (`hanasambo.cpp:1045-1058`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SmsSamboHeadSpec {
    pub yaw: f32,
    pub unit_scale: f32,
}

/// Optional Super Mario Sunshine `TTobiPukuLaunchPad` / `MoePukuLaunchPad` parameters (`tobiPuku.cpp:75-90`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SmsTobiPukuPadSpec {
    pub yaw: f32,
    pub unit_scale: f32,
    #[serde(default = "default_puku_interval")]
    pub launch_interval: u32,
    #[serde(default)]
    pub fiery: bool,
}
fn default_puku_interval() -> u32 {
    300
}

/// Optional Super Mario Sunshine `TTabePuku` parameters (`TabePuku.cpp:49-58`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SmsTabePukuSpec {
    pub yaw: f32,
    pub unit_scale: f32,
}

/// Optional Super Mario Sunshine `THamuKuri` / `THaneHamuKuri` actor parameters (`hamukuri.cpp`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SmsHamuKuriSpec {
    pub yaw: f32,
    pub unit_scale: f32,
    #[serde(default)]
    pub winged: bool,
}

/// Optional Super Mario Sunshine `THamuKuriLauncher` / `TLauncher` parameters (`launcher.cpp`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SmsLauncherSpec {
    pub rotation: [f32; 3],
    pub unit_scale: f32,
    #[serde(default = "default_sms_launch_period")]
    pub launch_period: u32,
    #[serde(default = "default_sms_max_active")]
    pub max_active: u32,
}
fn default_sms_launch_period() -> u32 {
    180
}
fn default_sms_max_active() -> u32 {
    3
}

/// Optional Super Mario 64 `bhvSmallBully` actor parameters.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sm64Bully {
    /// Initial facing yaw in radians.
    pub yaw: f32,
    /// Metres per game unit (default 0.01).
    pub unit_scale: f32,
}

/// Optional Super Mario 64 `bhvBouncingFireball` spawner parameters.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sm64BouncingFireball {
    /// Launch direction yaw in radians.
    pub yaw: f32,
    /// Metres per game unit (default 0.01).
    pub unit_scale: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DsFlame {
    /// Signed 16-bit game angle.
    pub yaw: i16,
    /// Metres per game unit.
    pub unit_scale: f32,
}

/// A reusable DS tag linked to a lit Bob-omb spawner by an event bit.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DsEnemySpawner {
    pub id: String,
    pub position: Vec3,
    pub yaw: i16,
    pub unit_scale: f32,
    pub tag_position: Vec3,
    pub tag_radius: f32,
    pub tag_height: f32,
    pub hold_controls: u16,
    #[serde(default)]
    pub variants: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DsThrow {
    /// Signed 16-bit game angle. The player is thrown opposite this direction.
    pub yaw: i16,
    /// Metres per game unit.
    pub unit_scale: f32,
    /// Enable a wandering and chasing actor around the throw sensor.
    #[serde(default)]
    pub mobile: bool,
}

/// A Super Mario 64 DS Amp's record.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DsAmp {
    /// The record's parameter: bit 0 turns the orbit one way or the other, bit 1 makes it small.
    pub param: u8,
    /// Metres per game unit.
    pub unit_scale: f32,
}
impl Enemy {
    pub fn at(&self, t: f32) -> Vec3 {
        if self.kind == "thwomp" {
            return self.position + Vec3::Y * (t * self.speed).sin().max(0.0) * 3.0;
        }
        if self.patrol.len() < 2 || self.speed == 0.0 {
            return self.position;
        }
        let length: f32 = self.patrol.windows(2).map(|w| w[0].distance(w[1])).sum();
        if length < 1e-6 {
            return self.position;
        }
        let cycle = (t * self.speed).rem_euclid(2.0 * length);
        let mut d = if cycle > length {
            2.0 * length - cycle
        } else {
            cycle
        };
        for pair in self.patrol.windows(2) {
            let len = pair[0].distance(pair[1]);
            if d <= len && len > 1e-6 {
                return pair[0].lerp(pair[1], d / len);
            }
            d -= len;
        }
        *self.patrol.last().unwrap()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hazard {
    pub id: String,
    pub kind: String,
    pub position: Vec3,
    #[serde(default = "unit_size")]
    pub size: Vec3,
    #[serde(default)]
    pub rotation: Vec3,
    #[serde(default)]
    pub variants: Vec<String>,
    /// Required for `kind: "fire_bar"`; forbidden otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fire_bar: Option<FireBar>,
    /// Required for `kind: "flame_jet"`; forbidden otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flame_jet: Option<FlameJet>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub electric_rail: Option<ElectricRail>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lava_prominence: Option<LavaProminence>,
    /// Required for `kind: "lava_prominence_triple"`; forbidden otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lava_prominence_triple: Option<LavaProminenceTriple>,
    /// The hazard exists only while this stage signal is on (`SW_SLEEP`); only
    /// `fire_bar` hazards support it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sleep_signal: Option<String>,
}
/// LavaProminence.cpp: world-space sampled rail, with original actor units/frames.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LavaProminence {
    pub path: Vec<Vec3>,
    /// Optional positions after each 60 Hz rail tick, ending on the transition to exit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rail_frames: Option<Vec<Vec3>>,
    /// Use the Galaxy 1 strong-fire player response on contact.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub source_fire: bool,
    pub unit_scale: f32,
    #[serde(default = "prominence_wait")]
    pub wait_frames: u32,
    #[serde(default = "prominence_speed")]
    pub speed: f32,
    #[serde(default)]
    pub end_offset: f32,
    #[serde(default)]
    pub start_direction: Option<Vec3>,
    #[serde(default)]
    pub end_direction: Option<Vec3>,
    #[serde(default)]
    pub signal: Option<String>,
}
fn prominence_wait() -> u32 {
    180
}
fn prominence_speed() -> f32 {
    20.0
}
/// Petari `LavaProminenceTriple.cpp`: three rotating lava-arc sensors around a ring
/// (`sNoSensorTable`, radius `1900 * scale_y`, hit sphere `80 * scale_y`, `rotate_vel / 100` deg/60Hz).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LavaProminenceTriple {
    #[serde(default = "triple_unit_scale")]
    pub unit_scale: f32,
    #[serde(default = "triple_scale_y")]
    pub scale_y: f32,
    #[serde(default = "triple_rotate_vel")]
    pub rotate_vel: f32,
    #[serde(default)]
    pub appear_time: u32,
    /// Use the Galaxy 1 strong-fire player response on contact.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub source_fire: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<String>,
}
fn triple_unit_scale() -> f32 {
    0.01
}
fn triple_scale_y() -> f32 {
    1.0
}
fn triple_rotate_vel() -> f32 {
    100.0
}
/// Galaxy ElectricRail collision sampled from the original cubic path.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ElectricRail {
    pub path: Vec<Vec3>,
    #[serde(default)]
    pub posts: Vec<Vec3>,
    #[serde(default = "rail_layers")]
    pub layers: u8,
    #[serde(default = "rail_radius")]
    pub radius: f32,
    /// None follows gravity at each point; Some freezes the upward axis.
    #[serde(default)]
    pub up: Option<Vec3>,
    /// Sample the initial native gravity here once, instead of at each wire point.
    /// Galaxy ElectricRail Obj_arg4 uses the rail's clipping-box centre.
    #[serde(default)]
    pub gravity_origin: Option<Vec3>,
    #[serde(default)]
    pub disable_signal: Option<String>,
    /// Petari `ElectricRailPoint::attackSensor`: after `disable_signal` turns the wire off,
    /// endpoint posts (`radius = 0.35 m`) remain solid and push the player out (`sendMsgPush`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inactive_post_push: bool,
}
fn rail_layers() -> u8 {
    1
}
fn rail_radius() -> f32 {
    0.3
}
/// A periodic flame (SM64 `bhvFlamethrower`): idle until the character is within
/// `trigger_distance`, then a jet along the hazard's local +Z of length `range` for `full_seconds`
/// (it grows to full length in `grow_seconds`), shrinking for `shrink_seconds`, then `rest_seconds`
/// of nothing. The jet damages like a fire bar tip: it is a capsule of `radius` around the segment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlameJet {
    pub range: f32,
    #[serde(default = "jet_radius")]
    pub radius: f32,
    #[serde(default = "jet_trigger")]
    pub trigger_distance: f32,
    #[serde(default = "jet_grow")]
    pub grow_seconds: f32,
    #[serde(default = "jet_full")]
    pub full_seconds: f32,
    #[serde(default = "jet_shrink")]
    pub shrink_seconds: f32,
    #[serde(default = "jet_rest")]
    pub rest_seconds: f32,
    /// The jet turns about the hazard's Y axis at this rate (rad/s), like the flamethrower on Rainbow
    /// Ride's rotating bridge.
    #[serde(default)]
    pub angular_speed: f32,
    /// The jet's direction in the hazard's local frame (default +Z; Galaxy's lava geysers shoot along +Y).
    #[serde(default = "jet_direction")]
    pub direction: Vec3,
    /// Optional detached tip sphere offset along `direction` (m), used by `LavaSteam` (`4.0 m`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip_offset: Option<f32>,
    /// Optional detached tip sphere radius (m), used by `LavaSteam` (`0.70 m`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip_radius: Option<f32>,
}
fn jet_direction() -> Vec3 {
    Vec3::Z
}
fn jet_radius() -> f32 {
    0.5
}
fn jet_trigger() -> f32 {
    20.0
}
fn jet_grow() -> f32 {
    0.5
}
fn jet_full() -> f32 {
    2.0
}
fn jet_shrink() -> f32 {
    14.0 / 30.0
}
fn jet_rest() -> f32 {
    2.0
}
fn rise_frames() -> u16 {
    14
}
fn is_rise_frames(frames: &u16) -> bool {
    *frames == rise_frames()
}
fn pole_radius() -> f32 {
    0.8
}
fn heart_radius() -> f32 {
    0.5
}
/// A climbable pole (SM64 `bhvPoleGrabbing`): `position` is its base, `height` its length. An airborne
/// character that touches it grabs it; forward/back climbs or slides, jump kicks off, crouch lets go.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pole {
    pub id: String,
    pub position: Vec3,
    pub height: f32,
    #[serde(default = "pole_radius")]
    pub radius: f32,
    /// With `player_physics.ds_body`: he can stand on his hands on top of it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub handstand: bool,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// What goop does to who walks on it (`EPollutionType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoopKind {
    /// He slides on it.
    Slip,
    /// It burns him.
    Fire,
    /// It shocks him.
    Electric,
}
/// One of Sunshine's goop maps (`TPollutionLayerInfo`), by rows along x. Its figures come in pairs of how many cells and their
/// value.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GoopLayer {
    pub kind: GoopKind,
    /// Its lowest x, the height its depths count from, and its lowest z.
    pub min: [f32; 3],
    /// Its highest x and z.
    pub max: [f32; 2],
    /// How wide a cell is.
    pub cell: f32,
    pub width: u32,
    pub height: u32,
    /// The ground in steps of 0.4 m; 255 is where goop cannot lie.
    pub depth: Vec<u32>,
    /// How dirty the ground is, from 0 to 255.
    pub amount: Vec<u32>,
}
/// The goop of a Sunshine level, and the two stamps of 64 by 64 that wash it away and smear it. Used with
/// `player_physics.sun_body`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Goop {
    pub layers: Vec<GoopLayer>,
    pub clean: Vec<u32>,
    pub pollute: Vec<u32>,
}
impl Goop {
    fn valid(&self) -> bool {
        let fills = |runs: &[u32], cells: u64| {
            runs.len().is_multiple_of(2)
                && runs.as_chunks::<2>().0.iter().all(|run| run[1] <= 255)
                && runs
                    .iter()
                    .step_by(2)
                    .map(|&run| u64::from(run))
                    .sum::<u64>()
                    == cells
        };
        self.layers.len() <= 20
            && fills(&self.clean, 4096)
            && fills(&self.pollute, 4096)
            && self.layers.iter().all(|layer| {
                let edges = layer.min.iter().chain(&layer.max);
                edges.into_iter().all(|edge| edge.is_finite())
                    && layer.cell.is_finite()
                    && layer.cell > 0.0
                    && (1..=2048).contains(&layer.width)
                    && (1..=2048).contains(&layer.height)
                    && fills(
                        &layer.depth,
                        u64::from(layer.width) * u64::from(layer.height),
                    )
                    && fills(
                        &layer.amount,
                        u64::from(layer.width) * u64::from(layer.height),
                    )
            })
    }
}
/// A wire of Sunshine (`TMapWire`): the box that catches whoever is in it, and with it the wire along
/// its top. Used with `player_physics.sun_body`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Wire {
    pub id: String,
    /// The middle of the box's floor.
    pub position: Vec3,
    /// Degrees around x, then y, then z.
    #[serde(default)]
    pub rotation: Vec3,
    /// Width, height and length; the wire is as long as the box.
    pub size: Vec3,
    #[serde(default)]
    pub variants: Vec<String>,
}
impl Wire {
    fn turn(&self) -> Quat {
        let [x, y, z] = self.rotation.to_array().map(f32::to_radians);
        Quat::from_rotation_z(z) * Quat::from_rotation_y(y) * Quat::from_rotation_x(x)
    }
    /// Where the wire is fixed (`TMapWire::initTipPoints`).
    pub fn ends(&self) -> [Vec3; 2] {
        let half = self.turn() * Vec3::Z * (0.5 * self.size.z);
        let middle = self.position + Vec3::Y * self.size.y;
        [middle - half, middle + half]
    }
    /// Whether a point is in the box (`CLBIsPointInCube`).
    pub fn holds(&self, at: Vec3) -> bool {
        let at = self.turn().conjugate() * (at - self.position);
        at.x.abs() < 0.5 * self.size.x
            && 0.0 < at.y
            && at.y < self.size.y
            && at.z.abs() < 0.5 * self.size.z
    }
}
/// A Sunshine NPC that throws Mario after being talked to (TNpcThrow).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Thrower {
    pub id: String,
    /// The NPC's feet.
    pub position: Vec3,
    /// Launch velocity in m/s with the authored facing.
    pub velocity: Vec3,
    /// The NPC faces the talking player and throws him behind itself, so the
    /// horizontal launch direction points from the player through the NPC.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub turns_to_player: bool,
    /// Horizontal and vertical talk limits (mSLThrowTalkAcceptDist / Height).
    pub accept_distance: f32,
    pub accept_height: f32,
    /// Time Mario is held between talking and the launch.
    pub delay_seconds: f32,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// A recovery heart (SM64 `bhvRecoveryHeart`): heals while the character touches it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Heart {
    pub id: String,
    #[serde(default = "heart_kind")]
    pub kind: String,
    pub position: Vec3,
    #[serde(default = "heart_radius")]
    pub radius: f32,
    #[serde(default)]
    pub variants: Vec<String>,
}
fn heart_kind() -> String {
    "n64".into()
}
fn fludd_nozzle() -> String {
    "hover".into()
}
fn fludd_water() -> f32 {
    100.0
}
fn refill_radius() -> f32 {
    1.5
}
/// A Galaxy launch star. `path` is sampled by normalized flight time when
/// `uniform_parameter` is true, otherwise by arc length. Controls are bound in flight.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LaunchStar {
    pub id: String,
    pub position: Vec3,
    pub radius: f32,
    pub path: Vec<Vec3>,
    pub flight_seconds: f32,
    #[serde(default)]
    pub charge_seconds: f32,
    #[serde(default)]
    pub uniform_parameter: bool,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// Galaxy's automatic tractor beam (`GravityLightRoad`). The beam extends
/// backwards from `position` along `axis`; bound actors travel forwards.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GravityRoad {
    pub id: String,
    pub position: Vec3,
    pub axis: Vec3,
    pub length: f32,
    pub radius: f32,
    /// Metres per original game unit (60 actor updates per second).
    pub unit_scale: f32,
    #[serde(default)]
    pub disappear_signal: Option<String>,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// Sunshine's FLUDD, driven by the `spin` action while the profile is `sunshine`.
/// `nozzle`: `hover` (airborne: slow fall and a little lift while water lasts), `rocket` (grounded: hold to charge,
/// then a high jump) or `turbo` (grounded: fast running). The tank holds `water_max` units and refills in water and
/// at `refills`. A level without `fludd` is a Mario without FLUDD: the button does nothing.
/// Reference FLUDD adapter. Optional nominal rates/trigger times can be imported
/// from parameter files; this does not execute the original water manager.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fludd {
    /// Empty means every variant, as for other optional level entities.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<String>,
    #[serde(default = "fludd_nozzle")]
    pub nozzle: String,
    #[serde(default = "fludd_water")]
    pub water_max: f32,
    #[serde(default)]
    pub switchable: bool,
    #[serde(default)]
    pub start_with_spray: bool,
    #[serde(default = "spray_range")]
    pub spray_range: f32,
    #[serde(default)]
    pub nozzles: std::collections::BTreeMap<String, NozzleSettings>,
}
fn spray_range() -> f32 {
    10.0
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NozzleSettings {
    #[serde(default)]
    pub drain_fraction_per_second: Option<f32>,
    #[serde(default)]
    pub max_active_seconds: Option<f32>,
    #[serde(default)]
    pub charge_seconds: Option<f32>,
    #[serde(default)]
    pub rocket_cost_fraction: Option<f32>,
    #[serde(default)]
    pub recoil: f32,
    #[serde(default)]
    pub vertical_recoil: f32,
}
/// A spot that fills the FLUDD tank when the character touches it (Sunshine's `WaterRecoverObj`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Refill {
    pub id: String,
    pub position: Vec3,
    #[serde(default = "refill_radius")]
    pub radius: f32,
    #[serde(default)]
    pub variants: Vec<String>,
}
fn collapse_seconds() -> f32 {
    140.0 / 60.0
}
/// A mesh that vanishes for good `seconds` after the character first stands on it (Galaxy's
/// `CollapsePlane`: 140 frames at 60 Hz unless `Obj_arg0` says otherwise). Ignored on meshes with `motion`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Collapse {
    #[serde(default = "collapse_seconds")]
    pub seconds: f32,
    /// Remaining local X/Z scale just before disappearance (1 keeps legacy geometry).
    #[serde(default = "one")]
    pub shrink_to: f32,
    /// The mesh comes back while the character is between these two distances (meters) from its
    /// centre (SM64's donut-platform spawner uses 10 and 20).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub respawn: Option<[f32; 2]>,
}
fn clone_delay() -> f32 {
    5.0
}
fn clone_radius() -> f32 {
    0.5
}
fn damage_kind() -> String {
    "damage".into()
}
/// A clone that replays the character's own path `delay_seconds` later (like the Cosmic Clones that
/// follow Mario). It does not exist before the delay has elapsed. Touching it damages the character
/// (`kind: "damage"`) or ends the episode (`kind: "kill"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReplayClone {
    pub id: String,
    #[serde(default = "clone_delay")]
    pub delay_seconds: f32,
    #[serde(default = "clone_radius")]
    pub radius: f32,
    #[serde(default = "damage_kind")]
    pub kind: String,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// Optional parameter adapter for Mario-style jump equations. Defaults preserve
/// the reference controller; imported tables do not constitute a full player port.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayerPhysics {
    pub run_speed: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ground_response: Option<GroundResponse>,
    pub jump_speeds: [f32; 3],
    pub jump_run_factor: f32,
    pub jump_run_factors: Option<[f32; 3]>,
    pub jump_horizontal_factor: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stationary_jump_response: Option<StationaryJumpResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub running_jump_response: Option<RunningJumpResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub air_spin_response: Option<AirSpinResponse>,
    /// The vertical response of the jump that follows a landing at once (Galaxy has no triple jump).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub double_jump_response: Option<StationaryJumpResponse>,
    /// Backflip, long jump, side flip, ground pound and turn of Super Mario Galaxy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub galaxy_moves: Option<GalaxyMoves>,
    /// The ground pound of Super Mario 64 DS: a hop, a pause, then a fall that speeds up.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ground_pound_response: Option<GroundPoundResponse>,
    /// Gravity of every flight that has no measured response of its own, as a share of the level's.
    pub air_gravity_scale: f32,
    pub triple_min_speed: f32,
    pub combo_min_speed: f32,
    pub combo_seconds: f32,
    pub combo_from_landing: bool,
    pub backflip_speed: f32,
    pub backflip_horizontal: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backflip_response: Option<AirResponse>,
    /// Optional 30 Hz response for single, double, triple and side-flip jumps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jump_response: Option<AirResponse>,
    /// The same response for the `mario64_ds` profile, without the Mario 64 walking rules.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub air_jump_response: Option<AirResponse>,
    /// The flight of a side flip, for the `mario64_ds` profile; `air_jump_response` when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side_flip_response: Option<AirResponse>,
    /// Gravity applied once per 30 Hz control, before the move, with its own scales for a
    /// held and a released jump button while rising (Super Mario 64 DS).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub discrete_gravity: Option<DiscreteGravity>,
    pub sideflip_speed: f32,
    pub sideflip_horizontal: f32,
    pub wall_jump_speed: f32,
    pub wall_jump_horizontal: f32,
    pub long_jump_speed: f32,
    pub long_jump_forward: f32,
    pub long_jump_multiplier: f32,
    pub long_jump_gravity_scale: f32,
    pub long_jump_preserve_speed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub long_jump_response: Option<AirResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub air_wall_rebound: Option<AirWallRebound>,
    /// Apply the measured N64 release rule to single and double jumps.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_jump_release: bool,
    /// Move through the N64 turnaround with the source heading and speed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_turnaround_motion: bool,
    /// End a bound jump's horizontal movement at the substep that lands.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_touchdown_stop: bool,
    /// Follow the source's landing actions after a calibrated jump.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_landing_recovery: bool,
    /// Walk, brake and stop on flat ground as the source does.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_walking: bool,
    /// Super Mario 64's own Mario, from the decompilation: his actions, and his searches for floors, ceilings and walls
    /// at the course's whole units, instead of every other rule here. Button 4 is B.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_body: bool,
    /// With `n64_body`: differ from the cartridge where libsm64 does, to compare with it. It takes the highest floor and
    /// the lowest ceiling instead of the first of the game's sorted lists, carries Mario with everything that moves but
    /// the treadmills, and crushes nobody.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_like_libsm64: bool,
    /// Super Mario Sunshine's own Mario, from the decompilation: his statuses, and his searches for floors, roofs and
    /// walls in the game's units, four times a control, instead of every other rule here.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sun_body: bool,
    /// Walk, turn, crouch, jump, fall and land with the integer states of Super Mario 64 DS.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ds_motion: bool,
    /// Use the walking speed cap for DS policies whose action space omits Y.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ds_walk_only: bool,
    /// With `ds_motion`: move through the level as the game does too, with its sphere, its lines, its
    /// platforms' ways of carrying, its ledges and its ground pound, instead of the framework's collision.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ds_body: bool,
    /// With `ds_motion`: a stick pushed less than three quarters is the directional pad alone, which
    /// walks, and one pushed further the pad with the button Y held, which runs.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ds_pad: bool,
    /// With `ds_motion`: the fifth action is the attack button, for the punches, kicks, dives and Yoshi's tongue.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ds_attack: bool,
    /// Lava throws Mario up and burns him, as `ACT_LAVA_BOOST` of Super Mario 64 does.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_lava_boost: bool,
    /// Multi-frame N64 `hurtCounter` health drain (0x40 raw health per control over 12 controls).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_hurt_counter: bool,
    /// N64 `ACT_BURNING_GROUND` / `ACT_BURNING_JUMP` / `ACT_BURNING_FALL` on flame contact.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_flame_burn: bool,
    /// N64 sloped sliding (`mario_floor_is_slippery` and `update_sliding`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub n64_slope_sliding: bool,
    pub terminal_speed: f32,
    /// Optional base health meter size (defaults to 8 for SM64/DS/Sunshine; set to 3 for authentic Galaxy 3/6 HP).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_health: Option<u32>,
    /// Optional cap on airborne horizontal speed when walking off a ledge without jumping (calibrated vs Dolphin SMG1/SMG2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air_fall_max_speed: Option<f32>,
    /// Press grounded gravity along the floor normal on walkable slopes to match SMG1/SMG2 rotating-prism adhesion (opt-in).
    #[serde(default)]
    pub galaxy_floor_stick: bool,
    /// Stand on the floor under the foot point, as SMG1/SMG2 do, instead of on the body sphere (opt-in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub galaxy_foot: Option<GalaxyFoot>,
    /// Horizontal flight as SMG1/SMG2 compute it every frame (opt-in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub galaxy_air: Option<GalaxyAir>,
    /// The spin button shakes an emulated controller and the game's own rules decide whether and
    /// when that shake becomes a spin (opt-in).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub galaxy_shake: bool,
    /// Which jump of a sequence he makes, and the button pressed just before landing (opt-in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub galaxy_jump: Option<GalaxyJump>,
    /// Luigi moves by Mario's laws with the constants of his own table (opt-in).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub galaxy_luigi: Option<crate::avatar::GalaxyLuigi>,
    /// Sticking to walls, jumping off them and spinning into them, as the games do it (opt-in).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub galaxy_wall: Option<GalaxyWall>,
    /// What electricity does to him, as the games do it (opt-in; needs `galaxy_wall`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub galaxy_shock: Option<GalaxyShock>,
    /// What the blow of an enemy does to him, as the games do it (opt-in; needs `galaxy_wall`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub galaxy_blow: Option<GalaxyBlow>,
    /// Where the games read his gravity, and what a sudden turn of it does (opt-in).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub galaxy_gravity: Option<GalaxyGravity>,
    /// Ported Petari/SB4E01 Bee Mario, Boo Mario, Fire Mario (`FireMarioBall`), and Spring Mario
    /// power-up physics (opt-in; default `false` preserves legacy power-up behavior).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub galaxy_powers: bool,
    /// Span of the random time the mechanisms have already run when a run starts, in seconds (opt-in).
    /// Platforms and free-running meshes start there; those that wait for the player do not move.
    #[serde(default)]
    pub random_initial_phase_s: f32,
    /// Optional spread of the least certain Galaxy air measurements, drawn again for every run:
    /// each of `coast`, `ledge`, `spin_wall` and `fall_entry` is scaled by a factor from
    /// `1 - spread` to `1 + spread` (opt-in sim-to-real DR; 0 keeps the measured values).
    #[serde(default)]
    pub galaxy_air_dr: f32,
    /// Random small shifts and changes of speed on every control, for training only (opt-in):
    /// 1 strays about as far as the simulator does from recorded runs of Super Mario Galaxy.
    /// Runs with seed 0 never stray.
    #[serde(default, skip_serializing_if = "is_zero_seconds")]
    pub galaxy_stray: f32,
}
impl Default for PlayerPhysics {
    fn default() -> Self {
        Self {
            run_speed: 10.0,
            ground_response: None,
            jump_speeds: [11.5, 13.0, 16.0],
            jump_run_factor: 0.0,
            jump_run_factors: None,
            jump_horizontal_factor: 1.0,
            stationary_jump_response: None,
            running_jump_response: None,
            air_spin_response: None,
            double_jump_response: None,
            galaxy_moves: None,
            ground_pound_response: None,
            air_gravity_scale: 1.0,
            triple_min_speed: 0.0,
            combo_min_speed: 4.0,
            combo_seconds: 1.15,
            combo_from_landing: false,
            backflip_speed: 16.0,
            backflip_horizontal: 3.5,
            backflip_response: None,
            jump_response: None,
            air_jump_response: None,
            side_flip_response: None,
            discrete_gravity: None,
            sideflip_speed: 15.0,
            sideflip_horizontal: 5.0,
            wall_jump_speed: 12.0,
            wall_jump_horizontal: 10.0,
            long_jump_speed: 8.0,
            long_jump_forward: 17.0,
            long_jump_multiplier: 0.0,
            long_jump_gravity_scale: 1.0,
            long_jump_preserve_speed: false,
            long_jump_response: None,
            air_wall_rebound: None,
            n64_jump_release: false,
            n64_turnaround_motion: false,
            n64_touchdown_stop: false,
            n64_landing_recovery: false,
            n64_walking: false,
            n64_body: false,
            n64_like_libsm64: false,
            sun_body: false,
            ds_motion: false,
            ds_walk_only: false,
            ds_body: false,
            ds_pad: false,
            ds_attack: false,
            n64_lava_boost: false,
            n64_hurt_counter: false,
            n64_flame_burn: false,
            n64_slope_sliding: false,
            terminal_speed: 65.0,
            max_health: None,
            air_fall_max_speed: None,
            galaxy_floor_stick: false,
            galaxy_foot: None,
            galaxy_air: None,
            galaxy_shake: false,
            galaxy_jump: None,
            galaxy_luigi: None,
            galaxy_wall: None,
            galaxy_shock: None,
            galaxy_blow: None,
            galaxy_gravity: None,
            galaxy_powers: false,
            random_initial_phase_s: 0.0,
            galaxy_air_dr: 0.0,
            galaxy_stray: 0.0,
        }
    }
}
impl PlayerPhysics {
    fn validate(&self) -> bool {
        [
            self.run_speed,
            self.jump_horizontal_factor,
            self.combo_seconds,
            self.backflip_speed,
            self.sideflip_speed,
            self.wall_jump_speed,
            self.long_jump_speed,
            self.long_jump_forward,
            self.long_jump_gravity_scale,
            self.air_gravity_scale,
            self.terminal_speed,
        ]
        .into_iter()
        .chain(self.jump_speeds)
        .all(|x| x.is_finite() && x > 0.0)
            && [
                self.jump_run_factor,
                self.triple_min_speed,
                self.combo_min_speed,
                self.backflip_horizontal,
                self.wall_jump_horizontal,
                self.sideflip_horizontal,
                self.long_jump_multiplier,
            ]
            .into_iter()
            .chain(self.jump_run_factors.into_iter().flatten())
            .all(|x| x.is_finite() && x >= 0.0)
            && self.ground_response.is_none_or(|ground| ground.validate())
            && self
                .stationary_jump_response
                .is_none_or(|jump| jump.validate())
            && self
                .running_jump_response
                .is_none_or(|jump| jump.validate())
            && self.air_spin_response.is_none_or(|spin| spin.validate())
            && self.galaxy_moves.is_none_or(|moves| moves.validate())
            && self.double_jump_response.is_none_or(|jump| jump.validate())
            && self
                .ground_pound_response
                .is_none_or(|pound| pound.validate())
            && self
                .backflip_response
                .is_none_or(|flight| flight.validate())
            && self.jump_response.is_none_or(|flight| flight.validate())
            && self
                .air_jump_response
                .is_none_or(|flight| flight.validate())
            && self
                .side_flip_response
                .is_none_or(|flight| flight.validate())
            && self.discrete_gravity.is_none_or(|rule| rule.validate())
            && self
                .long_jump_response
                .is_none_or(|flight| flight.validate())
            && self
                .air_wall_rebound
                .is_none_or(|rebound| rebound.validate())
            && self.max_health.is_none_or(|m| (1..=8).contains(&m))
            && self
                .air_fall_max_speed
                .is_none_or(|s| s.is_finite() && s > 0.0)
            && self.galaxy_foot.is_none_or(|foot| foot.validate())
            && self.galaxy_air.is_none_or(|air| air.validate())
            && self.galaxy_jump.is_none_or(|jump| jump.validate())
            && self.galaxy_wall.is_none_or(|wall| wall.validate())
            && self
                .galaxy_shock
                .is_none_or(|shock| shock.validate() && self.galaxy_wall.is_some())
            && self
                .galaxy_blow
                .is_none_or(|blow| blow.validate() && self.galaxy_wall.is_some())
            && self.galaxy_gravity.is_none_or(|rule| rule.validate())
            && self.galaxy_luigi.is_none_or(|luigi| luigi.validate())
            && self.random_initial_phase_s.is_finite()
            && self.random_initial_phase_s >= 0.0
            && (0.0..1.0).contains(&self.galaxy_air_dr)
            && (0.0..=4.0).contains(&self.galaxy_stray)
    }
}
/// Gravity as one step per 30 Hz control, as `Super Mario 64 DS` applies it: the step comes
/// before the move, a launch control always takes the full step, and a rising character takes
/// `held_rising` times gravity while the jump button is held and `released_rising` times after
/// letting go. A triple jump does not take the released step.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DiscreteGravity {
    pub held_rising: f32,
    pub released_rising: f32,
}
impl DiscreteGravity {
    fn validate(&self) -> bool {
        self.held_rising.is_finite()
            && self.held_rising > 0.0
            && self.released_rising.is_finite()
            && self.released_rising >= self.held_rising
    }
}
/// Optional 60 Hz vertical response for a single jump from rest.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct StationaryJumpResponse {
    pub launch_speed: f32,
    pub gravity_scale: f32,
    pub release_multiplier: f32,
}
impl StationaryJumpResponse {
    fn validate(&self) -> bool {
        [
            self.launch_speed,
            self.gravity_scale,
            self.release_multiplier,
        ]
        .into_iter()
        .all(|value| value.is_finite() && value > 0.0)
            && self.release_multiplier >= 1.0
            && (self.gravity_scale * self.release_multiplier).is_finite()
    }
}
/// Optional ground pound of Super Mario 64 DS, in metres per second.
///
/// On the control of the press gravity acts on a standstill; then `hop_controls` controls rise at `rise_speed`
/// without gravity; one more control is gravity on a standstill; then the fall leaves at `fall_speed` and
/// gravity goes on. The horizontal speed is lost.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundPoundResponse {
    pub hop_controls: u32,
    pub rise_speed: f32,
    pub fall_speed: f32,
}
impl GroundPoundResponse {
    fn validate(&self) -> bool {
        (1..=120).contains(&self.hop_controls)
            && self.rise_speed.is_finite()
            && self.rise_speed >= 0.0
            && self.fall_speed.is_finite()
            && self.fall_speed >= 0.0
    }
}
/// Moves of Super Mario Galaxy measured in Dolphin that the other responses do not cover.
///
/// A backflip starts `backflip_delay` controls after its press, keeps its horizontal speed for
/// `backflip_hold` controls and then multiplies it by `backflip_decay` every control. A long jump
/// starts part-way into its launch control, which loses `long_jump_lag` metres of the first
/// control's rise and `long_jump_lag_forward` metres of its run. With the stick held, a long jump gains
/// `long_jump_rise_gain` metres per second a control while it rises and loses `long_jump_fall_loss`
/// a control while it falls. A ground pound hangs for `pound_hang_controls` controls after
/// the press (which falls at `pound_press_speed`), then falls at `pound_fall` metres per second per
/// control, the last one for good.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GalaxyMoves {
    pub backflip_delay: u32,
    pub backflip_hold: u32,
    pub backflip_decay: f32,
    pub long_jump_lag: f32,
    pub long_jump_lag_forward: f32,
    pub long_jump_rise_gain: f32,
    pub long_jump_fall_loss: f32,
    pub pound_press_speed: f32,
    pub pound_hang_controls: u32,
    pub pound_fall: [f32; 12],
    /// First falling frame after the press, counted at 60 Hz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pound_fall_frame: Option<u32>,
    /// First falling frame when a pound interrupts the lift of an air spin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pound_spin_fall_frame: Option<u32>,
    /// Petari `MarioJump.cpp:1776-1785`: pressing jump out of a ground-pound landing
    /// increments the jump combo to a double jump (`26.0 u/f = 15.6 m/s` instead of `22.0 u/f`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pound_jump_double: bool,
}
impl GalaxyMoves {
    fn validate(&self) -> bool {
        self.backflip_delay <= 8
            && self.backflip_hold <= 120
            && self.pound_hang_controls <= 60
            && self.pound_fall_frame.is_none_or(|n| (2..=120).contains(&n))
            && self.pound_spin_fall_frame.is_none_or(|n| {
                self.pound_fall_frame
                    .is_some_and(|ordinary| (ordinary..=120).contains(&n))
            })
            && [
                self.backflip_decay,
                self.long_jump_lag,
                self.long_jump_lag_forward,
                self.long_jump_rise_gain,
                self.long_jump_fall_loss,
                self.pound_press_speed,
            ]
            .into_iter()
            .chain(self.pound_fall)
            .all(|x| x.is_finite() && x >= 0.0)
            && self.backflip_decay <= 1.0
    }
}
/// Flight of Super Mario Galaxy per 60 Hz frame. Pairs hold the value of a long jump, then the one
/// of every other jump. Speeds are in metres per second.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyAir {
    /// Speed the stick adds every frame.
    pub acceleration: [f32; 2],
    /// Extra speed along the stick from the top of the jump on.
    pub lean: [f32; 2],
    /// Speed kept every frame on the way down with a floor below.
    pub drag: [f32; 2],
    /// Vertical speed lost every frame, which tells the last rising frame.
    pub frame_drop: [f32; 2],
    /// Speed kept every frame while the stick points backwards.
    pub reverse: f32,
    /// How near the edge of a floor at rest still carries him, and the frames he runs on in the
    /// air beyond that before he falls.
    pub ledge: f32,
    pub coast: u32,
    /// Share of the run that is left when that fall starts, and the top speed of the fall.
    pub fall_entry: f32,
    pub fall_speed: f32,
    /// Air spin: top speed it starts with, speed added every frame and top speed.
    pub spin_entry: f32,
    pub spin_acceleration: f32,
    pub spin_speed: f32,
    /// An air spin that meets a wall this near loses its lift and is thrown off at `spin_bounce`.
    pub spin_wall: f32,
    pub spin_bounce: f32,
    /// How far down a floor still counts as being below.
    pub floor_reach: f32,
    /// Gravity multiplier of Cloud Mario on the way down. On the way up he jumps like Mario.
    pub cloud_fall: f32,
    /// The game's own air control. It replaces every value above for the level speed, except
    /// `frame_drop`, `ledge`, `coast` and the wall of a spin.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_law: Option<GalaxyFlight>,
}
/// The walls of Super Mario Galaxy, with the constants of the Petari decompilation
/// (metres, seconds and 60 Hz frames).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyWall {
    /// Walls this near a point `centre` above his feet count, or `low_centre` in a long jump.
    pub reach: f32,
    pub centre: f32,
    pub low_centre: f32,
    /// The wall must go on at this height, and the floor be this far below.
    pub head: f32,
    pub min_height: f32,
    /// Distance he keeps from a wall that holds him.
    pub gap: f32,
    /// Frames he stays still, frames he slides after them, and the count at which a stick held
    /// away from the wall puts him.
    pub stick_frames: u32,
    pub slide_frames: u32,
    pub away_frames: u32,
    /// The slide's final speed and the share of the difference it keeps per frame.
    pub slide_speed: f32,
    pub slide_keep: f32,
    /// Letting go: the speed of the first frame, away from the wall, and the frames before he falls.
    pub push: f32,
    pub drop_wait: u32,
    /// The wall jump, its gravity (as that of the flight after a punch), and its frames
    /// without air control.
    pub jump_up: f32,
    pub jump_out: f32,
    pub jump_gravity: f32,
    pub still_frames: u32,
    /// A spin hits walls for these frames. It throws him up and away, less far in the air.
    pub punch_frames: u32,
    pub punch_up: f32,
    pub punch_out: f32,
    pub punch_air: f32,
    pub punch_gravity: f32,
    /// A long jump into a wall knocks him back with this share of his speed (0: it does not). He
    /// rises for two frames, falls, slides on the floor keeping `blown_keep` of his speed per frame
    /// and gets up by himself after `blown_frames`, or with the jump button after `blown_wait`.
    pub blown_share: f32,
    pub blown_up: f32,
    pub blown_gravity: f32,
    pub blown_keep: f32,
    pub blown_frames: u32,
    pub blown_wait: u32,
}
impl Default for GalaxyWall {
    fn default() -> Self {
        Self {
            reach: 0.8,
            centre: 0.6,
            low_centre: 0.4,
            head: 1.2,
            min_height: 1.0,
            gap: 0.6,
            stick_frames: 15,
            slide_frames: 180,
            away_frames: 165,
            slide_speed: 8.4,
            slide_keep: 0.9,
            push: 18.0,
            drop_wait: 5,
            jump_up: 18.0,
            jump_out: 7.8,
            jump_gravity: 39.6,
            still_frames: 15,
            punch_frames: 25,
            punch_up: 7.2,
            punch_out: 3.0,
            punch_air: 0.75,
            punch_gravity: 32.4,
            blown_share: 0.2,
            blown_up: 6.0,
            blown_gravity: 36.0,
            blown_keep: 0.95,
            blown_frames: 68,
            blown_wait: 15,
        }
    }
}
impl GalaxyWall {
    fn validate(&self) -> bool {
        [
            self.reach,
            self.centre,
            self.low_centre,
            self.head,
            self.min_height,
            self.gap,
            self.slide_speed,
            self.slide_keep,
            self.push,
            self.jump_up,
            self.jump_out,
            self.jump_gravity,
            self.punch_up,
            self.punch_out,
            self.punch_air,
            self.punch_gravity,
            self.blown_share,
            self.blown_up,
            self.blown_gravity,
            self.blown_keep,
        ]
        .into_iter()
        .all(|x| x.is_finite() && (0.0..=100.0).contains(&x))
            && self.reach > 0.0
            && self.reach <= 3.0
            && self.slide_keep <= 1.0
            && self.blown_share <= 1.0
            && self.blown_keep <= 1.0
            && self.away_frames <= self.stick_frames.saturating_add(self.slide_frames)
    }
}
/// The direction of the game's camera while the character is near `position`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraPoint {
    pub position: Vec3,
    /// A unit vector.
    pub look: Vec3,
}
/// How Super Mario Galaxy reads the gravity of Mario, with the constants of the Petari decompilation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyGravity {
    /// The second point of the body that reads the fields: its height above his feet.
    pub centre: f32,
    /// A turn of the gravity by this much or more in one frame throws him: he loses his rise, his
    /// fall and half of his level speed.
    pub turn_degrees: f32,
    /// 60 Hz frames after it in which the gravity stays, he barely falls and the stick does nothing.
    pub turn_frames: u32,
    /// Apply `MarioActor::updateGravityVec` (`MarioActorGravity.cpp:339-348`) head-pivot push
    /// (`mHeadVec * 80 cm`) while `turn_frames > 0` and height above ground exceeds `1.60 m`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub head_pivot: bool,
}
impl Default for GalaxyGravity {
    fn default() -> Self {
        Self {
            centre: 0.6,
            turn_degrees: 72.0,
            turn_frames: 15,
            head_pivot: false,
        }
    }
}
impl GalaxyGravity {
    fn validate(self) -> bool {
        (0.0..=3.0).contains(&self.centre)
            && self.turn_degrees > 0.0
            && self.turn_degrees <= 180.0
            && self.turn_frames <= 600
    }
}
/// The electric shock of Super Mario Galaxy, with the constants of the Petari decompilation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyShock {
    /// 60 Hz frames in which he does not move, not even in the air.
    pub frames: u32,
    /// Frames more in the air, after which he falls, thrown back at `throw`.
    pub air_frames: u32,
    pub throw: f32,
    /// Frames more on the floor, in which he steps back at `back`.
    pub ground_frames: u32,
    pub back: f32,
    /// Frames after it in which nothing hurts him.
    pub guard_frames: u32,
    /// The upright cylinder that a wire must touch: its radius, its half height and the height of
    /// its centre above his feet, which is lower in a long jump.
    pub radius: f32,
    pub half_height: f32,
    pub centre: f32,
    pub low_centre: f32,
}
impl Default for GalaxyShock {
    fn default() -> Self {
        Self {
            frames: 60,
            air_frames: 10,
            throw: 6.0,
            ground_frames: 30,
            back: 1.8,
            guard_frames: 120,
            radius: 0.35,
            half_height: 0.6,
            centre: 0.6,
            low_centre: 0.4,
        }
    }
}
impl GalaxyShock {
    fn validate(&self) -> bool {
        [self.throw, self.back]
            .into_iter()
            .all(|x| x.is_finite() && (0.0..=100.0).contains(&x))
            && [self.radius, self.half_height, self.centre, self.low_centre]
                .into_iter()
                .all(|x| (0.0..=1.0).contains(&x))
            && self.frames > 0
            && self.air_frames > 0
            && self.ground_frames > 0
            && [self.frames, self.air_frames, self.ground_frames]
                .into_iter()
                .chain([self.guard_frames])
                .all(|n| n <= 6000)
    }
}
/// The blow of an enemy in Super Mario Galaxy, with the constants of the Petari decompilation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyBlow {
    /// Thrown back at `speed` and up at `rise`, he falls with `gravity`.
    pub speed: f32,
    pub rise: f32,
    pub gravity: f32,
    /// 60 Hz frames in which he then lies on the floor, and the share of his speed that one keeps.
    pub lie_frames: u32,
    pub lie_keep: f32,
    /// On his feet he slides back at `slide` instead, which keeps `slide_keep` in each frame. A
    /// jump ends the second half.
    pub slide: f32,
    pub slide_keep: f32,
    pub slide_frames: u32,
    /// Frames after it in which nothing hurts him.
    pub guard_frames: u32,
    /// Launch speed off an enemy he jumps on, and what the held jump button adds.
    pub stomp: f32,
    pub stomp_held: f32,
    pub stomp_gravity: f32,
    /// Frames in which he hangs still when his spin hits an enemy, the rise after them if he was
    /// falling, and the least one if he was rising.
    pub hit_frames: u32,
    pub hop: f32,
    pub hop_rise: f32,
    /// Frames he lies flat after a Thwomp fell on him.
    pub press_frames: u32,
    /// When true, a Thwomp crush kills immediately instead of dealing one hit, matching
    /// `MarioActor::damage` press damage (`for idx in 0..6 { decLife(0); }` in Petari
    /// `MarioActor.cpp:2784-2796`). Defaults to false to keep existing level expectations intact.
    pub press_fatal: bool,
    /// Lava floors and fire bars throw him straight up and set him on fire.
    pub fire: bool,
}
impl Default for GalaxyBlow {
    fn default() -> Self {
        Self {
            speed: 5.4,
            rise: 9.0,
            gravity: 36.0,
            lie_frames: 100,
            lie_keep: 0.95,
            slide: 9.0,
            slide_keep: 0.9,
            slide_frames: 15,
            guard_frames: 120,
            stomp: 11.4,
            stomp_held: 2.4,
            stomp_gravity: 32.4,
            hit_frames: 5,
            hop: 9.0,
            hop_rise: 6.0,
            press_frames: 240,
            press_fatal: false,
            fire: true,
        }
    }
}
impl GalaxyBlow {
    fn validate(&self) -> bool {
        [
            self.speed,
            self.rise,
            self.gravity,
            self.slide,
            self.stomp,
            self.stomp_held,
            self.stomp_gravity,
            self.hop,
            self.hop_rise,
        ]
        .into_iter()
        .all(|x| (0.0..=100.0).contains(&x))
            && [self.lie_keep, self.slide_keep]
                .into_iter()
                .all(|x| (0.0..=1.0).contains(&x))
            && [
                self.lie_frames,
                self.slide_frames,
                self.guard_frames,
                self.hit_frames,
                self.press_frames,
            ]
            .into_iter()
            .all(|n| n <= 6000)
    }
}
/// The jumps of Super Mario Galaxy, with the constants of the Petari decompilation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyJump {
    /// Launch speeds of the first, the second and the third jump of a sequence.
    pub speeds: [f32; 3],
    /// Slowest run that makes the third one.
    pub third_run: f32,
    /// A jump button pressed on a fall that ends within these 60 Hz frames jumps on landing.
    pub stored_frames: u32,
    /// With it a landing follows Mario::doLanding: the run goes on if the stick is held beyond
    /// this share and never pointed backwards in the air. Otherwise only a fast ordinary jump
    /// goes on, at the speed it lands with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landing_stick: Option<f32>,
}
impl Default for GalaxyJump {
    fn default() -> Self {
        Self {
            speeds: [13.2, 15.6, 21.6],
            third_run: 4.68,
            stored_frames: 4,
            landing_stick: None,
        }
    }
}
impl GalaxyJump {
    fn validate(&self) -> bool {
        self.speeds.into_iter().all(|x| x.is_finite() && x > 0.0)
            && self.third_run.is_finite()
            && self.third_run >= 0.0
            && self.stored_frames <= 60
            && self
                .landing_stick
                .is_none_or(|stick| (0.0..=1.0).contains(&stick))
    }
}
/// Air control of Super Mario Galaxy per 60 Hz frame, with the constants of the Petari
/// decompilation (13 units per frame, his run, are 7.8 m/s). Pairs hold the value of a long
/// jump, then the one of every other jump. Speeds are in metres per second.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyFlight {
    /// Speed the stick adds on the first frame. It fades as `fade_frames / (fade_frames + t)`.
    pub acceleration: f32,
    pub fade_frames: f32,
    /// Extra speed along the stick on the frames of a fall.
    pub lean: f32,
    /// Speed kept every frame once the flight is older than `drag_after` frames, or older than
    /// `carried_drag_after` while the moving floor he jumped from is the last one below him.
    pub drag: [f32; 2],
    pub drag_after: [u32; 2],
    pub carried_drag_after: u32,
    /// Strength of a stick held backwards on its first frame, which fades over `pull_frames`.
    /// Those frames do not count in a fall nearer than `near_floor` to a floor.
    pub pull: f32,
    pub pull_frames: u32,
    pub near_floor: f32,
    /// Share of the speed lost every frame against a stick that points straight back.
    pub against: f32,
    pub top_speed: f32,
    /// Speed a spin adds every frame and its top speed.
    pub spin_acceleration: f32,
    pub spin_speed: f32,
    /// Share of the run that a jump, a fall off a ledge and a spin start with.
    pub jump_share: f32,
    pub drop_share: f32,
    pub spin_share: f32,
}
impl Default for GalaxyFlight {
    fn default() -> Self {
        Self {
            acceleration: 0.078,
            fade_frames: 300.0,
            lean: 1.17,
            drag: [0.99, 0.98],
            drag_after: [30, 15],
            carried_drag_after: 180,
            pull: 3.0,
            pull_frames: 60,
            near_floor: 1.2,
            against: 0.1,
            top_speed: 19.2,
            spin_acceleration: 0.13,
            spin_speed: 3.6,
            jump_share: 12.5 / 13.0,
            drop_share: 2.0 / 13.0,
            spin_share: 5.0 / 13.0,
        }
    }
}
impl GalaxyFlight {
    fn validate(&self) -> bool {
        self.drag
            .into_iter()
            .chain([
                self.acceleration,
                self.lean,
                self.pull,
                self.near_floor,
                self.against,
                self.top_speed,
                self.spin_acceleration,
                self.spin_speed,
                self.jump_share,
                self.drop_share,
                self.spin_share,
            ])
            .all(|x| x.is_finite() && x >= 0.0)
            && self.fade_frames.is_finite()
            && self.fade_frames > 0.0
            && self.pull_frames > 0
            && self.drag.into_iter().all(|x| x <= 1.0)
            && self.against <= 1.0
    }
}
impl Default for GalaxyAir {
    fn default() -> Self {
        Self {
            acceleration: [0.0765, 0.0775],
            lean: [1.16, 1.16],
            drag: [0.99, 0.98],
            frame_drop: [0.285, 0.54],
            reverse: 0.88,
            ledge: 0.55,
            coast: 5,
            fall_entry: 0.15,
            fall_speed: 3.6,
            spin_entry: 2.6,
            spin_acceleration: 0.13,
            spin_speed: 3.6,
            spin_wall: 0.43,
            spin_bounce: 2.1,
            floor_reach: 20.0,
            cloud_fall: 0.5,
            frame_law: None,
        }
    }
}
impl GalaxyAir {
    fn validate(&self) -> bool {
        self.acceleration
            .into_iter()
            .chain(self.lean)
            .chain(self.drag)
            .chain(self.frame_drop)
            .chain([
                self.reverse,
                self.ledge,
                self.fall_entry,
                self.fall_speed,
                self.spin_entry,
                self.spin_acceleration,
                self.spin_speed,
                self.spin_wall,
                self.spin_bounce,
                self.floor_reach,
                self.cloud_fall,
            ])
            .all(|x| x.is_finite() && x >= 0.0)
            && self.drag.into_iter().all(|x| x <= 1.0)
            && self.reverse <= 1.0
            && self.cloud_fall <= 1.0
            && self.frame_law.is_none_or(|law| law.validate())
    }
}
/// Optional lift of the first spin in a flight, as measured in Super Mario Galaxy.
///
/// The control after the press takes `lift_speed`, each following control `step` less, for
/// `lift_controls` controls; `tail` then gives the next vertical speeds, and gravity returns.
/// Speeds are in metres per second and `step` is per control.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AirSpinResponse {
    pub lift_speed: f32,
    pub step: f32,
    pub lift_controls: u32,
    pub tail: [f32; 4],
    pub tail_controls: u32,
    /// The vertical speed gravity takes over from once the table ends.
    pub release_speed: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_jump_drive: Option<AirSpinLongJumpDrive>,
    /// Optional horizontal speed brake & cap during a non-long-jump air spin (calibrated vs Dolphin SMG1/SMG2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jump_spin_drive: Option<AirSpinLongJumpDrive>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AirSpinLongJumpDrive {
    pub initial_speed: f32,
    pub acceleration_per_control: f32,
    pub max_speed: f32,
    pub tail_acceleration_per_control: f32,
    pub coast_multiplier: f32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub measured_directions: bool,
}

impl AirSpinResponse {
    fn validate(&self) -> bool {
        self.lift_speed.is_finite()
            && self.lift_speed > 0.0
            && self.step.is_finite()
            && self.step >= 0.0
            && (1..=64).contains(&self.lift_controls)
            && self.tail_controls <= 4
            && self.release_speed.is_finite()
            && self.tail.iter().all(|speed| speed.is_finite())
            && self
                .long_jump_drive
                .is_none_or(AirSpinResponse::valid_drive)
            && self
                .jump_spin_drive
                .is_none_or(AirSpinResponse::valid_drive)
    }
    fn valid_drive(drive: AirSpinLongJumpDrive) -> bool {
        [
            drive.initial_speed,
            drive.acceleration_per_control,
            drive.max_speed,
            drive.tail_acceleration_per_control,
            drive.coast_multiplier,
        ]
        .into_iter()
        .all(|speed| speed.is_finite() && speed >= 0.0)
            && drive.initial_speed <= drive.max_speed
            && drive.coast_multiplier <= 1.0
    }
    /// The vertical speed of the `index`th control after the press, or none once the response is over.
    pub fn speed(&self, index: u32) -> Option<f32> {
        if index < self.lift_controls {
            Some(self.lift_speed - self.step * index as f32)
        } else if index < self.lift_controls + self.tail_controls {
            Some(self.tail[(index - self.lift_controls) as usize])
        } else {
            None
        }
    }
}
/// Optional response to a single, forward jump after a run-up.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RunningJumpResponse {
    pub vertical: StationaryJumpResponse,
    pub drive_acceleration: f32,
    pub drive_drag: f32,
    pub release_drive_frames: u32,
    pub coast_frames: u32,
    pub release_speed_multiplier: f32,
    /// Speed added once, when the stick is held, on the control the jump turns downward.
    #[serde(default)]
    pub apex_boost: f32,
    /// After that control the held stick pulls the speed toward `descent_target` by this share a control.
    #[serde(default)]
    pub descent_rate: f32,
    #[serde(default)]
    pub descent_target: f32,
    /// With the stick let go, the speed falls this much a control once the jump turns downward.
    #[serde(default)]
    pub release_deceleration: f32,
    /// Use the Sweet Sweet running jump's 60 Hz drive, brake and release timing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sweet_sweet_timing: bool,
}
impl RunningJumpResponse {
    fn validate(&self) -> bool {
        self.vertical.validate()
            && self.drive_acceleration.is_finite()
            && self.drive_acceleration > 0.0
            && self.drive_drag.is_finite()
            && self.drive_drag >= 0.0
            && self
                .release_drive_frames
                .checked_add(self.coast_frames)
                .is_some()
            && (0.0..=1.0).contains(&self.release_speed_multiplier)
            && [
                self.apex_boost,
                self.descent_rate,
                self.descent_target,
                self.release_deceleration,
            ]
            .into_iter()
            .all(|value| value.is_finite() && value >= 0.0)
            && self.descent_rate <= 1.0
    }
}
/// Optional ground response for the reference controller, using SI units.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundResponse {
    pub start_speed: f32,
    pub drive: f32,
    pub drag: f32,
    pub coast_deceleration: f32,
    pub brake_deceleration: f32,
    pub brake_threshold: f32,
    pub turn_speed: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation: Option<GroundActivation>,
    /// Optional standing walk bands with separate thresholds for speeding up and slowing down.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_walk: Option<GroundWalkBands>,
    /// Releasing the stick at or above `brake_threshold` first drops the speed to this
    /// (Super Mario 64 DS), then slows at `brake_deceleration`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_cap: Option<f32>,
    /// Slows at this rate against a stick that is turned around, keeping the facing until
    /// the character stops, in place of `brake_deceleration`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_deceleration: Option<f32>,
    /// Controls a stick pushed from rest moves nothing before the walk begins.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub start_delay_controls: u32,
    /// Controls the walk goes on with the old stick after it is let go.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub release_delay_controls: u32,
    /// How a landing slows the character before the walk takes over again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub landing: Option<GroundLanding>,
    /// The speed a full stick asks for, in place of `run_speed`, which the other characters keep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_speed: Option<f32>,
    /// A landing turns the speed `v` into `scale * v + offset` (Super Mario Galaxy, measured after
    /// running jumps) before the walk takes over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub landing_map: Option<[f32; 2]>,
    /// What a spin on the ground does to the walk (Super Mario Galaxy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<GroundSpin>,
    /// A stick turned against a run swings the heading in measured steps instead of braking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<GroundTurn>,
    /// Holding crouch does not cut the running speed (the jump that follows needs it).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub crouch_keeps_speed: bool,
    /// A run at this speed or more is not slowed by holding crouch (the long jump that follows needs it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crouch_keeps_run_above: Option<f32>,
    /// Rate (1/s) at which a run fades while nothing drives it: with crouch held, and while the
    /// drive builds up again. With it a jump keeps the run it began with and goes on from there
    /// when it lands (Super Mario Galaxy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undriven_drag: Option<f32>,
    /// Full-stick crawl speed in m/s, with the optional measured Galaxy crawl response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub galaxy_crawl_speed: Option<f32>,
    /// Crouched speed at the lower end of the active stick range, in m/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub galaxy_crawl_min_speed: Option<f32>,
    /// The game's own per-frame walk-speed rule (Super Mario Galaxy 1 and 2). It replaces the
    /// fitted drive and drag of a run on the ground.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub galaxy_walk: Option<GalaxyWalk>,
}
/// The walk speed of Mario::updateWalkSpeed, decideInertia and decideWalkSpeed in the Petari
/// decompilation of Super Mario Galaxy, checked bit for bit on frame traces of both games
/// (tools/check_petari_walk.py). A normalised speed `w` is updated every frame:
/// `w = w * inertia + target * (1 - inertia)`; the stick picks `target` from `targets`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GalaxyWalk {
    /// Speed at `w = 1`, in m/s (13 units per frame).
    pub top: f32,
    /// Frames of the squared start ramp after the stick was at rest.
    pub slow_start_frames: u16,
    /// Inertia at rest (`w = 0`) and at full speed (`w = 1`), blended linearly.
    pub inertia_stop: f32,
    pub inertia_max: f32,
    /// Inertia while the start spin plays, blended in by a share that falls as `w` nears the target.
    pub inertia_start: f32,
    /// Inertia with the stick at rest, shortly after a jump ended, and above full speed.
    pub inertia_release: f32,
    pub inertia_after_jump: f32,
    pub inertia_over_speed: f32,
    /// Frames after a landing during which `inertia_after_jump` applies (Mario + 0x3CE).
    pub after_jump_frames: u16,
    /// Normalised target speed of each stick index, then the stick amplitudes that raise
    /// the index (`raise[i]` reaches index `i + 1`) and that let it fall.
    pub targets: [f32; 8],
    pub raise: [f32; 7],
    pub lower: [f32; 7],
    /// Frames between a stick change and the first speed update that follows it. Under `turn` the
    /// stick itself comes a frame late, and this counts from there.
    pub stick_delay_frames: u16,
    /// Inertia of a crouched run, which has no speed to aim at. A stick held once the run is over
    /// makes him creep. Without it a crouched run slows as measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inertia_crouch: Option<f32>,
    /// Frames of standing up from a slow crouch, in which the run keeps its step: 14 in the first
    /// game, 15 in the second. Used with `inertia_crouch`.
    #[serde(default = "rise_frames", skip_serializing_if = "is_rise_frames")]
    pub rise_frames: u16,
    /// The braking animation that a run ends in, when it changes the speed at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brake: Option<GalaxyBrake>,
    /// The game's own turn, in place of the measured one (opt-in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<GalaxyTurn>,
}
/// Mario::mainMove of the Petari decompilation: how the front follows the stick. Angles are in
/// radians and times in 60 Hz frames; speeds are shares of the top speed.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyTurn {
    /// The step of a run, reached after `full_frames` of turning, and the one below the speed
    /// `slow_below` and with the stick pushed gently.
    pub step: f32,
    pub full_frames: u16,
    pub slow_step: f32,
    pub slow_below: f32,
    pub gentle_step: f32,
    /// A turn wider than this goes on at its own step.
    pub round_angle: f32,
    pub round_step: f32,
    /// A stick let go above `slip_speed` holds the front for `ready_frames`, with this inertia.
    /// If it comes back further round than `slip_angle` he stops for `stop_frames`.
    pub slip_speed: f32,
    pub slip_neutral: f32,
    pub slip_angle: f32,
    pub ready_frames: u16,
    pub stop_frames: u16,
    pub inertia_slip: f32,
    /// A spin on the ground aims at this share of the speed, with these inertias.
    pub spin_share: f32,
    pub spin_gain: f32,
    pub spin_loss: f32,
    /// A turn on the spot keeps the run waiting for a frame (Galaxy 1).
    pub waits: bool,
}
impl Default for GalaxyTurn {
    fn default() -> Self {
        Self {
            step: 0.15,
            full_frames: 15,
            slow_step: 0.9,
            slow_below: 0.1,
            gentle_step: 0.04,
            round_angle: 2.5,
            round_step: 0.12,
            slip_speed: 0.25,
            slip_neutral: 0.7,
            slip_angle: 2.6,
            ready_frames: 10,
            stop_frames: 6,
            inertia_slip: 0.91,
            spin_share: 0.5,
            spin_gain: 0.95,
            spin_loss: 0.95,
            waits: false,
        }
    }
}
impl GalaxyTurn {
    fn validate(&self) -> bool {
        [
            self.step,
            self.slow_step,
            self.slow_below,
            self.gentle_step,
            self.round_step,
            self.slip_speed,
            self.slip_neutral,
            self.inertia_slip,
            self.spin_share,
            self.spin_gain,
            self.spin_loss,
        ]
        .into_iter()
        .all(|value| (0.0..=1.0).contains(&value))
            && [self.round_angle, self.slip_angle]
                .into_iter()
                .all(|angle| (0.0..=std::f32::consts::PI).contains(&angle))
            && (1..=600).contains(&self.full_frames)
            && self.ready_frames.max(self.stop_frames) <= 600
    }
}
/// The braking animation (Mario::decideWalkAnimation, updateBrakeAnimation): a run faster than
/// `run`, let go within `armed_frames`, slows by `inertia` for up to `frames` and then stands.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GalaxyBrake {
    pub run: f32,
    pub armed_frames: u16,
    pub frames: u16,
    pub inertia: f32,
}
impl GalaxyWalk {
    fn validate(&self) -> bool {
        let unit = |x: f32| (0.0..=1.0).contains(&x);
        self.top.is_finite()
            && self.top > 0.0
            && self.slow_start_frames <= 600
            && self.brake.is_none_or(|b| {
                unit(b.run) && unit(b.inertia) && b.armed_frames.max(b.frames) <= 600
            })
            && self.turn.is_none_or(|turn| turn.validate())
            && self
                .inertia_crouch
                .is_none_or(|share| unit(share) && self.turn.is_some())
            && self.after_jump_frames <= 600
            && self.rise_frames <= 600
            && (1..=8).contains(&self.stick_delay_frames)
            && [
                self.inertia_stop,
                self.inertia_max,
                self.inertia_start,
                self.inertia_release,
                self.inertia_after_jump,
                self.inertia_over_speed,
            ]
            .into_iter()
            .all(unit)
            && self.targets.iter().all(|&x| (0.0..=2.0).contains(&x))
            && self.raise.iter().chain(&self.lower).all(|&x| unit(x))
            && self.raise.windows(2).all(|w| w[0] <= w[1])
            && self.lower.windows(2).all(|w| w[0] <= w[1])
    }
}
fn is_zero_seconds(value: &f32) -> bool {
    *value == 0.0
}
fn is_zero(value: &u32) -> bool {
    *value == 0
}
/// The controls after a landing (Super Mario 64 DS): the first keeps the flight's speed; the
/// next `hold_controls` slow it by `deceleration`, down to `speed_limit` with the stick held
/// and down to nothing without it; a stick let go goes on slowing at that rate until it stops.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundLanding {
    pub hold_controls: u32,
    pub speed_limit: f32,
    pub deceleration: f32,
}
impl GroundLanding {
    fn validate(&self) -> bool {
        self.hold_controls > 0
            && self.speed_limit.is_finite()
            && self.speed_limit > 0.0
            && self.deceleration.is_finite()
            && self.deceleration > 0.0
    }
}
impl GroundResponse {
    fn validate(&self) -> bool {
        [self.start_speed, self.drag, self.brake_threshold]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0)
            && [
                self.drive,
                self.coast_deceleration,
                self.brake_deceleration,
                self.turn_speed,
            ]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.0)
            // A release cap is for a run that slows more gently than a walk does.
            && (self.brake_deceleration >= self.coast_deceleration || self.release_cap.is_some())
            && self
                .release_cap
                .into_iter()
                .chain(self.reverse_deceleration)
                .chain(self.top_speed)
                .chain(self.crouch_keeps_run_above)
                .chain(self.undriven_drag)
                .chain(self.galaxy_crawl_speed)
                .all(|v| v.is_finite() && v > 0.0)
            && self.galaxy_crawl_min_speed.is_none_or(|minimum| {
                minimum.is_finite() && minimum >= 0.0
                    && self.galaxy_crawl_speed.is_some_and(|full| minimum <= full)
            })
            && self.landing.is_none_or(|landing| landing.validate())
            && self.spin.is_none_or(|spin| spin.validate())
            && self.galaxy_walk.is_none_or(|walk| walk.validate())
            && self.turn.is_none_or(|turn| turn.validate())
            && self
                .landing_map
                .is_none_or(|[scale, offset]| scale.is_finite() && offset.is_finite() && scale >= 0.0)
            && self
                .activation
                .is_none_or(|activation| activation.validate())
            && self.partial_walk.is_none_or(|bands| self.activation.is_some() && bands.validate())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundWalkBands {
    pub bands: [GroundWalkBand; 7],
    pub slow_start_below: f32,
    pub slow_start_delay: f32,
}

impl GroundWalkBands {
    fn validate(&self) -> bool {
        (0.0..=1.0).contains(&self.slow_start_below)
            && self.slow_start_delay.is_finite()
            && self.slow_start_delay >= 0.0
            && self.bands.iter().all(GroundWalkBand::validate)
            && self.bands.windows(2).all(|pair| {
                pair[0].enter_at < pair[1].enter_at && pair[0].release_below < pair[1].release_below
            })
    }

    pub(crate) fn select(&self, amplitude: f32, current: usize) -> usize {
        let next = self
            .bands
            .partition_point(|band| amplitude >= band.enter_at);
        if next < current && amplitude >= self.bands[current - 1].release_below {
            current
        } else {
            next
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundWalkBand {
    pub enter_at: f32,
    pub release_below: f32,
    pub drive: f32,
    pub drag: f32,
    pub delay: f32,
    pub rise_time: f32,
    pub speed_fraction: f32,
}

impl GroundWalkBand {
    fn validate(&self) -> bool {
        (0.0..=1.0).contains(&self.enter_at)
            && (0.0..=self.enter_at).contains(&self.release_below)
            && self.drive.is_finite()
            && self.drive > 0.0
            && self.drag.is_finite()
            && self.drag >= 0.0
            && self.delay.is_finite()
            && self.delay >= 0.0
            && self.rise_time.is_finite()
            && self.rise_time > 0.0
            && (self.delay + self.rise_time).is_finite()
            && (0.0..=1.0).contains(&self.speed_fraction)
    }
}
/// A stick turned away from the heading of a run at `min_speed` or more swings the heading by
/// `steps` radians a control (the last one for good), keeping the speed (Super Mario Galaxy).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundTurn {
    pub min_speed: f32,
    pub steps: [f32; 12],
    /// Replaces `steps` with the same turn measured frame by frame.
    #[serde(default)]
    pub swing: Option<GroundSwing>,
}
impl GroundTurn {
    fn validate(&self) -> bool {
        self.min_speed.is_finite()
            && self.min_speed >= 0.0
            && self.steps.iter().all(|s| s.is_finite() && *s > 0.0)
            && self.swing.is_none_or(|swing| swing.validate())
    }
}
/// The heading of a run in Super Mario Galaxy, 60 times a second, for a stick read one frame late.
/// Frame `n` of a turn swings it by `rate * sqrt(n / frames)`, at most `rate`. A stick that changes
/// sides starts again from zero unless it is more than a right angle away. At full rate, a stick
/// more than `circle_angle` away starts a circle at `circle_rate`, which ignores the stick until the
/// heading comes within `circle_end` of it.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GroundSwing {
    /// Finish the last 60 Hz ground turn before launching a running long jump.
    pub turn_on_long_jump: bool,
    pub rate: f32,
    pub frames: u32,
    pub circle_rate: f32,
    pub circle_angle: f32,
    pub circle_end: f32,
}
impl Default for GroundSwing {
    fn default() -> Self {
        Self {
            turn_on_long_jump: false,
            rate: 0.15,
            frames: 15,
            circle_rate: 0.12,
            circle_angle: 2.356,
            circle_end: 0.7,
        }
    }
}
impl GroundSwing {
    fn validate(&self) -> bool {
        let angle = |v: f32| v.is_finite() && (0.0..=std::f32::consts::PI).contains(&v);
        self.frames > 0
            && [self.rate, self.circle_rate]
                .iter()
                .all(|v| angle(*v) && *v > 0.0)
            && angle(self.circle_angle)
            && angle(self.circle_end)
    }
}
/// A spin on the ground holds a standing Mario still and slows a moving one to `speed`, for `controls`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundSpin {
    pub controls: u32,
    pub speed: f32,
    /// The share of the speed above `speed` that is left each control.
    pub relax: f32,
}
impl GroundSpin {
    fn validate(&self) -> bool {
        self.controls > 0
            && self.controls <= 600
            && self.speed.is_finite()
            && self.speed > 0.0
            && (0.0..=1.0).contains(&self.relax)
    }
}
/// Input onset and release timing for the optional ground response.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GroundActivation {
    pub delay: f32,
    pub rise_time: f32,
    pub release_controls: u32,
    pub release_drag: f32,
}
impl GroundActivation {
    fn validate(&self) -> bool {
        self.delay.is_finite()
            && self.delay >= 0.0
            && self.rise_time.is_finite()
            && self.rise_time > 0.0
            && (self.delay + self.rise_time).is_finite()
            && self.release_drag.is_finite()
            && self.release_drag > 0.0
    }
}
/// Optional 30 Hz response during a bound jump, using SI units.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AirResponse {
    pub drive: f32,
    pub coast_deceleration: f32,
    pub limit_deceleration: f32,
    pub forward_threshold: f32,
    pub reverse_threshold: f32,
    pub lateral_speed: f32,
    /// Extra drag beyond `reverse_threshold`; `limit_deceleration` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reverse_limit_deceleration: Option<f32>,
    /// The forward speed never exceeds this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_limit: Option<f32>,
}

pub type LongJumpResponse = AirResponse;

impl AirResponse {
    fn validate(&self) -> bool {
        [self.forward_threshold, self.reverse_threshold]
            .into_iter()
            .chain(self.forward_limit)
            .all(|value| value.is_finite() && value > 0.0)
            && [
                self.drive,
                self.coast_deceleration,
                self.limit_deceleration,
                self.lateral_speed,
            ]
            .into_iter()
            .chain(self.reverse_limit_deceleration)
            .all(|value| value.is_finite() && value >= 0.0)
    }
}
/// Floor contact at the foot point. The floor is looked for on a vertical line through
/// the feet and gives the height; the body sphere only meets walls and ceilings.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyFoot {
    /// Reject motion normal to the support when recovering walking speed.
    pub tangent_speed: bool,
    /// Additional horizontal reach of the descending foot at a platform rim.
    pub landing_reach: f32,
    /// Highest step the walk climbs, and the height below which walls do not stop it.
    pub step_up: f32,
    /// Largest drop in one substep that the walk follows.
    pub step_down: f32,
    /// Radius of the body against walls.
    pub wall_radius: f32,
    /// Downhill drift of a run straight across a slope, per sine of the slope and unit
    /// of forward speed. The recorded game shows none on any other heading.
    pub cross_slope_drift: f32,
    /// Extra drift blended in between 30 and 45 degrees of inclination.
    pub steep_drift_gain: f32,
    /// Where the game's camera looks. The game lays this direction on the floor for a stick pushed
    /// straight ahead, so a tilted floor turns the run. It replaces `cross_slope_drift`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view: Option<Vec3>,
    /// The three rays by which the game decides that he stands (opt-in).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stance: Option<GalaxyStance>,
    /// How Galaxy lets him slide on a steep floor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slope: Option<GalaxySlope>,
    /// Enable Super Mario Galaxy 1/2 ledge hang (`MarioHang.cpp`, `SB4E01 0x803ecb50..0x803ed650`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hang: bool,
}
/// Mario::slopeMove of the Petari decompilation, in metres, degrees and 60 Hz frames.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxySlope {
    /// A floor this steep makes him slip, and one of `at_once` at the first frame.
    pub steep: f32,
    pub at_once: f32,
    /// A run slower than this, or with the stick at rest, also slips at the first frame.
    pub stands: f32,
    /// Share of the way to slipping that a run loses per frame and degree, and that a flatter
    /// floor gives back per frame (twice as much below 15 degrees).
    pub slipping: f32,
    pub recovers: f32,
    /// Speed gained per frame and degree.
    pub accel: f32,
    /// The slide settles at this speed, or at the second one with the stick uphill.
    pub fast: f32,
    pub braked: f32,
    /// Share of the angle to straight downhill that each frame turns the slide.
    pub assist: f32,
    /// Sideways speed under the stick, the share of it gained per frame and the one kept without.
    pub side_speed: f32,
    pub side_gain: f32,
    pub side_keep: f32,
    /// What each frame keeps of the slide once it is over, with the stick and without.
    pub cancel: f32,
    pub finish: f32,
    /// A jump against the slope leaves at this speed with this share of the run, and without the
    /// spin in the air.
    pub weak_jump: f32,
    pub weak_run: f32,
    /// The share of a slide down the slope that such a jump takes along, less what presses the slide
    /// into the floor.
    pub weak_slide: f32,
    /// Zero the walk speed and target speed index on every frame spent sliding, as in
    /// `Mario::mainMove` (`MarioMove.cpp:23-28`, `mMovementStates._23`). Prevents the pre-slide
    /// run speed from re-appearing on top of the residual slide velocity when leaving a steep face.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stops_walk: bool,
    /// Test downhill running (`mDrawStates._4`) using horizontal `worldPadDir` and `mFrontVec`
    /// dotted with the camera-Y-killed slope vector, matching `MarioSlip.cpp:146-152` instead of
    /// projecting `stick` along the pitched camera view ray.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub world_pad_down: bool,
}
impl Default for GalaxySlope {
    fn default() -> Self {
        Self {
            steep: 44.5,
            at_once: 60.0,
            stands: 0.78,
            slipping: 0.03 / 90.0,
            recovers: 0.04,
            accel: 0.006,
            fast: 13.2,
            braked: 12.0,
            assist: 0.05,
            side_speed: 6.0,
            side_gain: 0.05,
            side_keep: 0.98,
            cancel: 0.94,
            finish: 0.95,
            weak_jump: 14.4,
            weak_run: 0.5,
            weak_slide: 0.0,
            stops_walk: false,
            world_pad_down: false,
        }
    }
}
impl GalaxySlope {
    fn validate(&self) -> bool {
        let shares = [
            self.slipping,
            self.recovers,
            self.assist,
            self.side_gain,
            self.side_keep,
            self.cancel,
            self.finish,
            self.weak_run,
            self.weak_slide,
        ];
        let speeds = [
            self.stands,
            self.accel,
            self.fast,
            self.braked,
            self.side_speed,
            self.weak_jump,
        ];
        shares.iter().all(|share| (0.0..=1.0).contains(share))
            && speeds.iter().all(|speed| (0.0..=65.0).contains(speed))
            && (0.0..90.0).contains(&self.steep)
            && (self.steep..=90.0).contains(&self.at_once)
    }
}
/// Mario::checkGround of the Petari decompilation, in metres and 60 Hz frames.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GalaxyStance {
    /// Distance of the three rays from the middle of his feet.
    pub radius: f32,
    /// How far above or below his feet a floor still holds him.
    pub reach: f32,
    /// How far he goes per frame to the floor under him after landing above it.
    pub sink: f32,
    /// How far he slips per frame off an edge on which he rests.
    pub slip: f32,
    /// The sphere of his body, which meets the walls: its middle above his feet and its radius.
    pub body_height: f32,
    pub body_radius: f32,
    /// Its radius while he crouches and through a long jump.
    pub low_radius: f32,
    /// Each ray counts by the height of the floor over his feet and stands in the plane of any floor
    /// below him, so the high side of a slope lands him early. Used for Super Mario Galaxy 2.
    pub level: bool,
    /// A run takes the tilt of the floor from the first ray that meets one, half a metre ahead of
    /// him, his body leans with it, and he turns in the plane of his body. `galaxy_foot.view` then
    /// only says how the camera lays the stick on that plane, as in Super Mario Galaxy 1.
    pub ahead: bool,
    /// Walls push his head, and a run goes on along a floor that a turn of gravity makes a wall
    /// (`Mario::checkHeadPoint`): the push along it throws him ahead.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub head: bool, // head_run
    /// At an edge over lava, needles or sinking sand the game pushes him out over it and lets him
    /// fall at once (`Mario::isCurrentShadowFloorDangerAction`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub peril: bool,
}
impl Default for GalaxyStance {
    fn default() -> Self {
        Self {
            radius: 0.5,
            reach: 0.3,
            sink: 0.05,
            slip: 0.06,
            body_height: 0.7,
            body_radius: 0.6,
            low_radius: 0.4,
            level: false,
            ahead: false,
            head: false, // head_run
            peril: false,
        }
    }
}
impl Default for GalaxyFoot {
    fn default() -> Self {
        Self {
            tangent_speed: false,
            landing_reach: 0.0,
            step_up: 0.4,
            step_down: 0.3,
            wall_radius: 0.45,
            cross_slope_drift: 0.65,
            steep_drift_gain: 0.0,
            view: None,
            stance: None,
            slope: None,
            hang: false,
        }
    }
}
impl GalaxyFoot {
    fn validate(&self) -> bool {
        [self.step_up, self.step_down, self.wall_radius]
            .into_iter()
            .all(|value| value.is_finite() && value > 0.0 && value < 2.0)
            && (0.0..2.0).contains(&self.cross_slope_drift)
            && (0.0..2.0).contains(&self.steep_drift_gain)
            && (0.0..=0.45).contains(&self.landing_reach)
            && self
                .view
                .is_none_or(|view| (view.length_squared() - 1.0).abs() < 0.01)
            && self.slope.is_none_or(|slope| slope.validate())
            && self.stance.is_none_or(|stance| {
                [
                    stance.radius,
                    stance.reach,
                    stance.sink,
                    stance.slip,
                    stance.body_height,
                    stance.body_radius,
                    stance.low_radius,
                ]
                .into_iter()
                .all(|value| (0.0..=1.0).contains(&value))
            })
    }
}
/// Optional outward response to wall contact during a calibrated long jump.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AirWallRebound {
    pub min_impact_speed: f32,
    pub full_impact_speed: f32,
    pub full_alignment: f32,
    pub full_speed: f32,
    pub glancing_speed: f32,
}
impl AirWallRebound {
    fn validate(&self) -> bool {
        [
            self.min_impact_speed,
            self.full_impact_speed,
            self.full_speed,
            self.glancing_speed,
        ]
        .into_iter()
        .all(|value| value.is_finite() && value > 0.0)
            && self.full_impact_speed >= self.min_impact_speed
            && self.full_speed >= self.glancing_speed
            && (0.0..=1.0).contains(&self.full_alignment)
    }
}
/// Optional triangle collision geometry, e.g. imported COL_VERTEX / COL_TRI data.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mesh {
    pub id: String,
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    #[serde(default)]
    pub surfaces: Vec<String>,
    #[serde(default)]
    pub variants: Vec<String>,
    #[serde(default)]
    pub position: Vec3,
    #[serde(default)]
    pub rotation: Vec3,
    #[serde(default)]
    pub motion: Option<Motion>,
    #[serde(default)]
    pub surface_velocity: Vec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collapse: Option<Collapse>,
    /// A static mesh that only exists while this stage signal is on (`bhvAnimatesOnFloorSwitchPress`
    /// swaps collision models; the importer models each frame as a gated mesh).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_signal: Option<String>,
    /// ...and while this one is off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_signal: Option<String>,
    /// Galaxy `AssemblyBlock`: the part waits at a home point and flies into place when the character comes near.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assembly: Option<Assembly>,
    /// Super Mario 64 DS: the prism depth of the mesh's `.kcl` file, in metres: how far behind a face a body
    /// may be and still be pushed out of it. One game unit where absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_depth: Option<f32>,
    /// Super Mario 64 DS: the scale, in 4,096ths, a moving collider's file is loaded at. The game works out the way
    /// into the collider's own space with 12 bits, so a file loaded at a tenth has sides a few hundredths off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ds_scale: Option<u16>,
}
fn assembly_home() -> Vec3 {
    Vec3::new(0.0, 10.0, 10.0)
}
fn assembly_step() -> f32 {
    10.0 / 60.0
}
/// Petari `AssemblyBlock.cpp`: the part floats (solid) at `position + home_offset`. When the character is within
/// `search_distance` of its assembled position it flies there in `step_seconds` (not solid meanwhile) and becomes
/// solid. Then either it vanishes for good `timer_seconds` later (`Obj_arg7 = 0`), or, without a timer, it flies
/// back home once the character is more than `search_distance + 0.5` m away. `sleep_signal`: absent while that
/// stage signal is off (`SW_SLEEP`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Assembly {
    #[serde(default = "assembly_home")]
    pub home_offset: Vec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home_rotation: Option<Vec3>,
    /// Magnitude of local XYZ idle rotation (rad/s); seeded sign per part.
    #[serde(default)]
    pub float_speed: f32,
    #[serde(default = "float_axis")]
    pub float_axis: Vec3,
    /// Metres per source unit, for the accumulated sin-degree bob.
    #[serde(default)]
    pub float_unit: f32,
    pub search_distance: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timer_seconds: Option<f32>,
    #[serde(default = "assembly_step")]
    pub step_seconds: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sleep_signal: Option<String>,
}
fn float_axis() -> Vec3 {
    Vec3::NEG_Y
}
impl Assembly {
    /// How far a waiting part bobs along `float_axis`, in metres, and how far it has turned, in one of its 60 Hz
    /// frames. `sign` is the way that this part turns.
    pub fn float_at(&self, frame: u32, sign: f32) -> (f32, Quat) {
        if frame == 0 {
            return (0.0, Quat::IDENTITY);
        }
        let frames = frame as f32;
        let theta = 1.0_f32.to_radians();
        let offset =
            self.float_unit * ((frames - 1.0) * theta * 0.5).sin() * (frames * theta * 0.5).sin()
                / (theta * 0.5).sin();
        let angle = self.float_speed * sign / 60.0;
        if angle == 0.0 {
            return (offset, Quat::IDENTITY);
        }
        let step = Quat::from_euler(EulerRot::XYZ, angle, angle, angle);
        let (axis, turn) = step.to_axis_angle();
        (offset, Quat::from_axis_angle(axis, turn * frames))
    }
}
impl Mesh {
    /// Whether the motion depends only on the time since the stage began, so that a run may start
    /// part-way through it. Meshes that wait for the player or keep a state of their own do not.
    pub(crate) fn runs_from_entry(&self) -> bool {
        self.assembly.is_none()
            && self.motion.as_ref().is_some_and(|m| {
                m.kind != "seesaw"
                    && m.trigger_delay.is_none()
                    && matches!(m.activation, None | Some(MeshActivation::Always))
                    && m.sunshine_rail().is_none()
                    && m.ttc.is_none()
                    && m.ride_cloud.is_none()
                    && m.sand_block.is_none()
                    && m.sun_part.is_none()
                    && m.fruit_boat.is_none()
                    && m.float_on_sea.is_none()
                    && !m.lava_step
                    && m.ds_thwomp.is_none()
                    && m.ds_clock.is_none()
                    && m.sm64.is_none()
                    && m.sampled_rotation.is_none()
            })
    }
    pub(crate) fn sampled_pose(&self, frame: u64) -> Option<(Vec3, Quat)> {
        let motion = self.motion.as_ref()?;
        let samples = motion.sampled_rotation.as_ref()?;
        let base = Quat::from_euler(
            EulerRot::XYZ,
            self.rotation.x,
            self.rotation.y,
            self.rotation.z,
        );
        let rotation = axis_rotation(motion.axis.normalize(), samples.angle(frame));
        Some((self.position, rotation * base))
    }
    /// The position `pose` gives, without working out the rotation.
    pub(crate) fn position_at(&self, time: f32) -> Vec3 {
        match &self.motion {
            Some(m) if m.sampled_rotation.is_some() || m.kind == "seesaw" => self.position,
            Some(m) if m.kind == "rotate" || m.kind == "swing" => {
                m.path_position(self.position, time)
            }
            Some(m) => {
                m.path_position(self.position, time)
                    + m.axis.normalize_or_zero() * m.amplitude * (m.speed * time + m.phase).sin()
            }
            None => self.position,
        }
    }
    pub fn pose(&self, time: f32) -> (Vec3, Quat) {
        if let Some(pose) = self.sampled_pose((time * 30.0).floor() as u64) {
            return pose;
        }
        let q = Quat::from_euler(
            EulerRot::XYZ,
            self.rotation.x,
            self.rotation.y,
            self.rotation.z,
        );
        match &self.motion {
            Some(m) if m.kind == "seesaw" => (self.position, q),
            Some(m) if m.kind == "rotate" || m.kind == "swing" => (
                m.path_position(self.position, time),
                axis_rotation(m.axis.normalize_or_zero(), m.angle(time)) * q,
            ),
            Some(m) => (
                m.path_position(self.position, time)
                    + m.axis.normalize_or_zero() * m.amplitude * (m.speed * time + m.phase).sin(),
                q,
            ),
            None => (self.position, q),
        }
    }
}
fn water_depth() -> f32 {
    40.0
}
/// A body of water given by its surface triangles. The character is "in water" while its center
/// is below the surface at its horizontal position and no deeper than `depth` meters under it.
/// In water: gentle sinking (buoyancy and drag), slower swimming, and a jump press is a swim stroke.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Water {
    pub id: String,
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    #[serde(default = "water_depth")]
    pub depth: f32,
    /// Optional stage signal that raises/lowers the water surface by `level_offset` meters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_signal: Option<String>,
    #[serde(default)]
    pub level_offset: f32,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// A subarea warp / door transition that moves the player to `destination` without dying.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Warp {
    pub id: String,
    pub position: Vec3,
    pub radius: f32,
    pub destination: Vec3,
    #[serde(default)]
    pub yaw: f32,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// A stage cannon that launches the player with `launch_velocity` upon entry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cannon {
    pub id: String,
    pub position: Vec3,
    pub radius: f32,
    pub launch_velocity: Vec3,
    #[serde(default)]
    pub variants: Vec<String>,
}
/// Galaxy 2D plane constraint area (`PlaneModeCube` / `PlaneModeArea` in Petari):
/// inside the oriented box (`center`, `half_extents`, orthonormal `axis_x`/`axis_y`/`axis_z`),
/// Mario's stick input and motion are projected onto the 2D (`axis_x`, `axis_y`) plane by removing
/// components along `axis_z`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlaneArea {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub axis_x: Vec3,
    pub axis_y: Vec3,
    pub axis_z: Vec3,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Level {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_visuals: Option<Box<crate::sim::pose::Visuals>>,
    #[serde(default)]
    pub character: crate::avatar::Character,
    #[serde(default)]
    pub powerups: crate::avatar::PowerConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloud: Option<CloudConfig>,
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default = "profile")]
    pub physics_profile: String,
    pub spawn: Spawn,
    pub bounds: Bounds,
    #[serde(default)]
    pub default_variant: String,
    #[serde(default)]
    pub variants: Vec<Variant>,
    #[serde(default)]
    pub gravity: Gravity,
    #[serde(default)]
    pub gravity_fields: Vec<GravityField>,
    /// Where the game's camera looks along the course: the nearest point counts, instead of
    /// `galaxy_foot.view`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub camera_path: Vec<CameraPoint>,
    /// Optional Galaxy `PlaneModeCube` 2D-plane constraint regions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plane_areas: Vec<PlaneArea>,
    #[serde(default)]
    pub platforms: Vec<Platform>,
    #[serde(default)]
    pub meshes: Vec<Mesh>,
    #[serde(default)]
    pub waypoints: Vec<Waypoint>,
    #[serde(default)]
    pub collectibles: Vec<Collectible>,
    #[serde(default)]
    pub switches: Vec<Switch>,
    /// Optional Galaxy 1 `FlipPanel` + `FlipPanelObserver` groups (`Petari FlipPanel.cpp`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flip_panel_groups: Vec<FlipPanelGroupSpec>,
    #[serde(default)]
    pub switch_areas: Vec<SwitchArea>,
    #[serde(default)]
    pub signal_logic: Vec<SignalLogic>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub launchers: Vec<LaunchStar>,
    #[serde(default)]
    pub gravity_roads: Vec<GravityRoad>,
    #[serde(default)]
    pub breakables: Vec<Breakable>,
    #[serde(default)]
    pub enemies: Vec<Enemy>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ds_enemy_spawners: Vec<DsEnemySpawner>,
    #[serde(default)]
    pub hazards: Vec<Hazard>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub water: Vec<Water>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warps: Vec<Warp>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cannons: Vec<Cannon>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clones: Vec<ReplayClone>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fludd: Option<Fludd>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_physics: Option<PlayerPhysics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yoshi: Option<YoshiConfig>,
    /// The Yoshi of Super Mario Sunshine, out of his egg.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_yoshi: Option<SunYoshi>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refills: Vec<Refill>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub poles: Vec<Pole>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wires: Vec<Wire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goop: Option<Goop>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hearts: Vec<Heart>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub throwers: Vec<Thrower>,
    #[serde(default = "steps")]
    pub max_steps: u32,
    #[serde(default, skip_serializing_if = "RewardConfig::is_empty")]
    pub reward: RewardConfig,
    /// Ground behavior: "" / "default", or "slide" (every floor is slippery, as in the
    /// slide courses: no ground friction, only gentle steering, gravity accelerates along slopes).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub terrain: String,
    /// Sunshine: slip floors make Mario slide (the default); a level can turn this off
    /// and keep him standing on them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sunshine_slip: Option<bool>,
    /// Sunshine: the source's dive, belly slide, ways out of it and wall knockdowns (the
    /// default); a level can turn this off for the simulator's earlier dive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sunshine_dive: Option<bool>,
    /// Sunshine: a walking Mario stays on floors up to a metre below him (the default);
    /// a level can turn this off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sunshine_step_down: Option<bool>,
    /// Optional `TMario::barWait` / `barClimb` pole climbing rules (`doldecomp/sms MarioSpecial.cpp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sunshine_pole: Option<bool>,
    /// Optional `TMario::checkSwimJump` / `swimPaddleStart` / `swimUp` rules (`doldecomp/sms MarioSwim.cpp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sunshine_swim: Option<bool>,
    /// Super Mario 64 DS: the floor class (0 to 5) of the triangles with each surface label,
    /// which the ported movement slides and slows by. A label left out is class 2.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub ds_floor_classes: std::collections::BTreeMap<String, u8>,
    /// Super Mario 64 DS: the mechanisms of Tick Tock Clock as compared with the game. They and
    /// the Thwomps draw random numbers in the game's actor order, not the level's, and the
    /// plunger rounds its fixed-point products.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ds_measured_clock: bool,
    /// The observation tells of the nearest fire bars, jets and lava arcs instead of the nearest items.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_hazards: bool,
    /// With `observe_hazards`: tell of moving enemies as of fire bars, and in place of the coin counters whether the
    /// floor below hurts, or kills or is missing, where he is heading and on four sides.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_dangers: bool,
    /// Tell of the two nearest turning platforms with gaps, in place of enemy health and mechanism speed: how far along
    /// their axis, and in how many seconds the floor on the character's side comes or goes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_turning: bool,
    /// With `observe_turning`: the same of the third nearest, in place of the phase of the level's clock.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub observe_third_turning: bool,
    #[serde(flatten)]
    pub metadata: serde_json::Map<String, serde_json::Value>,
}
pub fn active(variants: &[String], variant: &str) -> bool {
    variants.is_empty() || variants.iter().any(|v| v == variant)
}
impl Level {
    pub fn prepare_paths(&mut self) {
        for field in &mut self.gravity_fields {
            field.inverse_rotation = Some(
                Quat::from_euler(
                    EulerRot::XYZ,
                    field.rotation.x,
                    field.rotation.y,
                    field.rotation.z,
                )
                .conjugate(),
            );
        }
        for follow in self
            .gravity_fields
            .iter_mut()
            .filter_map(|f| f.follow.as_mut())
        {
            follow.motion.prepare();
        }
        for motion in self
            .platforms
            .iter_mut()
            .filter_map(|p| p.motion.as_mut())
            .chain(self.meshes.iter_mut().filter_map(|m| m.motion.as_mut()))
        {
            motion.prepare();
        }
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let level: Self = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        level.validate()?;
        Ok(level)
    }
    pub fn validate(&self) -> Result<(), String> {
        let check = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(msg.to_owned()) };
        check(
            self.character.allowed(&self.physics_profile)
                && self.variants.iter().all(|v| {
                    v.character
                        .is_none_or(|ch| ch.allowed(&self.physics_profile))
                }),
            "character is unavailable for this physics profile",
        )?;
        check(
            self.powerups
                .durations
                .values()
                .all(|s| s.is_finite() && *s >= 0.0 && *s <= 3600.0),
            "invalid power-up duration",
        )?;
        check(self.schema_version == 1, "schema_version must be 1")?;
        check(
            self.player_physics
                .as_ref()
                .is_none_or(PlayerPhysics::validate),
            "invalid player physics parameters",
        )?;
        check(
            self.physics_profile == "mario64"
                || self.player_physics.is_none_or(|p| !p.n64_jump_release),
            "n64_jump_release requires the mario64 physics profile",
        )?;
        check(
            self.player_physics.is_none_or(|p| {
                !p.n64_turnaround_motion || p.jump_response.is_some() && p.ground_response.is_some()
            }),
            "n64_turnaround_motion requires jump_response and ground_response",
        )?;
        check(
            self.player_physics.is_none_or(|p| {
                !p.n64_touchdown_stop
                    || p.jump_response.is_some()
                    || p.long_jump_response.is_some()
                    || p.backflip_response.is_some()
            }),
            "n64_touchdown_stop requires jump_response, long_jump_response or backflip_response",
        )?;
        check(
            self.player_physics
                .is_none_or(|p| !p.n64_landing_recovery || p.n64_turnaround_motion),
            "n64_landing_recovery requires n64_turnaround_motion",
        )?;
        check(
            self.player_physics
                .is_none_or(|p| !p.n64_walking || p.n64_landing_recovery),
            "n64_walking requires n64_landing_recovery",
        )?;
        check(
            self.player_physics.is_none_or(|p| {
                !p.n64_body
                    || self.physics_profile == "mario64"
                        && self.platforms.is_empty()
                        && !(p.n64_turnaround_motion
                            || p.n64_touchdown_stop
                            || p.n64_landing_recovery
                            || p.n64_walking
                            || p.n64_jump_release
                            || p.n64_lava_boost
                            || p.n64_hurt_counter
                            || p.n64_flame_burn
                            || p.n64_slope_sliding)
            }),
            "n64_body requires the mario64 physics profile, a level of meshes alone and no other n64 rule",
        )?;
        check(
            self.player_physics
                .is_none_or(|p| !p.n64_like_libsm64 || p.n64_body),
            "n64_like_libsm64 requires n64_body",
        )?;
        check(
            self.player_physics.is_none_or(|p| {
                !p.sun_body || self.physics_profile == "sunshine" && self.platforms.is_empty()
            }),
            "sun_body requires the sunshine physics profile and a level of meshes alone",
        )?;
        check(
            self.physics_profile == "mario64_ds"
                || self.player_physics.is_none_or(|p| !p.ds_motion),
            "ds_motion requires the mario64_ds physics profile",
        )?;
        check(
            self.player_physics
                .is_none_or(|p| !p.ds_body || p.ds_motion),
            "ds_body requires ds_motion",
        )?;
        check(
            self.player_physics
                .is_none_or(|p| !p.ds_attack || p.ds_motion),
            "ds_attack requires ds_motion",
        )?;
        check(
            self.ds_floor_classes.values().all(|&class| class <= 5)
                && (self.physics_profile == "mario64_ds" || self.ds_floor_classes.is_empty()),
            "ds_floor_classes requires the mario64_ds physics profile and classes 0 to 5",
        )?;
        check(
            !self.ds_measured_clock || self.physics_profile == "mario64_ds",
            "ds_measured_clock requires the mario64_ds physics profile",
        )?;
        check(
            self.player_physics
                .is_none_or(|p| !p.n64_lava_boost || p.n64_walking),
            "n64_lava_boost requires n64_walking",
        )?;
        check(
            self.player_physics.is_none_or(|p| {
                (!p.n64_hurt_counter && !p.n64_flame_burn && !p.n64_slope_sliding) || p.n64_walking
            }),
            "n64_hurt_counter, n64_flame_burn and n64_slope_sliding require n64_walking",
        )?;
        check(
            matches!(
                self.physics_profile.as_str(),
                "mario64" | "galaxy" | "mario64_ds"
            ) || self
                .player_physics
                .is_none_or(|p| p.ground_response.is_none()),
            "ground_response requires the mario64, galaxy or mario64_ds physics profile",
        )?;
        check(
            matches!(self.physics_profile.as_str(), "mario64" | "mario64_ds")
                || self
                    .player_physics
                    .is_none_or(|p| p.long_jump_response.is_none()),
            "long_jump_response requires the mario64 or mario64_ds physics profile",
        )?;
        check(
            matches!(self.physics_profile.as_str(), "mario64" | "mario64_ds")
                || self
                    .player_physics
                    .is_none_or(|p| p.backflip_response.is_none()),
            "backflip_response requires the mario64 or mario64_ds physics profile",
        )?;
        check(
            self.physics_profile == "mario64_ds"
                || self.player_physics.is_none_or(|p| {
                    p.air_jump_response.is_none()
                        && p.side_flip_response.is_none()
                        && p.discrete_gravity.is_none()
                }),
            "air_jump_response, side_flip_response and discrete_gravity require the mario64_ds physics profile",
        )?;
        check(
            self.physics_profile == "mario64"
                || self
                    .player_physics
                    .is_none_or(|p| p.jump_response.is_none()),
            "jump_response requires the mario64 physics profile",
        )?;
        check(
            self.physics_profile == "galaxy"
                || self
                    .player_physics
                    .is_none_or(|p| p.stationary_jump_response.is_none()),
            "stationary_jump_response requires the galaxy physics profile",
        )?;
        check(
            self.physics_profile == "galaxy"
                || self
                    .player_physics
                    .is_none_or(|p| p.running_jump_response.is_none()),
            "running_jump_response requires the galaxy physics profile",
        )?;
        check(
            self.physics_profile == "mario64_ds"
                || self
                    .player_physics
                    .is_none_or(|p| p.ground_pound_response.is_none()),
            "ground_pound_response requires the mario64_ds physics profile",
        )?;
        check(
            self.physics_profile == "galaxy"
                || self.player_physics.is_none_or(|p| {
                    p.air_spin_response.is_none()
                        && p.double_jump_response.is_none()
                        && p.galaxy_moves.is_none()
                        && !p.galaxy_shake
                        && p.galaxy_jump.is_none()
                        && p.galaxy_wall.is_none()
                        && p.galaxy_luigi.is_none()
                }),
            "air_spin_response, double_jump_response, galaxy_moves, galaxy_shake, galaxy_jump, galaxy_wall and galaxy_luigi require the galaxy physics profile",
        )?;
        check(
            self.player_physics
                .is_none_or(|p| p.air_wall_rebound.is_none() || p.long_jump_response.is_some()),
            "air_wall_rebound requires long_jump_response",
        )?;
        check(
            !self.id.is_empty() && !self.name.is_empty(),
            "id/name required",
        )?;
        check(
            matches!(
                self.physics_profile.as_str(),
                "mario64" | "galaxy" | "mario64_ds" | "sunshine"
            ),
            "unknown physics_profile",
        )?;
        check(
            self.spawn.position.is_finite() && self.spawn.yaw.is_finite(),
            "non-finite spawn",
        )?;
        check(
            self.bounds.min.is_finite()
                && self.bounds.max.is_finite()
                && self.bounds.min.cmplt(self.bounds.max).all(),
            "invalid bounds",
        )?;
        check(
            self.spawn.position.cmpge(self.bounds.min).all()
                && self.spawn.position.cmple(self.bounds.max).all(),
            "spawn outside bounds",
        )?;
        check(self.max_steps > 0, "max_steps must be positive")?;
        check(
            self.game_visuals.as_ref().is_none_or(|v| v.valid()),
            "invalid camera or animation profile",
        )?;
        if let Some(y) = self.yoshi {
            check(
                y.panic.is_none_or(|panic| {
                    panic.seconds.is_finite()
                        && panic.seconds > 0.0
                        && panic.speed.is_finite()
                        && panic.speed > 0.0
                }),
                "invalid yoshi panic movement",
            )?;
            check(
                y.flutter_seconds.is_finite()
                    && y.flutter_seconds > 0.0
                    && y.flutter_speed.is_finite()
                    && y.flutter_speed >= 0.0,
                "invalid yoshi flutter",
            )?;
        }
        if let Some(cloud) = self.cloud {
            check(
                (1..=16).contains(&cloud.charges)
                    && cloud.lifetime.is_finite()
                    && cloud.lifetime > 0.0
                    && cloud.fade_seconds.is_none_or(|fade| {
                        fade.is_finite() && fade > 2.0 / 60.0 && fade <= cloud.lifetime
                    })
                    && cloud.size.is_finite()
                    && cloud.size.min_element() > 0.0
                    && cloud.gravity_scale.is_finite()
                    && cloud
                        .fall_gravity_scale
                        .is_none_or(|scale| scale.is_finite() && scale > 0.0)
                    && cloud.stationary_jump.is_none_or(|jump| {
                        jump.validate() && (jump.gravity_scale / cloud.gravity_scale).is_finite()
                    })
                    && cloud.gravity_scale > 0.0
                    && cloud.gravity_scale <= 2.0,
                "invalid cloud configuration",
            )?;
        }
        check(
            matches!(self.terrain.as_str(), "" | "default" | "slide"),
            "terrain must be default or slide",
        )?;
        if let Some(f) = &self.fludd {
            check(
                f.variants
                    .iter()
                    .all(|id| self.variants.iter().any(|v| &v.id == id)),
                "fludd references an unknown variant",
            )?;
            check(
                matches!(f.nozzle.as_str(), "hover" | "rocket" | "turbo")
                    && f.water_max.is_finite()
                    && f.water_max > 0.0,
                "fludd nozzle must be hover, rocket or turbo and water_max positive",
            )?;
            check(
                f.spray_range.is_finite() && f.spray_range > 0.0,
                "invalid spray range",
            )?;
            for (name, p) in &f.nozzles {
                check(
                    matches!(name.as_str(), "spray" | "hover" | "rocket" | "turbo")
                        && [
                            p.drain_fraction_per_second,
                            p.max_active_seconds,
                            p.charge_seconds,
                            p.rocket_cost_fraction,
                        ]
                        .iter()
                        .all(|p| p.is_none_or(|v| v.is_finite() && v >= 0.0))
                        && p.recoil.is_finite()
                        && p.recoil >= 0.0
                        && p.vertical_recoil.is_finite()
                        && p.vertical_recoil >= 0.0,
                    "invalid nozzle settings",
                )?;
            }
        }
        for r in &self.refills {
            check(
                r.position.is_finite() && r.radius.is_finite() && r.radius > 0.0,
                "refill needs a finite position and a positive radius",
            )?;
        }
        for c in &self.clones {
            check(
                c.delay_seconds.is_finite()
                    && c.delay_seconds > 0.0
                    && c.radius.is_finite()
                    && c.radius > 0.0
                    && matches!(c.kind.as_str(), "damage" | "kill"),
                "clone delay/radius must be positive and kind damage or kill",
            )?;
        }
        for m in &self.meshes {
            if let Some(collapse) = &m.collapse {
                check(
                    collapse.seconds.is_finite() && collapse.seconds > 0.0,
                    "mesh collapse seconds must be positive",
                )?;
                check(
                    collapse.shrink_to.is_finite()
                        && collapse.shrink_to > 0.0
                        && collapse.shrink_to <= 1.0,
                    "mesh collapse shrink_to must be in (0, 1]",
                )?;
                check(
                    collapse.respawn.is_none_or(|r| {
                        r[0].is_finite() && r[1].is_finite() && 0.0 <= r[0] && r[0] < r[1]
                    }),
                    "mesh collapse respawn needs 0 <= min < max",
                )?;
            }
        }
        for p in &self.poles {
            check(
                p.position.is_finite()
                    && p.height.is_finite()
                    && p.height > 0.0
                    && p.radius.is_finite()
                    && p.radius > 0.0,
                "invalid pole",
            )?;
        }
        check(self.goop.as_ref().is_none_or(Goop::valid), "invalid goop")?;
        check(
            self.sun_yoshi
                .is_none_or(|yoshi| yoshi.position.is_finite() && yoshi.yaw.is_finite()),
            "invalid sun_yoshi",
        )?;
        for w in &self.wires {
            check(
                w.position.is_finite()
                    && w.rotation.is_finite()
                    && w.size.is_finite()
                    && w.size.min_element() > 0.0
                    && w.size.z > 2.0,
                "invalid wire",
            )?;
        }
        for t in &self.throwers {
            check(
                t.position.is_finite()
                    && t.velocity.is_finite()
                    && t.velocity.x.hypot(t.velocity.z) > 0.0
                    && t.velocity.y > 0.0
                    && [t.accept_distance, t.accept_height]
                        .iter()
                        .all(|v| v.is_finite() && *v > 0.0)
                    && t.delay_seconds.is_finite()
                    && t.delay_seconds >= 0.0,
                "invalid thrower",
            )?;
        }
        for h in &self.hearts {
            check(
                matches!(h.kind.as_str(), "n64" | "ds"),
                "unknown heart kind",
            )?;
            check(
                h.position.is_finite() && h.radius.is_finite() && h.radius > 0.0,
                "invalid heart",
            )?;
        }
        for w in &self.water {
            check(
                w.depth.is_finite()
                    && w.depth > 0.0
                    && w.level_offset.is_finite()
                    && !w.triangles.is_empty(),
                "water needs triangles and a positive depth",
            )?;
            check(
                w.vertices.iter().all(|v| v.is_finite())
                    && w.triangles
                        .iter()
                        .all(|t| t.iter().all(|&i| (i as usize) < w.vertices.len())),
                "water vertices must be finite and triangle indices in range",
            )?;
        }
        for w in &self.warps {
            check(
                !w.id.is_empty()
                    && w.position.is_finite()
                    && w.destination.is_finite()
                    && w.radius.is_finite()
                    && w.radius > 0.0
                    && w.yaw.is_finite(),
                "invalid warp",
            )?;
        }
        for cn in &self.cannons {
            check(
                !cn.id.is_empty()
                    && cn.position.is_finite()
                    && cn.launch_velocity.is_finite()
                    && cn.radius.is_finite()
                    && cn.radius > 0.0,
                "invalid cannon",
            )?;
        }
        self.reward.validate()?;
        for v in &self.variants {
            if let Some(r) = &v.reward {
                r.validate()?;
            }
        }
        check(
            self.variants.iter().all(|v| v.max_steps != Some(0)),
            "variant max_steps must be positive",
        )?;
        check(
            self.gravity.mode.is_empty() || self.gravity.mode == "uniform",
            "fallback gravity.mode must be uniform",
        )?;
        check(
            self.gravity.vector.is_finite() && self.gravity.vector.length() > 0.01,
            "invalid gravity vector",
        )?;
        let variant_ids: HashSet<_> = self.variants.iter().map(|v| v.id.as_str()).collect();
        check(
            variant_ids.len() == self.variants.len(),
            "duplicate variant id",
        )?;
        check(
            self.default_variant.is_empty() || variant_ids.contains(self.default_variant.as_str()),
            "unknown default_variant",
        )?;
        let mut ids = HashSet::new();
        let mut entity = |id: &str, pos: Vec3, variants: &[String]| -> Result<(), String> {
            check(
                !id.is_empty() && ids.insert(id.to_owned()),
                &format!("duplicate/empty entity id: {id}"),
            )?;
            check(pos.is_finite(), &format!("invalid position: {id}"))?;
            for v in variants {
                check(
                    variant_ids.contains(v.as_str()),
                    &format!("{id}: unknown variant {v}"),
                )?;
            }
            Ok(())
        };
        for w in &self.warps {
            entity(&w.id, w.position, &w.variants)?;
        }
        for obj in &self.cannons {
            entity(&obj.id, obj.position, &obj.variants)?;
        }
        for w in &self.water {
            entity(&w.id, Vec3::ZERO, &w.variants)?;
        }
        for p in &self.platforms {
            entity(&p.id, p.position, &p.variants)?;
            check(
                matches!(p.shape.as_str(), "box" | "sphere"),
                "platform shape must be box/sphere",
            )?;
            check(
                p.size.is_finite()
                    && p.size.min_element() > 0.0
                    && p.radius.is_finite()
                    && p.radius > 0.0
                    && p.rotation.is_finite(),
                "invalid platform dimensions",
            )?;
            if let Some(m) = &p.motion {
                check(m.validate(), "invalid motion/path")?;
                check(
                    m.sunshine_rail().is_none()
                        && m.ride_cloud.is_none()
                        && m.sand_block.is_none()
                        && m.sun_part.is_none()
                        && m.fruit_boat.is_none()
                        && m.float_on_sea.is_none()
                        && !m.lava_step
                        && m.ds_thwomp.is_none()
                        && m.ds_clock.is_none()
                        && m.sm64.is_none()
                        && m.sampled_rotation.is_none(),
                    "Source actor motion and sampled rotation require a triangle mesh",
                )?;
                check(
                    matches!(m.kind.as_str(), "rotate" | "ping_pong" | "swing"),
                    "unknown motion kind",
                )?;
                check(
                    m.axis.is_finite()
                        && m.axis.length() > 0.01
                        && m.speed.is_finite()
                        && m.amplitude.is_finite()
                        && m.phase.is_finite(),
                    "invalid motion",
                )?;
            }
        }
        for w in &self.waypoints {
            entity(&w.id, w.position, &w.variants)?;
            check(
                w.radius > 0.0 && w.radius.is_finite() && w.reward.is_finite() && w.yaw.is_finite(),
                "invalid waypoint",
            )?;
            if w.spawn || w.respawn {
                check(
                    w.position.cmpge(self.bounds.min).all()
                        && w.position.cmple(self.bounds.max).all(),
                    "spawn/respawn waypoint outside bounds",
                )?;
            }
        }
        for s in &self.switches {
            entity(&s.id, s.position, &s.variants)?;
            check(
                matches!(s.kind.as_str(), "ground_pound" | "step"),
                "unknown switch kind",
            )?;
            check(
                s.radius > 0.0 && s.radius.is_finite(),
                "invalid switch radius",
            )?;
        }
        for b in &self.breakables {
            entity(&b.id, b.position, &b.variants)?;
            check(
                matches!(b.kind.as_str(), "box" | "crystal"),
                "unknown breakable kind",
            )?;
            check(
                matches!(
                    b.attack.as_str(),
                    "ground_pound"
                        | "stomp"
                        | "spin"
                        | "water"
                        | "turbo"
                        | "dive"
                        | "any"
                        | "wario"
                        | "metal"
                        | "rock"
                        | "fire"
                        | "head_hit"
                ),
                "unknown breakable attack",
            )?;
            check(
                b.break_signal.as_ref().is_none_or(|s| !s.trim().is_empty()),
                "empty break signal",
            )?;
            check(
                b.size.is_finite() && b.size.min_element() > 0.0,
                "invalid breakable dimensions",
            )?;
        }
        for road in &self.gravity_roads {
            entity(&road.id, road.position, &road.variants)?;
            check(
                road.axis.is_finite()
                    && road.axis.length_squared() > 1e-6
                    && [road.length, road.radius, road.unit_scale]
                        .into_iter()
                        .all(|x| x.is_finite() && x > 0.0)
                    && road
                        .disappear_signal
                        .as_ref()
                        .is_none_or(|s| !s.trim().is_empty()),
                "invalid gravity road",
            )?;
        }
        for l in &self.launchers {
            entity(&l.id, l.position, &l.variants)?;
            check(
                l.radius.is_finite()
                    && l.radius > 0.0
                    && l.path.len() >= 2
                    && l.path.iter().all(|p| p.is_finite())
                    && l.flight_seconds.is_finite()
                    && l.flight_seconds > 0.0
                    && l.charge_seconds.is_finite()
                    && l.charge_seconds >= 0.0
                    && l.path
                        .windows(2)
                        .any(|p| p[0].distance_squared(p[1]) > 1e-8),
                "invalid launch star",
            )?;
        }
        for c in &self.collectibles {
            entity(&c.id, c.position, &c.variants)?;
            check(
                crate::avatar::PowerUp::item_allowed(&c.kind, &self.physics_profile)
                    || matches!(
                        c.kind.as_str(),
                        "coin"
                            | "red_coin"
                            | "purple_coin"
                            | "blue_coin"
                            | "one_up"
                            | "life_up"
                            | "cloud_flower"
                            | "yoshi_egg"
                            | "star"
                            | "grand_star"
                            | "finish"
                            | "nozzle_hover"
                            | "nozzle_rocket"
                            | "nozzle_turbo"
                    ),
                "unknown collectible kind",
            )?;
            check(
                c.kind != "cloud_flower" || self.physics_profile == "galaxy",
                "cloud flowers require the galaxy profile",
            )?;
            check(
                c.kind != "yoshi_egg" || (self.physics_profile == "galaxy" && self.yoshi.is_some()),
                "yoshi eggs require galaxy and a yoshi configuration",
            )?;
            check(
                !c.kind.starts_with("nozzle_")
                    || (self.physics_profile == "sunshine" && self.fludd.is_some()),
                "nozzle items require sunshine and a fludd configuration",
            )?;
            check(
                c.respawn_steps == 0
                    || ((c.kind == "cloud_flower"
                        || crate::avatar::PowerUp::item_allowed(&c.kind, &self.physics_profile))
                        && c.spawn.is_none()),
                "respawning power-ups must be directly placed",
            )?;
            check(
                c.radius > 0.0 && c.radius.is_finite(),
                "invalid collectible radius",
            )?;
            if let Some(spawn) = &c.spawn {
                check(spawn.offset.is_finite(), "invalid collectible spawn offset")?;
                check(
                    matches!(spawn.at.as_str(), "authored" | "player" | "source"),
                    "unknown collectible spawn position",
                )?;
                let shares_variants = |source_variants: &[String]| {
                    if self.variants.is_empty() {
                        active(&c.variants, "") && active(source_variants, "")
                    } else {
                        self.variants
                            .iter()
                            .filter(|v| active(&c.variants, &v.id))
                            .all(|v| active(source_variants, &v.id))
                    }
                };
                match spawn.trigger.as_str() {
                    "requirements" => {
                        check(
                            spawn.source.is_none()
                                && matches!(spawn.at.as_str(), "authored" | "player")
                                && spawn.lifetime_steps == 0,
                            "requirements spawn forbids source/lifetime and uses authored/player",
                        )?;
                    }
                    "switch" => {
                        let source = spawn.source.as_deref().unwrap_or("");
                        let switch = self.switches.iter().find(|s| s.id == source);
                        check(
                            switch.is_some_and(|s| shares_variants(&s.variants)),
                            "switch spawn must reference a switch active in every applicable variant",
                        )?;
                        check(
                            matches!(spawn.at.as_str(), "authored" | "source"),
                            "switch spawn uses authored/source position",
                        )?;
                    }
                    "breakable" => {
                        let source = spawn.source.as_deref().unwrap_or("");
                        let breakable = self.breakables.iter().find(|b| b.id == source);
                        check(
                            breakable.is_some_and(|b| shares_variants(&b.variants)),
                            "breakable spawn must reference a breakable active in every applicable variant",
                        )?;
                        check(
                            matches!(spawn.at.as_str(), "authored" | "source")
                                && spawn.lifetime_steps == 0,
                            "breakable spawn uses authored/source and forbids lifetime",
                        )?;
                    }
                    "enemy_defeated" => {
                        let source = spawn.source.as_deref().unwrap_or("");
                        check(
                            self.enemies
                                .iter()
                                .any(|e| e.id == source && shares_variants(&e.variants)),
                            "enemy_defeated needs a named enemy active in every applicable variant",
                        )?;
                        check(
                            matches!(spawn.at.as_str(), "source" | "authored")
                                && spawn.lifetime_steps == 0,
                            "enemy_defeated uses source/authored and forbids lifetime",
                        )?;
                    }
                    _ => return Err("unknown collectible spawn trigger".into()),
                }
            }
        }
        for e in &self.enemies {
            entity(&e.id, e.position, &e.variants)?;
            check(
                matches!(
                    e.kind.as_str(),
                    "goomba"
                        | "thwomp"
                        | "bobomb"
                        | "boss"
                        | "ds_amp"
                        | "ds_thrower"
                        | "ds_flame"
                        | "sm64_bully"
                        | "sm64_bouncing_fireball"
                        | "sms_hamukuri"
                        | "sms_hamukuri_launcher"
                        | "sms_sambo_head"
                        | "sms_tobi_puku_pad"
                        | "sms_tabe_puku"
                        | "sms_hana_sambo"
                ),
                "unknown enemy kind",
            )?;
            check(
                (e.kind == "ds_amp") == e.ds_amp.is_some(),
                "a ds_amp enemy, and no other, needs its ds_amp record",
            )?;
            if let Some(amp) = &e.ds_amp {
                check(
                    self.physics_profile == "mario64_ds"
                        && self.player_physics.is_some_and(|p| p.ds_motion)
                        && (1e-6..=1.0).contains(&amp.unit_scale),
                    "ds_amp requires the mario64_ds profile, ds_motion and a sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "ds_thrower") == e.ds_throw.is_some(),
                "a ds_thrower enemy, and no other, needs its ds_throw record",
            )?;
            if let Some(throw) = &e.ds_throw {
                check(
                    self.physics_profile == "mario64_ds"
                        && self.player_physics.is_some_and(|p| p.ds_motion)
                        && (1e-6..=1.0).contains(&throw.unit_scale),
                    "ds_thrower requires the mario64_ds profile, ds_motion and a sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "ds_flame") == e.ds_flame.is_some(),
                "a ds_flame enemy, and no other, needs its ds_flame record",
            )?;
            if let Some(flame) = &e.ds_flame {
                check(
                    self.physics_profile == "mario64_ds"
                        && (1e-6..=1.0).contains(&flame.unit_scale),
                    "ds_flame requires the mario64_ds profile and a sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "sm64_bully") == e.sm64_bully.is_some(),
                "a sm64_bully enemy, and no other, needs its sm64_bully record",
            )?;
            if let Some(bully) = &e.sm64_bully {
                check(
                    bully.yaw.is_finite() && (1e-6..=1.0).contains(&bully.unit_scale),
                    "sm64_bully requires a finite yaw and sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "sm64_bouncing_fireball") == e.sm64_bouncing_fireball.is_some(),
                "a sm64_bouncing_fireball enemy, and no other, needs its sm64_bouncing_fireball record",
            )?;
            if let Some(fireball) = &e.sm64_bouncing_fireball {
                check(
                    fireball.yaw.is_finite() && (1e-6..=1.0).contains(&fireball.unit_scale),
                    "sm64_bouncing_fireball requires a finite yaw and sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "sms_hamukuri") == e.sms_hamukuri.is_some(),
                "a sms_hamukuri enemy, and no other, needs its sms_hamukuri record",
            )?;
            if let Some(hamu) = &e.sms_hamukuri {
                check(
                    hamu.yaw.is_finite() && (1e-6..=1.0).contains(&hamu.unit_scale),
                    "sms_hamukuri requires a finite yaw and sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "sms_hamukuri_launcher") == e.sms_launcher.is_some(),
                "a sms_hamukuri_launcher enemy, and no other, needs its sms_launcher record",
            )?;
            if let Some(launcher) = &e.sms_launcher {
                check(
                    launcher.rotation.iter().all(|v| v.is_finite())
                        && (1e-6..=1.0).contains(&launcher.unit_scale)
                        && launcher.launch_period > 0
                        && launcher.max_active > 0,
                    "sms_hamukuri_launcher requires finite rotation, unit_scale, launch_period > 0, max_active > 0",
                )?;
            }
            check(
                (e.kind == "sms_sambo_head") == e.sms_sambo_head.is_some(),
                "a sms_sambo_head enemy, and no other, needs its sms_sambo_head record",
            )?;
            if let Some(sambo) = &e.sms_sambo_head {
                check(
                    sambo.yaw.is_finite() && (1e-6..=1.0).contains(&sambo.unit_scale),
                    "sms_sambo_head requires a finite yaw and sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "sms_tobi_puku_pad") == e.sms_tobi_puku_pad.is_some(),
                "a sms_tobi_puku_pad enemy, and no other, needs its sms_tobi_puku_pad record",
            )?;
            if let Some(pad) = &e.sms_tobi_puku_pad {
                check(
                    pad.yaw.is_finite()
                        && (1e-6..=1.0).contains(&pad.unit_scale)
                        && pad.launch_interval > 0,
                    "sms_tobi_puku_pad requires finite yaw, unit_scale, and launch_interval > 0",
                )?;
            }
            check(
                (e.kind == "sms_tabe_puku") == e.sms_tabe_puku.is_some(),
                "a sms_tabe_puku enemy, and no other, needs its sms_tabe_puku record",
            )?;
            if let Some(tabe) = &e.sms_tabe_puku {
                check(
                    tabe.yaw.is_finite() && (1e-6..=1.0).contains(&tabe.unit_scale),
                    "sms_tabe_puku requires finite yaw and sensible unit_scale",
                )?;
            }
            check(
                (e.kind == "sms_hana_sambo") == e.sms_hana_sambo.is_some(),
                "a sms_hana_sambo enemy, and no other, needs its sms_hana_sambo record",
            )?;
            if let Some(hana) = &e.sms_hana_sambo {
                check(
                    hana.yaw.is_finite() && (1e-6..=1.0).contains(&hana.unit_scale),
                    "sms_hana_sambo requires finite yaw and sensible unit_scale",
                )?;
            }
            if let Some(actor) = &e.galaxy_actor {
                check(e.galaxy_ai.is_none(), "galaxy_actor and galaxy_ai conflict")?;
                check(actor.validate(), "invalid galaxy_actor")?;
            }
            if let Some(ai) = &e.galaxy_ai {
                check(
                    crate::sim::actor_ai::known(&ai.behavior),
                    "unknown galaxy_ai behavior",
                )?;
                check(
                    matches!(e.kind.as_str(), "goomba" | "thwomp" | "bobomb" | "boss"),
                    "galaxy_ai conflicts with dedicated enemy physics",
                )?;
                check(
                    ai.speed.is_finite()
                        && ai.speed >= 0.
                        && ai.detect_radius.is_finite()
                        && ai.detect_radius > 0.
                        && ai.turn_rate.is_finite()
                        && ai.turn_rate >= 0.
                        && ai.patrol_radius.is_finite()
                        && ai.patrol_radius >= 0.,
                    "invalid galaxy_ai speed, detection, turn rate or patrol radius",
                )?;
            }
            check(
                e.radius > 0.0
                    && e.radius.is_finite()
                    && e.speed.is_finite()
                    && e.health > 0
                    && e.patrol.iter().all(|p| p.is_finite()),
                "invalid enemy",
            )?;
        }
        for spawner in &self.ds_enemy_spawners {
            entity(&spawner.id, spawner.position, &spawner.variants)?;
            check(
                self.physics_profile == "mario64_ds"
                    && (1e-6..=1.0).contains(&spawner.unit_scale)
                    && spawner.tag_position.is_finite()
                    && spawner.tag_radius.is_finite()
                    && spawner.tag_radius > 0.0
                    && spawner.tag_height.is_finite()
                    && spawner.tag_height > 0.0
                    && spawner.hold_controls > 0,
                "invalid DS enemy switch or spawner",
            )?;
        }
        for a in &self.switch_areas {
            entity(&a.id, a.position, &a.variants)?;
            check(
                !a.signal.is_empty() && a.enable_signal.as_deref() != Some(a.signal.as_str()),
                "switch area needs a signal distinct from its enable_signal",
            )?;
            check(
                matches!(a.mode.as_str(), "hold" | "latch"),
                "switch area mode must be hold/latch",
            )?;
            check(
                a.spin_delay
                    .is_none_or(|delay| a.mode == "latch" && delay.is_finite() && delay > 0.0),
                "a spin switch needs latch mode and a positive finite delay",
            )?;
            check(
                matches!(a.shape.as_str(), "box" | "cylinder" | "sphere")
                    && a.rotation.is_finite()
                    && a.size.is_finite()
                    && a.radius.is_finite(),
                "invalid switch area shape",
            )?;
            check(
                match a.shape.as_str() {
                    "box" => a.size.min_element() > 0.0,
                    "cylinder" => a.radius > 0.0 && a.size.y > 0.0,
                    _ => a.radius > 0.0,
                },
                "invalid switch area dimensions",
            )?;
        }
        for l in &self.signal_logic {
            entity(&l.id, Vec3::ZERO, &l.variants)?;
            check(
                matches!(l.kind.as_str(), "reverse" | "follow" | "timer" | "toggle"),
                "signal logic kind must be reverse/follow/timer/toggle",
            )?;
            check(
                !l.output.is_empty() && !l.input.is_empty() && l.output != l.input,
                "signal logic needs distinct non-empty input/output",
            )?;
            check(
                (l.kind == "timer") == (l.duration > 0.0 && l.kind != "toggle")
                    && l.duration.is_finite()
                    && l.duration >= 0.0
                    && (l.kind == "timer" || l.kind == "toggle" || l.duration == 0.0),
                "timer logic requires a positive duration (toggle accepts an optional one; others none)",
            )?;
            check(
                l.sleep_signal.is_none() || l.kind == "timer",
                "sleep_signal is supported only by timer logic",
            )?;
        }
        let written = |name: &str| {
            self.switch_areas.iter().any(|a| a.signal == name)
                || self.flip_panel_groups.iter().any(|g| g.signal == name)
                || self.signal_logic.iter().any(|l| l.output == name)
                || self
                    .breakables
                    .iter()
                    .any(|b| b.break_signal.as_deref() == Some(name))
        };
        for water in &self.water {
            check(
                water.level_signal.as_deref().is_none_or(written),
                "water level_signal is never written",
            )?;
        }
        for a in &self.switch_areas {
            check(
                a.enable_signal.as_deref().is_none_or(written),
                "switch area enable_signal is never written",
            )?;
        }
        for road in &self.gravity_roads {
            check(
                road.disappear_signal.as_deref().is_none_or(written),
                "gravity road disappear_signal is never written",
            )?;
        }
        // Nodes run in file order on the signals defined so far, so an input must come
        // from a switch area or an earlier node (this also forbids cycles).
        let mut defined: HashSet<&str> = self
            .switch_areas
            .iter()
            .map(|a| a.signal.as_str())
            .chain(self.flip_panel_groups.iter().map(|g| g.signal.as_str()))
            .chain(
                self.breakables
                    .iter()
                    .filter_map(|b| b.break_signal.as_deref()),
            )
            .collect();
        for l in &self.signal_logic {
            check(
                defined.contains(l.input.as_str()) && l.sleep_signal.as_deref().is_none_or(written),
                "signal logic input must be written by a switch area or an earlier node",
            )?;
            defined.insert(l.output.as_str());
        }
        for h in &self.hazards {
            entity(&h.id, h.position, &h.variants)?;
            check(
                matches!(
                    h.kind.as_str(),
                    "lava"
                        | "kill"
                        | "spike"
                        | "fire_bar"
                        | "flame_jet"
                        | "electric_rail"
                        | "lava_prominence"
                        | "lava_prominence_triple"
                ),
                "unknown hazard",
            )?;
            check(
                h.size.is_finite() && h.size.min_element() > 0.0 && h.rotation.is_finite(),
                "invalid hazard",
            )?;
            check(
                (h.kind == "fire_bar") == h.fire_bar.is_some(),
                "fire_bar parameters are required by (and only valid for) kind fire_bar",
            )?;
            check(
                (h.kind == "flame_jet") == h.flame_jet.is_some(),
                "flame_jet parameters are required by (and only valid for) kind flame_jet",
            )?;
            check(
                (h.kind == "electric_rail") == h.electric_rail.is_some(),
                "electric_rail parameters are required only for electric_rail hazards",
            )?;
            check(
                (h.kind == "lava_prominence") == h.lava_prominence.is_some(),
                "lava_prominence parameters are required only for lava_prominence hazards",
            )?;
            check(
                (h.kind == "lava_prominence_triple") == h.lava_prominence_triple.is_some(),
                "lava_prominence_triple parameters are required only for lava_prominence_triple hazards",
            )?;
            if let Some(triple) = &h.lava_prominence_triple {
                check(
                    triple.unit_scale.is_finite()
                        && triple.unit_scale > 0.0
                        && triple.scale_y.is_finite()
                        && triple.scale_y > 0.0
                        && triple.rotate_vel.is_finite(),
                    "invalid lava_prominence_triple parameters",
                )?;
                check(
                    triple.signal.as_deref().is_none_or(written),
                    "lava_prominence_triple signal has no writer",
                )?;
            }
            if let Some(lava) = &h.lava_prominence {
                let length: f32 = lava.path.windows(2).map(|p| p[0].distance(p[1])).sum();
                check(
                    (2..=65536).contains(&lava.path.len())
                        && lava.path.iter().all(|p| p.is_finite())
                        && length.is_finite()
                        && length > 1e-6
                        && lava.unit_scale.is_finite()
                        && lava.unit_scale > 0.0
                        && (length / lava.unit_scale).is_finite()
                        && lava.speed.is_finite()
                        && lava.speed > 0.0
                        && (lava.speed * lava.unit_scale).is_finite()
                        && (300.0 * lava.unit_scale).is_finite()
                        && (300.0 * lava.unit_scale).powi(2).is_finite()
                        && (300.0 / lava.speed).is_finite()
                        && 300.0 / lava.speed < i32::MAX as f32
                        && lava.end_offset.is_finite()
                        && (lava.end_offset * lava.unit_scale).is_finite()
                        && lava.rail_frames.as_ref().is_none_or(|frames| {
                            (1..=65536).contains(&frames.len())
                                && frames.iter().all(|point| point.is_finite())
                        })
                        && [lava.start_direction, lava.end_direction].iter().all(|d| {
                            d.is_none_or(|d| {
                                d.is_finite() && d.length().is_finite() && d.length() > 1e-6
                            })
                        }),
                    "invalid lava_prominence parameters",
                )?;
                check(
                    lava.signal.as_deref().is_none_or(written),
                    "lava_prominence signal has no writer",
                )?;
            }
            if let Some(rail) = &h.electric_rail {
                check(
                    rail.path.len() >= 2
                        && rail.path.iter().chain(&rail.posts).all(|p| p.is_finite())
                        && (1..=8).contains(&rail.layers)
                        && rail.radius.is_finite()
                        && rail.radius > 0.0
                        && rail
                            .up
                            .is_none_or(|up| up.is_finite() && up.length() > 0.01)
                        && rail.gravity_origin.is_none_or(|p| p.is_finite())
                        && !(rail.up.is_some() && rail.gravity_origin.is_some()),
                    "invalid electric_rail parameters",
                )?;
                check(
                    rail.disable_signal.as_deref().is_none_or(written),
                    "electric rail disable signal is never written",
                )?;
            }
            if let Some(j) = &h.flame_jet {
                check(
                    [
                        j.range,
                        j.radius,
                        j.trigger_distance,
                        j.grow_seconds,
                        j.full_seconds,
                        j.shrink_seconds,
                        j.rest_seconds,
                    ]
                    .iter()
                    .all(|v| v.is_finite() && *v >= 0.0)
                        && j.range > 0.0
                        && j.radius > 0.0
                        && j.angular_speed.is_finite()
                        && j.direction.is_finite()
                        && j.direction.length() > 0.01
                        && j.grow_seconds > 0.0
                        && j.full_seconds + j.shrink_seconds + j.rest_seconds > 0.0,
                    "invalid flame_jet parameters",
                )?;
            }
            check(
                h.sleep_signal.is_none() || matches!(h.kind.as_str(), "fire_bar" | "electric_rail"),
                "sleep_signal is supported only by fire_bar and electric_rail hazards",
            )?;
            check(
                h.sleep_signal.as_deref().is_none_or(written),
                "hazard sleep_signal is never written",
            )?;
            if let Some(f) = &h.fire_bar {
                check(
                    f.balls >= 1
                        && f.sticks >= 1
                        && f.angular_speed.is_finite()
                        && f.stick_distance.is_finite()
                        && f.stick_distance >= 0.0
                        && f.ball_spacing.is_finite()
                        && f.ball_spacing > 0.0
                        && f.lift.is_finite()
                        && f.sensor_radius.is_finite()
                        && f.sensor_radius > 0.0
                        && f.phase.is_finite(),
                    "invalid fire_bar parameters",
                )?;
            }
        }
        check(
            self.camera_path
                .iter()
                .all(|point| point.position.is_finite() && point.look.is_normalized()),
            "camera_path needs places and unit vectors",
        )?;
        for f in &self.gravity_fields {
            entity(&f.id, f.center, &f.variants)?;
            check(
                matches!(f.kind.as_str(), "uniform" | "point" | "segment" | "wire"),
                "unknown gravity field",
            )?;
            check(
                f.radius > 0.0
                    && f.radius.is_finite()
                    && f.strength > 0.0
                    && f.strength.is_finite()
                    && f.vector.is_finite(),
                "invalid gravity field",
            )?;
            check(
                f.kind != "uniform" || f.vector.length() > 0.01,
                "uniform field requires vector",
            )?;
            check(
                matches!(f.falloff.as_str(), "constant" | "inverse_square")
                    && f.distance_offset.is_finite()
                    && f.reference_distance.is_finite()
                    && f.reference_distance >= 0.0
                    && matches!(
                        f.distance_mode.as_str(),
                        "constant" | "radial" | "local_x" | "local_y" | "local_z"
                    )
                    && f.path.iter().all(|p| p.is_finite())
                    && (f.kind != "wire" || f.path.len() >= 2),
                "invalid gravity falloff/path",
            )?;
            check(
                matches!(
                    f.region_shape.as_str(),
                    "sphere" | "box" | "cylinder" | "unlimited"
                ) && f.rotation.is_finite()
                    && f.half_extents.is_finite()
                    && f.half_extents.min_element() > 0.0
                    && f.region_center.is_none_or(|p| p.is_finite())
                    && f.end.is_finite(),
                "invalid gravity region",
            )?;
        }
        for f in &self.gravity_fields {
            for signal in [
                &f.require_signal,
                &f.block_signal,
                &f.sleep_signal,
                &f.follow
                    .as_ref()
                    .and_then(|follow| follow.run_signal.clone()),
            ]
            .into_iter()
            .flatten()
            {
                check(written(signal), "gravity field signal is never written")?;
            }
            if let Some(follow) = &f.follow {
                check(
                    follow.motion.validate()
                        && follow.motion.path.len() >= 2
                        && follow.start_seconds.is_finite()
                        && follow.start_seconds >= 0.0,
                    "invalid gravity field follow motion",
                )?;
            }
        }
        for m in &self.meshes {
            entity(&m.id, m.position, &m.variants)?;
            check(m.rotation.is_finite(), "invalid mesh rotation")?;
            for signal in [&m.require_signal, &m.block_signal].into_iter().flatten() {
                check(written(signal), "mesh signal is never written")?;
            }
            check(
                m.motion.is_none() || (m.require_signal.is_none() && m.block_signal.is_none()),
                "mesh signals are supported only on static meshes",
            )?;
            if let Some(a) = &m.assembly {
                check(
                    m.motion.is_none()
                        && m.collapse.is_none()
                        && m.require_signal.is_none()
                        && m.block_signal.is_none(),
                    "an assembly mesh has no motion, collapse or mesh signals",
                )?;
                check(
                    a.home_offset.is_finite()
                        && a.home_rotation.is_none_or(|r| r.is_finite())
                        && a.float_speed.is_finite()
                        && a.float_speed >= 0.0
                        && a.float_unit.is_finite()
                        && a.float_unit >= 0.0
                        && a.float_axis.is_finite()
                        && a.float_axis.length_squared() > 1e-6
                        && a.search_distance.is_finite()
                        && a.search_distance > 0.0
                        && a.step_seconds.is_finite()
                        && a.step_seconds > 0.0
                        && a.timer_seconds.is_none_or(|t| t.is_finite() && t > 0.0),
                    "invalid assembly parameters",
                )?;
                if let Some(signal) = &a.sleep_signal {
                    check(written(signal), "assembly sleep_signal is never written")?;
                }
            }
            check(
                m.surface_velocity.is_finite(),
                "invalid mesh surface velocity",
            )?;
            if let Some(motion) = &m.motion {
                check(motion.validate(), "invalid mesh motion/path")?;
                check(
                    matches!(
                        motion.kind.as_str(),
                        "rotate" | "ping_pong" | "swing" | "seesaw"
                    ) && motion.axis.is_finite()
                        && motion.axis.length() > 0.01
                        && motion.speed.is_finite()
                        && motion.amplitude.is_finite()
                        && motion.phase.is_finite(),
                    "invalid mesh motion",
                )?;
            }
            check(
                m.vertices.iter().all(|v| v.is_finite()),
                "invalid mesh vertex",
            )?;
            check(
                m.triangles
                    .iter()
                    .flatten()
                    .all(|&i| (i as usize) < m.vertices.len()),
                "mesh index out of range",
            )?;
            check(
                m.surfaces.is_empty() || m.surfaces.len() == m.triangles.len(),
                "mesh surfaces must match triangles",
            )?;
        }
        for v in &self.variants {
            check(
                v.time_scale >= 0.0 && v.time_scale.is_finite(),
                "invalid variant time_scale",
            )?;
            if let Some(s) = &v.spawn {
                check(
                    s.position.is_finite() && s.yaw.is_finite(),
                    "invalid variant spawn",
                )?;
            }
            check(
                v.spawn.is_none() || v.spawn_waypoint.is_none(),
                "variant spawn and spawn_waypoint are mutually exclusive",
            )?;
            if let Some(id) = &v.spawn_waypoint {
                check(
                    self.waypoints
                        .iter()
                        .any(|w| &w.id == id && w.spawn && active(&w.variants, &v.id)),
                    "spawn_waypoint must reference an active spawn waypoint",
                )?;
            }
            if let Some(goal) = &v.goal_star {
                check(
                    self.collectibles.iter().any(|c| {
                        &c.id == goal
                            && matches!(c.kind.as_str(), "star" | "grand_star" | "finish")
                            && active(&c.variants, &v.id)
                    }),
                    "goal_star must reference active star",
                )?;
            }
        }
        Ok(())
    }
}
