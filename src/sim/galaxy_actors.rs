//! The enemies of Super Mario Galaxy with the rules of their own code (`Enemy.galaxy_actor`), from
//! the Petari decompilation: `Karon` (a Dry Bones that walks, looks for him, runs after him and
//! falls apart for five seconds) and `HomingKiller` with its launcher (a Bullet Bill that flies out
//! of a cannon, turns after him and bursts). Checked against the game in Dolphin, frame by frame.
use super::{CompiledLevel, State};
use crate::{
    collision::{closest_triangle, Shape},
    level::GalaxyActor,
};
use glam::{Quat, Vec3};

const FRAME: f32 = 1.0 / 60.0;
/// Metres per frame in the game's units per frame.
const UNIT: f32 = 0.01;
/// From units per frame to metres per second.
pub(super) const PER_SECOND: f32 = UNIT / FRAME;
/// The point of his body that blows and stomps are measured from, above his feet; lower in a long
/// jump.
const CENTRE: f32 = 0.6;
const LOW_CENTRE: f32 = 0.4;
/// The upright cylinder around it that a blow must also reach (MarioActor::cylinderHitCheck).
const BODY: f32 = 0.35;
const HALF_HEIGHT: f32 = 0.6;
const SENSOR: f32 = 1.0;
/// Reach of a spin and of a stomp beyond the enemy's own sphere.
const SPIN: f32 = 1.2;
const STOMP: f32 = 0.8;

/// An enemy farther away than this stands still: the game stops the ones it does not draw.
const FAR: f32 = 120.0;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    /// Not there: the launcher counts to the next one.
    Gone,
    Appears,
    Flies,
    Chases,
    Bursts,
    /// Before its signal.
    Stands,
    Waits,
    Walks,
    Turns,
    Rail,
    Looks,
    Runs,
    Recoils,
    Broken,
    Rises,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Actor {
    pub(super) enemy: usize,
    pub(super) mode: Mode,
    pub(super) position: Vec3,
    /// In the game's units per frame.
    pub(super) velocity: Vec3,
    pub(super) front: Vec3,
    up: Vec3,
    /// Frames of this mode, of the flight, and since the flight may turn after him.
    pub(super) frames: u32,
    flown: u32,
    ready: u32,
    /// The floor under a Dry Bones.
    floor: Option<Vec3>,
    target: Vec3,
    back: bool,
    /// Frames that the launcher's signal has been on, and that it has waited since the last shot.
    on: u32,
    waits: Option<u32>,
}
impl Actor {
    fn enters(&mut self, mode: Mode) {
        self.mode = mode;
        self.frames = 0;
    }
    /// Takes over what a running game shows of it (`Batch::set_galaxy_actor`).
    pub(super) fn follow(&mut self, position: Vec3, velocity: Vec3, there: bool) {
        (self.position, self.velocity) = (position, velocity);
        if there && !self.visible() {
            self.enters(Mode::Chases);
        } else if !there {
            self.enters(Mode::Gone);
            self.waits = None;
        }
        if velocity.length() > 1.0 {
            self.front = velocity.normalize();
        }
    }
    pub(super) fn visible(&self) -> bool {
        !matches!(self.mode, Mode::Gone | Mode::Bursts)
    }
}

/// Every enemy of these kinds. After `phase` seconds, whatever the course, those with a rail are
/// anywhere on it: the game stops them while the camera does not see them.
pub(super) fn all(c: &CompiledLevel, phase: f32) -> Vec<Actor> {
    c.enemies
        .iter()
        .filter_map(|&enemy| {
            let spec = &c.level.enemies[enemy];
            let (mode, front, up) = match spec.galaxy_actor.as_ref()? {
                GalaxyActor::Karon { front, waits, .. } => {
                    let mode = if waits.is_some() {
                        Mode::Stands
                    } else {
                        Mode::Waits
                    };
                    (mode, *front, Vec3::Y)
                }
                GalaxyActor::Killer { front, up, .. } => (Mode::Gone, *front, *up),
            };
            let position = match spec.galaxy_actor.as_ref() {
                Some(GalaxyActor::Karon { rail, .. }) if phase > 0.0 && rail.len() > 1 => {
                    let share = (phase * 60.0 * 0.618_034 + enemy as f32 * 0.414_214).fract();
                    let far = share * (rail.len() - 1) as f32;
                    let leg = (far as usize).min(rail.len() - 2);
                    rail[leg].lerp(rail[leg + 1], far - leg as f32)
                }
                _ => spec.position,
            };
            Some(Actor {
                enemy,
                mode,
                position,
                velocity: Vec3::ZERO,
                front,
                up,
                frames: 0,
                flown: 0,
                ready: 0,
                floor: None,
                target: spec.position,
                back: false,
                on: 0,
                waits: None,
            })
        })
        .collect()
}

/// `from` turned towards `to` by at most the angle with this cosine (MR::turnVecToVecCos).
fn turned(from: Vec3, to: Vec3, cos: f32, axis: Vec3) -> Vec3 {
    let dot = from.dot(to).clamp(-1.0, 1.0);
    if dot >= cos {
        return to;
    }
    let around = from.cross(to).try_normalize().unwrap_or(axis);
    (Quat::from_axis_angle(around, cos.clamp(-1.0, 1.0).acos()) * from).normalize_or(from)
}
fn level(v: Vec3, up: Vec3) -> Vec3 {
    v - up * v.dot(up)
}

/// How a Dry Bones moves in a mode: push, pull to the floor, what it keeps, and turn in degrees.
struct Gait(f32, f32, f32, f32);
const STILL: Gait = Gait(0.0, 1.2, 0.8, 0.0);
const FALLS: Gait = Gait(0.0, 2.0, 0.95, 0.0);
const WALK: Gait = Gait(0.12, 1.2, 0.95, 2.0);
const LOOK: Gait = Gait(0.0, 1.2, 0.95, 2.0);
const RUN: Gait = Gait(0.25, 1.2, 0.95, 2.0);
const RECOIL: Gait = Gait(0.0, 1.2, 0.8, 5.0);
const RECOIL_AIR: Gait = Gait(0.0, 2.0, 0.95, 5.0);

const KARON_RADIUS: f32 = 0.9;
const KARON_BODY: f32 = 0.7;
/// Frames of its animations.
const LOOK_FRAMES: u32 = 46;
const RECOIL_FRAMES: u32 = 60;
const RISE_FRAMES: u32 = 90;
const BROKEN_FRAMES: u32 = 300;

impl State {
    fn body_centre(&self) -> Vec3 {
        let height = if self.long_jump { LOW_CENTRE } else { CENTRE };
        self.position + self.up * (height - self.body_radius())
    }
    /// Whether a sphere touches his body and the cylinder around it, which is one frame ahead.
    fn blow_reaches(&self, point: Vec3, radius: f32) -> bool {
        let offset = point - self.body_centre();
        let ahead = offset - self.velocity * FRAME;
        let axial = ahead.dot(self.up);
        offset.length() < radius + SENSOR
            && (ahead - self.up * axial).length() < radius + BODY
            && axial.abs() < radius + HALF_HEIGHT
    }

    /// One frame of every enemy, then what they and he do to each other.
    #[inline(never)]
    pub(super) fn step_galaxy_actors(&mut self, c: &CompiledLevel, jump_held: bool) {
        self.blow_presses(c);
        for k in 0..self.galaxy_actors.len() {
            let mut actor = self.galaxy_actors[k];
            match c.level.enemies[actor.enemy].galaxy_actor.as_ref() {
                Some(GalaxyActor::Karon {
                    rail, rail_loop, ..
                }) => {
                    let signal = c.actor_signals[actor.enemy];
                    let called = signal.is_none_or(|s| self.signals[s]);
                    if actor.position.distance(self.position) < FAR {
                        self.karon_moves(c, &mut actor, rail, *rail_loop, called);
                        self.karon_meets(c, &mut actor, jump_held);
                    }
                }
                Some(spec @ GalaxyActor::Killer { .. }) => {
                    self.killer_moves(c, &mut actor, spec);
                }
                None => {}
            }
            self.galaxy_actors[k] = actor;
        }
    }

    fn killer_moves(&mut self, c: &CompiledLevel, actor: &mut Actor, spec: &GalaxyActor) {
        const RISE: f32 = 2.0;
        const RISE_FRAMES: u32 = 20;
        const APPEAR_FRAMES: u32 = 72;
        const BURST_FRAMES: u32 = 83;
        const SPEED: f32 = 12.0;
        const LOST: f32 = 30.0;
        const WAIT_FRAMES: u32 = 180;
        const FLIGHT_FRAMES: u32 = 600;
        const BLIND_FRAMES: u32 = 35;
        const RADIUS: f32 = 0.7;
        const BACK: f32 = 0.1;
        const ABOVE: f32 = 2.0;
        const LOW: f32 = 1.5;
        const LEVELS: f32 = 0.9995;
        /// From the switch to the launcher and from there to the shot.
        const SWITCH_FRAMES: u32 = 4;
        let GalaxyActor::Killer {
            front: base,
            start_distance,
            turn,
            straight,
            wide,
            magnum,
            scale,
            ..
        } = *spec
        else {
            return;
        };
        let home = c.level.enemies[actor.enemy].position;
        // Its launcher (HomingKillerLauncher).
        let on = c.actor_signals[actor.enemy].is_none_or(|s| self.signals[s]);
        actor.on = if on { actor.on.saturating_add(1) } else { 0 };
        let shoots = if actor.on < SWITCH_FRAMES {
            actor.waits = None;
            false
        } else if actor.on == SWITCH_FRAMES {
            actor.waits = (actor.mode == Mode::Gone).then_some(0);
            actor.mode == Mode::Gone
        } else if actor.mode != Mode::Gone {
            actor.waits = None;
            false
        } else {
            let waited = actor.waits.map_or(0, |waited| waited + 1);
            actor.waits = Some(waited);
            waited > WAIT_FRAMES
        };
        if shoots {
            actor.position = home;
            actor.velocity = Vec3::ZERO;
            actor.flown = 0;
            actor.ready = 0;
            actor.waits = None;
            actor.enters(Mode::Appears);
        }
        if !matches!(
            actor.mode,
            Mode::Appears | Mode::Bursts | Mode::Flies | Mode::Chases
        ) {
            return;
        }
        let up = (-self.gravity_here(c, actor.position)).normalize_or(actor.up);
        let free = straight || wide || magnum;
        let base = if free {
            base
        } else {
            level(base, (-self.gravity_here(c, home)).normalize_or(up)).normalize_or(base)
        };
        if shoots {
            actor.front = base;
        }
        match actor.mode {
            Mode::Appears => {
                let step = actor.frames.min(RISE_FRAMES) as f32 / RISE_FRAMES as f32;
                actor.position = home + base * (RISE * step);
                actor.frames += 1;
                if actor.frames >= APPEAR_FRAMES {
                    actor.enters(Mode::Flies);
                }
                return;
            }
            Mode::Bursts => {
                actor.frames += 1;
                if actor.frames >= BURST_FRAMES {
                    actor.enters(Mode::Gone);
                }
                return;
            }
            Mode::Flies | Mode::Chases => {}
            _ => return,
        }
        let bound = actor.ready >= BLIND_FRAMES;
        let feet = self.position - self.up * self.body_radius();
        if bound && self.touches_solid(c, actor.position, RADIUS * scale) {
            actor.velocity = Vec3::ZERO;
            return actor.enters(Mode::Bursts);
        }
        if actor.mode == Mode::Flies {
            actor.flown += 1;
            if actor.flown > FLIGHT_FRAMES {
                actor.velocity = Vec3::ZERO;
                return actor.enters(Mode::Bursts);
            }
            if !free {
                let ahead = level(actor.front, up).normalize_or(actor.front);
                actor.front = turned(actor.front, ahead, LEVELS, up);
            }
        } else {
            if feet.distance(actor.position) > LOST {
                actor.velocity = Vec3::ZERO;
                return actor.enters(Mode::Bursts);
            }
            let aim = feet + self.up * ABOVE - actor.position;
            let mut aim = aim.normalize_or(actor.front);
            if self.ray_distance(c, actor.position, -up, LOW) < LOW {
                let above = level(actor.up, actor.front).normalize_or(up);
                aim = level(aim, above).normalize_or(aim);
            }
            actor.front = turned(actor.front, aim, turn, up);
        }
        actor.frames += 1;
        actor.velocity = actor.front * SPEED;
        actor.position += actor.velocity * UNIT;
        if !free || actor.mode == Mode::Chases {
            actor.up = up;
        }
        if actor.mode == Mode::Flies {
            actor.ready += 1;
            let to = feet - actor.position;
            // Half of the whole angle, or all of it.
            let sees = wide || to.dot(actor.front) > 0.0;
            if actor.ready >= BLIND_FRAMES
                && !straight
                && !magnum
                && to.length() < start_distance
                && sees
            {
                actor.enters(Mode::Chases);
            }
        }
        let body = actor.position - actor.front * (BACK * scale);
        if self.blow_reaches(body, RADIUS * scale) && self.sees_him(c, body) {
            if let Some(rule) = self.blow_rule(c) {
                if self.blow_throws(rule, self.body_centre() - body) {
                    actor.velocity = Vec3::ZERO;
                    actor.enters(Mode::Bursts);
                }
            }
        }
    }
    fn blow_rule(&self, c: &CompiledLevel) -> Option<crate::level::GalaxyBlow> {
        c.character_physics[self.avatar.character as usize].galaxy_blow
    }
    fn sees_him(&self, c: &CompiledLevel, from: Vec3) -> bool {
        let to = self.body_centre() - from;
        let far = to.length();
        self.ray_distance(c, from, to, far) >= far
    }
    /// Whether the front of a wall or a floor lies within `radius` of a point.
    fn touches_solid(&self, c: &CompiledLevel, point: Vec3, radius: f32) -> bool {
        self.sphere_push(c, point, radius).is_some()
    }
    /// How far the nearest solid pushes a sphere out, and its normal.
    fn sphere_push(&self, c: &CompiledLevel, point: Vec3, radius: f32) -> Option<(Vec3, f32)> {
        let mut nearest: Option<(Vec3, f32)> = None;
        self.near_shapes(c, point, radius, |shape, o, (rotation, scale, _)| {
            let (offset, normal) = match shape {
                Shape::Triangle { vertices, .. } => {
                    let [a, b, c] = vertices.map(|v| v * scale);
                    let point = o * scale;
                    let normal = (b - a).cross(c - a).normalize_or_zero();
                    (point - closest_triangle(point, a, b, c), normal)
                }
                Shape::Box {
                    center,
                    half,
                    rotation: turn,
                } => {
                    let local = turn.conjugate() * (o - *center);
                    let offset = local - local.clamp(-*half, *half);
                    let offset = *turn * offset;
                    (offset, offset.normalize_or_zero())
                }
                Shape::Sphere { .. } => return,
            };
            let distance = offset.length();
            let front = offset.dot(normal) > 0.0;
            if front && distance < radius && nearest.is_none_or(|(_, d)| radius - distance > d) {
                nearest = Some((rotation * (offset / distance), radius - distance));
            }
        });
        nearest
    }

    fn karon_moves(
        &mut self,
        c: &CompiledLevel,
        actor: &mut Actor,
        rail: &[Vec3],
        rail_loop: bool,
        called: bool,
    ) {
        const NOTICE: f32 = 7.0;
        const LOSE: f32 = 12.0;
        const WAIT_FRAMES: u32 = 120;
        const WALK_FRAMES: u32 = 180;
        const TERRITORY: f32 = 5.0;
        const REACHED: f32 = 0.4;
        const HOP: f32 = 10.0;
        const RAIL_CURVE: f32 = 6.0;
        /// Sideways of 80 degrees.
        const SEES: f32 = 0.173_648_2;
        let up = (-self.gravity_here(c, actor.position)).normalize_or(actor.up);
        actor.up = up;
        let feet = self.position - self.up * self.body_radius();
        let to = feet - actor.position;
        let far = to.length();
        let faces = to.normalize_or_zero().dot(actor.front) >= SEES;
        let notices = far < NOTICE && faces;
        let grounded = actor.floor.is_some();
        let step = actor.frames;
        actor.frames += 1;
        let (gait, way) = match actor.mode {
            Mode::Walks | Mode::Turns => (
                if actor.mode == Mode::Walks {
                    WALK
                } else {
                    LOOK
                },
                actor.target - actor.position,
            ),
            Mode::Rail => {
                let way = Self::rail_way(actor, rail, rail_loop, RAIL_CURVE);
                (WALK, way)
            }
            Mode::Looks => (LOOK, to),
            Mode::Runs => {
                if step == 0 {
                    actor.velocity += up * HOP;
                }
                (RUN, to)
            }
            Mode::Recoils if grounded => (RECOIL, to),
            Mode::Recoils => (RECOIL_AIR, to),
            Mode::Waits if !grounded => (FALLS, to),
            _ => (STILL, to),
        };
        let Gait(push, pull, keep, turn) = gait;
        let floor = actor.floor.unwrap_or(up);
        if turn > 0.0 {
            if let Some(way) = level(way, up).try_normalize() {
                actor.front = turned(actor.front, way, turn.to_radians().cos(), up);
            }
        }
        actor.front = level(actor.front, floor).normalize_or(actor.front);
        actor.velocity = (actor.velocity + actor.front * push) * keep;
        if let Some(floor) = actor.floor {
            actor.velocity -= floor * actor.velocity.dot(floor).min(0.0);
        }
        actor.velocity -= floor * pull;
        actor.position += actor.velocity * UNIT;
        actor.floor = None;
        // The binder: a sphere around its body.
        for _ in 0..3 {
            let centre = actor.position + up * KARON_BODY;
            let Some((normal, depth)) = self.sphere_push(c, centre, KARON_BODY) else {
                break;
            };
            actor.position += normal * depth;
            if normal.dot(up) > 0.5 {
                actor.floor = Some(normal);
            } else {
                actor.velocity -= normal * actor.velocity.dot(normal).min(0.0);
            }
        }
        let next = match actor.mode {
            Mode::Stands => called.then_some(Mode::Waits),
            Mode::Waits if notices => Some(Mode::Looks),
            Mode::Waits if step >= WAIT_FRAMES => Some(if rail.len() > 1 {
                Mode::Rail
            } else {
                self.karon_target(c, actor, TERRITORY);
                Mode::Walks
            }),
            Mode::Walks => {
                let left = level(actor.target - actor.position, up).length();
                if step >= WALK_FRAMES || left < REACHED {
                    Some(Mode::Waits)
                } else if self.karon_falls(c, actor, actor.velocity) {
                    self.karon_target(c, actor, TERRITORY);
                    Some(Mode::Turns)
                } else {
                    notices.then_some(Mode::Looks)
                }
            }
            Mode::Turns if notices => Some(Mode::Runs),
            Mode::Turns if step >= 10 => {
                let way = level(actor.target - actor.position, up).normalize_or_zero();
                let there = way.dot(level(actor.front, up).normalize_or_zero());
                if there < 4f32.to_radians().cos() {
                    None
                } else if self.karon_falls(c, actor, actor.front) {
                    self.karon_target(c, actor, TERRITORY);
                    Some(Mode::Turns)
                } else {
                    Some(Mode::Walks)
                }
            }
            Mode::Rail => notices.then_some(Mode::Looks),
            Mode::Looks => (step >= LOOK_FRAMES).then_some(Mode::Runs),
            Mode::Runs => (far > LOSE || !faces).then_some(Mode::Waits),
            Mode::Recoils => {
                (actor.floor.is_some() && step >= RECOIL_FRAMES).then_some(Mode::Waits)
            }
            Mode::Broken => (step >= BROKEN_FRAMES).then_some(Mode::Rises),
            Mode::Rises => (step >= RISE_FRAMES).then_some(Mode::Waits),
            _ => None,
        };
        if let Some(mode) = next {
            actor.enters(mode);
        }
    }
    /// A new place to walk to (TerritoryMover::decideNextTargetPos).
    fn karon_target(&mut self, c: &CompiledLevel, actor: &mut Actor, radius: f32) {
        let mut draw = || self.ds_rng.next() as f32 / u32::MAX as f32 * 2.0 - 1.0;
        let way = level(Vec3::new(draw(), draw(), draw()), actor.up);
        actor.target = c.level.enemies[actor.enemy].position + way.normalize_or_zero() * radius;
    }
    /// Whether its next steps lead off the floor (MR::isFallOrDangerNextMove).
    fn karon_falls(&self, c: &CompiledLevel, actor: &Actor, way: Vec3) -> bool {
        const AHEAD: f32 = 1.5;
        const FROM: f32 = 1.4;
        const DEEP: f32 = 1.5;
        let Some(way) = level(way, actor.up).try_normalize() else {
            return false;
        };
        let from = actor.position + way * AHEAD + actor.up * FROM;
        self.ray_distance(c, from, -actor.up, FROM + DEEP) >= FROM + DEEP
    }
    /// The way along its rail (MR::calcMovingDirectionAlongRail); it turns back at the ends.
    fn rail_way(actor: &mut Actor, rail: &[Vec3], rail_loop: bool, curve: f32) -> Vec3 {
        let mut nearest = f32::INFINITY;
        let (mut point, mut way, mut at_end) = (actor.position, actor.front, false);
        let last = rail.len().saturating_sub(2);
        for (i, leg) in rail.windows(2).enumerate() {
            let along = leg[1] - leg[0];
            let t = (actor.position - leg[0]).dot(along) / along.length_squared().max(1e-9);
            let on = leg[0] + along * t.clamp(0.0, 1.0);
            let distance = on.distance_squared(actor.position);
            if distance < nearest {
                nearest = distance;
                point = on;
                way = along.normalize_or_zero();
                at_end = if actor.back {
                    i == 0 && t <= 0.0
                } else {
                    i == last && t >= 1.0
                };
            }
        }
        if at_end && !rail_loop {
            actor.back = !actor.back;
        }
        if actor.back {
            way = -way;
        }
        let up = actor.up;
        level(point - actor.position, up) / curve + level(way, up)
    }

    /// What a Dry Bones and Mario do to each other in one frame.
    fn karon_meets(&mut self, c: &CompiledLevel, actor: &mut Actor, jump_held: bool) {
        let Some(rule) = self.blow_rule(c) else {
            return;
        };
        if matches!(actor.mode, Mode::Broken | Mode::Rises) {
            return;
        }
        let up = self.up;
        let sensor = actor.position + actor.up * KARON_RADIUS;
        let centre = self.body_centre();
        let offset = centre - sensor;
        let distance = offset.length();
        let hurt = self.galaxy_blow.is_some_and(|b| b.holds());
        let falls = -self.velocity.dot(up) * FRAME;
        if !hurt && self.galaxy_wall_spins() && distance < KARON_RADIUS + SPIN {
            self.blow_hits(rule);
            return actor.enters(Mode::Broken);
        }
        let pounds = self.ground_pound && !self.grounded;
        if pounds && distance < KARON_RADIUS + STOMP + falls {
            return actor.enters(Mode::Broken);
        }
        let feet = self.position - up * self.body_radius();
        let over = (feet - sensor).dot(up) >= 0.0;
        let wide = level(offset + self.velocity * FRAME, up).length() < KARON_RADIUS + BODY;
        let near = distance < KARON_RADIUS + STOMP + 1.5 * falls;
        let stomps = !hurt && !self.grounded && !self.ground_pound && falls > 0.0;
        if stomps && over && wide && near {
            self.blow_stomps(rule, jump_held);
            return actor.enters(Mode::Broken);
        }
        if distance >= KARON_RADIUS + SENSOR || !self.grounded || self.ground_pound {
            return;
        }
        if offset.normalize_or_zero().dot(actor.up) > 0.25 {
            self.blow_stomps(rule, jump_held);
            return actor.enters(Mode::Broken);
        }
        let strikes = !matches!(actor.mode, Mode::Recoils | Mode::Stands);
        if strikes && self.blow_reaches(sensor, KARON_RADIUS) && self.blow_slides(rule, offset) {
            let away = level(-offset, actor.up).normalize_or_zero();
            actor.velocity += away * 10.0 + actor.up * 20.0;
            actor.enters(Mode::Recoils);
        }
    }
}
