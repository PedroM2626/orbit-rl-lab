//! How Super Mario Sunshine's Mario meets the simulator: the searches of `Map/MapCollisionManager` over the level's
//! triangles, and the hand-over between the simulator's state and `sun_motion`.
//!
//! The game updates him four times in a frame of a thirtieth of a second, which is once in each of the simulator's
//! substeps. The buttons he presses count in the first of the four alone.
use super::ds_drive::Drive;
use super::n64_motion::{atan2s, coss, sins};
use super::sun_goop::Stamp;
use super::sun_motion::yoshi::Yoshi;
use super::sun_motion::{
    self, Gun, Harm, Mario, Nozzle, Pad, Plane, Pole, Walls, World, HP_MAX, NO_FLOOR, NO_ROOF,
};
use super::sun_part::Weight;
use super::{CompiledLevel, State, Support, DT, SUBSTEPS, SUN_UNIT, WALL_CONTACT_GRACE};
use crate::collision::{Shape, SurfaceProps};
use crate::level::{GoopKind, PlayerPhysics, SunPart};
use glam::{Quat, Vec3};

/// Game units in a metre.
const UNITS: f32 = 100.0;
/// The kind of surface only Mario goes through.
const MARIO_THROUGH: u16 = 0x0400;
/// How far below a floor, and above a ceiling, the point may be that finds it.
const SLACK: f32 = 78.0;
/// A cast turns up what lies this near, in units.
const MARGIN: f32 = 3.0;
/// The walls a search keeps before it takes them in the game's order.
const WALLS: usize = 16;
/// How far from his axis something hurts or notices him (`mDamageRadius`), in units.
const HURT_RADIUS: f32 = 42.0;

/// Undoes the rounding of metres. Things stand on whole units and move by quarters, and he touches a ceiling or a wall
/// that is exactly as far as he is tall or wide.
fn clean(at: Vec3) -> Vec3 {
    let whole = (at * 4.0).round() / 4.0;
    Vec3::select((at - whole).abs().cmplt(Vec3::splat(0.004)), whole, at)
}

fn turn(radians: f32) -> i16 {
    (radians / std::f32::consts::PI * 32768.0) as i32 as i16
}

/// One triangle as the game holds it: `TBGCheckData`. `rank` is its place among the others of its height.
struct Triangle {
    corners: [Vec3; 3],
    plane: Plane,
    low: f32,
    high: f32,
    rank: (usize, u16),
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Ground,
    Roof,
    Wall,
}

impl Triangle {
    /// `TBGCheckData::setVertex`.
    fn new(corners: [Vec3; 3], props: &SurfaceProps, object: Option<Support>) -> Option<Self> {
        let [a, b, c] = corners;
        let normal = (b - a).cross(c - b);
        let size = normal.length();
        if size <= 0.0 {
            return None;
        }
        let normal = normal / size;
        Some(Self {
            corners,
            plane: Plane {
                normal,
                offset: -normal.dot(a),
                kind: props.n64_kind,
                data: props.n64_force,
                object,
                legal: true,
            },
            low: a.y.min(b.y).min(c.y),
            high: a.y.max(b.y).max(c.y),
            rank: (object.map_or(0, object_rank), props.ds_order),
        })
    }

    /// `TMapCollisionBase::getGridArea` and the list it goes to.
    fn kind(&self) -> Kind {
        let rise = self.plane.normal.y;
        if self.plane.kind == 0x0801 || rise > 0.2 {
            Kind::Ground
        } else if rise < -0.2 {
            Kind::Roof
        } else {
            Kind::Wall
        }
    }

    /// Whether (x, z) is over or under it. A roof is wound the other way.
    fn spans(&self, x: f32, z: f32, floor: bool) -> bool {
        let [a, b, c] = self.corners;
        [(a, b), (b, c), (c, a)].into_iter().all(|(p, q)| {
            let side = (p.z - z) * (q.x - p.x) - (p.x - x) * (q.z - p.z);
            if floor {
                side >= -1.0
            } else {
                side <= 1.0
            }
        })
    }

    fn height(&self, x: f32, z: f32) -> f32 {
        let Plane { normal, offset, .. } = self.plane;
        -(x * normal.x + normal.z * z + offset) / normal.y
    }

    /// The part of `checkWallList` that keeps `at` between the wall's edges.
    fn faces(&self, at: Vec3) -> bool {
        let normal = self.plane.normal;
        let along_x = normal.x.abs() > 0.707;
        let across = |p: Vec3| if along_x { -p.z } else { p.x };
        let out = if along_x { normal.x } else { normal.z } > 0.0;
        let [a, b, c] = self.corners;
        [(a, b), (b, c), (c, a)].into_iter().all(|(p, q)| {
            let side =
                (p.y - at.y) * (across(q) - across(p)) - (across(p) - across(at)) * (q.y - p.y);
            if out {
                side <= 1.0
            } else {
                side >= -1.0
            }
        })
    }
}

fn nozzle(name: &str) -> Nozzle {
    match name {
        "hover" => Nozzle::Hover,
        "rocket" => Nozzle::Rocket,
        "turbo" => Nozzle::Turbo,
        _ => Nozzle::Spray,
    }
}

fn nozzle_name(nozzle: Nozzle) -> &'static str {
    match nozzle {
        Nozzle::Hover => "hover",
        Nozzle::Rocket => "rocket",
        Nozzle::Turbo => "turbo",
        Nozzle::Spray => "spray",
    }
}

fn object_rank(object: Support) -> usize {
    1 + match object {
        Support::Platform(i) => i,
        Support::Mesh(i) | Support::Collapse(i) => i,
    }
}

/// The level as the game's searches see it.
struct Course<'a> {
    state: &'a State,
    c: &'a CompiledLevel,
}

impl Course<'_> {
    /// Every triangle near the line from `at` over `along`, in units.
    fn each(&self, at: Vec3, along: Vec3, reach: f32, mut test: impl FnMut(&Triangle)) {
        let mut last: Option<(usize, (Vec3, Quat))> = None;
        self.state.cast_shapes(
            self.c,
            at / UNITS,
            along / UNITS,
            (reach + MARGIN) / UNITS,
            |shape, _, _, (_, _, support)| {
                let Shape::Triangle {
                    vertices, props, ..
                } = shape
                else {
                    return;
                };
                if self.state.ability_passes_surface(*props) {
                    return;
                }
                // The disc's corners are floats a hundred times the level's.
                let corner = |v: Vec3| (v * UNITS * 256.0).round() / 256.0;
                let corners = match support {
                    Some(Support::Mesh(j)) => {
                        let (place, rotation) = match last {
                            Some((k, pose)) if k == j => pose,
                            _ => {
                                let pose = self.state.mesh_pose(self.c, j);
                                last = Some((j, pose));
                                pose
                            }
                        };
                        let scale = self.state.mesh_scale(self.c, j);
                        vertices.map(|v| clean((place + rotation * (v * scale)) * UNITS))
                    }
                    _ => vertices.map(corner),
                };
                let object = support.filter(|support| matches!(support, Support::Mesh(_)));
                if let Some(mut triangle) = Triangle::new(corners, props, object) {
                    if let Some(Support::Mesh(j)) = object {
                        if self.state.mesh_dyn[j].ride_cloud.through {
                            triangle.plane.kind = MARIO_THROUGH;
                        }
                    }
                    test(&triangle);
                }
            },
        );
    }

    /// `checkGroundList` and `checkRoofList`, over the map and over the objects. The list runs from the highest
    /// lowest corner to the lowest, a roof's from the lowest highest corner to the highest, and the first that fits
    /// is taken.
    fn level(&self, at: Vec3, floor: bool, reach: f32) -> [Option<(f32, f32, Triangle)>; 2] {
        let sign = if floor { 1.0 } else { -1.0 };
        let kind = if floor { Kind::Ground } else { Kind::Roof };
        let from = at + Vec3::Y * SLACK * sign;
        let mut found = [None, None];
        self.each(from, Vec3::Y * -(sign * reach), 0.0, |triangle| {
            if triangle.kind() != kind || !triangle.spans(at.x, at.z, floor) {
                return;
            }
            let (first, then) = if floor {
                (triangle.low, triangle.high)
            } else {
                (-triangle.high, -triangle.low)
            };
            // Only a floor's list leaves out what is wholly past the point.
            if floor && first > at.y {
                return;
            }
            let height = triangle.height(at.x, at.z);
            if (at.y - (height - SLACK * sign)) * sign < 0.0 {
                return;
            }
            let best: &mut Option<(f32, f32, Triangle)> =
                &mut found[usize::from(triangle.plane.object.is_some())];
            let better = best.as_ref().is_none_or(|(_, sorted, held)| {
                let after = if floor { held.high } else { -held.low };
                first > *sorted
                    || first == *sorted
                        && (then > after || then == after && triangle.rank < held.rank)
            });
            if better {
                let kept = Triangle {
                    corners: triangle.corners,
                    ..*triangle
                };
                *best = Some((height, first, kept));
            }
        });
        found
    }

    /// `level` near the point first. What is further cannot come before what was found if that begins nearby.
    fn nearest(&self, at: Vec3, floor: bool) -> Option<(f32, Plane)> {
        const NEAR: f32 = 400.0;
        let sign = if floor { 1.0 } else { -1.0 };
        let near = self.level(at, floor, NEAR + SLACK);
        let settled = near.iter().any(Option::is_some)
            && near
                .iter()
                .flatten()
                .all(|(_, first, _)| *first >= at.y * sign - NEAR);
        let [still, moving] = if settled {
            near
        } else {
            let far = if floor { at.y - NO_FLOOR } else { 60_000.0 };
            self.level(at, floor, far.max(0.0) + SLACK)
        };
        let best = match (still, moving) {
            (Some(still), Some(moving)) if (moving.0 - still.0) * sign > 0.0 => Some(moving),
            (still, moving) => still.or(moving),
        };
        best.map(|(height, _, triangle)| (height, triangle.plane))
    }

    fn pose(&self, object: Support) -> (Vec3, Quat) {
        match object {
            Support::Mesh(j) => self.state.mesh_pose(self.c, j),
            _ => (Vec3::ZERO, Quat::IDENTITY),
        }
    }

    /// `getRidingMtx`: he collides with an object where it was last drawn, and rides most of them where they are now.
    fn ride_pose(&self, object: Support) -> (Vec3, Quat, Vec3) {
        let (mut place, mut rotation) = self.pose(object);
        let mut scale = Vec3::ONE;
        if let Support::Mesh(j) = object {
            if self.c.is_leaf(j) {
                // He rides on the tree, which stands still, and not on its leaf.
                return (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE);
            }
            let mesh = &self.c.level.meshes[self.c.moving_meshes[j].mesh];
            let now = &self.state.mesh_dyn[j];
            if let Some(motion) = &mesh.motion {
                if let Some(rail) = &motion.normal_lift {
                    place = now.normal_lift.position;
                    if rail.spline {
                        rotation = now.normal_lift.collision_rotation;
                    }
                } else if motion.ride_cloud.is_some() {
                    (place, rotation) = (now.ride_cloud.position, now.ride_cloud.rotation);
                } else if motion.sand_block.is_some() {
                    scale = self.state.mesh_scale(self.c, j);
                }
            }
        }
        (place, rotation, scale)
    }
}

impl World for Course<'_> {
    fn any_ground(&self, at: Vec3) -> (f32, Plane) {
        self.nearest(at, true)
            .unwrap_or((NO_FLOOR, Plane::illegal()))
    }

    fn roof(&self, at: Vec3) -> (f32, Plane) {
        self.nearest(at, false)
            .unwrap_or((NO_ROOF, Plane::illegal()))
    }

    fn walls(&self, at: Vec3, radius: f32, most: usize) -> Walls {
        // Walls push one after the other, and each looks at where the last one left the point.
        let mut near: [Option<Triangle>; WALLS] = Default::default();
        let mut count = 0;
        self.each(at, Vec3::ZERO, 2.0 * radius, |triangle| {
            if count == WALLS
                || triangle.kind() != Kind::Wall
                || triangle.low > at.y
                || triangle.high < at.y
            {
                return;
            }
            let apart = triangle.plane.normal.dot(at) + triangle.plane.offset;
            if apart.abs() > 3.0 * radius {
                return;
            }
            // What moves comes before the map, and then the walls that reach highest.
            let before = |held: &Triangle| {
                let moves = triangle.plane.object.is_some();
                let held_moves = held.plane.object.is_some();
                if moves != held_moves {
                    return moves;
                }
                (triangle.high, -triangle.low) > (held.high, -held.low)
                    || (triangle.high, triangle.low) == (held.high, held.low)
                        && triangle.rank < held.rank
            };
            let place = near[..count]
                .iter()
                .position(|held| held.as_ref().is_some_and(before))
                .unwrap_or(count);
            near[place..=count].rotate_right(1);
            near[place] = Some(Triangle {
                corners: triangle.corners,
                ..*triangle
            });
            count += 1;
        });
        let mut walls = Walls {
            at,
            ..Walls::default()
        };
        for wall in near[..count].iter().flatten() {
            let apart = wall.plane.normal.dot(walls.at) + wall.plane.offset;
            if apart < -radius || apart > radius || !wall.faces(walls.at) {
                continue;
            }
            walls.at.x += wall.plane.normal.x * (radius - apart);
            walls.at.z += wall.plane.normal.z * (radius - apart);
            walls.found[walls.count] = wall.plane;
            walls.count += 1;
            if walls.count == most.min(4) {
                break;
            }
        }
        walls
    }

    fn water(&self, at: Vec3) -> Option<f32> {
        let surface = self.c.water_under(at / UNITS, &self.state.signals)? * UNITS;
        (surface >= self.any_ground(at).0).then_some(surface)
    }

    fn has_harm(&self) -> bool {
        self.c.sunshine_harm
    }

    fn pole(&self, feet: Vec3, [wide, tall]: [f32; 2]) -> Option<Pole> {
        self.c.poles.iter().find_map(|&index| {
            let pole = &self.c.level.poles[index];
            let foot = pole.position * UNITS;
            let height = pole.height * UNITS;
            let radius = pole.radius * UNITS;
            let apart = (feet.x - foot.x).hypot(feet.z - foot.z);
            (apart < wide + radius && feet.y <= foot.y + height && feet.y + tall >= foot.y)
                .then_some(Pole {
                    index,
                    foot,
                    height,
                    radius,
                })
        })
    }

    fn wire(&self, at: Vec3) -> Option<[Vec3; 2]> {
        let at = at / UNITS;
        let wires = self.c.wires.iter().map(|&index| &self.c.level.wires[index]);
        let wire = wires.into_iter().find(|wire| wire.holds(at))?;
        Some(wire.ends().map(|end| end * UNITS))
    }

    fn turns(&self, object: Support) -> bool {
        let Support::Mesh(j) = object else {
            return false;
        };
        let motion = self.c.level.meshes[self.c.moving_meshes[j].mesh]
            .motion
            .as_ref();
        let part = motion.and_then(|motion| motion.sun_part.as_ref());
        matches!(part, Some(SunPart::Panel { .. } | SunPart::Hatch { .. }))
    }

    fn goop(&self, at: Vec3) -> Option<GoopKind> {
        self.c.goops.kind(at)
    }

    fn goopy(&self, at: Vec3) -> bool {
        self.c.goops.covers(&self.state.sun_smears, at)
    }

    fn is_block(&self, object: Support) -> bool {
        matches!(object, Support::Mesh(j) if self.c.is_sun_block(j))
    }

    fn to_object(&self, object: Support, at: Vec3) -> Vec3 {
        let (place, rotation, scale) = self.ride_pose(object);
        rotation.conjugate() * (at - place * UNITS) / scale
    }

    fn out_of_object(&self, object: Support, at: Vec3) -> Vec3 {
        let (place, rotation, scale) = self.ride_pose(object);
        place * UNITS + rotation * (at * scale)
    }

    fn object_yaw(&self, object: Support) -> i16 {
        if let Support::Mesh(j) = object {
            let mesh = &self.c.level.meshes[self.c.moving_meshes[j].mesh];
            if let Some(motion) = &mesh.motion {
                let spline = |r: &crate::level::NormalLiftRail| r.spline;
                if motion.rail_block.is_some() || motion.normal_lift.as_ref().is_some_and(spline) {
                    let degrees = self.state.mesh_dyn[j].normal_lift.turned;
                    return turn(degrees.to_radians());
                }
                if matches!(motion.sun_part, Some(SunPart::Hatch { .. })) {
                    // Its animation turns it, not its `mRotation`.
                    return 0;
                }
                if motion.kind == "rotate" && motion.sun_part.is_none() {
                    // TRollBlock turns its pose, not its `mRotation`.
                    return 0;
                }
            }
        }
        // `mRotation` is where it is now, not where it was drawn.
        let ahead = self.ride_pose(object).1 * Vec3::Z;
        turn(ahead.x.atan2(ahead.z))
    }
}

/// The game's Mario and what the simulator was last told of him.
#[derive(Clone, Copy)]
pub(super) struct Driven {
    mario: Mario,
    position: Vec3,
    velocity: Vec3,
    health: u32,
    /// The simulator's tank, in its own units.
    water: f32,
}

impl State {
    fn sun_eligible(&self, c: &CompiledLevel, physics: &PlayerPhysics) -> bool {
        physics.sun_body
            && c.sunshine
            && self.avatar.power == crate::avatar::PowerUp::None
            && (!self.riding_yoshi || self.sun_driven.is_some())
            && self.up.y > 0.999
    }

    /// The feet of the waiting Yoshi and where he looks.
    pub(super) fn sun_yoshi_waits(&self) -> Option<(Vec3, Vec3)> {
        let (feet, face) = self.sun_driven.as_ref()?.mario.yoshi?.stands()?;
        let angle = f32::from(face) * std::f32::consts::PI / 32768.0;
        Some((feet / UNITS, Vec3::new(angle.sin(), 0.0, angle.cos())))
    }

    /// `TMario::initValues` where the simulator has him.
    fn sun_start(&self, c: &CompiledLevel) -> Driven {
        let feet = (self.position - self.up * self.body_radius()) * UNITS;
        let speed = self.velocity / SUN_UNIT;
        let level = Vec3::new(speed.x, 0.0, speed.z);
        let runs = level.length() > 1.0;
        let ahead = if runs { level } else { self.facing };
        let mut mario = Mario::new(feet, atan2s(ahead.z, ahead.x));
        mario.yoshi = match self.sun_driven {
            Some(before) => before.mario.yoshi.map(Yoshi::loses_rider),
            None => c.level.sun_yoshi.as_ref().map(|yoshi| {
                let ahead = yoshi.yaw.to_radians();
                Yoshi::new(yoshi.position * UNITS, turn(ahead))
            }),
        };
        mario.health = self.health.min(HP_MAX as u32) as i32;
        mario.held = [
            self.jump_held,
            self.dive_held,
            self.crouch_held,
            self.spin_held,
            self.nozzle_switch_held,
        ];
        if !self.grounded {
            mario.force(sun_motion::LANDING, 0);
        } else if runs {
            mario.force(sun_motion::RUN, 0);
        }
        mario.set_velocity(level.length());
        if !self.grounded {
            mario.vel.y = speed.y;
        }
        Driven {
            mario,
            position: self.position,
            velocity: self.velocity,
            health: self.health,
            water: f32::NAN,
        }
    }

    /// The start of a control: whether the game's own Mario has it.
    pub(super) fn sun_begin(&mut self, c: &CompiledLevel, physics: &PlayerPhysics) {
        if !self.sun_eligible(c, physics) {
            self.sun_driven = None;
            return;
        }
        let mut driven = match self.sun_driven {
            Some(driven) if driven.position == self.position => driven,
            // He starts, or something put him elsewhere.
            _ => self.sun_start(c),
        };
        if self.velocity != driven.velocity {
            // Something threw him: an enemy he bounced off, a cannon.
            let speed = self.velocity / SUN_UNIT;
            let mario = &mut driven.mario;
            if speed.y > 0.0 && !mario.in_air() {
                mario.force(sun_motion::LANDING, 0);
            }
            mario.set_velocity(speed.dot(self.facing));
            mario.vel = speed;
        }
        let mario = &mut driven.mario;
        let healed = self.health as i32 - driven.health as i32;
        mario.health = (mario.health + healed).clamp(0, HP_MAX);
        mario.gun = c.level.fludd.as_ref().map(|fludd| {
            // The level's boxes and water change what he carries.
            let name = self.nozzle.as_str();
            let second = fludd.switchable.then(|| nozzle(&self.secondary_nozzle));
            let water = |of: Nozzle| (self.water / fludd.water_max * of.amount()).round();
            match mario.gun {
                Some(mut gun) if gun.second == second && nozzle_name(gun.nozzle) == name => {
                    if self.water != driven.water {
                        gun.water = water(gun.nozzle);
                    }
                    gun
                }
                _ => Gun::new(nozzle(name), second, water(nozzle(name))),
            }
        });
        self.sun_driven = Some(driven);
    }

    /// `marioIsOn`: whether the game's Mario is on this mesh or just above it, or `None` when it does not drive him.
    pub(super) fn sun_is_on(&self, j: usize) -> Option<bool> {
        let mario = &self.sun_driven.as_ref()?.mario;
        let under = matches!(mario.floor.object, Some(Support::Mesh(k)) if k == j);
        Some(under && mario.touches_ground())
    }

    /// Whether the game's Mario goes up.
    pub(super) fn sun_rises(&self) -> bool {
        self.sun_driven
            .is_some_and(|driven| driven.mario.vel.y > 0.0)
    }

    /// `checkMarioRiding`: a rail object leaves only with someone who stands, runs or lies on it, and keeps whom it has.
    pub(super) fn sun_rides(&self, j: usize, already: bool) -> Option<bool> {
        let status = self.sun_driven.as_ref()?.mario.status;
        let boards = status & 0x200 != 0 && status & 0x20_0000 == 0;
        Some(self.sun_is_on(j)? && (already || boards))
    }

    /// What the simulator's own movement is told of him.
    pub(super) fn sun_drive(&self) -> Option<Drive> {
        let mario = self.sun_driven?.mario;
        let rise = self.velocity.dot(self.up);
        Some(Drive {
            planar: self.velocity - self.up * rise,
            vertical: Some(rise),
            facing: self.facing,
            long_jump: false,
            stage: Some(mario.jump_stage()),
            takes_off: false,
            slides: false,
            pounds: mario.status == sun_motion::HIP_DROP,
        })
    }

    /// Something hurt him, from `from` as he sees it. Whether the game's own Mario took it.
    pub(super) fn sun_struck(&mut self, from: Vec3, harm: Harm) -> bool {
        let Some(mut driven) = self.sun_driven else {
            return false;
        };
        if driven.mario.struck(from, harm) {
            self.sun_moved(&mut driven);
            self.health = driven.mario.health as u32;
            driven.health = self.health;
            self.terminated |= self.health == 0;
        }
        self.sun_driven = Some(driven);
        true
    }

    /// He trod on something. Whether the game's own Mario did.
    pub(super) fn sun_tramples(&mut self) -> bool {
        let Some(mut driven) = self.sun_driven else {
            return false;
        };
        if driven.mario.in_air() {
            driven.mario.tramples();
            self.sun_moved(&mut driven);
        }
        self.sun_driven = Some(driven);
        true
    }

    /// The simulator learns that his speed changed.
    fn sun_moved(&mut self, driven: &mut Driven) {
        self.velocity = driven.mario.vel * SUN_UNIT;
        driven.velocity = self.velocity;
        self.grounded = driven.mario.grounded();
    }

    pub(super) fn sun_json(&self) -> Option<serde_json::Value> {
        let mario = self.sun_driven?.mario;
        Some(serde_json::json!({
            "status": mario.status, "state": mario.state, "timer": mario.timer, "health": mario.health,
            "animation": mario.anim.id, "animation_frame": mario.frame,
            "forward_speed": mario.forward_vel, "yaw": mario.face,
            "yoshi": mario.yoshi.map(|yoshi| yoshi.json()),
        }))
    }

    /// The two drops a hover lets fall in an update, on the clouds under it: they grow while they are wet.
    fn hover_rains(&mut self, c: &CompiledLevel, mario: &Mario) {
        /// A drop falls 37.5 units an update from the nozzle, and gravity adds to it.
        const FALL: f32 = 40.0;
        /// Reach and height of a drop (`mHitRadius`, `mHitHeight`), and the height of a cloud.
        const DROP: [f32; 2] = [100.0, 80.0];
        const CLOUD: f32 = 50.0;
        let ahead = Vec3::new(sins(mario.face), 0.0, coss(mario.face));
        let aside = Vec3::new(ahead.z, 0.0, -ahead.x);
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let motion = c.level.meshes[moving.mesh].motion.as_ref();
            let Some(spec) = motion.and_then(|m| m.ride_cloud.as_ref()) else {
                continue;
            };
            let cloud = &mut self.mesh_dyn[j].ride_cloud;
            let at = cloud.position * UNITS;
            let under = matches!(mario.floor.object, Some(Support::Mesh(k)) if k == j);
            if !under && mario.floor_y > at.y + CLOUD {
                continue;
            }
            for (side, sign) in [-1.0, 1.0].into_iter().enumerate() {
                let from = mario.pos + Vec3::Y * 100.0 - ahead * 25.0 + aside * (35.0 * sign);
                let apart = (from.x - at.x).hypot(from.z - at.z);
                if apart < spec.water_radius * cloud.scale * UNITS + DROP[0]
                    && from.y > at.y - DROP[1]
                {
                    let fall = (from.y - at.y - CLOUD).max(0.0) / FALL;
                    cloud.rains(side, fall as u32 + 2);
                }
            }
        }
    }

    /// Sand blocks hear of him only from the contacts of a frame's last update, and their round reach, as wide as their
    /// wider side, leaves the corners out.
    fn touch_sand(&mut self, c: &CompiledLevel, mario: &Mario) {
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let mesh = &c.level.meshes[moving.mesh];
            let motion = mesh.motion.as_ref();
            if motion.is_some_and(|motion| motion.sand_block.is_some()) {
                let away = mario.pos - mesh.position * UNITS;
                let wide = mesh
                    .vertices
                    .iter()
                    .map(|corner| corner.x.abs().max(corner.z.abs()));
                let reach = wide.fold(0.0, f32::max) * UNITS + HURT_RADIUS;
                self.mesh_dyn[j].sand.touched = away.x.hypot(away.z) < reach;
            }
        }
    }

    /// `TMapObjTree::touchPlayer`, in every update for as long as he is near: the leaf under him hears of him.
    /// Contacts are found once a frame, in its last update and before he moves (`before`), for the updates after it.
    fn weigh_on_leaf(&mut self, c: &CompiledLevel, mario: &Mario, before: Option<Vec3>) {
        if let Some(at) = self.sun_near_leaf.take() {
            for tree in &c.trees {
                let away = at - tree.foot * UNITS;
                let near = away.x.hypot(away.z) < tree.reach * UNITS + HURT_RADIUS
                    && away.y < tree.height * UNITS
                    && away.y > -160.0;
                for &j in &tree.leaves {
                    self.mesh_dyn[j].part.near = near;
                }
            }
        }
        let under = match mario.floor.object {
            Some(Support::Mesh(j)) if c.is_leaf(j) && self.mesh_dyn[j].part.near => Some(j),
            _ => None,
        };
        if let Some(before) = self.sun_leaf.filter(|&j| Some(j) != under) {
            self.mesh_dyn[before].part.bears(Weight::None);
        }
        self.sun_leaf = under;
        if let Some(j) = under {
            self.mesh_dyn[j].part.bears(if mario.pounds_floor() {
                Weight::Pounds
            } else if mario.touches_ground() {
                Weight::Stands
            } else {
                Weight::None
            });
        }
        if before.is_some() {
            self.sun_near_leaf = before;
        }
    }

    /// What he and his water do to the goop.
    fn smear_goop(&mut self, c: &CompiledLevel, mario: &Mario, last: bool) {
        /// `mFootEraseTimes`, `mFootEraseSize` and `mFootEraseFront`: the spray nozzle cleans the ground before him.
        const FEET: (u8, f32, f32) = (4, 400.0, 200.0);
        /// How fast water leaves each nozzle, its `mGravity`, and the size it cleans (`mCleanSize`), in units and
        /// updates.
        const SPRAY: [f32; 3] = [40.0, 0.4, 180.0];
        const HOVER: [f32; 3] = [37.5, 1.0, 200.0];
        /// A drop cleans the ground for two hundred updates, and no more than 255 stamps fit in a frame.
        const DROPS: u8 = 32;
        if let Some(size) = mario.smears() {
            let at = mario.pos;
            self.sun_smears.ask(Stamp {
                dirty: true,
                at,
                size,
                times: 1,
            });
        }
        let ahead = Vec3::new(sins(mario.face), 0.0, coss(mario.face));
        let aside = Vec3::new(ahead.z, 0.0, -ahead.x);
        let wash = |state: &mut Self, at: Vec3, size: f32, times: u8| {
            state.sun_smears.ask(Stamp {
                dirty: false,
                at,
                size,
                times,
            });
        };
        match mario.gun.filter(|gun| gun.sprays).map(|gun| gun.nozzle) {
            Some(Nozzle::Spray) => {
                let (times, size, front) = FEET;
                wash(self, mario.pos + ahead * front, size, times);
                let from = mario.pos + Vec3::Y * 90.0 + ahead * 60.0;
                let [fast, gravity, size] = SPRAY;
                let way = ahead * self.aim_pitch.cos() + Vec3::Y * self.aim_pitch.sin();
                if let Some(at) = self.water_lands(c, from, way * fast, gravity) {
                    wash(self, at, size, DROPS);
                }
            }
            Some(Nozzle::Hover) => {
                let [fast, gravity, size] = HOVER;
                for sign in [-1.0, 1.0] {
                    let from = mario.pos + Vec3::Y * 100.0 - ahead * 25.0 + aside * (35.0 * sign);
                    if let Some(at) = self.water_lands(c, from, Vec3::Y * -fast, gravity) {
                        wash(self, at, size, DROPS);
                    }
                }
            }
            _ => {}
        }
        if last {
            c.goops.advance(&mut self.sun_smears);
        }
    }

    /// Where a drop meets the level.
    fn water_lands(
        &self,
        c: &CompiledLevel,
        from: Vec3,
        speed: Vec3,
        gravity: f32,
    ) -> Option<Vec3> {
        /// The updates a stretch of its way takes, and how many stretches it flies.
        const STRETCH: f32 = 8.0;
        const FLIGHT: usize = 12;
        let (mut at, mut speed) = (from, speed);
        for _ in 0..FLIGHT {
            let fall = Vec3::Y * (gravity * STRETCH);
            let way = (speed - 0.5 * fall) * STRETCH;
            let length = way.length();
            let met = self.ray_distance(c, at / UNITS, way / length, length / UNITS) * UNITS;
            if met < length {
                return Some(at + way * (met / length));
            }
            at += way;
            speed -= fall;
        }
        None
    }

    /// The turning fence he struck in this update, and from where.
    fn strike_fence(&mut self, c: &CompiledLevel, mario: &Mario) {
        let Some((Support::Mesh(j), from)) = mario.struck_fence else {
            return;
        };
        let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
        let spec = mesh
            .motion
            .as_ref()
            .and_then(|motion| motion.sun_part.as_ref());
        if let (Some(spec), Some((position, rotation))) = (spec, c.sand_block_poses[j]) {
            let from = rotation.conjugate() * (from / UNITS - position);
            self.mesh_dyn[j].part.struck(spec, from);
        }
    }

    /// One update of the game's Mario. The mechanisms have moved.
    #[inline(never)]
    pub(super) fn sun_body_step(&mut self, c: &CompiledLevel, action: &[f32], update: usize) {
        let Some(mut driven) = self.sun_driven.take() else {
            return;
        };
        let held = |index: usize| action.get(index).is_some_and(|value| *value > 0.5);
        let stick = [0, 1].map(|index| {
            let part = action[index];
            if part.is_finite() {
                part
            } else {
                0.0
            }
        });
        let pad = Pad {
            stick: stick[0].hypot(stick[1]).min(1.0),
            // The game adds the camera's heading to the stick's, so any of its 65,536 directions can come out.
            yaw: (stick[0].atan2(stick[1]) * (32768.0 / std::f32::consts::PI)).round() as i32
                as i16,
            a: held(2),
            l: held(3),
            r: action[4].clamp(0.0, 1.0),
            b: held(5),
            x: held(6),
            first: update == 0,
            last: update + 1 == SUBSTEPS,
        };
        let mario = &mut driven.mario;
        let before = pad.last.then_some(mario.pos);
        let dies = mario.tick(&Course { state: self, c }, &pad);

        let mario = &driven.mario;
        self.strike_fence(c, mario);
        self.weigh_on_leaf(c, mario, before);
        if !c.goops.is_empty() {
            self.smear_goop(c, mario, pad.last);
        }
        if pad.last {
            self.touch_sand(c, mario);
        }
        self.position = mario.pos / UNITS + self.up * self.body_radius();
        self.velocity = mario.vel * SUN_UNIT;
        self.facing = Vec3::new(sins(mario.face), 0.0, coss(mario.face));
        self.riding_yoshi = mario.rides();
        self.grounded = mario.grounded();
        self.support = mario.ride.map(|ride| ride.object).filter(|_| self.grounded);
        self.ground_velocity = Vec3::ZERO;
        if self.grounded {
            self.floor_normal = mario.floor.normal;
            self.ground_props = SurfaceProps {
                n64_kind: mario.floor.kind,
                n64_force: mario.floor.data,
                ..SurfaceProps::default()
            };
        }
        if let Some(wall) = mario.wall {
            self.wall_normal = wall.normal;
            self.wall_timer = WALL_CONTACT_GRACE;
        }
        self.ground_pound = mario.status == sun_motion::HIP_DROP;
        self.pole = mario.held_pole();
        self.jump_combo = mario.jump_stage();
        self.health = mario.health.max(0) as u32;
        let mut tick_spraying = false;
        if let (Some(gun), Some(fludd)) = (mario.gun, &c.level.fludd) {
            self.water = gun.water / gun.nozzle.amount() * fludd.water_max;
            tick_spraying = gun.sprays && gun.nozzle == Nozzle::Spray;
            self.spraying |= tick_spraying;
            let name = nozzle_name(gun.nozzle);
            if self.nozzle != name {
                self.nozzle = name.into();
            }
            if let Some(second) = gun.second.map(nozzle_name) {
                if self.secondary_nozzle != second {
                    self.secondary_nozzle = second.into();
                }
            }
        }
        driven.water = self.water;
        if mario
            .gun
            .is_some_and(|gun| gun.sprays && gun.nozzle == Nozzle::Hover)
        {
            self.hover_rains(c, mario);
        }
        if dies || self.health == 0 {
            self.terminated = true;
        }
        driven.position = self.position;
        driven.velocity = self.velocity;
        driven.health = self.health;
        self.sun_driven = Some(driven);
        if tick_spraying {
            let (origin, delta, fraction) = self.update_spray_ray(c);
            self.spray_fences(c, origin, delta * fraction);
        }
    }

    /// The fences his water turns.
    fn spray_fences(&mut self, c: &CompiledLevel, origin: Vec3, water: Vec3) {
        for (j, moving) in c.moving_meshes.iter().enumerate() {
            let motion = c.level.meshes[moving.mesh].motion.as_ref();
            let Some(SunPart::Water {
                target,
                reach,
                height,
                ..
            }) = motion.and_then(|motion| motion.sun_part.as_ref())
            else {
                continue;
            };
            let (position, mut rotation) = self.mesh_pose(c, j);
            if let Some((_, placed)) = c.sand_block_poses[j].filter(|_| target[0] == 0.0) {
                // The target of one that lies stays under it.
                rotation = placed;
            }
            let foot = position + rotation * Vec3::from_array(*target);
            if super::sunshine::cylinder_hit(origin, water, foot, *reach, *height).is_some() {
                self.mesh_dyn[j].part.sprayed();
            }
        }
    }
}

/// An update of the game is a substep.
const _: () = assert!(DT * 120.0 > 0.999 && DT * 120.0 < 1.001);
