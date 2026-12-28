//! How Super Mario 64's Mario meets the simulator: the searches of `surface_collision.c` over the level's triangles,
//! the carrying of `platform_displacement.c`, and the hand-over between the simulator's state and `n64_motion`.
//!
//! The game works on vertices of whole units and looks for floors, ceilings and walls at points, never with a body.
//! One control of his runs at the end of the simulator's control, when the mechanisms have moved, as in the game.
use super::ds_drive::Drive;
use super::n64_motion::{
    self, atan2s, coss, sins, Buttons, Mario, Pole, Surface, World, NO_CEILING, NO_FLOOR,
};
use super::{CompiledLevel, State, Support, CONTROL_DT, WALL_CONTACT_GRACE};
use crate::collision::{Shape, SurfaceProps};
use crate::level::{Mesh, PlayerPhysics};
use glam::{EulerRot, Quat, Vec3};

/// Game units in a metre.
const UNITS: f32 = 100.0;
/// A unit per control in metres per second.
const SPEED: f32 = 1.0 / UNITS / CONTROL_DT;
/// `LEVEL_BOUNDARY_MAX`: nothing is found past this.
const BOUNDARY: i32 = 8192;
/// How far below a floor, and above a ceiling, the point may be that finds it.
const SLACK: i32 = 78;
/// Mario's hitbox against other objects' is this wide.
const HITBOX: f32 = 37.0;
/// A cast turns up what lies this near, in units: moving corners are cut to whole units.
const MARGIN: f32 = 3.0;

/// How the game turns a moving mesh, and what of its movement takes Mario along.
#[derive(Clone, Copy)]
pub(super) struct Mover {
    /// `oFaceAngle` before the mechanism turns, and the part of it the mechanism turns with the sign it does.
    /// Without one the angles come from the mesh's pose.
    rest: [i16; 3],
    part: Option<(usize, i16)>,
    carry: Carry,
}

#[derive(Clone, Copy, PartialEq)]
enum Carry {
    /// `oVelX`, `oVelZ` and `oAngleVel` are what the pose changed by.
    Whole,
    /// The object turns without `oAngleVel`, or goes only up and down: it leaves him where he is.
    Nothing,
    /// `oForwardVel` alone: a treadmill.
    Belt,
}

fn turn(radians: f32) -> i16 {
    (radians / std::f32::consts::PI * 32768.0).round() as i32 as i16
}

/// `mtxf_rotate_zxy_and_translate`'s angles for a rotation.
fn angles(rotation: Quat) -> [i16; 3] {
    let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| rotation * axis);
    let pitch = (-z.y).atan2(z.x.hypot(z.z));
    if z.y.abs() > 0.999_999 {
        return [turn(pitch), turn((-x.z).atan2(x.x)), 0];
    }
    [turn(pitch), turn(z.x.atan2(z.z)), turn(x.y.atan2(y.y))]
}

impl Mover {
    pub(super) fn new(mesh: &Mesh) -> Self {
        let r = mesh.rotation;
        let base = Quat::from_euler(EulerRot::XYZ, r.x, r.y, r.z);
        let clock = mesh.motion.as_ref().and_then(|motion| motion.ttc.as_ref());
        let part = clock.and(mesh.motion.as_ref()).map(|motion| {
            let axis = (base.conjugate() * motion.axis.normalize_or_zero()).to_array();
            let part = usize::from(axis[0].abs() < 0.9) * (1 + usize::from(axis[1].abs() < 0.9));
            (part, if axis[part] < 0.0 { -1 } else { 1 })
        });
        Self {
            rest: angles(base),
            part,
            carry: match clock.map(|clock| clock.actor.as_str()) {
                Some("pendulum" | "elevator" | "pit_block") => Carry::Nothing,
                Some("treadmill") => Carry::Belt,
                _ => Carry::Whole,
            },
        }
    }
}

/// An object's transform: `oPos`, `oFaceAngle` and the matrix the game makes of them.
#[derive(Clone, Copy)]
pub(super) struct Frame {
    place: Vec3,
    angles: [i16; 3],
    columns: [Vec3; 3],
}

impl Frame {
    fn new(place: Vec3, angles: [i16; 3]) -> Self {
        // Positions are whole units or halves of them; the level's metres are not.
        let place = (place * UNITS * 512.0).round() / 512.0;
        let [sx, sy, sz] = angles.map(sins);
        let [cx, cy, cz] = angles.map(coss);
        Self {
            place,
            angles,
            columns: [
                Vec3::new(cy * cz + sx * sy * sz, cx * sz, -sy * cz + sx * cy * sz),
                Vec3::new(-cy * sz + sx * sy * cz, cx * cz, sy * sz + sx * cy * cz),
                Vec3::new(cx * sy, -sx, cx * cy),
            ],
        }
    }

    fn turned(&self, v: Vec3) -> Vec3 {
        self.columns[0] * v.x + self.columns[1] * v.y + self.columns[2] * v.z
    }

    /// `linear_mtxf_transpose_mul_vec3f`.
    fn unturned(&self, v: Vec3) -> Vec3 {
        Vec3::from_array(self.columns.map(|column| column.dot(v)))
    }

    /// A corner of the object's collision, cut to whole units.
    fn corner(&self, v: Vec3) -> [i32; 3] {
        (self.turned(v) + self.place)
            .to_array()
            .map(|part| part as i32)
    }
}

/// One triangle as the game holds it. `rank` is its place among the others of its kind.
struct Triangle {
    corners: [[i32; 3]; 3],
    props: SurfaceProps,
    object: Option<Support>,
    rank: (usize, u16),
}

impl Triangle {
    /// `read_surface_data`: the normal and `originOffset`.
    fn plane(&self) -> Option<(Vec3, f32)> {
        let [[x1, y1, z1], [x2, y2, z2], [x3, y3, z3]] = self.corners;
        let nx = ((y2 - y1) * (z3 - z2) - (z2 - z1) * (y3 - y2)) as f32;
        let ny = ((z2 - z1) * (x3 - x2) - (x2 - x1) * (z3 - z2)) as f32;
        let nz = ((x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)) as f32;
        let size = (nx * nx + ny * ny + nz * nz).sqrt();
        if size < 0.0001 {
            return None;
        }
        let over = (1.0 / f64::from(size)) as f32;
        let normal = Vec3::new(nx * over, ny * over, nz * over);
        let offset = -(normal.x * x1 as f32 + normal.y * y1 as f32 + normal.z * z1 as f32);
        Some((normal, offset))
    }

    /// Whether the triangle, wound like a floor, has (x, z) over or under it. A ceiling is wound the other way.
    fn spans(&self, x: i32, z: i32, floor: bool) -> bool {
        let [a, b, c] = self.corners;
        [(a, b), (b, c), (c, a)].into_iter().all(|(p, q)| {
            let side = (p[2] - z) * (q[0] - p[0]) - (p[0] - x) * (q[2] - p[2]);
            if floor {
                side >= 0
            } else {
                side <= 0
            }
        })
    }

    /// The part of `find_wall_collisions_from_list` that keeps `at` between the wall's edges.
    fn faces(&self, at: Vec3, normal: Vec3) -> bool {
        let along_x = !(-0.707..=0.707).contains(&normal.x);
        let across = |p: [i32; 3]| if along_x { -p[2] as f32 } else { p[0] as f32 };
        let (w, out) = if along_x {
            (-at.z, normal.x > 0.0)
        } else {
            (at.x, normal.z > 0.0)
        };
        let [a, b, c] = self.corners;
        [(a, b), (b, c), (c, a)].into_iter().all(|(p, q)| {
            let (wp, wq) = (across(p), across(q));
            let (yp, yq) = (p[1] as f32, q[1] as f32);
            let side = (yp - at.y) * (wq - wp) - (wp - w) * (yq - yp);
            if out {
                side <= 0.0
            } else {
                side >= 0.0
            }
        })
    }

    fn surface(&self, normal: Vec3) -> Surface {
        Surface {
            normal,
            kind: self.props.n64_kind,
            force: self.props.n64_force,
            object: self.object,
        }
    }
}

const SURFACE_INTANGIBLE: u16 = 0x0012;
const SURFACE_CAMERA_BOUNDARY: u16 = 0x0072;

/// The level as the game's searches see it.
struct Course<'a> {
    state: &'a State,
    c: &'a CompiledLevel,
    /// Search as libsm64 does (`n64_like_libsm64`).
    simple: bool,
}

/// The best floor or ceiling of a list so far: its height, what the list is sorted by, and itself.
type Found = Option<(f32, i32, (usize, u16), Surface)>;

impl Course<'_> {
    /// Every triangle near the line from `at` over `along`, in units.
    fn each(&self, at: Vec3, along: Vec3, reach: f32, mut test: impl FnMut(&Triangle)) {
        let mut last: Option<(usize, Frame)> = None;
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
                if props.n64_kind == SURFACE_CAMERA_BOUNDARY
                    || self.state.ability_passes_surface(*props)
                {
                    return;
                }
                let (corners, group) = match support {
                    Some(Support::Mesh(j)) => {
                        let frame = match last {
                            Some((k, frame)) if k == j => frame,
                            _ => {
                                let frame = self.state.n64_frame(self.c, j);
                                last = Some((j, frame));
                                frame
                            }
                        };
                        let corners =
                            vertices.map(|v| frame.corner((v * UNITS * 512.0).round() / 512.0));
                        (corners, j + 1)
                    }
                    _ => {
                        let corners = vertices
                            .map(|v| (v * UNITS).round().to_array().map(|part| part as i32));
                        (corners, 0)
                    }
                };
                test(&Triangle {
                    corners,
                    props: *props,
                    object: support,
                    rank: (group, props.ds_order),
                });
            },
        );
    }

    /// `find_floor_from_list` and `find_ceil_from_list`, over the course and over the objects.
    fn level(&self, at: Vec3, floor: bool, reach: f32) -> Option<(f32, Surface)> {
        let [x, y, z] = at.to_array().map(|part| part as i32);
        if x.abs() >= BOUNDARY || z.abs() >= BOUNDARY {
            return None;
        }
        let sign = if floor { 1 } else { -1 };
        let from = Vec3::new(x as f32, (y + SLACK * sign) as f32, z as f32);
        let mut found: [Found; 2] = [None; 2];
        self.each(from, Vec3::Y * -(sign as f32 * reach), 0.0, |triangle| {
            if !triangle.spans(x, z, floor) || triangle.props.n64_kind == SURFACE_INTANGIBLE {
                return;
            }
            let Some((normal, offset)) = triangle.plane() else {
                return;
            };
            if normal.y * sign as f32 <= 0.01 {
                return;
            }
            let height = -(x as f32 * normal.x + normal.z * z as f32 + offset) / normal.y;
            if (y as f32 - (height - (SLACK * sign) as f32)) * (sign as f32) < 0.0 {
                return;
            }
            // The course's list runs from the highest first corner to the lowest, a ceiling's the other way,
            // and the first that fits is taken. libsm64 takes the highest floor and the lowest ceiling.
            let first = triangle.corners[0][1] * sign;
            let best = &mut found[usize::from(!self.simple && triangle.object.is_some())];
            let better = best.is_none_or(|(held, sorted, rank, _)| {
                if self.simple {
                    let up = (height - held) * sign as f32;
                    up > 0.0 || up == 0.0 && triangle.rank < rank
                } else {
                    first > sorted || first == sorted && triangle.rank < rank
                }
            });
            if better {
                *best = Some((height, first, triangle.rank, triangle.surface(normal)));
            }
        });
        let [course, objects] = found;
        let best = match (course, objects) {
            (Some(still), Some(moving)) if (moving.0 - still.0) * sign as f32 > 0.0 => Some(moving),
            (still, moving) => still.or(moving),
        };
        best.map(|(height, _, _, surface)| (height, surface))
    }

    /// `level` near him first, where the nearest is the one, and then all the way.
    fn nearest(&self, at: Vec3, floor: bool) -> Option<(f32, Surface)> {
        const NEAR: f32 = 400.0;
        let far = if floor {
            at.y - NO_FLOOR
        } else {
            NO_CEILING - at.y
        };
        if self.simple {
            let near = self.level(at, floor, NEAR);
            let reached = near.filter(|(height, _)| (height - at.y).abs() < NEAR - 80.0);
            if reached.is_some() {
                return reached;
            }
        }
        self.level(at, floor, far.max(0.0))
    }

    /// `update_mario_platform`.
    fn platform(&self, feet: Vec3) -> Option<Support> {
        let (height, floor) = self.floor(feet);
        floor.filter(|_| (feet.y - height).abs() < 4.0)?.object
    }
}

impl World for Course<'_> {
    fn floor(&self, at: Vec3) -> (f32, Option<Surface>) {
        match self.nearest(at, true) {
            Some((height, surface)) => (height, Some(surface)),
            None => (NO_FLOOR, None),
        }
    }

    fn ceiling(&self, at: Vec3) -> (f32, Option<Surface>) {
        match self.nearest(at, false) {
            Some((height, surface)) => (height, Some(surface)),
            None => (NO_CEILING, None),
        }
    }

    fn walls(&self, at: Vec3, offset: f32, radius: f32) -> (Vec3, Option<Surface>) {
        let radius = radius.min(200.0);
        let probe = at + Vec3::Y * offset;
        let mut to = at;
        let mut last: Option<((bool, usize, u16), Surface)> = None;
        // A wall is measured along x or z, never further than this from the point.
        self.each(probe, Vec3::ZERO, radius * 1.415, |triangle| {
            let Some((normal, origin)) = triangle.plane() else {
                return;
            };
            if !(-0.01..=0.01).contains(&normal.y) {
                return;
            }
            let heights = triangle.corners.map(|corner| corner[1]);
            let low = heights[0].min(heights[1]).min(heights[2]) - 5;
            let high = heights[0].max(heights[1]).max(heights[2]) + 5;
            if probe.y < low as f32 || probe.y > high as f32 {
                return;
            }
            let gap = normal.x * probe.x + normal.y * probe.y + normal.z * probe.z + origin;
            if gap < -radius || gap > radius || !triangle.faces(probe, normal) {
                return;
            }
            to.x += normal.x * (radius - gap);
            to.z += normal.z * (radius - gap);
            // The course comes after the objects, in libsm64 before them.
            let (group, order) = triangle.rank;
            let place = ((group == 0) != self.simple, group, order);
            if last.is_none_or(|(held, _)| place > held) {
                last = Some((place, triangle.surface(normal)));
            }
        });
        (to, last.map(|(_, surface)| surface))
    }

    fn pole(&self, feet: Vec3, height: f32) -> Option<Pole> {
        self.c.poles.iter().find_map(|&index| {
            let pole = &self.c.level.poles[index];
            let foot = pole.position * UNITS;
            let tall = pole.height * UNITS;
            let apart = (feet.x - foot.x).hypot(feet.z - foot.z);
            (apart < HITBOX + pole.radius * UNITS
                && feet.y <= foot.y + tall
                && feet.y + height >= foot.y)
                .then_some(Pole {
                    index,
                    foot,
                    height: tall,
                })
        })
    }
}

/// The game's Mario and what the simulator was last told of him.
#[derive(Clone, Copy)]
pub(super) struct Driven {
    mario: Mario,
    position: Vec3,
    velocity: Vec3,
    health: u32,
    /// `gMarioPlatform`.
    platform: Option<Support>,
}

impl State {
    /// The transform of moving mesh `j` in the game's units and angles.
    fn n64_frame(&self, c: &CompiledLevel, j: usize) -> Frame {
        let mover = c.n64_movers[j];
        if let Some((part, sign)) = mover.part {
            let mut angles = mover.rest;
            let turned = self.mesh_dyn[j].ttc.angle as i32 as i16;
            angles[part] = angles[part].wrapping_add(turned.wrapping_mul(sign));
            return Frame::new(self.mesh_position(c, j), angles);
        }
        let (place, rotation) = self.mesh_pose(c, j);
        Frame::new(place, angles(rotation))
    }

    fn n64_eligible(&self, c: &CompiledLevel, physics: &PlayerPhysics) -> bool {
        physics.n64_body
            && c.level.physics_profile == "mario64"
            && self.avatar.power == crate::avatar::PowerUp::None
            && !self.riding_yoshi
            && !self.cloud_form
            && !self.in_water
            && !self.diving
            && self.up.y > 0.999
            && !self.npc_throw.busy()
    }

    /// `init_mario` where the simulator has him.
    fn n64_start(&self, c: &CompiledLevel, physics: &PlayerPhysics) -> Driven {
        let feet = (self.position - self.up * self.body_radius()) * UNITS;
        let speed = self.velocity / SPEED;
        let level = Vec3::new(speed.x, 0.0, speed.z);
        let runs = level.length() > 1.0;
        let ahead = if runs { level } else { self.facing };
        let mut mario = Mario::new(feet, atan2s(ahead.z, ahead.x));
        mario.terrain = if c.slide {
            n64_motion::TERRAIN_SLIDE
        } else {
            0
        };
        mario.health = (self.health.min(8) * 0x100 + 0x80) as i32;
        mario.held = [self.jump_held, self.spin_held, self.crouch_held];
        if !self.grounded {
            mario.set_action(n64_motion::ACT_FREEFALL, 0);
            mario.vel = speed;
        } else if runs {
            mario.set_action(n64_motion::ACT_WALKING, 0);
        }
        mario.set_forward_vel(level.length());
        let course = Course {
            state: self,
            c,
            simple: physics.n64_like_libsm64,
        };
        Driven {
            mario,
            position: self.position,
            velocity: self.velocity,
            health: self.health,
            platform: course.platform(mario.pos),
        }
    }

    /// The start of a control, before the mechanisms move: whether the game's own Mario has it, and what carries
    /// him.
    pub(super) fn n64_begin(
        &mut self,
        c: &CompiledLevel,
        physics: &PlayerPhysics,
    ) -> Option<(usize, Frame)> {
        if !self.n64_eligible(c, physics) {
            self.n64_driven = None;
            return None;
        }
        let mut driven = match self.n64_driven {
            Some(driven) if driven.position == self.position => driven,
            // He starts, or something put him elsewhere.
            _ => self.n64_start(c, physics),
        };
        if self.velocity != driven.velocity && driven.mario.hit.is_none() {
            // Something threw him: an enemy he bounced off, a cannon.
            let speed = self.velocity / SPEED;
            driven.mario.vel = speed;
            driven.mario.forward_vel = speed.dot(self.facing);
            if speed.y > 0.0 && !driven.mario.does(n64_motion::ACT_FLAG_AIR) {
                driven.mario.set_action(n64_motion::ACT_FREEFALL, 0);
            }
        }
        // What healed him counts up at the game's pace.
        let healed = self.health.saturating_sub(driven.health);
        driven.mario.heal_counter += 4 * healed as u16;
        self.n64_driven = Some(driven);
        match driven.platform? {
            Support::Mesh(j) => Some((j, self.n64_frame(c, j))),
            _ => None,
        }
    }

    /// What the simulator's own movement is told of him.
    pub(super) fn n64_drive(&self) -> Option<Drive> {
        let mario = self.n64_driven?.mario;
        let rise = self.velocity.dot(self.up);
        Some(Drive {
            planar: self.velocity - self.up * rise,
            vertical: Some(rise),
            facing: self.facing,
            long_jump: mario.action == n64_motion::ACT_LONG_JUMP,
            stage: Some(mario.jump_stage()),
            takes_off: false,
            slides: false,
            pounds: mario.action == n64_motion::ACT_GROUND_POUND,
        })
    }

    pub(super) fn n64_json(&self) -> Option<serde_json::Value> {
        let mario = self.n64_driven?.mario;
        Some(serde_json::json!({
            "action": mario.action, "timer": mario.action_timer, "health_raw": mario.health,
            "animation": mario.anim, "animation_frame": mario.anim_frame,
            "forward_speed": mario.forward_vel, "yaw": mario.yaw(),
        }))
    }

    /// An actor hurts him from the way opposite to `away`: the game takes it from there on the next control.
    pub(super) fn n64_struck(&mut self, away: Vec3, damage: u16) -> bool {
        let Some(driven) = &mut self.n64_driven else {
            return false;
        };
        driven.mario.hit = Some((atan2s(-away.z, -away.x), damage));
        true
    }

    /// `apply_platform_displacement`, from where the object stood at the last control.
    fn n64_carry(
        &self,
        c: &CompiledLevel,
        mario: &mut Mario,
        (j, before): (usize, Frame),
        simple: bool,
    ) {
        let now = self.n64_frame(c, j);
        match c.n64_movers[j].carry {
            Carry::Nothing if !simple => return,
            Carry::Belt => {
                if !simple {
                    let belt = self.mesh_surface_velocity(c, j) / SPEED;
                    mario.pos.x += belt.x;
                    mario.pos.z += belt.z;
                }
                return;
            }
            _ => {}
        }
        mario.pos.x += now.place.x - before.place.x;
        mario.pos.z += now.place.z - before.place.z;
        if now.angles != before.angles {
            let turned = now.angles[1].wrapping_sub(before.angles[1]);
            mario.face_angle[1] = mario.face_angle[1].wrapping_add(turned);
            let offset = mario.pos - now.place;
            mario.pos = now.place + now.turned(before.unturned(offset));
        }
    }

    /// One control of the game's Mario: `apply_mario_platform_displacement`, `bhv_mario_update` and
    /// `update_mario_platform`. The mechanisms have moved.
    #[inline(never)]
    pub(super) fn n64_body_step(
        &mut self,
        c: &CompiledLevel,
        physics: &PlayerPhysics,
        action: &[f32; 5],
        ride: Option<(usize, Frame)>,
    ) {
        let Some(mut driven) = self.n64_driven.take() else {
            return;
        };
        let simple = physics.n64_like_libsm64;
        let mario = &mut driven.mario;
        if let Some(ride) = ride {
            self.n64_carry(c, mario, ride, simple);
        }
        let stick = [action[0] * 64.0, action[1] * 64.0];
        let buttons = Buttons {
            stick,
            yaw: atan2s(stick[1], stick[0]),
            a: action[2] > 0.5,
            b: action[4] > 0.5,
            z: action[3] > 0.5,
        };
        let course = Course {
            state: self,
            c,
            simple,
        };
        let dies = mario.tick(&course, &buttons, !simple);
        driven.platform = course.platform(mario.pos);

        let mario = &driven.mario;
        self.position = mario.pos / UNITS + self.up * self.body_radius();
        self.velocity = mario.vel * SPEED;
        let yaw = mario.yaw();
        self.facing = Vec3::new(sins(yaw), 0.0, coss(yaw));
        self.grounded = mario.grounded();
        self.support = driven.platform.filter(|_| self.grounded);
        self.ground_velocity = Vec3::ZERO;
        if self.grounded {
            self.floor_normal = mario.floor.normal;
            self.ground_props = SurfaceProps {
                burning: mario.floor.kind == 1,
                n64_kind: mario.floor.kind,
                n64_force: mario.floor.force,
                ..SurfaceProps::default()
            };
        }
        if let Some(wall) = mario.wall {
            self.wall_normal = wall.normal;
            self.wall_timer = WALL_CONTACT_GRACE;
        }
        self.pole = mario.held_pole();
        self.long_jump = mario.action == n64_motion::ACT_LONG_JUMP;
        self.ground_pound = mario.action == n64_motion::ACT_GROUND_POUND;
        self.jump_combo = mario.jump_stage();
        self.squished = u32::from(mario.squish_timer);
        self.health = (mario.health >> 8).max(0) as u32;
        if dies || self.health == 0 || mario.is_dying() {
            self.terminated = true;
        }
        driven.position = self.position;
        driven.velocity = self.velocity;
        driven.health = self.health;
        self.n64_driven = Some(driven);
    }
}
