//! How Super Mario 64 DS moves its player through the world: `dBgCh_Actr::UpdateExtraContinous`, the prism tests of
//! `dBgW_Kc`, and what `daPly_c` makes of the result (`func_ov002_020c2db8`), at one step per 30 Hz control.
//!
//! The player is a sphere of 50 units resting on his feet. It is moved whole, pushed out of every triangle it
//! overlaps by the smallest and largest push of each axis, and lines catch what a fast move would skip.
use super::{ds_motion, CompiledLevel, State, Support, CONTROL_DT, WALL_CONTACT_GRACE};
use crate::collision::{Shape, SurfaceProps};
use glam::{Quat, Vec3};

/// A game unit in metres.
const UNIT: f32 = 0.01;
/// The sphere's radius, which is also the height of its centre above the feet.
const SPHERE: f32 = 50.0 * UNIT;
/// An fx32 in metres.
const FX: f32 = UNIT / 4096.0;
/// `ClassifyNormalY`: a floor above this, an underside below the other, a wall between them.
const FLOOR_ABOVE: f32 = 0x600 as f32 / 4096.0;
const UNDER_BELOW: f32 = -(0xCCC as f32) / 4096.0;
/// How far past its edges a line still meets a triangle.
const LINE_SLACK: f32 = 2.0 * UNIT;
/// Lines stop a quarter of a unit in front of what they meet.
const BACK_OFF: f32 = 0.25 * UNIT;
/// `mWallRejectHalfExtent`: a wall wholly within this of the feet is a step, not a wall.
const LOW_WALL: f32 = 40.0 * UNIT;
/// How far above the feet the ground is looked for.
const GROUND_FROM: f32 = 160.0 * UNIT;
/// A floor of class 1 this near takes the feet with it.
const SNAP: f32 = 200.0 * UNIT;
/// The radius of the cylinder other actors feel.
const BODY: f32 = 40.0 * UNIT;
/// What rests on a face, no nearer than the last push left it, still touches it.
const REST: f32 = 0.002 * UNIT;
/// The game drops the last bits of a place before it measures its distance to a face, once for the stage and twice
/// for a collider that moves: on average he counts as this much nearer.
const SUNK: f32 = 0.009 * UNIT;
const SUNK_MOVING: f32 = 0.024 * UNIT;
const SUNK_SCALED: f32 = 0.002 * UNIT;
/// How deep behind a face a sphere's centre may be, for a mesh whose file is not known.
const DEPTH: f32 = 1.0 * UNIT;

/// How far a collider's own space may lie from where its shape is drawn.
const STRAY: f32 = 20.0 * UNIT;

/// The space of a moving collider (`dBgW_KcMbg`) with the game's 12 bits: a turned or scaled one is not where its
/// matrix says, by the last bits of the matrix's volume times the distance to the middle of the course.
struct Space {
    to_world: [[i64; 3]; 3],
    to_local: [[i64; 3]; 3],
    place: [i64; 3],
    /// Metres of the level per unit of the file, in fx32.
    size: f64,
}

impl Space {
    fn new(position: Vec3, rotation: Quat, scale: u16) -> Self {
        let scale = i64::from(scale);
        let to_world = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
            (rotation * axis)
                .to_array()
                .map(|part| (((part * 4096.0).round() as i64) * scale) >> 12)
        });
        Self {
            to_world,
            to_local: inverse(&to_world),
            place: position.to_array().map(|part| (part / FX).round() as i64),
            size: f64::from(FX) * scale as f64 / 4096.0,
        }
    }
    fn scaled(&self) -> bool {
        self.size < 0.99 * f64::from(FX)
    }

    /// A point of the world among the vertices of the level's mesh.
    fn local(&self, at: Vec3) -> Vec3 {
        let at = at.to_array().map(|part| (part / FX).round() as i64);
        let m = &self.to_local;
        Vec3::from_array(std::array::from_fn(|j| {
            let sum = |p: &[i64; 3]| (0..3).map(|i| p[i] * m[i][j]).sum::<i64>() >> 12;
            ((sum(&at) - sum(&self.place)) as f64 * self.size) as f32
        }))
    }
    fn world(&self, at: Vec3) -> Vec3 {
        let at = at
            .to_array()
            .map(|part| (f64::from(part) / self.size).round() as i64);
        Vec3::from_array(std::array::from_fn(|j| {
            let sum = (0..3).map(|i| at[i] * self.to_world[i][j]).sum::<i64>() >> 12;
            (sum + self.place[j]) as f32 * FX
        }))
    }
}

/// The rotation part of `MTX_Inverse43`.
fn inverse(m: &[[i64; 3]; 3]) -> [[i64; 3]; 3] {
    let minor = |a: usize, b: usize, c: usize, d: usize| m[a][b] * m[c][d] - m[a][d] * m[c][b];
    let near = |v: i64| (v + 0x800) >> 12;
    let [p, q, r] = [
        near(minor(1, 1, 2, 2)),
        near(minor(1, 0, 2, 2)),
        near(minor(1, 0, 2, 1)),
    ];
    let volume = near(m[0][0] * p - m[0][1] * q + m[0][2] * r);
    if volume == 0 {
        return [[4096, 0, 0], [0, 4096, 0], [0, 0, 4096]];
    }
    // `FX_GetDivResult`: 1.0 over the volume, to the nearest.
    let over = (((1_i64 << 44) / volume) + (1 << 19)) >> 20;
    let part = |v: i64| (over * v) >> 12;
    [
        [
            part(p),
            -part(minor(0, 1, 2, 2) >> 12),
            part(minor(0, 1, 1, 2) >> 12),
        ],
        [
            -part(q),
            part(minor(0, 0, 2, 2) >> 12),
            -part(minor(0, 0, 1, 2) >> 12),
        ],
        [
            part(r),
            -part(minor(0, 0, 2, 1) >> 12),
            part(minor(0, 0, 1, 1) >> 12),
        ],
    ]
}

/// One thing the player touches.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Touch {
    pub normal: Vec3,
    pub props: SurfaceProps,
    pub support: Option<Support>,
}

/// What the last collision left.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Body {
    /// Whether anything has been looked for yet.
    ready: bool,
    /// The collider's own ground flag, and the player's copy of it.
    pub on_ground: bool,
    pub holds: bool,
    /// The floor he stands on, whose platform carries him.
    pub floor: Option<Touch>,
    /// The flattest floor normal of the last collision.
    flattest: Vec3,
    pub wall: Option<Touch>,
    pub ceiling: bool,
    /// `mGroundY`, `mFloorClass` and `mFloorNormal`.
    pub ground: Option<f32>,
    pub class: u8,
    pub normal: Vec3,
    /// `mSnapToFloor`.
    snaps: bool,
}

/// What the framework's collision may not change.
pub(super) struct Parked {
    position: Vec3,
    velocity: Vec3,
    grounded: bool,
    support: Option<Support>,
    floor_normal: Vec3,
    ground_props: SurfaceProps,
    wall_normal: Vec3,
    wall_timer: f32,
}

/// How high above his feet Yoshi puts out his tongue, in the game's units.
const TONGUE_HEIGHT: f32 = 80.0;

/// A line's nearest hit.
#[derive(Clone, Copy)]
struct Hit {
    at: Vec3,
    touch: Touch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Floor,
    Wall,
    Under,
}

fn kind(normal: Vec3) -> Kind {
    if normal.y > FLOOR_ABOVE {
        Kind::Floor
    } else if normal.y > UNDER_BELOW {
        Kind::Wall
    } else {
        Kind::Under
    }
}

/// How a mechanism takes along whoever stands on it (`BeforeClsnCallback`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Carry {
    Nothing,
    Move,
    MoveAndTurn,
}

/// The pushes of one collision: the least and the greatest of each axis.
#[derive(Default)]
struct Push {
    least: Vec3,
    most: Vec3,
}

impl Push {
    fn add(&mut self, push: Vec3) {
        self.least = self.least.min(push);
        self.most = self.most.max(push);
    }
}

/// What `dBgCh_SphCrr` found.
#[derive(Default)]
struct Overlap {
    floor: Option<Touch>,
    flattest: Vec3,
    wall: Option<Touch>,
    under: Option<Touch>,
    push: Push,
}

/// How far a sphere's centre is pushed out along the face's normal, and whether the face itself was met.
#[allow(clippy::too_many_arguments)]
fn overlap(
    [a, b, c]: [Vec3; 3],
    normal: Vec3,
    centre: Vec3,
    depth: f32,
    sunk: f32,
    wide: bool,
    class: u8,
    rises: bool,
    upward: f32,
    is: Kind,
) -> Option<(f32, bool)> {
    let from = centre - a;
    let face = from.dot(normal) - sunk;
    if face > SPHERE + REST || face < -depth {
        return None;
    }
    let edge = |p: Vec3, q: Vec3| {
        let out = (q - p).cross(normal).normalize_or_zero();
        (out, (centre - p).dot(out))
    };
    let mut edges = [edge(a, b), edge(b, c), edge(c, a)];
    if edges.iter().any(|(_, off)| *off >= SPHERE) {
        return None;
    }
    edges.sort_by(|p, q| q.1.total_cmp(&p.1));
    let [(first, off), (second, next), _] = edges;
    if off <= 0.0 {
        return Some(((SPHERE - face).max(0.0), true));
    }
    let square = SPHERE * SPHERE;
    let cosine = first.dot(second);
    let reach = if cosine * off > next {
        // Beside an edge.
        let share = if wide { face } else { face / 4.0 };
        match is {
            Kind::Wall => {
                let limit = if class == 1 { share } else { face };
                if off > limit {
                    return None;
                }
            }
            Kind::Under if off > share => return None,
            Kind::Floor if off > share && (rises || upward > face / face.hypot(off)) => {
                return None
            }
            _ => {}
        }
        square - off * off
    } else {
        // Beside a corner.
        let spread = cosine * cosine - 1.0;
        if spread.abs() < 8.0 / 1024.0 {
            return None;
        }
        let along = (cosine * next - off) / spread;
        let across = next - along * cosine;
        let beside = (first * along + second * across).length_squared();
        if face < 0.0 || face * face < beside || square <= beside {
            return None;
        }
        square - beside
    };
    let out = reach.max(0.0).sqrt() - face;
    (out >= 0.0).then_some((out, false))
}

/// Where the line from `start` along `delta` passes through the front of a triangle, from 0 to 1.
fn pierces([a, b, c]: [Vec3; 3], normal: Vec3, start: Vec3, delta: Vec3) -> Option<f32> {
    let from = (start - a).dot(normal);
    let to = from + delta.dot(normal);
    if from < 0.0 || to >= 0.0 || from == to {
        return None;
    }
    let share = from / (from - to);
    let at = start + delta * share;
    let inside =
        |p: Vec3, q: Vec3| (at - p).dot((q - p).cross(normal).normalize_or_zero()) <= LINE_SLACK;
    (inside(a, b) && inside(b, c) && inside(c, a)).then_some(share)
}

impl Body {
    /// The floor below `feet`, as the movement asks for it.
    pub(super) fn floor_under(&self, feet: Vec3) -> ds_motion::Floor {
        let fx = |part: f32| (part * 4096.0).round() as i32;
        ds_motion::Floor {
            normal: self.normal.to_array().map(fx),
            class: self.class,
            contact: self.holds,
            drop: self
                .ground
                .map_or(i32::MAX, |ground| ((feet.y - ground) / FX).round() as i32),
            follow: 0,
        }
    }
}

impl Body {
    /// The moving thing that holds him, if any.
    pub(super) fn support(&self) -> Option<Support> {
        self.floor.filter(|_| self.on_ground)?.support
    }
}

impl State {
    /// How `support` carries a rider in the game.
    fn ds_carry(&self, c: &CompiledLevel, support: Support) -> Carry {
        let Support::Mesh(j) = support else {
            return Carry::MoveAndTurn;
        };
        let motion = c.level.meshes[c.moving_meshes[j].mesh].motion.as_ref();
        match motion
            .and_then(|m| m.ds_clock.as_ref())
            .map(|spec| spec.actor.as_str())
        {
            Some("elevator" | "belt") => Carry::Nothing,
            Some("cube" | "pendulum" | "plunger" | "platform") => Carry::Move,
            _ => Carry::MoveAndTurn,
        }
    }

    /// Whether `support` holds a sphere past its edges by all of the depth left, not a quarter of it
    /// (`SetEdgeToleranceShift(0)`).
    fn ds_wide_edges(&self, c: &CompiledLevel, support: Option<Support>) -> bool {
        let Some(Support::Mesh(j)) = support else {
            return false;
        };
        let motion = c.level.meshes[c.moving_meshes[j].mesh].motion.as_ref();
        motion
            .and_then(|m| m.ds_clock.as_ref())
            .is_some_and(|spec| matches!(spec.actor.as_str(), "hand" | "platform"))
    }

    /// The space of the mesh `support`, if an actor of the game moves it.
    fn ds_space(&self, c: &CompiledLevel, support: Option<Support>) -> Option<Space> {
        let Support::Mesh(j) = support? else {
            return None;
        };
        let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
        let motion = mesh.motion.as_ref()?;
        if motion.ds_clock.is_none() && motion.ds_thwomp.is_none() {
            return None;
        }
        let (position, rotation) = self.mesh_pose(c, j);
        Some(Space::new(
            position,
            rotation,
            mesh.ds_scale.unwrap_or(4096),
        ))
    }

    /// The first thing on the line from `start` to `end`; `still` looks at the stage alone.
    fn ds_line(&self, c: &CompiledLevel, start: Vec3, end: Vec3, still: bool) -> Option<Hit> {
        let delta = end - start;
        let mut nearest = 1.0_f32;
        let mut found: Option<Hit> = None;
        let mut space: (Option<Support>, Option<Space>) = (None, None);
        let margin = LINE_SLACK + STRAY;
        self.cast_shapes(c, start, delta, margin, |shape, o, d, place| {
            let (rotation, scale, support) = place;
            if still && support.is_some() {
                return;
            }
            if space.0 != support {
                space = (support, self.ds_space(c, support));
            }
            let (o, d) = match &space.1 {
                Some(space) => {
                    let from = space.local(start);
                    (from, space.local(end) - from)
                }
                None => (o, d),
            };
            let (share, normal, props) = match shape {
                Shape::Triangle {
                    vertices, props, ..
                } => {
                    if self.ability_passes_surface(*props) {
                        return;
                    }
                    let Some(normal) = shape.face_normal(scale) else {
                        return;
                    };
                    let corners = vertices.map(|v| v * scale);
                    let Some(share) = pierces(corners, normal, o * scale, d * scale) else {
                        return;
                    };
                    (share, normal, *props)
                }
                _ => {
                    let Some((share, normal)) = super::sensors::front_hit(shape, o, d) else {
                        return;
                    };
                    (share, normal, SurfaceProps::default())
                }
            };
            if found.is_some() && share >= nearest {
                return;
            }
            nearest = share;
            found = Some(Hit {
                at: match &space.1 {
                    Some(space) => space.world(o + d * share),
                    None => start + delta * share,
                },
                touch: Touch {
                    normal: rotation * normal,
                    props,
                    support,
                },
            });
        });
        found
    }

    /// `dBgCh_Gnd`: the highest floor below `from`.
    fn ds_ground(&self, c: &CompiledLevel, from: Vec3) -> Option<Hit> {
        const DEEP: f32 = 400.0;
        self.ds_line(c, from, from - Vec3::Y * DEEP, false)
            .filter(|hit| hit.touch.normal.y > 0.0)
    }

    /// `dBgCh_SphCrr`: everything the sphere at `centre` overlaps.
    fn ds_overlaps(&self, c: &CompiledLevel, centre: Vec3, rises: bool, flattest: f32) -> Overlap {
        let mut found = Overlap {
            flattest: Vec3::NEG_Y,
            ..Overlap::default()
        };
        let mut space: (Option<Support>, Option<Space>) = (None, None);
        let reach = SPHERE + STRAY;
        self.near_shapes(c, centre, reach, |shape, at, (rotation, scale, support)| {
            if space.0 != support {
                space = (support, self.ds_space(c, support));
            }
            let at = space.1.as_ref().map_or(at, |space| space.local(centre));
            let (normal, out, faced, props) = match shape {
                Shape::Triangle {
                    vertices, props, ..
                } => {
                    if self.ability_passes_surface(*props) {
                        return;
                    }
                    let Some(local) = shape.face_normal(scale) else {
                        return;
                    };
                    let corners = vertices.map(|v| v * scale);
                    let centre = at * scale;
                    let normal = rotation * local;
                    let is = kind(normal);
                    let depth = match props.ds_depth {
                        0 => DEPTH,
                        depth => f32::from(depth) / 1000.0,
                    };
                    let wide = self.ds_wide_edges(c, support);
                    let Some((out, faced)) = overlap(
                        corners,
                        local,
                        centre,
                        depth,
                        match (&space.1, support) {
                            (Some(space), _) if space.scaled() => SUNK_SCALED,
                            (_, Some(_)) => SUNK_MOVING,
                            _ => SUNK,
                        },
                        wide,
                        props.ds_class,
                        rises,
                        // The game takes the world's normal along the collider's own up axis, a mix of two frames
                        // that lets an edge of a turned block lift him.
                        (rotation * normal).y,
                        is,
                    ) else {
                        return;
                    };
                    if is == Kind::Wall
                        && corners.iter().all(|&corner| {
                            let above = (rotation * (corner - centre)).y;
                            (-(LOW_WALL + SPHERE)..=LOW_WALL - SPHERE).contains(&above)
                        })
                    {
                        return;
                    }
                    (normal, out, faced, *props)
                }
                _ => {
                    let Some((normal, out)) = shape.contact(at, SPHERE) else {
                        return;
                    };
                    (rotation * normal, out, true, SurfaceProps::default())
                }
            };
            // The game hands the limit to the stage alone: a collider that moves starts its own query.
            if support.is_none() && flattest < normal.y {
                return;
            }
            let touch = Touch {
                normal,
                props,
                support,
            };
            let push = normal * out;
            match kind(normal) {
                Kind::Floor => {
                    if found.floor.is_none_or(|first| {
                        first.support == support && props.ds_order < first.props.ds_order
                    }) {
                        found.floor = Some(touch);
                    }
                    if normal.y > found.flattest.y {
                        found.flattest = normal;
                    }
                    found.push.add(Vec3::Y * push.y);
                }
                Kind::Wall => {
                    if found.wall.is_none_or(|last| {
                        last.support != support || props.ds_order >= last.props.ds_order
                    }) {
                        found.wall = Some(touch);
                    }
                    let level = if faced { 0.0 } else { push.y };
                    found.push.add(Vec3::new(push.x, level, push.z));
                }
                Kind::Under => {
                    found.under = Some(touch);
                    found.push.add(push);
                }
            }
        });
        found
    }

    /// `SetFloorSurfaceInfo`: a floor of class 1 stays the one that counts.
    fn ds_note_floor(body: &mut Body, touch: &Touch) {
        if body.class != 1 {
            body.class = touch.props.ds_class;
            body.normal = touch.normal;
        }
    }

    /// `func_ov002_020c14b8`.
    fn ds_find_ground(&self, c: &CompiledLevel, body: &mut Body, feet: Vec3) {
        body.class = 0;
        body.ground = None;
        if let Some(hit) = self.ds_ground(c, feet + Vec3::Y * GROUND_FROM) {
            Self::ds_note_floor(body, &hit.touch);
            body.ground = Some(hit.at.y);
        }
    }

    /// The body of someone the machine has just taken over.
    pub(super) fn ds_new_body(&self, c: &CompiledLevel) -> Body {
        let mut body = Body {
            ready: true,
            on_ground: self.grounded,
            holds: self.grounded,
            normal: self.floor_normal,
            flattest: self.floor_normal,
            ..Body::default()
        };
        self.ds_find_ground(c, &mut body, self.ds_feet());
        if self.grounded {
            body.floor = Some(Touch {
                normal: self.floor_normal,
                props: self.ground_props,
                support: self.support,
            });
        }
        body
    }

    /// The body of a player followed from the running game, whose floor and wall it finds again in the level.
    pub(super) fn ds_body_at(
        &self,
        c: &CompiledLevel,
        holds: bool,
        (class, normal): (u8, Vec3),
        ground: Option<f32>,
        wall: Option<Vec3>,
        ceiling: bool,
    ) -> Body {
        let feet = self.ds_feet();
        // What he rests on only just touches the sphere.
        let found = self.ds_overlaps(c, feet + Vec3::Y * (SPHERE - 0.002), false, 1.0);
        let near = |hit: &Hit| (hit.at.y - feet.y).abs() < 0.2;
        let below = self
            .ds_ground(c, feet + Vec3::Y * SPHERE)
            .filter(near)
            .map(|hit| hit.touch);
        let floor = found.floor.or(below).filter(|_| holds);
        Body {
            ready: true,
            on_ground: floor.is_some(),
            holds,
            floor,
            flattest: if floor.is_some() { normal } else { Vec3::NEG_Y },
            wall: wall.map(|normal| Touch {
                normal,
                support: found.wall.and_then(|wall| wall.support),
                ..Touch::default()
            }),
            ceiling,
            ground,
            class,
            normal,
            snaps: class == 1 && holds && normal.y < 0xFFF as f32 / 4096.0,
        }
    }

    /// Where a pole holds his feet; Wario hangs on in front of it.
    fn ds_on_pole(c: &CompiledLevel, k: usize, mario: &ds_motion::Mario) -> Vec3 {
        let off = match mario.grip {
            Some(face) if mario.character == crate::avatar::Character::Wario => {
                ds_motion::fixed_heading(face) * (-16.0 * UNIT)
            }
            _ => Vec3::ZERO,
        };
        c.level.poles[k].position + off + Vec3::Y * (mario.height as f32 * FX)
    }

    /// How a pole he does not hold pushes him out of its cylinder: by half of what is inside it on every control.
    fn ds_pole_push(&self, c: &CompiledLevel, feet: Vec3) -> Vec3 {
        let Some(k) = self.ds_finds_pole(c, feet) else {
            return Vec3::ZERO;
        };
        let pole = &c.level.poles[k];
        let away = (feet - pole.position).with_y(0.0);
        let inside = pole.radius + BODY - away.length();
        away.normalize_or_zero() * (0.5 * inside)
    }

    /// The pole whose cylinder his own meets.
    pub(super) fn ds_finds_pole(&self, c: &CompiledLevel, feet: Vec3) -> Option<usize> {
        c.poles.iter().copied().find(|&k| {
            let pole = &c.level.poles[k];
            let away = feet - pole.position;
            away.x.hypot(away.z) < pole.radius + BODY
                && away.y < pole.height
                && away.y > -150.0 * UNIT
        })
    }

    pub(super) fn ds_feet(&self) -> Vec3 {
        self.position - self.up * self.body_radius()
    }

    /// `func_ov002_020c19d0`: whether an upright wall crosses the line `reach` long along `face`, `height` up.
    pub(super) fn ds_faces_wall(
        &self,
        c: &CompiledLevel,
        feet: Vec3,
        face: i32,
        reach: f32,
        height: f32,
    ) -> bool {
        let from = feet + Vec3::Y * (height * UNIT);
        let to = from + ds_motion::fixed_heading(face) * (reach * UNIT);
        self.ds_line(c, from, to, false)
            .is_some_and(|hit| hit.touch.normal.y.abs() < 1.0 / 4096.0)
    }

    /// Whether an attack meets a wall ahead: for a punch or kick anything `reach` long at 60 units (`BgChEvt`) with an
    /// upright wall at 50 (`UpdatePunchKickAttack`), for Yoshi's tongue anything in its way.
    pub(super) fn ds_strikes(
        &self,
        c: &CompiledLevel,
        feet: Vec3,
        face: i32,
        reach: f32,
        tongue: bool,
    ) -> bool {
        let height = if tongue { TONGUE_HEIGHT } else { 60.0 };
        let from = feet + Vec3::Y * (height * UNIT);
        let to = from + ds_motion::fixed_heading(face) * (reach * UNIT);
        self.ds_line(c, from, to, false).is_some()
            && (tongue || self.ds_faces_wall(c, feet, face, 100.0, 50.0))
    }

    /// The water, the caps and the pole that change what he can do.
    pub(super) fn ds_around(
        &self,
        c: &CompiledLevel,
        feet: Vec3,
        mario: &ds_motion::Mario,
    ) -> ds_motion::Around {
        use crate::avatar::PowerUp;
        let up = |units: f32| feet + Vec3::Y * (units * UNIT);
        ds_motion::Around {
            water: self.ds_water(c, feet).map(|surface| {
                ((surface - feet.y) / UNIT * 4096.0)
                    .clamp(-2e9, 2e9)
                    .round() as i32
            }),
            roof: mario.action == ds_motion::Action::Swim
                && self.ds_line(c, up(80.0), up(150.0), false).is_some(),
            metal: self.avatar.metal(),
            wings: self.avatar.wing_seconds != 0.0 || self.avatar.power == PowerUp::Wing,
            balloon: self.avatar.power == PowerUp::Balloon,
            handstand: self.pole.is_some_and(|k| c.level.poles[k].handstand),
        }
    }

    /// The water he is in, or the one under him (`mWaterSurfaceY`).
    fn ds_water(&self, c: &CompiledLevel, feet: Vec3) -> Option<f32> {
        if c.water.is_empty() {
            return None;
        }
        c.water_surface_with(feet, &self.signals)
            .or_else(|| c.water_surface_with(feet - Vec3::Y * (160.0 * UNIT), &self.signals))
    }

    /// `ClampSwimHeight`: a swimmer stays under the surface, and under what hangs low over it.
    fn ds_swims(&self, c: &CompiledLevel, mut feet: Vec3, holds: bool) -> Vec3 {
        let Some(surface) = self.ds_water(c, feet) else {
            return feet;
        };
        if !holds {
            feet.y = feet.y.min(surface - 80.0 * UNIT);
        }
        let up = |units: f32| feet + Vec3::Y * (units * UNIT);
        if let Some(hit) = self.ds_line(c, up(80.0), up(150.0), false) {
            let most = hit.at.y - 130.0 * UNIT;
            if feet.y >= most {
                feet.y = (feet.y - 4.0 * UNIT).max(most);
            }
        }
        feet
    }

    /// What `St_LedgeHang_Main` looks at around the ledge.
    pub(super) fn ds_ledge(
        &self,
        c: &CompiledLevel,
        body: &Body,
        mario: &ds_motion::Mario,
    ) -> ds_motion::Ledge {
        let feet = self.ds_feet();
        let back = -ds_motion::fixed_heading(mario.face);
        let side = ds_motion::fixed_heading(mario.face + 0x4000) * (60.0 * UNIT);
        let behind = feet + back * (32.0 * UNIT);
        let up = |units: f32| Vec3::Y * (units * UNIT);
        let turns = |support: Option<Support>| -> bool {
            // `AngleDiff(mAngle.y, other->mAngle.y) >= 0x4000`.
            let Some(Support::Mesh(j)) = support else {
                return false;
            };
            let (_, rotation) = self.mesh_pose(c, j);
            let ahead = rotation * Vec3::Z;
            Vec3::new(ahead.x, 0.0, ahead.z).dot(back) >= 0.0
        };
        let settled = !mario.just_caught() && body.wall.is_some();
        let floor = body.floor.filter(|_| body.on_ground);
        let moved = |hit: Option<Hit>| hit.is_some_and(|hit| hit.touch.support.is_some());
        let low = behind - up(10.0);
        ds_motion::Ledge {
            blocked: self
                .ds_line(c, behind - up(32.0), behind + up(32.0), false)
                .is_some(),
            climbs: settled
                && (floor.is_some_and(|floor| turns(floor.support))
                    || body.wall.is_some_and(|wall| wall.support.is_some()))
                || self
                    .ds_ground(c, behind + up(20.0))
                    .is_some_and(|hit| hit.at.y >= feet.y - 80.0 * UNIT)
                || moved(self.ds_line(c, low, low + side, false))
                || moved(self.ds_line(c, low, low - side, false)),
            drops: settled && floor.is_some_and(|floor| floor.support.is_some())
                || self
                    .ds_line(c, low, feet + back * (96.0 * UNIT) - up(10.0), false)
                    .is_some(),
        }
    }

    /// `func_ov002_020d0178`: the ledge in front of him, or with `behind` the one he has just stepped off.
    /// Gives his new place and facing.
    fn ds_find_ledge(
        &self,
        c: &CompiledLevel,
        feet: Vec3,
        face: i32,
        behind: bool,
    ) -> Option<(Vec3, i32)> {
        const TOP: f32 = 0xF04 as f32 / 4096.0;
        const SIDE: f32 = 0x2C7 as f32 / 4096.0;
        let along = if behind { face + 0x8000 } else { face };
        let over = feet + ds_motion::fixed_heading(along) * (64.0 * UNIT);
        let top = self.ds_ground(c, over + Vec3::Y * (200.0 * UNIT))?;
        let rise = top.at.y - feet.y;
        let range = if behind { 0.0..=1.0 } else { 1.0..=2.0 };
        if !range.contains(&rise) || top.touch.normal.y < TOP {
            return None;
        }
        let edge = Vec3::new(over.x, top.at.y, over.z);
        let wall = self.ds_line(c, feet, edge, false)?;
        let normal = wall.touch.normal;
        if normal.y >= SIDE {
            return None;
        }
        let fx = |part: f32| (part * 4096.0).round() as i32;
        let angle = ds_motion::atan2(fx(normal.x), fx(normal.z));
        let off = i32::from((angle - face) as i16).abs();
        if behind && off > 0x4000 || !behind && off < 0x4000 {
            return None;
        }
        let lift = Vec3::Y;
        if self.ds_line(c, feet + lift, edge + lift, false).is_some() {
            return None;
        }
        let above = Vec3::new(feet.x, top.at.y + 10.0 * UNIT, feet.z);
        if self.ds_line(c, feet, above, false).is_some() {
            return None;
        }
        let place = Vec3::new(
            wall.at.x - normal.x * UNIT,
            top.at.y,
            wall.at.z - normal.z * UNIT,
        );
        Some((place, i32::from((angle + 0x8000) as i16)))
    }

    /// `dBgS_RideCallBack`: what a belt does to whoever has come to stand on it.
    fn ds_rides(&self, c: &CompiledLevel, support: Option<Support>) -> Vec3 {
        match support {
            Some(Support::Mesh(j)) => self.mesh_surface_velocity(c, j) * CONTROL_DT,
            _ => Vec3::ZERO,
        }
    }

    /// `func_ov002_020c231c`: a walk on a floor of class 1 keeps his feet on it.
    fn ds_snap(
        &self,
        c: &CompiledLevel,
        body: &mut Body,
        mario: &ds_motion::Mario,
        from: Vec3,
        feet: &mut Vec3,
    ) -> bool {
        use ds_motion::Action;
        let snapped = body.snaps;
        if body.ground.is_none() {
            if !snapped {
                return false;
            }
            *feet = (*feet + from) * 0.5;
            self.ds_find_ground(c, body, *feet);
        }
        let Some(ground) = body.ground else {
            return false;
        };
        if matches!(
            mario.action,
            Action::Walk | Action::TurnAround | Action::Crouch | Action::Crawl | Action::BurnFire
        ) {
            if body.class == 1 && body.normal.y < 0xFFF as f32 / 4096.0 {
                if (feet.y - ground).abs() < SNAP {
                    feet.y = ground;
                    body.snaps = true;
                    return true;
                }
                if !snapped {
                    let back = -ds_motion::fixed_heading(mario.heading) * (80.0 * UNIT);
                    let hit = self.ds_line(c, *feet, *feet + back, false);
                    if let Some(hit) = hit.filter(|hit| hit.touch.props.ds_class == 1) {
                        *feet = hit.at;
                        body.snaps = true;
                        return true;
                    }
                }
            }
            if snapped && (feet.y - ground).abs() < SNAP {
                feet.y = ground;
            }
        }
        body.snaps = false;
        false
    }

    /// `dBgCh_Actr::UpdateExtraContinous`. `from` is where the control began; tells whether a floor stopped him.
    fn ds_collide(
        &self,
        c: &CompiledLevel,
        body: &mut Body,
        from: Vec3,
        feet: &mut Vec3,
        flattest: f32,
    ) -> (bool, Overlap) {
        let height = Vec3::Y * SPHERE;
        let mut start = from + height;
        if let Some(hit) = self.ds_line(c, from, start, true) {
            start = hit.at + hit.touch.normal * BACK_OFF;
        }
        let (mut line_floor, mut line_wall, mut line_under) = (None, None, None);
        if let Some(hit) = self.ds_line(c, start, *feet + height, false) {
            match kind(hit.touch.normal) {
                Kind::Floor => line_floor = Some(hit.touch),
                Kind::Wall => line_wall = Some(hit.touch),
                Kind::Under => line_under = Some(hit.touch),
            }
            let back = hit.at + hit.touch.normal * BACK_OFF;
            if let Some(under) = self.ds_line(c, back, back - height, false) {
                let normal = under.touch.normal;
                if kind(normal) == Kind::Floor {
                    line_floor = Some(under.touch);
                }
                let floor = under.at + normal * (4.0 * UNIT);
                *feet = match self.ds_line(c, floor, floor + 2.0 * height, false) {
                    Some(roof) => {
                        let middle = (roof.at.y + floor.y) * 0.5;
                        Vec3::new(roof.at.x, middle, roof.at.z) - height
                    }
                    None => floor - normal * BACK_OFF - 0.5 * height,
                };
            } else {
                *feet = back - height;
            }
            if let Some(hit) = self.ds_line(c, from + height, *feet + height, false) {
                if hit.touch.normal.y >= 0.0 {
                    *feet = hit.at;
                }
            }
        }
        body.on_ground = false;
        let rises = feet.y > from.y;
        let mut stops = false;
        if let Some(floor) = line_floor {
            *feet += self.ds_rides(c, floor.support);
            stops = true;
        }
        let mut found = self.ds_overlaps(c, *feet + height, rises, flattest);
        // A floor the line had met already does not count as met by the sphere, and what nothing new met does
        // not push: a fast fall ends half a body deep for one control.
        let any = found.floor.is_some() && line_floor.is_none()
            || found.wall.is_some()
            || found.under.is_some();
        // A line's floor is the first to be noted, and the sphere's walls come after a line's.
        found.floor = line_floor.or(found.floor);
        found.wall = found.wall.or(line_wall);
        found.under = found.under.or(line_under);
        if any {
            if let Some(floor) = found.floor.filter(|_| !stops) {
                *feet += self.ds_rides(c, floor.support);
                stops = true;
            }
            *feet += found.push.least + found.push.most;
            if let (None, Some(wall)) = (found.floor, found.wall) {
                if wall.normal.y >= 0.0 {
                    if let Some(hit) = self.ds_line(c, *feet + 2.0 * height, *feet, false) {
                        *feet = hit.at + hit.touch.normal * BACK_OFF;
                        match kind(hit.touch.normal) {
                            Kind::Floor => {
                                found.floor = Some(hit.touch);
                                *feet += self.ds_rides(c, hit.touch.support);
                                stops = true;
                            }
                            Kind::Under => {
                                found.under.get_or_insert(hit.touch);
                            }
                            Kind::Wall => {}
                        }
                    }
                } else if let Some(hit) = self.ds_line(c, *feet, *feet + 2.0 * height, false) {
                    *feet = hit.at + hit.touch.normal * BACK_OFF - 2.0 * height;
                }
            } else if found.push.least.y <= -SPHERE {
                if let Some(hit) = self.ds_line(c, from + height, *feet + height, true) {
                    *feet = hit.at + hit.touch.normal * BACK_OFF;
                }
            }
        }
        body.on_ground = stops;
        (stops, found)
    }

    /// One control of the game's own collision, after its movement has set the speeds: `ride` is where the platform
    /// under him stood when the control began.
    pub(super) fn ds_body_step(&mut self, c: &CompiledLevel, ride: Option<(Support, Vec3, Quat)>) {
        let Some(mut driven) = self.ds_driven.take() else {
            return;
        };
        let mario = &mut driven.mario;
        let body = &mut driven.body;
        let shift = mario.shift.map(|part| part as f32 * FX);
        let from = self.ds_feet() + Vec3::from(shift) - Vec3::Y * (mario.snap as f32 * FX);
        // `UpdatePos`: on the ground the slope shortens the level speed.
        let mut level = ds_motion::fixed_heading(mario.heading) * (mario.speed as f32 * FX);
        if body.holds {
            level *= body.normal.y;
        }
        let mut feet = from
            + level
            + self.ds_pole_push(c, self.ds_feet())
            + Vec3::Y * (mario.rise as f32 * FX);
        let pole = self.pole.filter(|_| mario.action.on_a_pole());
        if let Some(k) = pole {
            feet = Self::ds_on_pole(c, k, mario);
        }
        if mario.action == ds_motion::Action::Swim {
            feet = self.ds_swims(c, feet, body.holds);
        }
        // `func_ov002_020c2db8`.
        self.ds_find_ground(c, body, feet);
        let snapped = self.ds_snap(c, body, mario, from, &mut feet);
        // `func_ov002_020c25a8`.
        let in_air = mario.is_airborne() && mario.in_air_state();
        let steep = body.on_ground && !in_air && body.flattest.y < 0xF20 as f32 / 4096.0;
        if body.on_ground {
            if let Some((support, at, turned)) = ride {
                let carry = self.ds_carry(c, support);
                let (to, turns) = match support {
                    Support::Mesh(j) => self.mesh_pose(c, j),
                    Support::Platform(i) => {
                        c.level.platforms[i].pose((self.time + super::DT) * c.time_scale)
                    }
                    Support::Collapse(_) => (at, turned),
                };
                if carry != Carry::Nothing {
                    // `dBgW_KcMbg::TransformPos`.
                    feet =
                        Space::new(to, turns, 4096).world(Space::new(at, turned, 4096).local(feet));
                }
                if carry == Carry::MoveAndTurn {
                    let ahead = turns * (turned.conjugate() * Vec3::Z);
                    let turn = ahead.x.atan2(ahead.z) / std::f32::consts::TAU * 65536.0;
                    mario.turn(turn.round() as i32);
                }
            }
        }
        let (stops, found) =
            self.ds_collide(c, body, from, &mut feet, if snapped { 0.0 } else { 1.0 });
        if stops {
            mario.rise = 0;
        }
        body.flattest = found.flattest;
        body.floor = found.floor;
        body.wall = found.wall;
        body.ceiling = found.under.is_some();
        body.holds = body.on_ground;
        if body.wall.is_some() && steep && !mario.action.submerged() {
            // `func_020371fc`: a wall may not lift him off a steep floor.
            if let Some(hit) = self.ds_ground(c, feet + Vec3::Y * SPHERE) {
                let gap = feet.y - hit.at.y;
                if gap > 0.0 && gap < 2.0 * SPHERE {
                    feet.y = hit.at.y;
                    body.floor = Some(hit.touch);
                    body.on_ground = true;
                }
            }
        }
        let mut airborne = !body.holds;
        if let Some(floor) = body.floor.filter(|_| body.holds) {
            Self::ds_note_floor(body, &floor);
            body.ground = Some(feet.y);
            if floor.props.ds_class != 1 && floor.normal.y != 0.0 && !mario.action.submerged() {
                let follow = level.dot(Vec3::new(floor.normal.x, 0.0, floor.normal.z)) / FX;
                let fall = -(follow / floor.normal.y + 0x8000 as f32);
                if fall < 0.0 {
                    mario.rise = fall.round() as i32;
                }
            }
        } else if airborne {
            if body.ceiling && mario.rise > 0 {
                mario.rise = -0x1000;
            }
            // `func_ov002_020cef84`.
            if in_air && mario.rise > 0 {
                let up = |units: f32| feet + Vec3::Y * (units * UNIT);
                let hit = self.ds_line(c, up(100.0), up(150.0), false);
                if hit.is_some_and(|hit| hit.at.y - feet.y < 140.0 * UNIT) {
                    mario.rise = -0x1000;
                    body.ceiling = true;
                }
            }
        }
        if snapped {
            body.holds = true;
            airborne = false;
        }
        if let Some(wall) = body.wall.filter(|_| !mario.action.submerged()) {
            feet -= Vec3::new(wall.normal.x, 0.0, wall.normal.z) * (2.0 * UNIT);
        }
        let fx = |part: f32| (part * 4096.0).round() as i32;
        let wall = body.wall.map(|wall| {
            let angle = ds_motion::atan2(fx(wall.normal.x), fx(wall.normal.z));
            let into = angle + 0x8000;
            // A probe that meets a wall is as good as one at no distance.
            let near = |hit: bool| if hit { 0 } else { i32::MAX };
            let slide = if mario.character == crate::avatar::Character::Mario {
                self.ds_faces_wall(c, feet, into, 60.0, 120.0)
            } else {
                self.ds_faces_wall(c, feet, into, 100.0, 150.0)
            };
            ds_motion::Wall {
                angle,
                slide_gap: near(slide),
                push_gap: near(self.ds_faces_wall(c, feet, mario.face, 80.0, 50.0)),
                upright: wall.normal.y.abs() < 1.0 / 4096.0,
            }
        });
        mario.touch(wall, airborne, body.floor_under(feet));
        if let Some(wall) = wall {
            let ledge = mario
                .may_catch()
                .then(|| self.ds_find_ledge(c, feet, mario.face, false))
                .flatten();
            if let Some((place, face)) = ledge {
                feet = place;
                mario.catch_ledge(face, false);
            } else {
                mario.meet(wall);
            }
        }
        // `func_ov002_020d06c0`: he slips off an edge and turns to hold on to it.
        if mario.may_catch_behind()
            && body
                .ground
                .is_none_or(|ground| ground <= feet.y - 160.0 * UNIT)
        {
            if let Some((place, face)) = self.ds_find_ledge(c, feet, mario.face, true) {
                feet = place;
                mario.catch_ledge(face, true);
            }
        }
        if mario.may_climb() {
            if let Some(k) = self.ds_finds_pole(c, feet) {
                let pole = &c.level.poles[k];
                let height = ((feet.y - pole.position.y) / FX).round() as i32;
                mario.climb_on(height, (pole.height / FX).round() as i32);
                feet = Vec3::new(pole.position.x, feet.y, pole.position.z);
                self.pole = Some(k);
            }
        }
        if !mario.action.on_a_pole() {
            self.pole = None;
        }
        mario.floor_moved(body.floor_under(feet));
        self.position = feet + self.up * self.body_radius();
        self.grounded = !mario.is_airborne();
        self.support = body
            .floor
            .filter(|_| body.on_ground)
            .and_then(|f| f.support);
        self.ground_velocity = Vec3::ZERO;
        self.floor_normal = if self.grounded { body.normal } else { self.up };
        self.ground_props = match body.floor.filter(|_| body.on_ground) {
            Some(floor) => floor.props,
            None => SurfaceProps {
                ds_class: body.class,
                ..SurfaceProps::default()
            },
        };
        if let Some(wall) = body.wall {
            self.wall_normal = wall.normal;
            self.wall_timer = WALL_CONTACT_GRACE;
        }
        let rise = if self.grounded {
            0.0
        } else {
            mario.rise as f32 * FX
        };
        driven.planar =
            ds_motion::fixed_heading(mario.heading) * (mario.speed as f32 * FX) / CONTROL_DT;
        driven.vertical = (!self.grounded).then_some(rise / CONTROL_DT);
        self.velocity = driven.planar + self.up * (rise / CONTROL_DT);
        self.facing = ds_motion::fixed_heading(mario.face);
        self.ds_driven = Some(driven);
    }

    /// Holds him still while the framework's collision looks at what he touches.
    pub(super) fn ds_park(&mut self) -> Parked {
        let parked = Parked {
            position: self.position,
            velocity: self.velocity,
            grounded: self.grounded,
            support: self.support,
            floor_normal: self.floor_normal,
            ground_props: self.ground_props,
            wall_normal: self.wall_normal,
            wall_timer: self.wall_timer,
        };
        self.velocity = Vec3::ZERO;
        parked
    }

    /// Puts him back, unless something struck him meanwhile.
    pub(super) fn ds_unpark(&mut self, parked: Parked) {
        self.position = parked.position;
        self.ds_touch = None;
        self.ground_velocity = Vec3::ZERO;
        if self.velocity.length_squared() > 1e-4 {
            return;
        }
        self.velocity = parked.velocity;
        self.grounded = parked.grounded;
        self.support = parked.support;
        self.floor_normal = parked.floor_normal;
        self.ground_props = parked.ground_props;
        self.wall_normal = parked.wall_normal;
        self.wall_timer = parked.wall_timer;
    }

    /// Whether the body needs looking for its first floor.
    pub(super) fn ds_ready(&self, body: &Body) -> bool {
        body.ready
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scaled_collider_has_the_running_games_inverse() {
        // Read from the Tick Tock Clock's Thwomp, one of its gears and one of its plungers.
        for (yaw, to_world, to_local) in [
            (
                -135.0_f32,
                [[-290, 0, 289], [0, 409, 0], [-290, 0, -290]],
                [[-29696, 0, -29696], [0, 40960, 0], [29696, 0, -29696]],
            ),
            (
                18.71,
                [[387, 0, -132], [0, 409, 0], [131, 0, 387]],
                [[39936, 0, 13312], [0, 40960, 0], [-13312, 0, 38912]],
            ),
            (
                45.0,
                [[289, 0, -290], [0, 409, 0], [289, 0, 289]],
                [[29696, 0, 28672], [0, 40960, 0], [-29696, 0, 28672]],
            ),
        ] {
            let space = Space::new(Vec3::ZERO, Quat::from_rotation_y(yaw.to_radians()), 409);
            assert_eq!(space.to_world, to_world, "{yaw}");
            assert_eq!(space.to_local, to_local, "{yaw}");
        }
    }
}
