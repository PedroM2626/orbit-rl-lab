//! What Mario does at a wall in Super Mario Galaxy (`player_physics.galaxy_wall`): he sticks to it
//! on the way down, slides, lets go or jumps off, and a spin next to it throws him back. A long jump
//! into one knocks him down. From the Petari decompilation (MarioWall.cpp, Mario::checkAllWall,
//! MarioActor::updatePunching, Mario::checkWallJumpHit and MarioBlown.cpp).
use super::{
    galaxy_flight::Flight,
    galaxy_stance::{face_depth, THICKNESS},
    AirReaction, CompiledLevel, State,
};
use crate::{
    collision::{closest_triangle, Shape},
    level::{GalaxyWall, StationaryJumpResponse},
};
use glam::Vec3;

const FRAME: f32 = 1.0 / 60.0;

/// A wall within reach: its normal, the distance and whether he faces it and not only its edge.
#[derive(Clone, Copy, Debug)]
struct Near {
    normal: Vec3,
    distance: f32,
    square: bool,
    /// The course forbids wall jumps on it.
    bare: bool,
}
#[derive(Clone, Copy, Debug)]
struct Stick {
    normal: Vec3,
    frames: u32,
    slide: f32,
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Wall {
    stick: Option<Stick>,
    /// The wall he left, which holds him again only after another one or a floor.
    left: Option<Vec3>,
    /// He is in the air from a wall jump, which sticks without the control stick.
    jumped: bool,
    /// Frames until he falls after letting go, and the push of the first one.
    letting_go: u32,
    /// Frames in which the spin still hits walls.
    punch: u32,
    /// Frames in which it still hits enemies, also after a wall.
    strikes: u32,
    /// A spin has already hit a wall on this flight.
    punched: bool,
    /// Frames in which the last press of the jump button still counts at a new wall.
    pressed: u32,
    /// A long jump hit a wall: he falls back and lies on the floor without control.
    blown: Option<Blown>,
}
#[derive(Clone, Copy, Debug)]
struct Blown {
    /// Level with the floor.
    velocity: Vec3,
    /// Frames in the air, then on the floor.
    frames: u32,
    down: bool,
}
impl Wall {
    pub(super) fn is_blown(&self) -> bool {
        self.blown.is_some()
    }
}
/// How one frame at a wall moves him.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Motion {
    Held(Vec3),
    /// Off the wall, with the velocity of the first frame.
    Jump(Vec3),
    Punch(Vec3),
    /// Without control on the floor.
    Down(Vec3),
    /// Falling again, with this velocity, when a shock ends in the air.
    Thrown(Vec3),
    /// Off an enemy he jumped on.
    Stomp(Vec3),
}

impl State {
    /// Whether a knock from a wall keeps the controls from him.
    pub(super) fn galaxy_blown(&self) -> bool {
        self.galaxy_wall.blown.is_some()
    }
    /// A press of the jump button gets him up once he has lain on the floor for a while.
    pub(super) fn galaxy_gets_up(&mut self, rule: GalaxyWall) -> bool {
        // The game reads the button in the second frame of the control.
        let up = self
            .galaxy_wall
            .blown
            .is_some_and(|b| b.down && self.grounded && b.frames + 2 > rule.blown_wait);
        if up {
            self.galaxy_wall.blown = None;
        }
        up
    }

    /// One frame of the knock (MarioBlown::update), or none once it is over.
    fn galaxy_blown_frame(&mut self, rule: GalaxyWall, mut blown: Blown) -> Option<Motion> {
        if self.grounded && !blown.down {
            blown.down = true;
            blown.frames = 0;
        }
        let over = blown.down && (!self.grounded || blown.frames >= rule.blown_frames);
        blown.frames += 1;
        let motion = if blown.down {
            let motion = Motion::Down(blown.velocity);
            blown.velocity *= rule.blown_keep;
            motion
        } else {
            // Two frames up; the rest of the rise is cut.
            let rise = if blown.frames <= 2 {
                rule.blown_up
            } else {
                -rule.blown_gravity * FRAME * (blown.frames - 3) as f32
            };
            Motion::Held(blown.velocity + self.up * rise)
        };
        self.galaxy_wall = Wall {
            blown: (!over).then_some(blown),
            ..Wall::default()
        };
        (!over).then_some(motion)
    }

    /// The spin of this control hits walls from now on.
    pub(super) fn galaxy_wall_spin(&mut self, rule: GalaxyWall) {
        self.galaxy_wall.punch = rule.punch_frames;
        self.galaxy_wall.strikes = rule.punch_frames;
    }
    /// Whether a spin still hits enemies around him.
    pub(super) fn galaxy_wall_spins(&self) -> bool {
        self.galaxy_wall.strikes > 0
    }
    pub(super) fn galaxy_wall_reset(&mut self) {
        self.galaxy_wall = Wall::default();
    }

    /// The walls around his chest, nearest first in each direction: ahead, behind and beside him.
    fn galaxy_walls(&self, c: &CompiledLevel, rule: GalaxyWall, front: Vec3) -> [Option<Near>; 3] {
        let height = if self.long_jump {
            rule.low_centre
        } else {
            rule.centre
        };
        let centre = self.position + self.up * (height - self.body_radius());
        let mut walls: [Option<Near>; 3] = [None; 3];
        let mut found = |normal: Vec3, offset: Vec3, bare: bool| {
            let distance = offset.length();
            let contact = offset / distance.max(1e-6);
            let depth = face_depth(
                normal,
                contact,
                rule.reach - distance,
                rule.reach,
                THICKNESS,
            );
            let steep = normal.dot(self.up).abs() <= 0.5;
            if !steep || distance >= rule.reach || depth.is_none() {
                return;
            }
            let facing = normal.dot(front);
            let side = if facing <= -0.5 {
                0
            } else if facing >= std::f32::consts::FRAC_1_SQRT_2 {
                1
            } else {
                2
            };
            if walls[side].is_none_or(|wall| distance < wall.distance) {
                walls[side] = Some(Near {
                    normal,
                    distance,
                    square: normal.dot(offset) > 0.999 * distance,
                    bare,
                });
            }
        };
        self.near_shapes(
            c,
            centre,
            rule.reach,
            |shape, o, (rotation, scale, _)| match shape {
                Shape::Triangle {
                    vertices, props, ..
                } => {
                    let [a, b, c] = vertices.map(|v| v * scale);
                    let point = o * scale;
                    let normal = (b - a).cross(c - a).normalize_or_zero();
                    found(
                        rotation * normal,
                        rotation * (point - closest_triangle(point, a, b, c)),
                        props.no_wall_jump,
                    );
                }
                Shape::Box {
                    center,
                    half,
                    rotation: turn,
                } => {
                    let local = turn.conjugate() * (o - *center);
                    let offset = local - local.clamp(-*half, *half);
                    let axis = offset.abs().max_position();
                    let mut normal = Vec3::ZERO;
                    normal[axis] = offset[axis].signum();
                    found(
                        rotation * (*turn * normal),
                        rotation * (*turn * offset),
                        false,
                    );
                }
                Shape::Sphere { .. } => {}
            },
        );
        walls
    }

    /// Whether he sticks to the wall ahead (Mario::isEnableStickWall).
    fn galaxy_sticks(
        &self,
        c: &CompiledLevel,
        rule: GalaxyWall,
        stick: Vec3,
        rise: f32,
        ahead: Option<Near>,
    ) -> Option<Near> {
        let wall = ahead.filter(|wall| wall.square && !wall.bare)?;
        let upright = wall.normal.dot(self.up).abs() < 10f32.to_radians().sin();
        let pushes = self.galaxy_wall.jumped || stick.dot(wall.normal) < -0.5;
        let body = self.body_radius();
        // The wall goes on at the height of his head.
        let head = self.position + self.up * (rule.head - body);
        let high = || self.ray_distance(c, self.position, -self.up, rule.min_height + body);
        let free = rise <= 0.0 && !self.ground_pound && self.galaxy_wall.punch == 0;
        (free
            && upright
            && pushes
            && self
                .galaxy_wall
                .left
                .is_none_or(|left| left.dot(wall.normal) < 0.1)
            && self.surface_hit(c, head, -wall.normal * 1.2).is_some()
            && high() >= rule.min_height + body)
            .then_some(wall)
    }

    /// One frame at a wall. `rise` is his vertical speed, `planar` the rest of his velocity and
    /// `pressed` a new press of the jump button.
    pub(super) fn galaxy_wall_frame(
        &mut self,
        c: &CompiledLevel,
        rule: GalaxyWall,
        stick: Vec3,
        (rise, planar): (f32, Vec3),
        pressed: bool,
    ) -> Option<Motion> {
        let up = self.up;
        if let Some(blown) = self.galaxy_wall.blown {
            return self.galaxy_blown_frame(rule, blown);
        }
        let wall = &mut self.galaxy_wall;
        wall.pressed = if pressed {
            6
        } else {
            wall.pressed.saturating_sub(1)
        };
        wall.strikes = wall.strikes.saturating_sub(1);
        if self.grounded {
            *wall = Wall {
                punch: wall.punch,
                strikes: wall.strikes,
                pressed: wall.pressed,
                ..Wall::default()
            };
        }
        let front = self.galaxy_front();
        if self.galaxy_wall.punch > 0 {
            self.galaxy_wall.punch -= 1;
            if !self.galaxy_wall.punched {
                let [ahead, behind, beside] = self.galaxy_walls(c, rule, front);
                if let Some(wall) = ahead.or(behind).or(beside) {
                    let out = (wall.normal - up * wall.normal.dot(up)).normalize_or_zero();
                    let share = if self.grounded { 1.0 } else { rule.punch_air };
                    self.galaxy_wall.punched = true;
                    self.galaxy_wall.punch = 0;
                    self.galaxy_wall.stick = None;
                    self.galaxy_wall.letting_go = 0;
                    return Some(Motion::Punch(
                        out * (rule.punch_out * share) + up * rule.punch_up,
                    ));
                }
            }
        }
        if self.grounded {
            return None;
        }
        if self.long_jump && rule.blown_share > 0.0 {
            let [ahead, ..] = self.galaxy_walls(c, rule, front);
            if let Some(wall) = ahead.filter(|wall| wall.square && planar.dot(wall.normal) < 0.0) {
                let back = planar - wall.normal * (2.0 * planar.dot(wall.normal));
                let level = (back - up * back.dot(up)) * rule.blown_share;
                self.facing = (-level).normalize_or(self.facing);
                return self.galaxy_blown_frame(
                    rule,
                    Blown {
                        velocity: level,
                        frames: 0,
                        down: false,
                    },
                );
            }
        }
        if self.galaxy_wall.letting_go > 0 {
            self.galaxy_wall.letting_go -= 1;
            return Some(Motion::Held(Vec3::ZERO));
        }
        let holding = self.galaxy_wall.stick;
        // While he holds on, his front stays turned to the wall.
        let front = holding.map_or(front, |held| -held.normal);
        let [ahead, ..] = self.galaxy_walls(c, rule, front);
        let Some(mut held) = holding else {
            let wall = self.galaxy_sticks(c, rule, stick, rise, ahead)?;
            self.position += wall.normal * (rule.gap - wall.distance);
            self.galaxy_wall.stick = Some(Stick {
                normal: wall.normal,
                frames: 0,
                slide: 0.0,
            });
            return Some(Motion::Held(Vec3::ZERO));
        };
        held.frames += 1;
        if let Some(wall) = ahead {
            held.normal = wall.normal;
        }
        if pressed || held.frames == 1 && self.galaxy_wall.pressed > 0 {
            let out = (held.normal - up * held.normal.dot(up)).normalize_or_zero();
            self.galaxy_wall.stick = None;
            self.galaxy_wall.left = Some(held.normal);
            self.galaxy_wall.jumped = true;
            self.galaxy_wall.pressed = 0;
            // The first frame already falls.
            return Some(Motion::Jump(
                out * rule.jump_out + up * (rule.jump_up - rule.jump_gravity * FRAME),
            ));
        }
        let away = stick.dot(held.normal) > 0.5;
        if away {
            held.frames = held.frames.max(rule.away_frames);
        }
        let gone = held.frames >= 3 && ahead.is_none();
        if gone || held.frames >= rule.stick_frames + rule.slide_frames {
            self.galaxy_wall.stick = None;
            self.galaxy_wall.left = Some(held.normal);
            self.galaxy_wall.jumped = false;
            self.galaxy_wall.letting_go = rule.drop_wait;
            return Some(Motion::Held(held.normal * rule.push));
        }
        if held.frames >= rule.stick_frames {
            held.slide = rule.slide_speed + (held.slide - rule.slide_speed) * rule.slide_keep;
        }
        self.galaxy_wall.stick = Some(held);
        let down = -(up - held.normal * up.dot(held.normal)).normalize_or_zero();
        Some(Motion::Held(down * held.slide))
    }

    /// The flight that a frame at a wall ends or starts. `gravity` is the level's.
    pub(super) fn galaxy_leaves_flight(&mut self, rule: GalaxyWall, motion: Motion, gravity: f32) {
        let up = self.up;
        self.long_jump = false;
        self.backflip_hold = false;
        self.launch_lag = 0.0;
        self.launch_lag_forward = 0.0;
        self.air_spin_index = None;
        self.air_spin_pending = false;
        self.galaxy_coast = None;
        self.galaxy_run = None;
        self.jump_combo = 0;
        let (velocity, front, still, fall) = match motion {
            Motion::Held(_) | Motion::Down(_) => {
                self.air_reaction = None;
                self.air_spin_done = false;
                self.galaxy_spun = false;
                self.galaxy_flight = None;
                return;
            }
            Motion::Jump(v) => {
                self.air_spin_done = false;
                self.galaxy_spun = false;
                (v, v - up * v.dot(up), rule.still_frames, rule.jump_gravity)
            }
            Motion::Stomp(v) => {
                self.air_spin_done = false;
                self.galaxy_spun = false;
                self.grounded = false;
                self.support = None;
                self.coyote = 0.0;
                (v, self.galaxy_front(), 0, rule.punch_gravity)
            }
            Motion::Thrown(v) => {
                self.air_spin_done = false;
                self.galaxy_spun = false;
                (v, self.galaxy_front(), 0, rule.punch_gravity)
            }
            Motion::Punch(v) => {
                self.air_spin_done = true;
                self.ground_spin_left = 0;
                self.grounded = false;
                self.support = None;
                self.coyote = 0.0;
                (v, self.galaxy_front(), 0, rule.punch_gravity)
            }
        };
        self.air_reaction = Some(AirReaction::SampledJump {
            vertical: StationaryJumpResponse {
                launch_speed: velocity.dot(up),
                gravity_scale: fall / gravity.max(1e-3),
                release_multiplier: 1.0,
            },
            drive: None,
        });
        let front = front.normalize_or(self.facing);
        if still > 0 {
            self.facing = front;
        }
        self.airborne_from_jump = true;
        let level = velocity - up * velocity.dot(up);
        self.galaxy_flight = Some(Flight::thrown(level, front, still));
    }
}
