//! Runs `ds_motion` in a `ds_motion` level: it takes the character over while he walks, jumps and lands on dry
//! ground or against a wall, and hands him back for water, poles, the ground pound and knockbacks.
use super::{ds_motion, CompiledLevel, State, COLLISION_SKIN, CONTROL_DT, WALL_CONTACT_GRACE};
use crate::collision::SurfaceProps;
use crate::level::{DsThrow, PlayerPhysics};
use glam::Vec3;

/// A game unit in metres.
const UNIT: f32 = 0.01;
/// An fx32 speed in units per control, in metres per second.
const SPEED: f32 = UNIT / 4096.0 / CONTROL_DT;
/// A velocity this far from the one handed out, in metres per second plus a share of it, came from outside.
const NUDGE: f32 = 0.3;
const NUDGE_SHARE: f32 = 0.25;
/// The share of a velocity that must lie along the heading for the heading to survive an outside change.
const KEEPS_HEADING: f32 = 0.5;
/// Mario's collision radius in the game, and the heights its wall probes look from, in metres.
const RADIUS: f32 = 0.5;
const LOW: f32 = 0.5;
const HIGH: f32 = 1.2;
/// How much farther than the body a probe may find the wall Mario leans on, in metres.
const LEAN: f32 = 0.05;
/// A walker stays on a slope that has dropped no more than this below him, in metres.
const STEP_DOWN: f32 = 0.4;

/// The machine and the velocity it last handed out.
#[derive(Clone, Copy)]
pub(super) struct Driven {
    mario: ds_motion::Mario,
    planar: Vec3,
    vertical: Option<f32>,
    /// The wall the last control met.
    wall: Option<Vec3>,
}

/// What one control moves with.
#[derive(Clone, Copy)]
pub(super) struct Drive {
    pub planar: Vec3,
    /// Set in the air, where the machine's gravity replaces the level's.
    pub vertical: Option<f32>,
    pub facing: Vec3,
    pub long_jump: bool,
    /// The stage of the jump combo, from 1, while a jump is in the air.
    pub stage: Option<u32>,
    /// A jump leaves the floor on this control.
    pub takes_off: bool,
    /// He is sliding, on the seat or on the belly.
    pub slides: bool,
}

/// The 16-bit heading of a level direction, and back.
fn angle(direction: Vec3) -> i32 {
    let turns = direction.x.atan2(direction.z) / std::f32::consts::TAU;
    i32::from((turns * 65536.0).round() as i32 as i16)
}

fn direction(angle: i32) -> Vec3 {
    let radians = angle as f32 / 65536.0 * std::f32::consts::TAU;
    Vec3::new(radians.sin(), 0.0, radians.cos())
}

/// A length in metres as the game's fx32.
fn fx(metres: f32) -> i32 {
    (metres / UNIT * 4096.0).round() as i32
}

fn speed(metres: f32) -> i32 {
    (metres / SPEED).round() as i32
}

impl State {
    pub(super) fn ds_thrown(&self) -> bool {
        self.ds_driven.is_some_and(|drive| drive.mario.is_thrown())
    }

    pub(super) fn ds_burning(&self) -> bool {
        self.ds_driven
            .is_some_and(|drive| drive.mario.action == ds_motion::Action::BurnFire)
    }

    pub(super) fn ds_burn_status(&self) -> Option<(i32, i32, u8)> {
        self.ds_driven.and_then(|drive| drive.mario.burn_status())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn start_ds_fire_burn(&mut self) {
        if !self.ds_damage_target() || self.npc_throw.busy() {
            return;
        }
        let planted = self.grounded && self.ground_props.ds_class == 1;
        let mario = ds_motion::Mario::burned(self.avatar.character, angle(self.facing), planted);
        let rise = mario.rise as f32 * SPEED;
        self.velocity = if planted { Vec3::ZERO } else { self.up * rise };
        self.grounded = planted;
        if !planted {
            self.support = None;
            self.ground_velocity = Vec3::ZERO;
        }
        self.coyote = 0.0;
        self.long_jump = false;
        self.ground_pound = false;
        self.diving = false;
        self.air_reaction = None;
        self.ds_touch = None;
        self.ds_driven = Some(Driven {
            mario,
            planar: Vec3::ZERO,
            vertical: (!planted).then_some(rise),
            wall: None,
        });
    }

    /// The idle throw sensor sits 44 game units ahead and uses a cylinder of radius 84
    /// and height 50. It installs the hurt motion for the next control.
    #[cold]
    #[inline(never)]
    pub(super) fn touch_ds_thrower(&mut self, home: Vec3, spec: &DsThrow) {
        if self.ds_throw_target() && self.ds_throw_contact(home, spec.yaw, spec.unit_scale) {
            self.start_ds_throw(spec.yaw);
        }
    }

    pub(super) fn ds_throw_target(&self) -> bool {
        self.ds_damage_target() && self.air_reaction.is_none()
    }

    fn ds_damage_target(&self) -> bool {
        self.ds_shock == 0
            && self.invulnerable <= 0.0
            && self.avatar.power == crate::avatar::PowerUp::None
            && !self.in_water
            && self.pole.is_none()
            && !self.riding_yoshi
            && self.ds_driven.is_none_or(|drive| {
                !matches!(
                    drive.mario.action,
                    ds_motion::Action::Hurt | ds_motion::Action::BurnFire
                )
            })
    }

    pub(super) fn ds_throw_contact(&self, home: Vec3, yaw: i16, unit: f32) -> bool {
        let foot = self.position - self.up * self.body_radius();
        let relative = (foot - home) / unit - direction(i32::from(yaw)) * 44.0;
        let height = if self.ds_crouched() { 90.0 } else { 150.0 };
        relative.y < 50.0 && relative.y + height > 0.0 && relative.x.hypot(relative.z) < 124.0
    }

    pub(super) fn start_ds_throw(&mut self, yaw: i16) {
        let facing = i32::from(yaw);
        let mario = ds_motion::Mario::thrown(self.avatar.character, facing);
        let planar = direction(mario.heading) * (mario.speed as f32 * SPEED);
        let rise = mario.rise as f32 * SPEED;
        self.velocity = planar + self.up * rise;
        self.facing = direction(facing);
        self.grounded = false;
        self.support = None;
        self.ground_velocity = Vec3::ZERO;
        self.coyote = 0.0;
        self.long_jump = false;
        self.ground_pound = false;
        self.ds_touch = None;
        self.ds_driven = Some(Driven {
            mario,
            planar,
            vertical: Some(rise),
            wall: None,
        });
    }

    /// Whether the ported movement holds Mario low: crouched, crawling or sliding.
    pub(super) fn ds_crouched(&self) -> bool {
        use ds_motion::Action;
        self.ds_driven.is_some_and(|driven| {
            matches!(
                driven.mario.action,
                Action::Crouch | Action::Crawl | Action::ButtSlide | Action::StomachSlide
            )
        })
    }

    /// Electrocuted, Mario neither moves nor falls; the machine starts again afterwards.
    #[cold]
    #[inline(never)]
    fn ds_shocked_drive(&mut self) -> Drive {
        self.ds_driven = None;
        Drive {
            planar: Vec3::ZERO,
            vertical: (!self.grounded).then_some(0.0),
            facing: self.facing,
            long_jump: false,
            stage: None,
            takes_off: false,
            slides: false,
        }
    }

    /// How far along the level `direction` a wall stands, `height` above Mario's feet and within `reach`.
    fn ds_wall_within(
        &self,
        c: &CompiledLevel,
        direction: Vec3,
        height: f32,
        reach: f32,
    ) -> Option<f32> {
        let along = Vec3::new(direction.x, 0.0, direction.z).normalize_or_zero();
        let origin = self.position + Vec3::Y * height;
        let distance = self.ray_distance(c, origin, along, reach);
        (distance < reach).then_some(distance)
    }

    /// The floor under Mario as the game's collision would leave it.
    fn ds_floor(&self, c: &CompiledLevel, action: ds_motion::Action) -> ds_motion::Floor {
        let radius = self.body_radius();
        if self.grounded {
            // On a seam the contact comes tilted; the game takes the triangle under its centre.
            let normal = self.slope_plane(c, radius).unwrap_or(self.floor_normal);
            let part = |value: f32| (value * 4096.0).round() as i32;
            return ds_motion::Floor {
                normal: [part(normal.x), part(normal.y), part(normal.z)],
                class: self.ground_props.ds_class,
                contact: true,
                drop: 0,
                follow: 0,
            };
        }
        // Only a slide and a crouch ask how far below the floor is.
        let drop = if action.slides() || action == ds_motion::Action::Crouch {
            let reach = radius + ds_motion::SLIDE_FALL as f32 / 4096.0 * UNIT + STEP_DOWN;
            let distance = self.source_floor_distance(c, self.position, reach);
            fx((distance - radius).max(0.0))
        } else {
            i32::MAX
        };
        ds_motion::Floor {
            contact: false,
            drop,
            ..ds_motion::Floor::default()
        }
    }

    /// After a substep's contacts: puts a walker's velocity along the floor under him, at the level speed
    /// `speed` shortened by the slope, and keeps him on a floor that has just turned downwards.
    pub(super) fn ds_walk(
        &mut self,
        c: &CompiledLevel,
        radius: f32,
        mut speed: Vec3,
        walked: bool,
        along_slope: bool,
        props: SurfaceProps,
    ) {
        if !self.grounded {
            if !walked {
                return;
            }
            let Some((normal, gap)) = self.floor_under(c, radius, STEP_DOWN) else {
                return;
            };
            // A step down off level ground is a fall, as in the game.
            if !along_slope && normal.dot(self.up) > 0.999 {
                return;
            }
            self.position -= self.up * gap.max(0.0);
            self.floor_normal = normal;
            self.ground_props = props;
            self.grounded = true;
            self.coyote = 0.10;
        }
        if self.wall_timer == WALL_CONTACT_GRACE {
            speed -= self.wall_normal * speed.dot(self.wall_normal).min(0.0);
        }
        if self.floor_normal.dot(self.up) > 0.999_99 {
            // Back on the level: the speed is whole again.
            if along_slope {
                self.velocity = speed - self.up * speed.dot(self.up);
            }
        } else if let Some(floor) = self.slope_plane(c, radius) {
            self.floor_normal = floor;
            self.velocity = speed * floor.dot(self.up) - self.up * speed.dot(floor);
            self.slope_walk = Some(floor);
        }
    }

    /// One control of the ported movement, or `None` where the level's own rules move Mario.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ds_drive(
        &mut self,
        c: &CompiledLevel,
        physics: &PlayerPhysics,
        action: &[f32],
        jumped_before: bool,
        crouched_before: bool,
        desired: Vec3,
        planar: Vec3,
        vertical: Vec3,
    ) -> Option<Drive> {
        let jump = action[2] > 0.5;
        let crouch = action[3] > 0.5;
        let touched = self.ds_touch.take();
        let burning = self.ds_burning();
        let eligible = (physics.ds_motion || burning)
            && self.avatar.power == crate::avatar::PowerUp::None
            && !self.riding_yoshi
            && !self.cloud_form
            && !self.in_water
            && !self.diving
            && !self.ground_pound
            && !c.slide
            && self.pole.is_none()
            && self.up.y > 0.999
            && !self.npc_throw.busy()
            // A reaction someone else started moves him its own way.
            && self.air_reaction.is_none();
        if !eligible {
            self.ds_driven = None;
            return None;
        }
        if self.ds_shock > 0 {
            return Some(self.ds_shocked_drive());
        }
        if burning && !self.grounded && vertical.y <= 0.0 {
            // A hop that landed on the collision skin counts as supported on the next control,
            // including sloped floors where the sphere centre rests at `radius / ny` vertically.
            let radius = self.body_radius();
            let reach = radius + 2.0 * COLLISION_SKIN;
            if self.source_floor_distance(c, self.position, reach) < reach {
                self.grounded = true;
            } else if let Some((normal, _)) = self.floor_under(c, radius, 2.0 * COLLISION_SKIN) {
                self.floor_normal = normal;
                self.grounded = true;
            }
        }
        let along = Vec3::new(planar.x, 0.0, planar.z);
        let rising = vertical.y;
        let mut driven = match self.ds_driven {
            Some(driven) => driven,
            None => {
                let heading = if along.length_squared() > 0.01 {
                    angle(along)
                } else {
                    angle(self.facing)
                };
                let mario = ds_motion::Mario::resume(
                    self.avatar.character,
                    heading,
                    angle(self.facing),
                    speed(along.length()),
                    self.grounded,
                    speed(rising),
                    jumped_before,
                    crouched_before,
                );
                Driven {
                    mario,
                    planar: along,
                    vertical: None,
                    wall: None,
                }
            }
        };
        // A cap can change who he is in the middle of anything.
        driven.mario.character = self.avatar.character;
        // A wall he leans on or slides down need not push back on every control.
        let leaning = matches!(
            driven.mario.action,
            ds_motion::Action::OnWall | ds_motion::Action::WallSlide
        );
        let met = touched.or_else(|| {
            driven.wall.filter(|&normal| {
                leaning
                    && self
                        .ds_wall_within(c, -normal, LOW, self.body_radius() + LEAN)
                        .is_some()
            })
        });
        driven.wall = met;
        let wall = met.map(|normal| {
            // The distance the game's probes would see, with his own radius in place of the body's.
            let gap = |height: f32| {
                let reach = self.body_radius() + 2.0 * LEAN;
                match self.ds_wall_within(c, -normal, height, reach) {
                    Some(_) => fx(RADIUS),
                    None => i32::MAX,
                }
            };
            ds_motion::Wall {
                angle: angle(normal),
                slide_gap: gap(
                    if driven.mario.character == crate::avatar::Character::Mario {
                        HIGH
                    } else {
                        ds_motion::OTHERS_HEIGHT as f32 / 4096.0 * UNIT
                    },
                ),
                push_gap: gap(LOW),
            }
        });
        let mut floor = self.ds_floor(c, driven.mario.action);
        if floor.contact && driven.vertical.is_none() {
            // How fast the floor led him down over the last control, whose velocity this was.
            let [x, _, z] = floor.normal.map(|part| part as f32 / 4096.0);
            floor.follow = speed(-(driven.planar.x * x + driven.planar.z * z));
        }
        driven.mario.collide(wall, !self.grounded, floor);
        // The machine answers walls itself; ceilings and bumps change the velocity under its feet.
        if wall.is_none()
            && (along - driven.planar).length() > NUDGE + NUDGE_SHARE * driven.planar.length()
        {
            let forward = direction(driven.mario.heading);
            let projected = along.dot(forward);
            if projected.abs() >= KEEPS_HEADING * along.length() {
                driven.mario.speed = speed(projected);
            } else {
                driven.mario.heading = angle(along);
                driven.mario.speed = speed(along.length());
            }
        }
        // A climb cut short is a ceiling, which ends Yoshi's flutter.
        let ceiling = driven
            .vertical
            .is_some_and(|expected| expected > NUDGE && rising <= 0.0)
            && !self.grounded;
        if let Some(expected) = driven.vertical.filter(|_| !self.grounded) {
            if (rising - expected).abs() > NUDGE + NUDGE_SHARE * expected.abs() {
                driven.mario.rise = speed(rising);
            }
        }
        let magnitude = (desired.length().min(1.0) * 4096.0).round() as i32;
        let high = !self.grounded && {
            let reach = self.body_radius() + ds_motion::FALL_HEIGHT as f32 / 4096.0 * UNIT;
            self.source_floor_distance(c, self.position, reach) >= reach
        };
        let grounded = self.grounded;
        // Only a jump looks ahead for a wall.
        let ahead = if jump || driven.mario.action == ds_motion::Action::Land {
            let radius = self.body_radius();
            let reach = radius + ds_motion::JUMP_REACH as f32 / 4096.0 * UNIT - RADIUS;
            self.ds_wall_within(c, direction(driven.mario.face), LOW, reach.max(0.0))
                .map_or(i32::MAX, |distance| fx(distance - radius + RADIUS))
        } else {
            i32::MAX
        };
        let low_ceiling = matches!(
            driven.mario.action,
            ds_motion::Action::Crouch | ds_motion::Action::Crawl
        ) && {
            let reach = ds_motion::CEILING as f32 / 4096.0 * UNIT;
            let feet = self.position - self.up * (self.body_radius() - COLLISION_SKIN);
            self.ray_distance(c, feet, self.up, reach) < reach
        };
        driven.mario.control(ds_motion::Input {
            magnitude,
            run: !physics.ds_walk_only,
            jump,
            crouch,
            wanted: if magnitude > 0 {
                angle(desired)
            } else {
                driven.mario.heading
            },
            floor,
            low_ceiling,
            ceiling,
            grounded,
            high,
            ahead,
        });
        let mario = &driven.mario;
        if mario.fire_damage_due() {
            self.health = self.health.saturating_sub(1);
            if self.health == 0 {
                self.terminated = true;
            }
        }
        // A knockdown that lands bounces off the floor again, and so does a slide on the seat.
        let bounces = matches!(
            mario.action,
            ds_motion::Action::Hurt | ds_motion::Action::ButtSlide | ds_motion::Action::BurnFire
        ) && mario.rise > 0;
        let takes_off = grounded && (mario.action.flies() || bounces);
        let airborne = !grounded || takes_off;
        let heading = if burning {
            ds_motion::fixed_heading(mario.heading)
        } else {
            direction(mario.heading)
        };
        let drive = Drive {
            // On a slope `ds_walk` shortens this by the floor normal's upward part.
            planar: heading * (mario.speed as f32 * SPEED),
            // A slide put back on the floor moves from there.
            vertical: airborne.then_some(
                mario.rise as f32 * SPEED - mario.snap as f32 / 4096.0 * UNIT / CONTROL_DT,
            ),
            facing: direction(mario.face),
            long_jump: mario.action == ds_motion::Action::LongJump,
            stage: mario.jump_stage(),
            takes_off,
            slides: mario.action.slides(),
        };
        driven.planar = drive.planar;
        driven.vertical = drive.vertical;
        self.ds_driven = Some(driven);
        Some(drive)
    }
}
