//! Player motion after a strong fire hit in Galaxy 1.
use super::{sunshine::ray_hit, tangent, CompiledLevel, State, Support, COLLISION_SKIN};
use crate::{
    avatar::PowerUp,
    collision::{Aabb, Shape, SurfaceProps},
};
use glam::{Quat, Vec3};
use serde::Serialize;

const FIRST_JUMP: f32 = 40.0;
const SECOND_JUMP: f32 = 20.0;
const DANCE_SPEED: f32 = 10.0;
const RUN_SPEED: f32 = 16.0;
const RUN_FRAMES: u16 = 30;
const RECOVERY_FRAMES: u16 = 15;

impl State {
    /// Find an upward-facing triangle directly below the character's centre
    /// on a rotating mesh. Distances are signed relative to the foot.
    fn fire_mesh_floor(
        &self,
        c: &CompiledLevel,
        j: usize,
        foot: Vec3,
        up: Vec3,
        reach_up: f32,
        reach_down: f32,
    ) -> Option<(f32, Vec3, SurfaceProps)> {
        let moving = &c.moving_meshes[j];
        let (position, rotation) = self.mesh_pose(c, j);
        let scale = self.mesh_scale(c, j);
        let local_start = rotation.conjugate() * (foot + up * reach_up - position) / scale;
        let ray_length = reach_up + reach_down;
        let local_ray = rotation.conjugate() * (-up * ray_length) / scale;
        let bounds = Aabb::sphere(local_start, COLLISION_SKIN)
            .union(Aabb::sphere(local_start + local_ray, COLLISION_SKIN));
        let mut floor = None;
        moving.local_bvh.query(bounds, |shape| {
            let Shape::Triangle { props, lethal, .. } = shape else {
                return;
            };
            if *lethal || self.ability_passes_surface(*props) {
                return;
            }
            let Some(normal) = shape.face_normal(scale).map(|n| rotation * n) else {
                return;
            };
            if normal.dot(up) <= 0.55 {
                return;
            }
            if let Some(t) = ray_hit(shape, local_start, local_ray) {
                let distance = t * ray_length - reach_up;
                if floor.is_none_or(|(nearest, _, _)| distance < nearest) {
                    floor = Some((distance, normal, *props));
                }
            }
        });
        floor
    }

    #[inline(never)]
    pub(super) fn find_galaxy_fire_floor(
        &mut self,
        c: &CompiledLevel,
        previous: Vec3,
        radius: f32,
    ) {
        if !self
            .galaxy_burn
            .is_some_and(|burn| !matches!(burn.phase, Phase::FireDance { bounced: false, .. }))
        {
            return;
        }
        // Use the foot sweep and the short reach observed on Center's disk.
        // Each match requires a live floor triangle beneath the current foot.
        let foot = self.position - self.up * radius;
        let reach_up = (previous - self.position).dot(self.up).max(0.05);
        let reach_down = 0.15;
        let mut closest = None;
        c.near_moving.near(
            Aabb::sphere(self.position, radius + reach_up + reach_down),
            |j| {
                let mesh = &c.level.meshes[c.moving_meshes[j].mesh];
                if !mesh.motion.as_ref().is_some_and(|m| m.kind == "rotate")
                    || !self.mesh_solid(c, j)
                {
                    return;
                }
                if let Some((distance, normal, props)) =
                    self.fire_mesh_floor(c, j, foot, self.up, reach_up, reach_down)
                {
                    if closest.is_none_or(|(nearest, _, _, _)| distance < nearest) {
                        closest = Some((distance, j, normal, props));
                    }
                }
            },
        );
        if let Some((distance, j, normal, props)) = closest {
            self.position -= self.up * (distance - COLLISION_SKIN);
            self.velocity -= self.up * self.velocity.dot(self.up).min(0.0);
            self.grounded = true;
            self.floor_normal = normal;
            self.support = Some(Support::Mesh(j));
            self.ground_velocity = self.mesh_surface_velocity(c, j);
            self.ground_props = props;
            if let Some(burn) = self.galaxy_burn.as_mut() {
                if !props.galaxy_fire_floor
                    && matches!(burn.phase, Phase::FireDance { bounced: true, .. })
                {
                    // The second safe landing starts the windup in the same
                    // Wii frame; the next drive update consumes its timer.
                    burn.phase = Phase::Windup { frames: 1 };
                    burn.rise = 0.0;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Serialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
enum Phase {
    FireDance { bounced: bool, drift: Vec3 },
    Windup { frames: u16 },
    FireRun { frames: u16 },
    Recovery { frames: u16 },
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Burn {
    #[serde(flatten)]
    phase: Phase,
    // Positive along local up, in source units per frame.
    rise: f32,
    unit_scale: f32,
    facing: Vec3,
}

#[derive(Clone, Copy)]
pub(super) struct Drive {
    pub planar: Vec3,
    pub rise: Option<f32>,
    pub facing: Vec3,
}

fn tangent_part(v: Vec3, up: Vec3) -> Vec3 {
    v - up * v.dot(up)
}

fn heading(facing: Vec3, up: Vec3) -> Vec3 {
    tangent_part(facing, up)
        .try_normalize()
        .unwrap_or_else(|| tangent(up).1)
}

fn turn(facing: Vec3, desired: Vec3, up: Vec3, fraction: f32) -> Vec3 {
    let Some(direction) = desired.try_normalize() else {
        return facing;
    };
    let angle = up.dot(facing.cross(direction)).atan2(facing.dot(direction));
    Quat::from_axis_angle(up, angle * fraction) * facing
}

impl Burn {
    fn new(velocity: Vec3, facing: Vec3, up: Vec3, unit_scale: f32) -> Self {
        let input_speed = tangent_part(velocity, up) / (60.0 * unit_scale);
        Self {
            phase: Phase::FireDance {
                bounced: false,
                drift: input_speed.clamp_length_max(2.0 * DANCE_SPEED) * 0.5,
            },
            rise: FIRST_JUMP,
            unit_scale,
            facing,
        }
    }

    fn drive(self, planar: Vec3, rise: Option<f32>) -> Drive {
        let scale = 60.0 * self.unit_scale;
        Drive {
            planar: planar * scale,
            rise: rise.map(|v| v * scale),
            facing: self.facing,
        }
    }

    /// Metres per second along local up on the next frame.
    pub(super) fn rises(self) -> f32 {
        self.rise * 60.0 * self.unit_scale
    }

    pub(super) fn can_jump(self) -> bool {
        matches!(self.phase, Phase::FireRun { .. } | Phase::Recovery { .. })
    }

    fn update(
        &mut self,
        up: Vec3,
        desired: Vec3,
        grounded: bool,
        burning_floor: bool,
    ) -> Option<Drive> {
        self.facing = heading(self.facing, up);
        match self.phase {
            Phase::FireDance {
                mut bounced,
                mut drift,
            } => {
                if grounded && self.rise <= 0.0 {
                    drift *= 0.5;
                    if burning_floor {
                        self.rise = FIRST_JUMP;
                    } else if bounced {
                        self.phase = Phase::Windup { frames: 1 };
                        self.rise = 0.0;
                        return Some(self.drive(Vec3::ZERO, None));
                    } else {
                        bounced = true;
                        self.rise = SECOND_JUMP;
                    }
                }
                if desired.length_squared() > 1e-6 {
                    self.facing = turn(self.facing, desired, up, 0.2);
                    drift += self.facing * 0.5;
                }
                drift = tangent_part(drift, up).clamp_length_max(DANCE_SPEED);
                self.phase = Phase::FireDance { bounced, drift };
                let drive = self.drive(drift, Some(self.rise));
                let gravity = if self.rise > 0.0 { 1.0 } else { 0.75 };
                self.rise = (self.rise - gravity).max(-50.0);
                Some(drive)
            }
            Phase::Windup { frames } => {
                if grounded {
                    self.phase = if frames == 0 {
                        Phase::FireRun { frames: RUN_FRAMES }
                    } else {
                        Phase::Windup { frames: frames - 1 }
                    };
                    Some(self.drive(Vec3::ZERO, None))
                } else {
                    Some(self.run_fall())
                }
            }
            Phase::FireRun { frames } => {
                let velocity = self.facing * RUN_SPEED;
                self.phase = if !grounded {
                    Phase::Recovery {
                        frames: frames + RECOVERY_FRAMES - 1,
                    }
                } else if frames == 1 {
                    Phase::Recovery {
                        frames: RECOVERY_FRAMES,
                    }
                } else {
                    Phase::FireRun { frames: frames - 1 }
                };
                self.facing = turn(self.facing, desired, up, 0.1);
                Some(self.drive(velocity, None))
            }
            Phase::Recovery { frames } => {
                if desired.length_squared() > 0.7f32.powi(2) || (grounded && frames == 0) {
                    return None;
                }
                self.phase = Phase::Recovery {
                    frames: frames.saturating_sub(1),
                };
                if grounded {
                    let velocity = self.facing
                        * (RUN_SPEED * f32::from(frames.min(RECOVERY_FRAMES))
                            / f32::from(RECOVERY_FRAMES));
                    self.facing = turn(self.facing, desired, up, 0.1);
                    Some(self.drive(velocity, None))
                } else {
                    Some(self.run_fall())
                }
            }
        }
    }

    fn run_fall(&mut self) -> Drive {
        let drive = self.drive(Vec3::ZERO, Some(self.rise));
        self.rise = (self.rise - 5.0).max(-50.0);
        drive
    }

    fn touching_fire_floor(self, grounded: bool, props: SurfaceProps) -> bool {
        grounded
            && self.rise <= 0.0
            && props.galaxy_fire_floor
            && matches!(self.phase, Phase::FireDance { .. })
    }
}

impl State {
    pub(super) fn start_galaxy_burn(&mut self, unit_scale: f32) {
        if self.galaxy_burn.is_some()
            || self.invulnerable > 0.0
            || self.avatar.invincible()
            || self.avatar.power == PowerUp::Ice
        {
            return;
        }
        self.avatar.clear_power();
        if self.riding_yoshi {
            self.leave_yoshi();
        }
        self.cloud_form = false;
        self.cloud_charges = 0;
        self.long_jump = false;
        self.ground_pound = false;
        self.air_reaction = None;
        self.backflip_wait = 0;
        self.ground_brake = None;
        self.ground_drive = None;
        self.ground_spin_left = 0;
        self.galaxy_crawl = Default::default();
        self.landing_resume = None;
        self.landing_hold = false;
        self.slope_walk = None;
        self.pole = None;
        self.galaxy_burn = Some(Burn::new(self.velocity, self.facing, self.up, unit_scale));
        self.take_galaxy_fire_damage();
    }

    pub(super) fn galaxy_fire_drive(&mut self, desired: Vec3) -> Option<Drive> {
        let mut burn = self.galaxy_burn?;
        let burning_floor = burn.touching_fire_floor(self.grounded, self.ground_props);
        if burning_floor {
            self.take_galaxy_fire_damage();
        }
        let drive = burn.update(self.up, desired, self.grounded, burning_floor);
        self.galaxy_burn = drive.map(|_| burn);
        if drive.is_some_and(|d| d.rise.is_some_and(|rise| rise > 0.0)) {
            self.grounded = false;
            self.support = None;
            self.coyote = 0.0;
        }
        drive
    }

    fn take_galaxy_fire_damage(&mut self) {
        self.health = self.health.saturating_sub(1);
        if self.health == 0 {
            self.terminated = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Burn, Phase};
    use glam::Vec3;

    #[test]
    fn launch_matches_the_measured_dolphin_impact_on_tilted_gravity() {
        // Center, captured at frame 3710. The original adds the retained
        // tangent drift and a 40-unit jump along local up on the impact frame.
        let up = Vec3::new(-0.066640414, 0.82013386, -0.5682776);
        let jump_before = Vec3::new(1.573071, 6.172496, 5.984524);
        let forward = Vec3::new(0.1484756, 0.6725707, 0.7249852);
        let measured_step = Vec3::new(-1.8261719, 35.25586, -19.289063) * 0.01;
        let mut burn = Burn::new(jump_before * 0.6, forward, up, 0.01);
        let drive = burn.update(up, Vec3::ZERO, false, false).unwrap();
        let step = (drive.planar + up * drive.rise.unwrap()) / 60.0;
        assert!(
            step.distance(measured_step) < 0.002,
            "{step} vs {measured_step}"
        );
        assert_eq!(burn.rise, 39.0);
    }

    #[test]
    fn first_safe_bounce_reduces_drift_before_steering() {
        let mut burn = Burn::new(Vec3::ZERO, Vec3::Z, Vec3::Y, 0.01);
        burn.rise = -5.0;
        burn.phase = Phase::FireDance {
            bounced: false,
            drift: Vec3::Z * 10.0,
        };
        let drive = burn.update(Vec3::Y, Vec3::Z, true, false).unwrap();
        assert!((drive.planar.z - 5.5 * 0.6).abs() < 1e-5);
        assert!(matches!(burn.phase, Phase::FireDance { bounced: true, .. }));
    }

    #[test]
    fn second_safe_landing_requires_a_face_below_the_foot() {
        use crate::{
            level::Level,
            sim::{CompiledLevel, State},
        };
        let level: Level = serde_json::from_value(serde_json::json!({
            "schema_version": 1, "id": "burn_disk", "name": "Burn disk",
            "spawn": {"position": [0, 0.8, 0]},
            "bounds": {"min": [-8, -8, -8], "max": [8, 8, 8]},
            "meshes": [{
                "id": "disk", "vertices": [[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]],
                "triangles": [[0, 2, 1], [0, 3, 2]],
                "motion": {"kind": "rotate", "axis": [0, 1, 0], "speed": 0.2}
            }]
        }))
        .unwrap();
        let course = CompiledLevel::new(level, "").unwrap();
        let mut state = State::new(&course, 0);
        let radius = state.body_radius();
        state.position = Vec3::Y * (radius + 0.1);
        state.start_galaxy_burn(0.01);
        state.find_galaxy_fire_floor(&course, state.position, radius);
        assert!(!state.grounded);
        state.galaxy_burn.as_mut().unwrap().phase = Phase::FireDance {
            bounced: true,
            drift: Vec3::ZERO,
        };
        state.position.x = 1.2;
        state.find_galaxy_fire_floor(&course, state.position, radius);
        assert!(!state.grounded);
        state.position.x = 0.0;
        state.find_galaxy_fire_floor(&course, state.position, radius);
        assert!(state.grounded && (state.position.y - radius).abs() < 0.001);
        assert!(matches!(
            state.galaxy_burn.unwrap().phase,
            Phase::Windup { frames: 1 }
        ));
    }

    #[test]
    #[ignore = "requires private Dolphin captures and locally imported Center collision"]
    fn center_fire_spatial_probe() {
        use crate::collision::Aabb;
        use crate::level::Level;
        use crate::sim::{tangent, CompiledLevel, State, Support};
        use serde_json::{json, Value};
        use std::{env, fs};

        let path = |key| env::var_os(key).unwrap_or_else(|| panic!("Set {key}"));
        let level: Level =
            serde_json::from_slice(&fs::read(path("GALAXY_CENTER_LEVEL")).unwrap()).unwrap();
        let course = CompiledLevel::new(level, "course_before_bowser").unwrap();
        let branches: Value =
            serde_json::from_slice(&fs::read(path("GALAXY_FIRE_CAPTURE")).unwrap()).unwrap();
        let vector =
            |row: &Value, field: &str| serde_json::from_value::<Vec3>(row[field].clone()).unwrap();
        // Experimental offset for continuous mesh motion. A scene frame does not
        // establish when each actor was activated, so the default remains zero.
        let mesh_clock = env::var("GALAXY_FIRE_MESH_CLOCK_SECONDS")
            .ok()
            .map_or(0.0, |value| {
                value.parse::<f32>().expect("mesh clock in seconds")
            });
        assert!(mesh_clock.is_finite() && mesh_clock >= 0.0);
        let use_disk_angle = env::var_os("GALAXY_FIRE_USE_DISK_ANGLE").is_some_and(|v| v == "1");
        let disk = use_disk_angle.then(|| {
            let mut matches = course
                .moving_meshes
                .iter()
                .enumerate()
                .filter_map(|(i, part)| {
                    let mesh = &course.level.meshes[part.mesh];
                    mesh.id
                        .starts_with("koopavs3rotatestepd_")
                        .then_some((i, mesh))
                });
            let (i, mesh) = matches.next().expect("Center rotating disk");
            assert!(matches.next().is_none(), "Expected one rotating disk");
            let motion = mesh.motion.as_ref().expect("disk rotation");
            assert_eq!(motion.kind, "rotate");
            assert!(
                motion.speed.abs() > 0.0
                    && motion.trigger_delay.is_none()
                    && motion.path.is_empty()
            );
            (i, motion)
        });
        let mut result = serde_json::Map::new();
        for (name, rows) in branches.as_object().unwrap() {
            let rows = rows.as_array().unwrap();
            let before = &rows[0];
            let hit = &rows[1];
            let mut state = State::new(&course, 0);
            for (i, running) in state.mesh_dyn.iter_mut().enumerate() {
                let mesh = &course.level.meshes[course.moving_meshes[i].mesh];
                if mesh
                    .motion
                    .as_ref()
                    .is_some_and(|motion| motion.kind == "rotate" && motion.trigger_delay.is_none())
                {
                    running.clock = mesh_clock;
                }
            }
            if let Some((i, motion)) = disk {
                let angle = before["rotating_disk"]["angle_deg"]
                    .as_f64()
                    .expect("captured disk angle") as f32;
                let speed = before["rotating_disk"]["speed_deg_per_frame"]
                    .as_f64()
                    .expect("captured disk speed") as f32;
                assert!((motion.speed.to_degrees() - speed * 60.0).abs() < 0.001);
                let period = std::f32::consts::TAU / motion.speed.abs();
                let elapsed = (angle.to_radians() - motion.phase) / motion.speed;
                state.mesh_dyn[i].clock = elapsed.rem_euclid(period) / course.time_scale;
            }
            state.up = -vector(hit, "gravity").normalize();
            state.position = vector(before, "position") * 0.01 + state.up * state.body_radius();
            state.facing = vector(hit, "front");
            state.velocity = vector(before, "jump") * 0.6;
            state.health = 3;
            state.start_galaxy_burn(0.01);
            let mut records = Vec::new();
            for samples in rows[1..].as_chunks::<2>().0 {
                let (right, forward) = tangent(state.up);
                let world_pad = vector(&samples[0], "pad");
                let keys = |key: &str| {
                    samples[0]["keys"]
                        .as_array()
                        .is_some_and(|keys| keys.iter().any(|k| k == key))
                };
                let start = state.position;
                state.step(
                    &course,
                    &[
                        right.dot(world_pad),
                        forward.dot(world_pad),
                        f32::from(u8::from(keys("jump"))),
                        f32::from(u8::from(keys("crouch"))),
                        f32::from(u8::from(keys("spin"))),
                    ],
                );
                let foot = state.position - state.up * state.body_radius();
                let dolphin_foot = vector(&samples[1], "position") * 0.01;
                let pos_error = foot - dolphin_foot;
                // Sample the imported disk under both paths at the same pose.
                // Positive clearance is above the disk along local up.
                let disk_clearance = |foot: Vec3, up: Vec3| {
                    disk.and_then(|(i, _)| {
                        let (position, rotation) = state.mesh_pose(&course, i);
                        let local_up = rotation.conjugate() * up;
                        let start = rotation.conjugate() * (foot - position) + local_up * 0.5;
                        let ray = -local_up * 2.5;
                        let bounds =
                            Aabb::sphere(start, 1e-4).union(Aabb::sphere(start + ray, 1e-4));
                        let mut nearest = None;
                        course.moving_meshes[i].local_bvh.query(bounds, |shape| {
                            if shape
                                .face_normal(Vec3::ONE)
                                .is_some_and(|n| n.dot(local_up) > 0.55)
                            {
                                if let Some(t) = super::super::sunshine::ray_hit(shape, start, ray)
                                {
                                    nearest = Some(nearest.map_or(t, |d: f32| d.min(t)));
                                }
                            }
                        });
                        nearest.map(|t| t * 2.5 - 0.5)
                    })
                };
                let support = match state.support {
                    Some(Support::Platform(i)) => Some(&course.level.platforms[i].id),
                    Some(Support::Mesh(i)) => {
                        Some(&course.level.meshes[course.moving_meshes[i].mesh].id)
                    }
                    Some(Support::Collapse(i)) => {
                        Some(&course.level.meshes[course.collapse_meshes[i].mesh].id)
                    }
                    None => None,
                };
                records.push(json!({
                    "frame": samples[1]["frame"],
                    "position_error_m": pos_error.to_array(),
                    "up_error": state.up.distance(-vector(&samples[1], "gravity")),
                    "native_burn": state.json(&course).get("galaxy_burn"),
                    "native_grounded": state.grounded,
                    "native_ground_support": support,
                    "native_ground_burning": state.ground_props.burning,
                    "native_ground_restarts_fire_dance": state.ground_props.galaxy_fire_floor,
                    "native_step_m": state.position.distance(start),
                    "native_foot_disk_clearance_m": disk_clearance(foot, state.up),
                    "dolphin_foot_disk_clearance_m": disk_clearance(
                        dolphin_foot, -vector(&samples[1], "gravity").normalize()),
                    "native_disk_angle_deg": disk.map(|(i, motion)| {
                        (motion.speed * state.mesh_dyn[i].clock * course.time_scale + motion.phase)
                            .to_degrees()
                    }),
                    "dolphin_disk_angle_deg": samples[1]["rotating_disk"]["angle_deg"],
                    "native_health": state.health,
                    "dolphin_health": samples[1]["health"],
                    "dolphin_grounded": samples[1]["grounded"],
                }));
                if state.done() {
                    break;
                }
            }
            result.insert(name.clone(), json!(records));
        }
        use std::fs::OpenOptions;
        let output = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path("GALAXY_FIRE_SPATIAL_OUTPUT"))
            .unwrap();
        serde_json::to_writer_pretty(output, &result).unwrap();
    }
}
