//! Super Mario Galaxy 1 and 2 ledge hang (`player_physics.galaxy_foot.hang`), ported from
//! `MarioHang.cpp` and `MarioJump.cpp:970-991` of the Petari SMG1 decompilation and verified
//! identical in SMG2 (`SB4E01` Ghidra `0x803ecb50..0x803ed650`: `MarioHang::update` `0x803ece40`,
//! `MarioHang::tryClimb` `0x803ed310`, `MarioHang::close` `0x803ed4b0`).
//!
//! Covers front-wall grab (`isEnableHang`), back-wall and side-wall cliff-edge grabs
//! (`isEnableBackHang`, `isEnableSideHang`), moving-wall pose tracking (`recordWallPolygon` /
//! `getBaseMtx`), normal climb, fast A-press `tryHangSlipUp`, back-stick drop, and 120-frame
//! `mHangTimer` cooldown.
//!
//! Units are converted from Wii centimetres and 60 Hz frames (`100 u = 1.0 m`, `1 u/frame = 0.6 m/s`).
use super::{CompiledLevel, State, Support};
use glam::{Quat, Vec3};

/// `mWallHangGrHeight = 225.0f` cm (`MarioConst.cpp:275, 770`): minimum height of the ledge lip
/// above the shadow floor below Mario when that shadow floor is flat (`dot(shadow_norm, up) > 0.707`).
pub(super) const WALL_HANG_GR_HEIGHT: f32 = 2.25;
/// `mWallHangMyHeight = 150.0f` cm (`MarioConst.cpp:276, 771`): maximum height of the ledge lip
/// above Mario's feet when grabbing.
pub(super) const WALL_HANG_MY_HEIGHT: f32 = 1.50;
/// Minimum ledge height above Mario's feet so a floor already at foot level is not grabbed.
const WALL_HANG_MIN_HEIGHT: f32 = 0.10;
/// Horizontal reach from Mario's body to detect a front/back/side wall for ledge grab (`65 cm`).
const FRONT_WALL_REACH: f32 = 0.65;
/// Maximum `dot(front_wall_norm, dir)` for a front ledge grab (`MarioHang.cpp:150`: `-0.8f`).
const FRONT_DOT_MAX: f32 = -0.8;
/// `mWallBackHangStickPower = 0.8f` and `mWallBackHangWalkSpeed = 0.5f` (`MarioConst.cpp:282-283`).
const BACK_HANG_STICK_MAX: f32 = 0.8;
const BACK_HANG_SPEED_MAX: f32 = 0.5 * 7.8;
/// Maximum vertical drop (`160 cm`, `MarioHang.cpp:175`) and horizontal offset (`84 cm`, `MarioHang.cpp:451`)
/// from last grounded position for back-hang and side-hang grabs.
const BACK_HANG_DROP_MAX: f32 = 1.60;
const BACK_HANG_DIST_MAX: f32 = 0.84;
/// Ledge top clearance ray (`MarioHang.cpp:154`): starts `50 cm` back and `5 cm` up, length `60 cm`.
const CLEARANCE_BACK: f32 = 0.50;
const CLEARANCE_UP: f32 = 0.05;
const CLEARANCE_LEN: f32 = 0.60;
/// Forced drop when shadow floor rises within `160 cm` (`MarioHang.cpp:634`: `mVerticalSpeed < 160.0f`).
const DROP_SHADOW_HEIGHT: f32 = 1.60;
/// Forced drop when ceiling is within `80 cm` above head (`MarioHang.cpp:647`: `calcDistToCeilHead() < 80.0f`).
const HEAD_CEIL_MIN: f32 = 0.80;
/// Climb blocked when ceiling is within `160 cm` (`MarioHang.cpp:760`: `calcDistToCeil(false) < 160.0f`).
const CLIMB_CEIL_MIN: f32 = 1.60;
/// Climb blocked when a front obstacle lies within `60 cm` at `+30 cm` above ledge (`MarioHang.cpp:765`).
const CLIMB_FRONT_UP: f32 = 0.30;
const CLIMB_FRONT_LEN: f32 = 0.60;
/// Frames before a normal climb or forward stick climb may begin (`MarioHang.cpp:702, 725`: `_14 > 18`).
const CLIMB_WAIT_FRAMES: u32 = 18;
/// Window of frames from a jump-grab (`_1E == 1`) where pressing A triggers fast slip-up (`MarioHang.cpp:794`).
const SLIP_UP_WINDOW_FRAMES: u32 = 30;
/// Windup frames before `tryHangSlipUp` launches (`MarioHang.cpp:795`: `_16 = 5`).
const SLIP_UP_WINDUP_FRAMES: u8 = 5;
/// `mSlipUpHeightHang = 12.0f` u/frame (`7.2 m/s`) and `mSlipUpFrontHang = 5.0f` u/frame (`3.0 m/s`)
/// (`MarioConst.cpp:34-35`, `MarioJump.cpp:978-983`).
pub(super) const SLIP_UP_HEIGHT: f32 = 7.2;
pub(super) const SLIP_UP_FRONT: f32 = 3.0;
/// Normal climb forward step (`MarioHang.cpp:665`: `6.0f` cm/frame = `3.6 m/s`).
const CLIMB_SPEED: f32 = 3.6;
/// Frames of climb-up animation (`崖つかまり終了`) before grounding cleanly on top of the ledge.
const CLIMB_DURATION_FRAMES: u32 = 12;
/// Minimum hang frames before a back-stick drop executes (`MarioHang.cpp:709`: `getFrame() < 20.0f`).
const BACK_DROP_WAIT_FRAMES: u32 = 20;
/// Push away from the wall when dropping (`MarioHang.cpp:626, 712`: `mFrontVec * -100.0f`).
const DROP_BACK_PUSH: f32 = 1.00;
/// `mHangTimer = 120` frames cooldown on `MarioHang::close()` (`MarioHang.cpp:742`).
pub(super) const HANG_COOLDOWN_FRAMES: u32 = 120;
/// Stick magnitude threshold for climb/drop (`MarioHang.cpp:691`: `getStickP() < 0.95f`).
const STICK_THRESHOLD: f32 = 0.95;

#[derive(Clone, Copy, Debug)]
struct ActiveHang {
    front: Vec3,
    ledge: Vec3,
    /// Optional moving wall support (`MarioHang::recordWallPolygon` / `getBaseMtx`).
    support: Option<Support>,
    /// Ledge lip and facing direction stored in `support`'s local frame when `support.is_some()`.
    local_ledge: Vec3,
    local_front: Vec3,
    /// `0` = hanging, `1` = starting climb, `2` = climbing onto ledge.
    phase: u8,
    /// Frames spent in the current phase (`_14`).
    frames: u32,
    /// Windup frames remaining before `tryHangSlipUp` (`_16`).
    slip_wait: u8,
    /// Queued normal climb once `frames > 18` (`_1B`).
    want_climb: bool,
    /// Queued back-stick drop once `frames >= 20` (`_1D`).
    want_drop: bool,
    /// Grabbed during a jump (not pure fall or back/side grab), enabling A-press fast slip-up (`_1E`).
    from_jump: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Hang {
    active: Option<ActiveHang>,
    /// `mHangTimer` (60 Hz frames until another ledge grab is permitted).
    pub(super) cooldown: u32,
    /// Last grounded feet position (`getLastGroundPos` for `isEnableBackHang`/`isEnableSideHang`).
    last_ground: Option<Vec3>,
}

impl Hang {
    pub(super) fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub(super) fn phase(&self) -> u8 {
        self.active.map_or(0, |a| a.phase)
    }

    pub(super) fn frames(&self) -> u32 {
        self.active.map_or(0, |a| a.frames)
    }

    pub(super) fn clear(&mut self) {
        self.active = None;
        self.cooldown = 0;
        self.last_ground = None;
    }
}

/// Result of one 60 Hz frame of `MarioHang`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Motion {
    /// Hanging still on the ledge (zero velocity, zero gravity).
    Held,
    /// Climbing forward onto the ledge at `CLIMB_SPEED` (`3.6 m/s`).
    Climbing(Vec3),
    /// Finished normal climb and landed on top of the ledge.
    Climbed,
    /// Launched via `tryHangSlipUp` (`7.2 m/s` up + `3.0 m/s` forward).
    SlipUp(Vec3),
    /// Dropped off the ledge (`-1.0 m` pushback, enters free fall).
    Drop,
}

impl State {
    fn hang_support_pose(&self, c: &CompiledLevel, support: Support) -> Option<(Vec3, Quat, Vec3)> {
        match support {
            Support::Platform(i) => {
                let (pos, rot) = c.level.platforms[i].pose(self.time * c.time_scale);
                Some((pos, rot, Vec3::ONE))
            }
            Support::Mesh(j) => {
                let (pos, rot) = self.mesh_pose(c, j);
                Some((pos, rot, self.mesh_scale(c, j)))
            }
            Support::Collapse(_) => None,
        }
    }

    /// Whether Mario is allowed to attempt or continue a Galaxy ledge hang.
    fn galaxy_hang_allowed(&self, c: &CompiledLevel, in_water: bool) -> bool {
        self.foot_rules.is_some_and(|foot| foot.hang)
            && !in_water
            && !self.riding_yoshi
            && !self.ground_pound
            // The game's hang never asks for the cloud form.
            && (!self.cloud_form || self.cloud_source_laws(c))
            && !self.galaxy_wall.is_blown()
            && self.galaxy_burn.is_none()
            && self.pole.is_none()
            && self.launcher.is_none()
            && !self.diving
    }

    /// Attempt to grab a ledge along probe direction `probe_dir`.
    fn try_grab_along(&mut self, c: &CompiledLevel, probe_dir: Vec3, allow_slip_up: bool) -> bool {
        let up = self.up;
        let body = self.body_radius();
        let feet = self.position - up * body;
        let wall_origin = feet + up * 0.55;
        let Some(wall_hit) = self.surface_hit(c, wall_origin, probe_dir * FRONT_WALL_REACH) else {
            return false;
        };
        let wall_normal = (wall_hit.normal - up * wall_hit.normal.dot(up)).normalize_or_zero();
        if wall_normal == Vec3::ZERO || wall_hit.normal.dot(up).abs() > 0.25 {
            return false;
        }
        // `getFrontWallNorm().dot(direction) >= -0.8f` rejects glancing angles (`MarioHang.cpp:150`).
        if wall_normal.dot(probe_dir) >= FRONT_DOT_MAX {
            return false;
        }
        let front = -wall_normal;
        let wall_point = wall_origin + probe_dir * wall_hit.distance;
        // Probe downward just past the wall lip (`12 cm` inward) to locate the ledge top (`_4A4`).
        let probe_top = wall_point + front * 0.12 + up * (WALL_HANG_MY_HEIGHT - 0.55 + 0.05);
        let probe_len = WALL_HANG_MY_HEIGHT + 0.15;
        let Some(top_hit) = self.floor_hit(c, probe_top, probe_len) else {
            return false;
        };
        if top_hit.normal.dot(up) <= 0.707 {
            return false;
        }
        let ledge_top = probe_top - up * top_hit.distance;
        let height_from_mario = (ledge_top - feet).dot(up);
        if !(WALL_HANG_MIN_HEIGHT..=WALL_HANG_MY_HEIGHT).contains(&height_from_mario) {
            return false;
        }
        let lip = wall_point + up * ((ledge_top - wall_point).dot(up));
        // Shadow floor check (`MarioHang.cpp:344-362`).
        if let Some(shadow) = self.floor_hit(c, feet + up * 0.10, 4.0) {
            if shadow.normal.dot(up) > 0.707 {
                let wall_up_slope = wall_hit.normal.dot(up).clamp(0.0, 0.2);
                let min_gr_height = WALL_HANG_GR_HEIGHT - 0.30 * (5.0 * wall_up_slope);
                let shadow_pos = feet + up * 0.10 - up * shadow.distance;
                if (lip - shadow_pos).dot(up) < min_gr_height {
                    return false;
                }
            }
        }
        // Forward clearance above the ledge lip (`MarioHang.cpp:154`).
        let clear_start = lip - front * CLEARANCE_BACK + up * CLEARANCE_UP;
        if self
            .surface_hit(c, clear_start, front * CLEARANCE_LEN)
            .is_some()
        {
            return false;
        }
        // Head ceiling clearance (`MarioHang.cpp:647`).
        if self
            .surface_hit(c, lip - front * 0.10 + up * 0.10, up * HEAD_CEIL_MIN)
            .is_some()
        {
            return false;
        }
        // Record moving-wall support local coordinates (`MarioHang::recordWallPolygon`).
        let (support, local_ledge, local_front) = match wall_hit.support {
            Some(sup) => {
                if let Some((pos, rot, scale)) = self.hang_support_pose(c, sup) {
                    let inv = rot.conjugate();
                    (
                        Some(sup),
                        (inv * (lip - pos)) / scale,
                        (inv * front).normalize_or(front),
                    )
                } else {
                    (None, Vec3::ZERO, Vec3::ZERO)
                }
            }
            None => (None, Vec3::ZERO, Vec3::ZERO),
        };
        let from_jump = allow_slip_up && self.airborne_from_jump;
        let wall_standoff = self
            .foot_rules
            .and_then(|foot| foot.stance)
            .map_or(body, |stance| stance.body_radius);
        self.position = lip - front * (wall_standoff + 0.02) + up * (body - 0.15);
        self.velocity = Vec3::ZERO;
        self.facing = front;
        self.grounded = false;
        self.long_jump = false;
        self.backflip_hold = false;
        self.galaxy_flight = None;
        self.galaxy_walk.stops();
        self.slope = Default::default();
        self.galaxy_hang.active = Some(ActiveHang {
            front,
            ledge: lip,
            support,
            local_ledge,
            local_front,
            phase: 0,
            frames: 0,
            slip_wait: 0,
            want_climb: false,
            want_drop: false,
            from_jump,
        });
        true
    }

    /// Check `Mario::checkHang`: front (`isEnableHang`), back (`isEnableBackHang`), and side
    /// (`isEnableSideHang`) ledge grabs (`MarioHang.cpp:74-295, 305-522`).
    fn try_start_galaxy_hang(
        &mut self,
        c: &CompiledLevel,
        desired: Vec3,
        vertical_speed: f32,
    ) -> bool {
        if self.grounded || vertical_speed > 0.0 || self.galaxy_hang.cooldown > 0 {
            return false;
        }
        let up = self.up;
        let facing = (self.facing - up * self.facing.dot(up)).normalize_or_zero();
        if facing == Vec3::ZERO {
            return false;
        }
        // 1. Front ledge hang (`isEnableHang`).
        if self.try_grab_along(c, facing, true) {
            return true;
        }
        // 2. Back and side cliff-edge grabs (`isEnableBackHang`, `isEnableSideHang`):
        //    only when stepping slowly off a ledge (not jumping), stick <= 0.8, horizontal speed <= 0.5*top,
        //    within 1.60 m vertically and 0.84 m horizontally of `last_ground`.
        if self.airborne_from_jump || desired.length() > BACK_HANG_STICK_MAX {
            return false;
        }
        let horiz_speed = (self.velocity - up * self.velocity.dot(up)).length();
        if horiz_speed > BACK_HANG_SPEED_MAX {
            return false;
        }
        let Some(last_ground) = self.galaxy_hang.last_ground else {
            return false;
        };
        let feet = self.position - up * self.body_radius();
        let diff = last_ground - feet;
        let drop = diff.dot(up);
        let horiz_dist = (diff - up * drop).length();
        if !(0.0..BACK_HANG_DROP_MAX).contains(&drop) || horiz_dist >= BACK_HANG_DIST_MAX {
            return false;
        }
        // Back wall grab (`-facing`) first, then left/right side walls (`±side`).
        if self.try_grab_along(c, -facing, false) {
            return true;
        }
        let side = up.cross(facing).normalize_or_zero();
        side != Vec3::ZERO
            && (self.try_grab_along(c, side, false) || self.try_grab_along(c, -side, false))
    }

    fn galaxy_hang_can_climb(&self, c: &CompiledLevel, hang: ActiveHang) -> bool {
        let up = self.up;
        // Ceiling check (`MarioHang.cpp:760`: `calcDistToCeil(false) < 160.0f`).
        if self
            .surface_hit(c, hang.ledge + up * 0.05, up * CLIMB_CEIL_MIN)
            .is_some()
        {
            return false;
        }
        // Front obstacle check (`MarioHang.cpp:765`: `ledge + up * 30`, `front * 60`).
        if self
            .surface_hit(
                c,
                hang.ledge + up * CLIMB_FRONT_UP,
                hang.front * CLIMB_FRONT_LEN,
            )
            .is_some()
        {
            return false;
        }
        true
    }

    /// One 60 Hz frame of `MarioHang` (`checkHang`, `MarioHang::update`, `tryClimb`, `close`).
    #[inline(never)]
    pub(super) fn galaxy_hang_frame(
        &mut self,
        c: &CompiledLevel,
        desired: Vec3,
        vertical_speed: f32,
        jump_edge: bool,
        in_water: bool,
    ) -> Option<Motion> {
        if !self.foot_rules.is_some_and(|foot| foot.hang) {
            return None;
        }
        if self.grounded {
            self.galaxy_hang.last_ground = Some(self.position - self.up * self.body_radius());
        }
        if !self.galaxy_hang_allowed(c, in_water) {
            if self.galaxy_hang.active.is_some() {
                self.galaxy_hang.active = None;
                self.galaxy_hang.cooldown = HANG_COOLDOWN_FRAMES;
            }
            return None;
        }
        if self.galaxy_hang.active.is_none() {
            self.galaxy_hang.cooldown = self.galaxy_hang.cooldown.saturating_sub(1);
            if self.try_start_galaxy_hang(c, desired, vertical_speed) {
                return Some(Motion::Held);
            }
            return None;
        }
        let up = self.up;
        let body = self.body_radius();
        let mut hang = self.galaxy_hang.active.unwrap();
        // Track moving wall pose (`MarioHang.cpp:575-586`: `PSMTXMultVecSR(baseMtx, &_28, &normal)`).
        if let Some(sup) = hang.support {
            if let Some((pos, rot, scale)) = self.hang_support_pose(c, sup) {
                let new_front = rot * hang.local_front;
                let flat_front = (new_front - up * new_front.dot(up)).normalize_or_zero();
                if flat_front == Vec3::ZERO || new_front.dot(up).abs() > 0.35 {
                    self.position -= hang.front * DROP_BACK_PUSH;
                    self.galaxy_hang.active = None;
                    self.galaxy_hang.cooldown = HANG_COOLDOWN_FRAMES;
                    self.grounded = false;
                    self.velocity = Vec3::ZERO;
                    return Some(Motion::Drop);
                }
                let new_ledge = pos + rot * (hang.local_ledge * scale);
                let delta = new_ledge - hang.ledge;
                hang.ledge = new_ledge;
                hang.front = flat_front;
                if hang.phase == 0 {
                    let wall_standoff = self
                        .foot_rules
                        .and_then(|foot| foot.stance)
                        .map_or(body, |stance| stance.body_radius);
                    self.position =
                        hang.ledge - hang.front * (wall_standoff + 0.02) + up * (body - 0.15);
                } else {
                    self.position += delta;
                }
            }
        }
        self.facing = hang.front;
        hang.frames += 1;

        // Pending fast slip-up windup (`MarioHang.cpp:587-598`).
        if hang.slip_wait > 0 {
            hang.slip_wait -= 1;
            if hang.slip_wait == 0 {
                // `MarioHang::close()` -> `tryHangSlipUp()` (`MarioJump.cpp:970-991`).
                self.galaxy_hang.active = None;
                self.galaxy_hang.cooldown = HANG_COOLDOWN_FRAMES;
                self.position = hang.ledge + up * (body + 0.05) + hang.front * 0.15;
                self.grounded = false;
                self.airborne_from_jump = true;
                self.facing = hang.front;
                let launch = up * SLIP_UP_HEIGHT + hang.front * SLIP_UP_FRONT;
                self.velocity = launch;
                return Some(Motion::SlipUp(launch));
            }
            self.galaxy_hang.active = Some(hang);
            self.velocity = Vec3::ZERO;
            return Some(Motion::Held);
        }

        match hang.phase {
            0 => {
                // Forced drops (`MarioHang.cpp:634-650`).
                let feet = self.position - up * body;
                let floor_too_close = self
                    .floor_hit(c, feet + up * 0.10, DROP_SHADOW_HEIGHT + 0.10)
                    .is_some_and(|hit| {
                        hit.distance - 0.10 < DROP_SHADOW_HEIGHT && hit.normal.dot(up) > 0.707
                    });
                let head_blocked = self
                    .surface_hit(
                        c,
                        hang.ledge - hang.front * 0.10 + up * 0.10,
                        up * HEAD_CEIL_MIN,
                    )
                    .is_some();
                if floor_too_close || head_blocked {
                    self.position -= hang.front * DROP_BACK_PUSH;
                    self.galaxy_hang.active = None;
                    self.galaxy_hang.cooldown = HANG_COOLDOWN_FRAMES;
                    self.grounded = false;
                    self.velocity = Vec3::ZERO;
                    return Some(Motion::Drop);
                }

                // A press -> `tryClimb(true)` (`MarioHang.cpp:681, 756-803`).
                if jump_edge && self.galaxy_hang_can_climb(c, hang) {
                    if hang.from_jump && hang.frames < SLIP_UP_WINDOW_FRAMES {
                        hang.slip_wait = SLIP_UP_WINDUP_FRAMES;
                        hang.want_climb = true;
                    } else if hang.frames > CLIMB_WAIT_FRAMES {
                        hang.phase = 1;
                        hang.frames = 0;
                    } else {
                        hang.want_climb = true;
                    }
                }

                // Stick forward/backward (`MarioHang.cpp:689-723`).
                let stick_len = desired.length();
                if hang.slip_wait == 0 && hang.phase == 0 {
                    let dot = if stick_len >= STICK_THRESHOLD {
                        desired.normalize().dot(hang.front)
                    } else {
                        0.0
                    };
                    let mut dir = if dot > 0.5 {
                        1
                    } else if dot < -0.5 {
                        2
                    } else {
                        0
                    };
                    if hang.want_drop {
                        dir = 2;
                    }
                    match dir {
                        1 => {
                            if hang.frames > CLIMB_WAIT_FRAMES
                                && self.galaxy_hang_can_climb(c, hang)
                            {
                                hang.phase = 1;
                                hang.frames = 0;
                            }
                        }
                        2 => {
                            if hang.frames < BACK_DROP_WAIT_FRAMES {
                                hang.want_drop = true;
                            } else {
                                self.position -= hang.front * DROP_BACK_PUSH;
                                self.galaxy_hang.active = None;
                                self.galaxy_hang.cooldown = HANG_COOLDOWN_FRAMES;
                                self.grounded = false;
                                self.velocity = Vec3::ZERO;
                                return Some(Motion::Drop);
                            }
                        }
                        _ => {}
                    }
                }

                if hang.want_climb
                    && hang.phase == 0
                    && hang.slip_wait == 0
                    && hang.frames > CLIMB_WAIT_FRAMES
                {
                    if self.galaxy_hang_can_climb(c, hang) {
                        hang.phase = 1;
                        hang.frames = 0;
                    } else {
                        hang.want_climb = false;
                    }
                }

                self.galaxy_hang.active = Some(hang);
                self.velocity = Vec3::ZERO;
                Some(Motion::Held)
            }
            1 => {
                // Start climb onto ledge (`MarioHang.cpp:651-662`).
                hang.phase = 2;
                hang.frames = 0;
                self.position = hang.ledge + up * (body + 0.02) + hang.front * 0.06;
                self.galaxy_hang.active = Some(hang);
                self.velocity = Vec3::ZERO;
                Some(Motion::Held)
            }
            _ => {
                // Phase 2: move forward at `6 cm/frame` (`3.6 m/s`) until grounded on top (`MarioHang.cpp:663-673`).
                let vel = hang.front * CLIMB_SPEED;
                if hang.frames >= CLIMB_DURATION_FRAMES {
                    let feet = self.position - up * body;
                    if let Some(floor) = self.floor_hit(c, feet + up * 0.25, 0.60) {
                        self.position = feet + up * (0.25 - floor.distance + body);
                        self.grounded = true;
                        self.floor_normal = floor.normal;
                        self.support = floor.support;
                        self.ground_velocity = floor.velocity;
                        self.ground_props = floor.props;
                        self.velocity = Vec3::ZERO;
                        self.galaxy_hang.active = None;
                        self.galaxy_hang.cooldown = HANG_COOLDOWN_FRAMES;
                        return Some(Motion::Climbed);
                    }
                    self.galaxy_hang.active = None;
                    self.galaxy_hang.cooldown = HANG_COOLDOWN_FRAMES;
                    return Some(Motion::Drop);
                }
                self.galaxy_hang.active = Some(hang);
                self.velocity = vel;
                Some(Motion::Climbing(vel))
            }
        }
    }
}
